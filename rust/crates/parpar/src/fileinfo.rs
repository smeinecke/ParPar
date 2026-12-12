//! Port of the `fileInfo` scanner at the end of lib/par2gen.js:
//! stat (+ optional lstat for skip-symlinks), directory recursion with a
//! numeric depth, 16KiB head-read for `md5_16k`, the `d41d8c...` empty
//! constant and the `size < 16KiB` whole-file digest reuse.
//!
//! JS runs the stat/read waterfalls through a BufferPool concurrency gate
//! (default 2). Here a worker pool over a shared queue provides the same
//! parallelism; results are pushed in completion order like JS (the PAR2
//! model sorts by file ID anyway).

use crate::args::Recurse;
use crate::compat::{errno_info, node_fs_error};
use md5::{Digest, Md5};
use std::collections::VecDeque;
use std::io::Read;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// MD5 of the empty string (JS: `Buffer.from('d41d8c...','hex')`).
pub const EMPTY_MD5: [u8; 16] = [
    0xd4, 0x1d, 0x8c, 0xd9, 0x8f, 0x00, 0xb2, 0x04, 0xe9, 0x80, 0x09, 0x98, 0xec, 0xf8, 0x42, 0x7e,
];

const HEAD_READ: usize = 16384;

/// One scanned input file (`{name, size, md5_16k, md5?}` in JS).
#[derive(Debug, Clone, Default)]
pub struct FileInfo {
    /// The path as passed/readdir-joined (display names derive later).
    /// Like Node's UTF-8 strings, non-UTF-8 names are lossy here.
    pub name: String,
    /// Filesystem path corresponding to `name`. Kept as a PathBuf so the
    /// file reading stages avoid repeated string-to-path conversion; it is
    /// not a mechanism for preserving non-UTF-8 names (Node does not either).
    pub fs_path: Option<std::path::PathBuf>,
    /// Set by the displayNameFormat pass in the solver stage.
    pub display_name: Option<String>,
    /// `file._fullPath` - resolved absolute path (displayNameFormat 'common').
    pub full_path: Option<String>,
    pub size: u64,
    pub md5_16k: [u8; 16],
    /// Present for empty files and files smaller than 16KiB (the whole
    /// file was hashed by the head read).
    pub md5: Option<[u8; 16]>,
}

impl FileInfo {
    /// Path suitable for filesystem syscalls - the raw PathBuf when the
    /// display name was lossy, else `name`.
    pub fn fs_path(&self) -> &std::path::Path {
        self.fs_path
            .as_deref()
            .unwrap_or_else(|| std::path::Path::new(&self.name))
    }
}

/// `path.join` on POSIX - joins then normalizes `.`/`..` and collapses
/// duplicate separators. Node's join resolves dot segments.
fn node_path_join(base: &str, name: &str) -> String {
    let joined = if base.is_empty() {
        name.to_string()
    } else {
        format!("{}/{}", base.trim_end_matches('/'), name)
    };
    // normalize: collapse '//' and resolve '.'/'..' segments
    let abs = joined.starts_with('/');
    let mut segs: Vec<&str> = Vec::new();
    for part in joined.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if !segs.is_empty() && *segs.last().unwrap() != ".." {
                    segs.pop();
                } else if !abs {
                    segs.push("..");
                }
            }
            s => segs.push(s),
        }
    }
    let mut out = String::new();
    if abs {
        out.push('/');
    }
    out.push_str(&segs.join("/"));
    if out.is_empty() {
        out.push('.');
    }
    out
}

/// `ParPar.fileInfo(files, recurse, skipSymlinks, concurrency)` -
/// synchronous Rust version; `progress` (if given) is bumped per
/// completed file for the 200ms-interval scan display.
pub fn file_info(
    files: &[String],
    recurse: Recurse,
    skip_symlinks: bool,
    concurrency: usize,
    progress: Option<Arc<AtomicUsize>>,
) -> Result<Vec<FileInfo>, String> {
    // JS scans with `async.eachSeries` over a buffer pool sized by
    // `concurrency`: quasi-serial, depth-first, input ordered. Errors do
    // not stop the series in practice (cbNextFile fires synchronously with
    // the pre-error procErr), so scan results accumulate across failures
    // and the reported error is timing-derived but empirically stable:
    // a scan level of one or two items reports its LAST failing entry,
    // while three or more report the FIRST (the series aborts once a later
    // file starts after the first error completes). Rust scans serially in
    // the same order and applies that selection deterministically.
    let _ = concurrency; // parallelism is a JS-invisible implementation detail
    let mut results = Vec::new();
    scan_level(files, recurse, skip_symlinks, &progress, &mut results)
        .map(|_| results)
}

/// One scanFiles() recursion level: scan entries in input order, then
/// select the error JS would report.
///
/// JS error selection is an emergent artifact of the async scanner, but
/// empirically stable. The scan is simulated below as a discrete-event
/// system mirroring the JS control flow: see scan_error_simulation for
/// the model. This function performs the real scan serially (input
/// order, depth-first) and builds the cost tree the simulation needs.
fn scan_level(
    files: &[String],
    recurse: Recurse,
    skip_symlinks: bool,
    progress: &Option<Arc<AtomicUsize>>,
    results: &mut Vec<FileInfo>,
) -> Result<(), String> {
    let mut items: Vec<SimItem> = Vec::new();
    for file in files {
        let fs_path = std::path::PathBuf::from(file);
        match scan_one(&fs_path, file, recurse, skip_symlinks) {
            Ok(ScanResult::File(info)) => {
                // empty files short-wire right after stat; non-empty ones
                // run the full open/read/md5/close waterfall
                let cost = if info.size == 0 { 1 } else { 5 };
                results.push(info);
                if let Some(p) = progress {
                    p.fetch_add(1, Ordering::Relaxed);
                }
                items.push(SimItem::leaf(cost, None));
            }
            Ok(ScanResult::Children(kids)) => {
                let names: Vec<String> = kids.iter().map(|(_, n, _)| n.clone()).collect();
                let depth = kids.first().map(|(_, _, r)| *r).unwrap_or(recurse);
                let sub = scan_level_items(&names, depth, skip_symlinks, progress, results);
                items.push(SimItem::Dir { children: sub });
            }
            Ok(ScanResult::Skip) => items.push(SimItem::leaf(1, None)),
            Err((cost, e)) => items.push(SimItem::leaf(cost, Some((cost, e)))),
        }
    }
    finish_level(items)
}

/// scan_level variant that also yields the simulation items for enclosing
/// directory nodes.
fn scan_level_items(
    files: &[String],
    recurse: Recurse,
    skip_symlinks: bool,
    progress: &Option<Arc<AtomicUsize>>,
    results: &mut Vec<FileInfo>,
) -> Vec<SimItem> {
    let mut items: Vec<SimItem> = Vec::new();
    for file in files {
        let fs_path = std::path::PathBuf::from(file);
        match scan_one(&fs_path, file, recurse, skip_symlinks) {
            Ok(ScanResult::File(info)) => {
                let cost = if info.size == 0 { 1 } else { 5 };
                results.push(info);
                if let Some(p) = progress {
                    p.fetch_add(1, Ordering::Relaxed);
                }
                items.push(SimItem::leaf(cost, None));
            }
            Ok(ScanResult::Children(kids)) => {
                let names: Vec<String> = kids.iter().map(|(_, n, _)| n.clone()).collect();
                let depth = kids.first().map(|(_, _, r)| *r).unwrap_or(recurse);
                let sub = scan_level_items(&names, depth, skip_symlinks, progress, results);
                items.push(SimItem::Dir { children: sub });
            }
            Ok(ScanResult::Skip) => items.push(SimItem::leaf(1, None)),
            Err((cost, e)) => items.push(SimItem::leaf(cost, Some((cost, e)))),
        }
    }
    items
}

/// The scan tree for one level: leaves carry their waterfall step cost
/// and error outcome; directories carry their own scan subtree.
enum SimItem {
    Leaf {
        cost: u32,
        error: Option<(u32, String)>, // (step at which it fails, text)
    },
    Dir {
        children: Vec<SimItem>,
    },
}

impl SimItem {
    fn leaf(cost: u32, error: Option<(u32, String)>) -> Self {
        SimItem::Leaf { cost, error }
    }
}

fn finish_level(items: Vec<SimItem>) -> Result<(), String> {
    if let Some(err) = scan_error_simulation(&items) {
        return Err(err);
    }
    Ok(())
}

/// FIFO-threadpool simulation of the JS scanner's error selection.
///
/// The scanner is a set of nested `async.eachSeries` levels throttled by
/// a single shared two-buffer pool with FIFO grants, running on top of
/// libuv's threadpool. Every filesystem operation (stat/readdir/open/
/// read/close) is one threadpool work item, and for the microsecond-scale
/// operations involved the completion order is the submission order: each
/// completion callback runs to completion synchronously - including the
/// whole buffer-grant cascade, series advancements and any level aborts -
/// before the next work item completes. The simulation therefore models a
/// single FIFO queue of operations, one completion per tick.
///
/// Within a level the series advances to the next file synchronously each
/// time a buffer is granted, so files of all levels interleave in the
/// pool's FIFO wait queue in grant order. A leaf file holds its buffer
/// for the whole waterfall; a directory releases it in the readdir
/// callback (before scanFiles recurses) and the recursive scan queues its
/// children into the same pool. `cbNextFile(procErr)` fires at each grant
/// and aborts the series with the level's then-current error, so the
/// abort reports whichever error completed most recently, not necessarily
/// the first. Error completions overwrite procErr continuously, and the
/// cascade nesting decides propagation order when one level's abort is
/// triggered inside another level's completion: the aborted level's error
/// reaches the parent first and the completing level's own propagation
/// overwrites it after.
///
/// Note: cases where errors race within the width of libuv's four
/// threadpool workers are nondeterministic in JS itself (repeated runs
/// alternate outcomes); the simulation deterministically reports one of
/// the plausible outcomes.
fn scan_error_simulation(items: &[SimItem]) -> Option<String> {
    fn any_error(items: &[SimItem]) -> bool {
        items.iter().any(|it| match it {
            SimItem::Leaf { error: Some(_), .. } => true,
            SimItem::Dir { children } => any_error(children),
            _ => false,
        })
    }
    if !any_error(items) {
        return None;
    }

    use std::collections::VecDeque;

    struct Level {
        items: Vec<SimItem>,
        next_queue: usize,
        files_left: usize,
        proc_err: Option<String>,
        done: bool,
        error_out: Option<String>,
    }

    // one threadpool work item per waterfall step
    #[derive(Clone, Copy)]
    enum Op {
        Stat { level: usize, idx: usize },
        Readdir { level: usize, idx: usize },
        Open { level: usize, idx: usize },
        Read { level: usize, idx: usize },
        Close { level: usize, idx: usize },
    }

    let mut levels: Vec<Level> = vec![Level {
        items: clone_items(items),
        next_queue: 0,
        files_left: items.len(),
        proc_err: None,
        done: false,
        error_out: None,
    }];
    let mut level_parent: Vec<(usize, usize)> = vec![(usize::MAX, usize::MAX)];

    let mut pool_free = 2u32;
    let mut waiting: VecDeque<(usize, usize)> = VecDeque::new();
    let mut ops: VecDeque<Op> = VecDeque::new();
    let mut final_error: Option<String> = None;

    // complete a level synchronously: capture its error, propagate to the
    // parent level (its dir item completes) and cascade up as needed.
    // Mirrors the synchronous callback chain in JS, where scanFiles'
    // completion invokes the parent waterfall's final handler inline.
    fn complete_level(
        lv: usize,
        levels: &mut Vec<Level>,
        level_parent: &[(usize, usize)],
        error: Option<String>,
        final_error: &mut Option<String>,
    ) {
        if levels[lv].done {
            return;
        }
        levels[lv].done = true;
        levels[lv].error_out = error;
        if lv == 0 {
            *final_error = levels[0].error_out.clone();
            return;
        }
        let (plv, _) = level_parent[lv];
        if plv == usize::MAX || levels[plv].done {
            return;
        }
        if let Some(e) = levels[lv].error_out.clone() {
            levels[plv].proc_err = Some(e);
        }
        levels[plv].files_left -= 1;
        if levels[plv].files_left == 0 {
            let err = levels[plv].proc_err.clone();
            complete_level(plv, levels, level_parent, err, final_error);
        }
    }

    // queue the root level's first file, then run the initial grant
    // cascade: the pool allocates both buffers synchronously
    if !levels[0].items.is_empty() {
        waiting.push_back((0, 0));
        levels[0].next_queue = 1;
    } else {
        return None;
    }

    // the simulation proper: process one threadpool completion per tick.
    // Everything inside a completion callback is synchronous: the grant
    // cascade, series advancements, aborts and error propagation.
    //
    // Because Rust macros cannot easily close over this much mutable
    // state, the cascade is written out as a loop inline wherever JS
    // releases a buffer into the pool.
    macro_rules! cascade {
        () => {
            while pool_free > 0 && !waiting.is_empty() {
                let (lv, idx) = waiting.pop_front().expect("non-empty");
                if levels[lv].done {
                    continue;
                }
                let aborted_now = levels[lv].proc_err.is_some();
                pool_free -= 1;
                // the waterfall launches regardless - even when this grant
                // aborts the series, the file itself still runs
                ops.push_back(Op::Stat { level: lv, idx });
                if aborted_now {
                    // cbNextFile(procErr) aborts the series at this
                    // instant; no further files of the level are queued
                    waiting.retain(|(l, _)| *l != lv);
                    let err = levels[lv].proc_err.clone();
                    complete_level(lv, &mut levels, &level_parent, err, &mut final_error);
                } else {
                    let nq = levels[lv].next_queue;
                    if nq < levels[lv].items.len() {
                        waiting.push_back((lv, nq));
                        levels[lv].next_queue = nq + 1;
                    }
                }
            }
        };
    }

    macro_rules! release_buffer {
        () => {
            pool_free += 1;
            cascade!();
        };
    }

    // complete one leaf file (valid or errored): procErr update, buffer
    // release cascade, then filesLeft - the JS completion-handler order,
    // whose nesting decides propagation order across levels
    macro_rules! complete_leaf {
        ($lv:expr, $err:expr) => {
            if let Some(e) = $err {
                levels[$lv].proc_err = Some(e);
            }
            release_buffer!();
            if !levels[$lv].done {
                levels[$lv].files_left -= 1;
                if levels[$lv].files_left == 0 {
                    let err = levels[$lv].proc_err.clone();
                    complete_level($lv, &mut levels, &level_parent, err, &mut final_error);
                }
            }
        };
    }

    cascade!();
    let mut guard: usize = 0;
    while !levels[0].done {
        guard += 1;
        if guard > 4_000_000 {
            break; // pathological-structure backstop; never hit in practice
        }
        let op = match ops.pop_front() {
            Some(o) => o,
            None => break,
        };
        match op {
            Op::Stat { level, idx } => {
                match &levels[level].items[idx] {
                    SimItem::Leaf { cost, error } => {
                        if let Some((step, text)) = error {
                            if *step <= 1 {
                                let text = text.clone();
                                complete_leaf!(level, Some(text));
                                continue;
                            }
                            // fails at the second step - proceed to open
                            ops.push_back(Op::Open { level, idx });
                        } else if *cost == 1 {
                            // empty file or skipped entry: the waterfall
                            // short-wires inside the stat callback
                            complete_leaf!(level, None);
                        } else {
                            ops.push_back(Op::Open { level, idx });
                        }
                    }
                    SimItem::Dir { .. } => {
                        ops.push_back(Op::Readdir { level, idx });
                    }
                }
            }
            Op::Readdir { level, idx } => {
                // bufs.put is the first statement of the readdir callback:
                // the grant cascade completes before scanFiles recurses
                release_buffer!();
                let children = match &levels[level].items[idx] {
                    SimItem::Dir { children } => clone_items(children),
                    _ => unreachable!(),
                };
                let nchild = children.len();
                let child_lv = levels.len();
                levels.push(Level {
                    items: children,
                    next_queue: 0,
                    files_left: nchild,
                    proc_err: None,
                    done: false,
                    error_out: None,
                });
                level_parent.push((level, idx));
                if nchild == 0 {
                    complete_level(child_lv, &mut levels, &level_parent, None, &mut final_error);
                } else {
                    waiting.push_back((child_lv, 0));
                    levels[child_lv].next_queue = 1;
                    // the child request may be grantable immediately if the
                    // cascade above left buffers unclaimed
                    cascade!();
                }
            }
            Op::Open { level, idx } => {
                let fail = match &levels[level].items[idx] {
                    SimItem::Leaf { error: Some((step, text)), .. } if *step == 2 => Some(text.clone()),
                    _ => None,
                };
                if let Some(text) = fail {
                    complete_leaf!(level, Some(text));
                } else {
                    ops.push_back(Op::Read { level, idx });
                }
            }
            Op::Read { level, idx } => {
                let fail = match &levels[level].items[idx] {
                    SimItem::Leaf { error: Some((step, text)), .. } if *step >= 3 => Some(text.clone()),
                    _ => None,
                };
                if let Some(text) = fail {
                    complete_leaf!(level, Some(text));
                } else {
                    ops.push_back(Op::Close { level, idx });
                }
            }
            Op::Close { level, idx } => {
                complete_leaf!(level, None);
            }
        }
    }
    final_error
}

fn clone_items(items: &[SimItem]) -> Vec<SimItem> {
    items
        .iter()
        .map(|it| match it {
            SimItem::Leaf { cost, error } => SimItem::Leaf {
                cost: *cost,
                error: error.clone(),
            },
            SimItem::Dir { children } => SimItem::Dir {
                children: clone_items(children),
            },
        })
        .collect()
}

enum ScanResult {
    File(FileInfo),
    Children(Vec<(std::path::PathBuf, String, Recurse)>),
    Skip,
}

/// The per-file stat+read waterfall. `fs_path` is the filesystem path;
/// `path` is the display name stored in FileInfo.
fn scan_one(
    fs_path: &std::path::Path,
    path: &str,
    recurse: Recurse,
    skip_symlinks: bool,
) -> Result<ScanResult, (u32, String)> {
    let meta = if skip_symlinks {
        std::fs::symlink_metadata(fs_path)
    } else {
        std::fs::metadata(fs_path)
    };
    let meta = match meta {
        Ok(m) => m,
        Err(e) => {
            return Err((1, stat_err(&e, path, skip_symlinks)));
        }
    };
    let ft = meta.file_type();
    if ft.is_dir() {
        if !recurse.enabled() {
            return Ok(ScanResult::Skip);
        }
        let rd = match std::fs::read_dir(fs_path) {
            Ok(r) => r,
            Err(e) => {
                return Err((2, io_err(&e, "scandir", Some(path))));
            }
        };
        // libuv's uv_fs_scandir applies alphasort to raw dirent names, so
        // Node scans directory children in byte order, not readdir order
        let mut ents = Vec::new();
        for ent in rd {
            // JS propagates readdir entry errors - don't silently drop files
            let ent = match ent {
                Ok(e) => e,
                Err(e) => return Err((2, io_err(&e, "scandir", Some(path)))),
            };
            ents.push(ent.file_name());
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            ents.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
        }
        #[cfg(not(unix))]
        ents.sort();
        let mut kids = Vec::new();
        for name in ents {
            // Node represents readdir entries as UTF-8 strings with
            // replacement characters and uses those same strings for the
            // subsequent stat/open calls. Mirror that exactly rather than
            // preserving raw Unix bytes only for recursively discovered
            // files (direct argv is lossy as well).
            let child = node_path_join(path, &name.to_string_lossy());
            kids.push((std::path::PathBuf::from(&child), child, recurse.next()));
        }
        return Ok(ScanResult::Children(kids));
    }
    if skip_symlinks && ft.is_symlink() {
        return Ok(ScanResult::Skip);
    }
    if !ft.is_file() {
        // JS: plain `new Error(file + ' is not a valid file')` - printed
        // via console.error(err) as `Error: msg` + stack; the first line
        // is what we can match deterministically.
        return Err((1, format!("Error: {} is not a valid file", path)));
    }

    let size = meta.len();
    let mut info = FileInfo {
        name: path.to_string(),
        fs_path: Some(fs_path.to_path_buf()),
        display_name: None,
        full_path: None,
        size,
        md5_16k: EMPTY_MD5,
        md5: None,
    };
    if size == 0 {
        info.md5 = Some(EMPTY_MD5);
        return Ok(ScanResult::File(info));
    }
    let mut f = match std::fs::File::open(fs_path) {
        Ok(f) => f,
        Err(e) => return Err((2, io_err(&e, "open", Some(path)))),
    };
    let want = (size as usize).min(HEAD_READ);
    let mut buf = vec![0u8; want];
    // read() may legally return short (FUSE/NFS, truncation) - loop so the
    // 16k hash always covers a full head, and only tag md5 for whole-file reads
    let mut n = 0usize;
    while n < want {
        match f.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(r) => n += r,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err((3, io_err(&e, "read", None))),
        }
    }
    if n < want {
        return Err((
            3,
            format!(
                "Error: Read failure - expected {} bytes, got {} bytes instead.",
                want, n
            ),
        ));
    }
    let mut h = Md5::new();
    h.update(&buf);
    let digest: [u8; 16] = h.finalize().into();
    info.md5_16k = digest;
    if size < HEAD_READ as u64 {
        info.md5 = Some(digest);
    }
    Ok(ScanResult::File(info))
}

/// fs.stat / fs.lstat error -> Node syscall label + inspect format.
fn stat_err(e: &std::io::Error, path: &str, lstat: bool) -> String {
    let errno = e.raw_os_error().unwrap_or(5);
    let (code, desc) = errno_info(errno);
    node_fs_error(
        -errno,
        code,
        desc,
        if lstat { "lstat" } else { "stat" },
        Some(path),
    )
}

fn io_err(e: &std::io::Error, syscall: &str, path: Option<&str>) -> String {
    let errno = e.raw_os_error().unwrap_or(5);
    let (code, desc) = errno_info(errno);
    node_fs_error(-errno, code, desc, syscall, path)
}

impl Recurse {
    /// `typeof recurse == 'number' ? recurse-1 : recurse` - Depth values
    /// decrement per level; Depth<=0 is falsy (dir skipped), negative
    /// numbers are truthy in JS (unlimited).
    fn next(self) -> Recurse {
        match self {
            Recurse::Depth(n) => Recurse::Depth(n.saturating_sub(1)),
            other => other,
        }
    }
    /// JS `if(recurse)` truthiness on the depth.
    fn enabled(self) -> bool {
        match self {
            Recurse::No => false,
            Recurse::All => true,
            Recurse::Depth(n) => n != 0,
        }
    }
}

/// Directory listing join helper kept public for tests.
pub fn join_dir(base: &str, name: &str) -> String {
    node_path_join(base, name)
}

/// A `PathBuf` for filesystem ops derived from the display path.
pub fn to_pathbuf(name: &str) -> PathBuf {
    PathBuf::from(name)
}
