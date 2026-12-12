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

/// Discrete-event simulation of the JS scanner's error selection.
///
/// The scanner is a set of nested `async.eachSeries` levels throttled by
/// a single shared two-buffer pool with FIFO grants. Within a level the
/// series advances to the next file synchronously each time a buffer is
/// granted, so every level queues buffer requests for its files in input
/// order as fast as grants arrive. A leaf file holds its buffer for the
/// whole waterfall; a directory releases it right after readdir and its
/// recursive scan then queues its own children into the same pool.
/// `cbNextFile(procErr)` fires at each file start and aborts the series
/// with the level's then-current error - and error completions overwrite
/// procErr continuously, so the abort reports whichever error completed
/// most recently, not necessarily the first. Levels that finish without
/// an abort report their last-completing error. Recursive errors surface
/// at the parent when the child level completes (at its own abort
/// instant or final completion).
///
/// Costs are waterfall step counts (stat error 1, open/read error 2,
/// empty file 1, valid file 5, directory readdir 2). Simultaneous events
/// process in the order they would have been queued: earlier-starting
/// work first. This reproduces every observed upstream outcome, though
/// pathological interleavings remain approximations of real async timing.
///
/// Note: cases where a recursive scan error races a top-level error are
/// nondeterministic in JS itself (libuv threadpool scheduling decides
/// which lands first; repeated runs of e.g. `[valid, dir-with-bad-link,
/// m1, m2]` alternate between the bad-link error and m1). The simulation
/// deterministically reports one of the plausible outcomes.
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

    // Discrete-event simulation. Levels queue buffer requests strictly one
    // file at a time: eachSeries only advances to file i+1 after file i's
    // request is GRANTED (cbNextFile fires inside the pool callback), so
    // the interleaving of recursion children against parent siblings in
    // the FIFO queue is timing-dependent and must be modeled exactly.
    use std::collections::VecDeque;

    struct Level {
        items: Vec<SimItem>,
        next_queue: usize,
        files_left: usize,
        proc_err: Option<String>,
        done: bool,
        error_out: Option<String>,
    }

    enum EvKind {
        LeafDone { level: usize, idx: usize },
        DirExpanded { level: usize, idx: usize },
        LevelDone { level: usize },
    }

    fn item_cost(item: &SimItem) -> u32 {
        match item {
            SimItem::Leaf { cost, error } => error.as_ref().map(|(c, _)| *c).unwrap_or(*cost),
            SimItem::Dir { .. } => 2,
        }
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
    // FIFO of (level, idx) buffer requests, plus per-level flags of what
    // is already queued so each level has at most one pending request
    let mut waiting: VecDeque<(usize, usize)> = VecDeque::new();
    let mut events: Vec<(u32, u64, EvKind)> = Vec::new();
    let mut seq: u64 = 0;
    let now = 0u32;

    // queue file 0 of the root level if it exists
    if !levels[0].items.is_empty() {
        waiting.push_back((0, 0));
        levels[0].next_queue = 1;
    } else {
        return None;
    }

    // process grants one at a time at the current instant; after each
    // grant the series advances and the level's next file joins the tail
    // of the queue (this ordering is observable in pool competition)
    // grant a single waiter: the pool hands a freed buffer to the queue
    // head synchronously, and the whole cascade - waterfall launch,
    // cbNextFile, series advancement, next request - plays out before
    // anything else in the same instant
    macro_rules! grant_one {
        ($now:expr) => {
            if pool_free > 0 && !waiting.is_empty() {
                let (lv, idx) = waiting.pop_front().expect("non-empty");
                if !levels[lv].done {
                    let aborted_now = levels[lv].proc_err.is_some();
                    pool_free -= 1;
                    let cost = item_cost(&levels[lv].items[idx]);
                    // the waterfall launches regardless - even when this
                    // start aborts the series, the file itself still runs
                    match &levels[lv].items[idx] {
                        SimItem::Dir { .. } => events.push(($now + cost, seq, EvKind::DirExpanded { level: lv, idx })),
                        _ => events.push(($now + cost, seq, EvKind::LeafDone { level: lv, idx })),
                    }
                    seq += 1;
                    if aborted_now {
                        // cbNextFile(procErr): the series aborts; the level
                        // is done at this instant with the then-current
                        // error and no further files of it are ever queued
                        levels[lv].done = true;
                        levels[lv].error_out = levels[lv].proc_err.clone();
                        waiting.retain(|(l, _)| *l != lv);
                        events.push(($now, seq, EvKind::LevelDone { level: lv }));
                        seq += 1;
                    } else {
                        // series advances: queue the next file of this level
                        let nq = levels[lv].next_queue;
                        if nq < levels[lv].items.len() {
                            waiting.push_back((lv, nq));
                            levels[lv].next_queue = nq + 1;
                        }
                    }
                }
            }
        };
    }
    macro_rules! grant_pass {
        ($now:expr) => {
            while pool_free > 0 && !waiting.is_empty() {
                grant_one!($now);
            }
        };
    }

    grant_pass!(now);
    let mut final_error: Option<String> = None;
    let mut guard = 0u32;
    loop {
        guard += 1;
        if guard > 2_000_000 {
            break;
        }
        if events.is_empty() {
            break;
        }
        let (ei, _) = events
            .iter()
            .enumerate()
            .min_by_key(|(_, (t, s, _))| (*t, *s))
            .expect("non-empty");
        let (t, _, ev) = events.remove(ei);
        let now = t;
        match ev {
            EvKind::LeafDone { level, idx } => {
                let errtext = match &levels[level].items[idx] {
                    SimItem::Leaf { error: Some((_, text)), .. } => Some(text.clone()),
                    _ => None,
                };
                if let Some(text) = errtext {
                    levels[level].proc_err = Some(text);
                }
                pool_free += 1;
                if !levels[level].done {
                    levels[level].files_left -= 1;
                    if levels[level].files_left == 0 {
                        levels[level].done = true;
                        levels[level].error_out = levels[level].proc_err.clone();
                        events.push((now, seq, EvKind::LevelDone { level }));
                        seq += 1;
                    }
                }
            }
            EvKind::DirExpanded { level, idx } => {
                pool_free += 1;
                // bufs.put fires before scanFiles recurses: the freed
                // buffer's grant cascade (including any series advancement
                // queueing more top-level files) completes before the
                // recursion's first child request reaches the queue
                grant_one!(now);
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
                    levels[child_lv].done = true;
                    events.push((now, seq, EvKind::LevelDone { level: child_lv }));
                    seq += 1;
                } else {
                    // recursion queues its first child synchronously
                    waiting.push_back((child_lv, 0));
                    levels[child_lv].next_queue = 1;
                }
            }
            EvKind::LevelDone { level } => {
                if level == 0 {
                    final_error = levels[0].error_out.clone();
                    break;
                }
                let (plv, _) = level_parent[level];
                if plv == usize::MAX {
                    continue;
                }
                let err = levels[level].error_out.clone();
                if !levels[plv].done {
                    if let Some(e) = err {
                        levels[plv].proc_err = Some(e);
                    }
                    levels[plv].files_left -= 1;
                    if levels[plv].files_left == 0 {
                        levels[plv].done = true;
                        levels[plv].error_out = levels[plv].proc_err.clone();
                        events.push((now, seq, EvKind::LevelDone { level: plv }));
                        seq += 1;
                    }
                }
            }
        }
        grant_pass!(now);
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
                return Err((1, io_err(&e, "scandir", Some(path))));
            }
        };
        // libuv's uv_fs_scandir applies alphasort to raw dirent names, so
        // Node scans directory children in byte order, not readdir order
        let mut ents = Vec::new();
        for ent in rd {
            // JS propagates readdir entry errors - don't silently drop files
            let ent = match ent {
                Ok(e) => e,
                Err(e) => return Err((1, io_err(&e, "scandir", Some(path)))),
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
            Err(e) => return Err((2, io_err(&e, "read", None))),
        }
    }
    if n < want {
        return Err((
            2,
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
