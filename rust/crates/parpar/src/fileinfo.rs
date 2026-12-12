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
/// empirically stable. The scanner is `async.eachSeries` throttled only by
/// a two-buffer pool: a file starts as soon as a buffer frees, and
/// `cbNextFile(procErr)` at file start aborts the series with the error
/// most recently completed at that point. Two timelines matter
/// separately:
///
/// - slot occupancy: how long an item holds its buffer. Leaf files hold
///   it for their whole waterfall (stat/open/read/md5/close), but a
///   directory releases it right after readdir - the recursive child scan
///   proceeds in the background without occupying the parent's slot.
/// - error visibility: when an error becomes the current procErr. Leaf
///   errors are visible the moment their waterfall completes (which also
///   frees the slot); a directory's recursive error surfaces only when
///   the child scan fully completes, long after the slot was released.
///
/// If no file ever starts after an error completes, the scan finishes
/// normally and the last-completing error wins.
///
/// Costs are waterfall-step counts (stat error 1, open/read error 2,
/// empty file 1, valid file 5, directory slot 2). Reproduces every
/// observed upstream outcome; the recursive-error timing itself stays an
/// approximation (100 + child count).
fn scan_level(
    files: &[String],
    recurse: Recurse,
    skip_symlinks: bool,
    progress: &Option<Arc<AtomicUsize>>,
    results: &mut Vec<FileInfo>,
) -> Result<(), String> {
    // per-item: (slot cost, error visibility time, error text)
    let mut items: Vec<(u32, Option<u32>, Option<String>)> = Vec::new();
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
                items.push((cost, None, None));
            }
            Ok(ScanResult::Children(kids)) => {
                let names: Vec<String> = kids.iter().map(|(_, n, _)| n.clone()).collect();
                let depth = kids.first().map(|(_, _, r)| *r).unwrap_or(recurse);
                match scan_level(&names, depth, skip_symlinks, progress, results) {
                    Ok(()) => items.push((2, None, None)),
                    // the slot frees after readdir; the recursive error
                    // surfaces only when the child scan fully completes
                    Err(e) => items.push((2, Some(100 + names.len() as u32), Some(e))),
                }
            }
            Ok(ScanResult::Skip) => items.push((1, None, None)),
            Err((cost, e)) => items.push((cost, Some(cost), Some(e))),
        }
    }
    if items.iter().all(|(_, _, e)| e.is_none()) {
        return Ok(());
    }
    // event simulation over the two-buffer pool. Two file slots start at
    // t0; every slot-free starts the next pending file at that instant.
    // Error visibility and slot-freeing coincide for leaf errors (the
    // completion handler sets procErr and then returns the buffer), so
    // error events at the same timestamp process first.
    #[derive(Clone, Copy, PartialEq, PartialOrd)]
    enum Ev {
        Error = 0,
        SlotFree = 1,
    }
    let n = items.len();
    // start times: file 0/1 at 0; file i starts when the i-1th slot frees
    let mut pending: Vec<(u32, Ev, usize)> = Vec::new();
    for i in 0..2.min(n) {
        let st = 0u32;
        pending.push((st + items[i].0, Ev::SlotFree, i));
        if let (Some(et), Some(_)) = (items[i].1, &items[i].2) {
            pending.push((st + et, Ev::Error, i));
        }
    }
    // index of next file to start: files 0,1 already started when present
    let mut to_start = if n >= 2 { 2 } else { n };
    let mut winner: Option<String> = None;
    let mut current_err: Option<String> = None;
    let mut err_order: Vec<usize> = Vec::new();
    while !pending.is_empty() {
        // pop earliest by (time, pos, kind): simultaneous completions
        // process in input order, and within one file's completion the
        // error lands before the buffer release starts the next file
        let (idx, _) = pending
            .iter()
            .enumerate()
            .min_by_key(|(_, (t, k, p))| (*t, *p, *k as u8))
            .unwrap();
        let (t, kind, pos) = pending.remove(idx);
        match kind {
            Ev::Error => {
                current_err = items[pos].2.clone();
                err_order.push(pos);
            }
            Ev::SlotFree => {
                if to_start < n {
                    let st = to_start;
                    to_start += 1;
                    pending.push((t + items[st].0, Ev::SlotFree, st));
                    if let (Some(et), Some(_)) = (items[st].1, &items[st].2) {
                        pending.push((t + et, Ev::Error, st));
                    }
                    if let Some(e) = &current_err {
                        winner = Some(e.clone());
                        break;
                    }
                }
            }
        }
    }
    if let Some(e) = winner {
        return Err(e);
    }
    // no abort: the last-completing error in event order wins
    if let Some(&pos) = err_order.last() {
        return Err(items[pos].2.clone().expect("errors exist"));
    }
    Err(items
        .iter()
        .find_map(|(_, _, e)| e.clone())
        .expect("errors exist"))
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
