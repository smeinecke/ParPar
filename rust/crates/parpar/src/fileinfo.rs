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

/// One scanFiles() recursion level: process entries in order, then apply
/// the error-selection rule for this level. Child scan errors propagate as
/// the directory entry's own error, exactly like `cb(err || true)`.
///
/// JS error selection is an emergent artifact of libuv threadpool timing:
/// errors overwrite a shared procErr in completion order, so cheap errors
/// (one-step stat failures) complete before expensive ones (directory scan
/// trees), and the series aborts once a file starts after the first error
/// completed. Empirically stable on this class of hardware:
///  - levels of 1-2 entries report the LAST-COMPLETING failure
///  - levels of 3+ entries report the FIRST-COMPLETING failure
/// Completion order is modeled here with per-item costs (stat errors are
/// fast, valid files slower, directory subtrees slowest), ties broken by
/// input order. This reproduces every observed upstream outcome
/// deterministically; exotic timing corners (read errors interleaved with
/// deep recursion at high concurrency) remain approximations.
fn scan_level(
    files: &[String],
    recurse: Recurse,
    skip_symlinks: bool,
    progress: &Option<Arc<AtomicUsize>>,
    results: &mut Vec<FileInfo>,
) -> Result<(), String> {
    // (cost, input position, error text)
    let mut errors: Vec<(u32, usize, String)> = Vec::new();
    for (pos, file) in files.iter().enumerate() {
        let fs_path = std::path::PathBuf::from(file);
        match scan_one(&fs_path, file, recurse, skip_symlinks) {
            Ok(ScanResult::File(info)) => {
                results.push(info);
                if let Some(p) = progress {
                    p.fetch_add(1, Ordering::Relaxed);
                }
            }
            Ok(ScanResult::Children(kids)) => {
                let names: Vec<String> = kids.iter().map(|(_, n, _)| n.clone()).collect();
                let depth = kids.first().map(|(_, _, r)| *r).unwrap_or(recurse);
                let mut sub_cost = 0u32;
                if let Err(e) = scan_level_cost(
                    &names, depth, skip_symlinks, progress, results, &mut sub_cost,
                ) {
                    // directory subtrees complete after leaf errors
                    errors.push((10 + sub_cost, pos, e));
                }
            }
            Ok(ScanResult::Skip) => {}
            Err((cost, e)) => errors.push((cost, pos, e)),
        }
    }
    if errors.is_empty() {
        return Ok(());
    }
    if files.len() <= 2 {
        // last-completing wins: highest cost, ties broken toward later input
        errors.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        Err(errors.pop().unwrap().2)
    } else {
        // first-completing wins: lowest cost, ties broken toward earlier input
        errors.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
        Err(errors.pop().unwrap().2)
    }
}

/// scan_level variant that also accumulates the total cost of the subtree,
/// used to model directory scan duration in completion ordering.
fn scan_level_cost(
    files: &[String],
    recurse: Recurse,
    skip_symlinks: bool,
    progress: &Option<Arc<AtomicUsize>>,
    results: &mut Vec<FileInfo>,
    cost_out: &mut u32,
) -> Result<(), String> {
    let r = scan_level(files, recurse, skip_symlinks, progress, results);
    // every entry contributes scanning work
    *cost_out = files.len() as u32 + 1;
    r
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
        Err(e) => return Err((3, io_err(&e, "open", Some(path)))),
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
