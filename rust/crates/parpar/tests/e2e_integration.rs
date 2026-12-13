//! Integration tests beyond oracle-equality - pure Rust, runs on every
//! platform the crate builds for:
//!
//! - method-invariance: every host-supported GF16 kernel must produce
//!   byte-identical .par2 output (kernels change speed, never bytes)
//! - determinism / thread-invariance: identical inputs+opts must give
//!   identical bytes regardless of run or worker count
//! - independent repair: `par2` (par2cmdline) verifies our output and
//!   recovers missing/damaged inputs - proof against a shared spec
//!   misreading in both our code and the JS oracle
//! - CLI parity vs the JS CLI wherever node + the native addon exist
//!
//! In-process tests drive SharedBackend<NativeBackend> - the same wiring
//! the --no-default-features binary uses. FFI-vs-native differentials
//! live in e2e_differential.rs (x86_64-gnu only).

mod common;
use common::*;

use parpar::args::MethodRef;
use parpar::par2::GF_METHODS;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Several CLI subprocess tests churn fixed /tmp dirs; serialize them
/// against each other (the harness runs tests on parallel threads).
static CLI_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn method_invariance() {
    let dir = std::env::temp_dir().join("e2e_method_inv");
    let _ = std::fs::remove_dir_all(&dir);
    write_inputs(&dir.join("in"));

    let mut reference: Option<BTreeMap<String, Vec<u8>>> = None;
    let mut methods_run = 0;
    for id in 0..GF_METHODS.len() as i32 {
        // only kernels usable on this host
        if parpar_gf16::kernel::pick_explicit(id).is_none() {
            continue;
        }
        let out_dir = dir.join(format!("m{id}"));
        std::fs::create_dir_all(&out_dir).unwrap();
        let mut files = file_info_for(&dir.join("in"), &["f1.bin", "f2.bin"]);
        let got = match generate(
            &mut files,
            &out_dir.join("o"),
            MethodRef::Index(id as f64),
            4.0,
        ) {
            Ok(g) => g,
            Err(e) => panic!("method {id} ({}) failed: {e}", GF_METHODS[id as usize]),
        };
        methods_run += 1;
        match &reference {
            None => reference = Some(got),
            Some(r) => assert_eq!(
                *r, got,
                "method {id} ({}) output differs",
                GF_METHODS[id as usize]
            ),
        }
    }
    assert!(
        methods_run >= 2,
        "need >= 2 host-supported kernels for invariance (got {methods_run})"
    );
}

#[test]
fn determinism() {
    let dir = std::env::temp_dir().join("e2e_determinism");
    let _ = std::fs::remove_dir_all(&dir);
    write_inputs(&dir.join("in"));

    let mut runs = Vec::new();
    for run in 0..2 {
        let out_dir = dir.join(format!("r{run}"));
        std::fs::create_dir_all(&out_dir).unwrap();
        let mut files = file_info_for(&dir.join("in"), &["f1.bin", "f2.bin"]);
        runs.push(
            generate(
                &mut files,
                &out_dir.join("o"),
                MethodRef::Name("".into()),
                4.0,
            )
            .unwrap(),
        );
    }
    assert_eq!(runs[0], runs[1], "identical runs produced different bytes");
}

/// num_threads changes scheduling, never bytes: 1 vs 8 workers must
/// produce identical output. Covers the multi-threaded staging paths
/// (packed staging buffers, write queue ordering) for byte-identity.
#[test]
fn thread_invariance() {
    let dir = std::env::temp_dir().join("e2e_thread_inv");
    let _ = std::fs::remove_dir_all(&dir);
    write_inputs(&dir.join("in"));

    let mut runs = Vec::new();
    for (i, t) in [1i32, 8].iter().enumerate() {
        let out_dir = dir.join(format!("t{i}"));
        std::fs::create_dir_all(&out_dir).unwrap();
        let mut files = file_info_for(&dir.join("in"), &["f1.bin", "f2.bin"]);
        runs.push(
            generate_opts(
                native_shared(),
                &mut files,
                &out_dir.join("o"),
                4096.0,
                None,
                4.0,
                MethodRef::Name("".into()),
                |o| o.num_threads = Some(*t),
            )
            .unwrap(),
        );
    }
    assert_eq!(runs[0], runs[1], "thread counts produced different bytes");
}

/// 0-byte and 1-byte inputs through the native pipeline. par2cmdline
/// misreports empty files even for upstream-JS output, so assert the
/// pipeline succeeds and stays deterministic instead of verifying.
#[test]
fn empty_and_tiny_inputs() {
    let dir = std::env::temp_dir().join("e2e_empty_tiny");
    let _ = std::fs::remove_dir_all(&dir);
    let in_dir = dir.join("in");
    std::fs::create_dir_all(&in_dir).unwrap();
    std::fs::write(in_dir.join("empty.bin"), Vec::<u8>::new()).unwrap();
    std::fs::write(in_dir.join("one.bin"), vec![0xabu8]).unwrap();
    std::fs::write(in_dir.join("tiny.bin"), vec![7u8; 3]).unwrap();

    let names = ["empty.bin", "one.bin", "tiny.bin"];
    let mut runs = Vec::new();
    for r in 0..2 {
        let out_dir = dir.join(format!("r{r}"));
        std::fs::create_dir_all(&out_dir).unwrap();
        let mut files = file_info_for(&in_dir, &names);
        runs.push(
            generate(
                &mut files,
                &out_dir.join("et"),
                MethodRef::Name("".into()),
                2.0,
            )
            .unwrap(),
        );
    }
    assert!(
        runs[0].keys().any(|k| k.ends_with(".par2")),
        "no .par2 produced for empty/tiny input set"
    );
    assert_eq!(
        runs[0], runs[1],
        "empty/tiny generation is not deterministic"
    );
}

#[test]
fn par2cmdline_repair() {
    let Some(par2) = par2_bin() else {
        eprintln!("par2cmdline not in PATH - skipping independent repair test");
        return;
    };
    let dir = std::env::temp_dir().join("e2e_par2cmd");
    let _ = std::fs::remove_dir_all(&dir);
    write_inputs(&dir);
    // keep pristine copies for post-repair comparison
    let orig1 = std::fs::read(dir.join("f1.bin")).unwrap();
    let orig2 = std::fs::read(dir.join("f2.bin")).unwrap();

    let mut files = file_info_for(&dir, &["f1.bin", "f2.bin"]);
    generate(
        &mut files,
        &dir.join("rep"),
        MethodRef::Name("".into()),
        8.0,
    )
    .unwrap();

    // clean verify must pass
    let st = std::process::Command::new(&par2)
        .arg("v")
        .arg("rep.par2")
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "par2 verify failed on clean set:\n{}",
        String::from_utf8_lossy(&st.stdout)
    );

    // delete f2 (5 slices), damage one slice of f1 - 6 lost vs 8 recovery
    std::fs::remove_file(dir.join("f2.bin")).unwrap();
    std::fs::write(dir.join("f1.bin"), {
        let mut v = orig1.clone();
        for (i, b) in v.iter_mut().take(4000).enumerate() {
            *b = (i * 31 & 0xff) as u8;
        }
        v
    })
    .unwrap();
    let st = std::process::Command::new(&par2)
        .arg("r")
        .arg("rep.par2")
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "par2 repair failed:\n{}\n{}",
        String::from_utf8_lossy(&st.stdout),
        String::from_utf8_lossy(&st.stderr)
    );
    assert_eq!(
        std::fs::read(dir.join("f1.bin")).unwrap(),
        orig1,
        "f1.bin damaged"
    );
    assert_eq!(
        std::fs::read(dir.join("f2.bin")).unwrap(),
        orig2,
        "f2.bin damaged"
    );
}

/// Edge-input tree through the native pipeline, verified independently by
/// par2cmdline. Includes a unicode filename - exercises the non-ASCII
/// packet path against a real decoder. (0-byte files and `/` in recorded
/// names are covered by the golden/differential tests instead: par2cmdline
/// misreports both even on upstream-JS output.)
#[test]
fn edge_inputs_par2() {
    let Some(par2) = par2_bin() else {
        eprintln!("par2cmdline not in PATH - skipping edge-input verify");
        return;
    };
    let dir = std::env::temp_dir().join("e2e_edge_par2");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("exact.bin"), vec![0xabu8; 4096]).unwrap();
    std::fs::write(dir.join("tiny.bin"), vec![7u8; 1000]).unwrap();
    std::fs::write(dir.join("uni-\u{20ac}.bin"), vec![3u8; 9000]).unwrap();

    let names = ["exact.bin", "tiny.bin", "uni-\u{20ac}.bin"];
    let mut files = file_info_for(&dir, &names);
    generate(
        &mut files,
        &dir.join("edge"),
        MethodRef::Name("".into()),
        4.0,
    )
    .unwrap();

    let st = std::process::Command::new(&par2)
        .arg("v")
        .arg("edge.par2")
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "par2 verify failed on edge-input set:\n{}\n{}",
        String::from_utf8_lossy(&st.stdout),
        String::from_utf8_lossy(&st.stderr)
    );
}

/// Regression: chunked-pass processing must consume read completions in
/// completion order. Strict slice ordering can deadlock when backend
/// backpressure holds the pool entries of completed later chunks while the
/// worker assigned to the earliest outstanding chunk is still waiting for a
/// free buffer. The exact option shape below hung in roughly a third of
/// runs before the fix; repeat it because the race was scheduling dependent.
#[test]
fn cli_chunked_backpressure_does_not_deadlock() {
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_chunk_deadlock");
    let _ = std::fs::remove_dir_all(&dir);
    let in_dir = dir.join("in");
    std::fs::create_dir_all(in_dir.join("sub/deep")).unwrap();
    for (name, size) in [
        ("b.bin", 65usize),
        ("a.bin", 4097),
        ("sub/a.bin", 40000),
        ("sub/deep/d.bin", 511),
        ("sub/c.bin", 4096),
    ] {
        std::fs::write(in_dir.join(name), vec![0x5au8; size]).unwrap();
    }
    let args: Vec<String> = [
        "-q",
        "-O",
        "-o",
        "out",
        "-s",
        "1024B",
        "-r",
        "50%",
        "-m",
        "32K",
        "--min-chunk-size",
        "64",
        "--seq-read-size",
        "512",
        "--proc-batch-size",
        "3",
        "-p",
        "5",
        "--slices-first-file",
        ">20%",
        "--std-naming",
        "-f",
        "basename",
        "-B",
        ".",
        "in/b.bin",
        "in/a.bin",
        "in/sub/a.bin",
        "in/sub/deep/d.bin",
        "in/sub/c.bin",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();

    for run in 0..6 {
        for ent in std::fs::read_dir(&dir).unwrap() {
            let p = ent.unwrap().path();
            if p.file_name().unwrap().to_string_lossy().ends_with(".par2") {
                std::fs::remove_file(p).unwrap();
            }
        }
        let mut child = std::process::Command::new(&rust_bin)
            .args(&args)
            .current_dir(&dir)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let status = loop {
            if let Some(st) = child.try_wait().unwrap() {
                break Some(st);
            }
            if std::time::Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        let Some(status) = status else {
            panic!("chunked backpressure run {run} deadlocked");
        };
        assert!(
            status.success(),
            "chunked backpressure run {run} failed: {status}"
        );
    }
}

/// Node raises the soft file-descriptor limit toward the hard limit at
/// startup. PAR2 generation can legitimately keep hundreds of volume files
/// open, so the Rust CLI must do the same when the hard limit permits it.
#[cfg(unix)]
#[test]
fn cli_many_volumes_raises_fd_limit_like_node() {
    unsafe {
        let mut lim: libc::rlimit = std::mem::zeroed();
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) != 0 || lim.rlim_max <= 64 {
            eprintln!("hard fd limit too low - skipping");
            return;
        }
    }

    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_manyvol_fd");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("in")).unwrap();
    std::fs::write(dir.join("in/a.bin"), vec![0x61u8; 6000]).unwrap();

    let script = format!(
        "ulimit -Sn 64; exec '{}' -q -O -o out -s 32B -r 1l -p 2 in/a.bin",
        rust_bin.to_string_lossy().replace('\'', "'\\''")
    );
    let out = std::process::Command::new("/bin/sh")
        .arg("-c")
        .arg(script)
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "generation failed under soft fd limit:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let volumes = std::fs::read_dir(&dir)
        .unwrap()
        .filter(|ent| {
            ent.as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .ends_with(".par2")
        })
        .count();
    assert!(volumes > 64, "expected many output volumes, got {volumes}");
}

/// RLIMIT_FSIZE must not kill the process: Node ignores SIGXFSZ during
/// platform init, so hitting the file-size cap surfaces as write errors
/// instead of a fatal signal. The JS CLI additionally swallows the
/// short writes entirely (it never checks bytesWritten) - a silent
/// corruption bug not replicated here; Rust must at least exit through
/// the normal error path (exit 1) rather than dying by signal.
#[cfg(unix)]
#[test]
fn cli_filesize_limit_does_not_kill_process() {
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_sigxfsz");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("in")).unwrap();
    std::fs::write(dir.join("in/a.bin"), vec![0x61u8; 8000]).unwrap();

    let script = format!(
        "ulimit -Sf 4; exec '{}' -q -O -o out -s 1K -r 3 in/",
        rust_bin.to_string_lossy().replace('\'', "'\\''")
    );
    let out = std::process::Command::new("/bin/sh")
        .arg("-c")
        .arg(script)
        .current_dir(&dir)
        .output()
        .unwrap();
    // exit 1 through the EFBIG error path - never a signal death (None
    // means killed by signal; 25 is SIGXFSZ)
    assert_eq!(out.status.code(), Some(1), "status: {:?} stderr: {}", out.status, String::from_utf8_lossy(&out.stderr));
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("EFBIG"),
        "missing EFBIG error: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// `-r 65535` must fail: the solver only bounds count+offset at 65535, but
/// the GF backend itself rejects more than 65534 recovery outputs (C++
/// GfProc::SetRecoverySlices). The JS CLI dies on an uncaught exception
/// there; the Rust CLI must at least fail with exit 1 and no output files
/// rather than silently generating them.
#[test]
fn cli_too_many_recovery_slices_rejected() {
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_recover_max");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("in")).unwrap();
    std::fs::write(dir.join("in/a.bin"), vec![0x61u8; 3000]).unwrap();

    let out = std::process::Command::new(&rust_bin)
        .args([
            "-q", "-O", "-o", "out", "-s", "1K", "-r", "65535", "in/a.bin",
        ])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "expected exit 1");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("Too many recovery indicies specified"),
        "missing backend error: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let par_files = std::fs::read_dir(&dir)
        .unwrap()
        .filter(|ent| {
            ent.as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .ends_with(".par2")
        })
        .count();
    assert_eq!(par_files, 0, "no .par2 files may be written on failure");
}

/// Error precedence across validation phases (JS order: methods ->
/// exponent conflicts -> input-file lists -> numeric spec validation ->
/// scanning). Each pair triggers two independent errors at once; the one
/// earlier in the JS sequence must win.
#[test]
fn cli_error_precedence_pairs() {
    let _ser = CLI_TEST_MUTEX.lock().unwrap();
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_precedence");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("in")).unwrap();
    std::fs::write(dir.join("in/a.bin"), vec![0x61u8; 100]).unwrap();

    // (extra args, use nonexistent scan target, expected error fragment)
    let cases: Vec<(Vec<&str>, bool, &str)> = vec![
        // bad method beats bad recovery spec
        (
            vec!["-r", "bogus!", "--hash-method", "zzbad"],
            false,
            "Unknown method",
        ),
        // bad method beats exponent conflict
        (
            vec!["--recovery-exponents", "1,2", "-r", "2", "--hash-method", "zzbad"],
            false,
            "Unknown method",
        ),
        // exponent conflict beats bad recovery spec value
        (
            vec!["--recovery-exponents", "1,2", "-r", "bogus!"],
            false,
            "cannot be used with `--recovery-slices`",
        ),
        // exponent conflict beats missing input list
        (
            vec!["--recovery-exponents", "1,2", "-r", "2", "-i", "nosuchlist.txt"],
            false,
            "cannot be used with `--recovery-slices`",
        ),
        // missing input list beats bad recovery spec
        (
            vec!["-r", "bogus!", "-i", "nosuchlist.txt"],
            false,
            "ENOENT",
        ),
        // bad recovery spec beats scan failure
        (
            vec!["-r", "bogus!"],
            true,
            "Invalid value specified for `recovery-slices`",
        ),
    ];
    for (extra, noscan, expect) in cases {
        // re-create per case: other parallel tests churn /tmp heavily
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("in")).unwrap();
        std::fs::write(dir.join("in/a.bin"), vec![0x61u8; 100]).unwrap();
        let mut argv: Vec<String> = ["-q", "-O", "-o", "out", "-s", "1K"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        argv.push(if noscan { "nodirxyz/".into() } else { "in/".into() });
        argv.extend(extra.iter().map(|s| s.to_string()));
        let out = std::process::Command::new(&rust_bin)
            .args(&argv)
            .current_dir(&dir)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1), "{:?}: rc", argv);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains(expect),
            "{:?}: expected '{}' in stderr, got: {}",
            argv,
            expect,
            err
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// In JS, an unparseable --slice-size-multiple becomes the boolean false
/// (parseSize failure), and the validation error interpolates that raw
/// value: `Slice size multiple (false) must be a multiple of 4`. Rust must
/// preserve the false/0 distinction instead of collapsing both to 0.
#[test]
fn cli_slice_size_multiple_error_renders_false() {
    let _ser = CLI_TEST_MUTEX.lock().unwrap();
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_ssmmsg");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("in")).unwrap();
    std::fs::write(dir.join("in/a.bin"), vec![0x61u8; 100]).unwrap();

    for (val, expect) in [
        ("zzbad", "Slice size multiple (false) must be a multiple of 4"),
        ("1.5x", "Slice size multiple (false) must be a multiple of 4"),
        ("0", "Slice size multiple (0) must be a multiple of 4"),
        ("5", "Slice size multiple (5) must be a multiple of 4"),
    ] {
        let out = std::process::Command::new(&rust_bin)
            .args([
                "-q",
                "-O",
                "-o",
                "out",
                "-s",
                "1K",
                "-r",
                "2",
                "in/",
                "--slice-size-multiple",
                val,
            ])
            .current_dir(&dir)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1), "ssm={}: rc", val);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains(expect),
            "ssm={}: expected '{}' in stderr, got: {}",
            val,
            expect,
            err
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// When stdout is a pipe whose reader closes early, Node surfaces an
/// uncaught `Error: write EPIPE` and exits 1; whether generation completes
/// upstream is timing-dependent (observed: complete files on fast runs,
/// empty files on others). Rust must not panic - it completes generation
/// deterministically, writes valid output, prints the error body and exits
/// with Node's invariant code 1.
#[cfg(unix)]
#[test]
fn cli_stdout_epipe_completes_generation() {
    use std::os::unix::io::FromRawFd;
    let _ser = CLI_TEST_MUTEX.lock().unwrap();
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_epipe");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("in")).unwrap();
    std::fs::write(dir.join("in/a.bin"), vec![0x61u8; 4000]).unwrap();

    // reference output with stdout intact
    let ok = std::process::Command::new(&rust_bin)
        .args(["--json", "-q", "-O", "-o", "out", "-s", "1K", "-r", "4", "in/"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert_eq!(ok.status.code(), Some(0));
    let mut reference: Vec<(String, Vec<u8>)> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| {
            let n = e.as_ref().ok()?.file_name().to_str()?.to_string();
            if n.ends_with(".par2") {
                Some((n, std::fs::read(e.as_ref().ok()?.path()).unwrap()))
            } else {
                None
            }
        })
        .collect();
    reference.sort();
    assert!(!reference.is_empty());
    for f in std::fs::read_dir(&dir).unwrap() {
        let n = f.unwrap().file_name();
        if n.to_str().unwrap().ends_with(".par2") {
            let _ = std::fs::remove_file(dir.join(&n));
        }
    }

    // stdout piped with the read end closed before the child writes
    let mut fds = [0i32; 2];
    unsafe { libc::pipe(fds.as_mut_ptr()) };
    let w = unsafe { std::fs::File::from_raw_fd(fds[1]) };
    unsafe { libc::close(fds[0]) };
    let out = std::process::Command::new(&rust_bin)
        .args(["--json", "-q", "-O", "-o", "out", "-s", "1K", "-r", "4", "in/"])
        .current_dir(&dir)
        .stdout(w)
        .stderr(std::process::Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(1),
        "EPIPE exit code must be 1, stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut got: Vec<(String, Vec<u8>)> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| {
            let n = e.as_ref().ok()?.file_name().to_str()?.to_string();
            if n.ends_with(".par2") {
                Some((n, std::fs::read(e.as_ref().ok()?.path()).unwrap()))
            } else {
                None
            }
        })
        .collect();
    got.sort();
    assert_eq!(got, reference, "generation output must be complete and valid");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("Error: write EPIPE"),
        "expected EPIPE report, got: {}",
        err
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Scan error selection in JS is a timing artifact of the async scanner,
/// but empirically stable: scan levels of 1-2 entries report the LAST
/// failing entry (completion order), levels of 3+ report the FIRST (the
/// series aborts once a later file starts after the first error). Directory
/// children scan in libuv's alphasort order, not raw readdir order.
#[test]
fn cli_scan_error_selection_matches_js() {
    let _ser = CLI_TEST_MUTEX.lock().unwrap();
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_scanorder");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("in")).unwrap();
    std::fs::write(dir.join("in/ok.bin"), vec![0x61u8; 100]).unwrap();

    // (inputs, expected failing path in the error)
    let cases: Vec<(Vec<&str>, &str)> = vec![
        // two failing inputs: the later one is reported
        (vec!["m1", "m2"], "m2"),
        (vec!["m2", "m1"], "m1"),
        // three or more: the first is reported
        (vec!["m1", "m2", "m3"], "m1"),
        (vec!["m3", "m2", "m1"], "m3"),
        // mixed valid/invalid still reports the first failure for n>=3
        (vec!["in/ok.bin", "m1", "m2"], "m1"),
        (vec!["in/ok.bin", "m1"], "m1"),
    ];
    for (inputs, expect_path) in cases {
        let mut argv: Vec<String> = ["-q", "-O", "-o", "out", "-s", "1K", "-r", "2"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        argv.extend(inputs.iter().map(|s| s.to_string()));
        let out = std::process::Command::new(&rust_bin)
            .args(&argv)
            .current_dir(&dir)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1), "{:?}: rc", argv);
        let err = String::from_utf8_lossy(&out.stderr);
        let expect = format!("stat '{}", expect_path);
        assert!(
            err.contains(&expect),
            "{:?}: expected '{}' in stderr, got: {}",
            argv,
            expect,
            err
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `proc://` input-list execution failures surface as plain Error objects:
/// console.error renders them `Error: <message>` (the message itself being
/// `Command failed: <cmd>\n<untrimmed stderr>`) where string errors print
/// raw. The shell must be spawned as /bin/sh so its own error prefix matches.
#[cfg(unix)] // asserts /bin/sh-specific error text; Windows uses cmd.exe
#[test]
fn cli_proc_list_error_format() {
    let _ser = CLI_TEST_MUTEX.lock().unwrap();
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_proclist");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let out = std::process::Command::new(&rust_bin)
        .args([
            "-q", "-O", "-o", "out", "-s", "1K", "-r", "2", "-i",
            "proc://false",
        ])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.starts_with("Error: Command failed: false\n"),
        "expected Error:-prefixed command failure, got: {}",
        err
    );
    assert!(
        err.contains("parpar --help"),
        "expected usage hint after error, got: {}",
        err
    );

    // a missing command carries the shell's own stderr, prefixed `/bin/sh:`
    let out = std::process::Command::new(&rust_bin)
        .args([
            "-q", "-O", "-o", "out", "-s", "1K", "-r", "2", "-i",
            "proc://definitely-missing-cmd-xyz",
        ])
        .current_dir(&dir)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("/bin/sh:"),
        "expected /bin/sh shell prefix in stderr, got: {}",
        err
    );

    // maxBuffer breach reports the RangeError constructor and code
    let out = std::process::Command::new(&rust_bin)
        .args([
            "-q", "-O", "-o", "out", "-s", "1K", "-r", "2", "-i",
            "proc://yes | head -c 34000000",
        ])
        .current_dir(&dir)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.starts_with("RangeError [ERR_CHILD_PROCESS_STDIO_MAXBUFFER]: stdout maxBuffer length exceeded"),
        "expected RangeError-prefixed maxBuffer failure, got: {}",
        err
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Scan error selection across mixed-cost failures: an open-time failure
/// (EACCES) costs more than a stat-time failure (ENOENT) but less than a
/// valid file's full waterfall, so with [valid, eacces, enoent] the EACCES
/// error completes first and the scan aborts with it before the missing
/// file's stat error matters.
#[cfg(unix)]
#[test]
fn cli_scan_error_mixed_costs() {
    let _ser = CLI_TEST_MUTEX.lock().unwrap();
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_scanmix");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("in")).unwrap();
    std::fs::write(dir.join("in/ok.bin"), vec![0x61u8; 100]).unwrap();
    std::fs::write(dir.join("in/noperm.bin"), vec![0x62u8; 100]).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(
            dir.join("in/noperm.bin"),
            std::fs::Permissions::from_mode(0),
        )
        .unwrap();
    }

    let out = std::process::Command::new(&rust_bin)
        .args([
            "-q", "-O", "-o", "out", "-s", "1K", "-r", "2",
            "in/ok.bin", "in/noperm.bin", "m1",
        ])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("EACCES"),
        "expected the EACCES open error to win, got: {}",
        err
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(
            dir.join("in/noperm.bin"),
            std::fs::Permissions::from_mode(0o644),
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Directories release their scan buffer right after readdir - the child
/// scan proceeds in the background without occupying the parent's pool
/// slot. This makes top-level scanning advance faster past directory
/// inputs than leaf-file inputs, which decides scan-error selection: with
/// [dir, valid, valid, valid, missing1, missing2] the first missing file
/// errors before the second even starts, so the scan aborts with the
/// FIRST error rather than the usual n=2 last-error rule.
#[test]
fn cli_scan_dir_releases_slot_early() {
    let _ser = CLI_TEST_MUTEX.lock().unwrap();
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_scandirslot");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("in/sub")).unwrap();
    std::fs::write(dir.join("in/child.bin"), vec![0x63u8; 64]).unwrap();
    std::fs::write(dir.join("in/sub/deep.bin"), vec![0x64u8; 64]).unwrap();
    std::fs::write(dir.join("ok.bin"), vec![0x61u8; 100]).unwrap();

    let out = std::process::Command::new(&rust_bin)
        .args([
            "-q", "-O", "-o", "out", "-s", "1K", "-r", "2",
            "in", "ok.bin", "ok.bin", "ok.bin", "missing-aa", "missing-mm",
        ])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("missing-aa"),
        "expected the first error (missing-aa) after early dir release, got: {}",
        err
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// libuv's uv_fs_scandir sorts entries with alphasort, so recursive scans
/// process directory children in byte order regardless of creation order.
/// This drives both scan ordering and scan error selection.
#[cfg(unix)] // dangling symlinks are the scan-error fixture - unix-only
#[test]
fn cli_scan_readdir_sorted() {
    let _ser = CLI_TEST_MUTEX.lock().unwrap();
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_scansort");
    let _ = std::fs::remove_dir_all(&dir);
    // create in reverse-alphabetical order so raw readdir != sorted order
    std::fs::create_dir_all(dir.join("d")).unwrap();
    std::fs::write(dir.join("d/zeta.bin"), vec![0x7a; 64]).unwrap();
    std::fs::write(dir.join("d/alpha.bin"), vec![0x61; 64]).unwrap();
    std::fs::write(dir.join("d/mid.bin"), vec![0x6d; 64]).unwrap();

    // two bad entries created reverse-alphabetical: zbad before abad.
    // sorted scan order is abad,zbad -> n=2 rule reports the LAST (zbad)
    std::fs::create_dir_all(dir.join("bad")).unwrap();
    std::os::unix::fs::symlink("nowhere", dir.join("bad/zbad")).unwrap();
    std::os::unix::fs::symlink("nowhere", dir.join("bad/abad")).unwrap();

    let out = std::process::Command::new(&rust_bin)
        .args(["-q", "-O", "-o", "out", "-s", "1K", "-r", "2", "-R", "bad/"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("zbad"),
        "expected zbad (last in sorted order) reported, got: {}",
        err
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// JS validates hash/md5 method names at CLI startup (bin/parpar.js
/// lines 441-446), before input lists load or files are scanned. When both
/// the method and the inputs are invalid, the method error must win.
#[test]
fn cli_method_validation_precedes_input_scan() {
    let _ser = CLI_TEST_MUTEX.lock().unwrap();
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_methorder");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("in")).unwrap();
    std::fs::write(dir.join("in/a.bin"), vec![0x61u8; 100]).unwrap();

    for (flag, val) in [("--hash-method", "avx2"), ("--md5-method", "avx512f-cap")]
 {
        for inputs in [vec!["in/"], vec!["in"]] {
            // in/ scans fine, `in` (no slash, no -R) finds nothing - either
            // way the method error must be reported
            let mut argv: Vec<String> =
                ["-q", "-O", "-o", "out", "-s", "1K", "-r", "2"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect();
            argv.extend(inputs.iter().map(|s| s.to_string()));
            argv.push(flag.into());
            argv.push(val.into());
            let out = std::process::Command::new(&rust_bin)
                .args(&argv)
                .current_dir(&dir)
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(1));
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(
                err.contains("Unknown method"),
                "method error must precede input errors ({} {} {:?}): {}",
                flag,
                val,
                inputs,
                err
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// CLI-level error parity vs the JS CLI: identical exit codes and stderr
/// for missing files, bad specs, unknown flags. Skips without node.
#[test]
fn cli_error_parity() {
    if js_cli().is_none() {
        eprintln!("no JS CLI - skipping CLI error parity");
        return;
    }
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let js = js_cli().unwrap();
    let dir = std::env::temp_dir().join("e2e_clierr");
    std::fs::create_dir_all(&dir).unwrap();

    let cases: Vec<Vec<String>> = vec![
        // missing input file
        vec!["-q", "-s4K", "-r3", "-o", "x", "nope.bin"]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        // missing slice spec
        vec!["-q", "-o", "x", "nope.bin"]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        // bad slice spec value
        vec!["-q", "-sbanana", "-r3", "-o", "x", "nope.bin"]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        // unknown flag
        vec![
            "-q",
            "--definitely-not-an-option",
            "-s4K",
            "-r3",
            "-o",
            "x",
            "nope.bin",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect(),
        // unknown gf method
        vec!["-q", "-s4K", "-r3", "-mnope", "-o", "x", "nope.bin"]
            .iter()
            .map(|s| s.to_string())
            .collect(),
    ];

    for (i, args) in cases.iter().enumerate() {
        let (js_out, rs_out) = cli_pair(&js, &rust_bin, args, &dir);
        assert_eq!(
            js_out.status.code(),
            rs_out.status.code(),
            "case {i} {args:?}: exit code differs (js={:?} rust={:?})\njs stderr: {}\nrs stderr: {}",
            js_out.status.code(),
            rs_out.status.code(),
            String::from_utf8_lossy(&js_out.stderr),
            String::from_utf8_lossy(&rs_out.stderr)
        );
        assert_eq!(
            js_out.stderr,
            rs_out.stderr,
            "case {i} {args:?}: stderr differs\njs: {}\nrs: {}",
            String::from_utf8_lossy(&js_out.stderr),
            String::from_utf8_lossy(&rs_out.stderr)
        );
    }
}

/// Regression: the CLI used to drop the GenOpts default
/// max_recovery_slices {slices:65536}, so any non-integral -r spec
/// (percent, bytes, power, file-based) failed with "Could not satisfy
/// min/max recovery slice count constraints". Drives the real binaries
/// and requires byte-identical output.
#[test]
fn cli_recovery_specs() {
    let Some(js) = js_cli() else {
        eprintln!("node/JS CLI unavailable - skipping CLI spec parity");
        return;
    };
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_clispec");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("in.bin"), vec![0xabu8; 100_000]).unwrap();

    for rspec in ["10%", "2K", "0.5w"].iter() {
        let js_args: Vec<String> = ["-q", "-O", "-s4K", "-r", rspec, "-o", "js", "in.bin"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let rs_args: Vec<String> = ["-q", "-O", "-s4K", "-r", rspec, "-o", "rs", "in.bin"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let js_out = std::process::Command::new("node")
            .arg(&js)
            .args(&js_args)
            .current_dir(&dir)
            .output()
            .unwrap();
        let rs_out = std::process::Command::new(&rust_bin)
            .args(&rs_args)
            .current_dir(&dir)
            .output()
            .unwrap();
        assert_cli_outputs_identical(
            &dir,
            "js",
            "rs",
            &js_out,
            &rs_out,
            &format!("-r{rspec}"),
        );
        // clean up for the next spec iteration
        for ent in std::fs::read_dir(&dir).unwrap() {
            let p = ent.unwrap().path();
            if p.file_name().unwrap().to_string_lossy() != "in.bin" {
                let _ = std::fs::remove_file(&p);
            }
        }
    }
}

/// CLI option matrix: a broad spread of generation flags driven through
/// both binaries; every emitted file must be byte-identical to the JS
/// oracle's. Covers volume splitting, naming schemes, recorded-name
/// formats, comments, unicode packets and thread-count independence in
/// one sweep. Skips without node+addon.
#[test]
fn cli_option_matrix() {
    let Some(js) = js_cli() else {
        eprintln!("node/JS CLI unavailable - skipping CLI option matrix");
        return;
    };
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_climatrix");
    let _ = std::fs::remove_dir_all(&dir);
    let in_dir = dir.join("in");
    std::fs::create_dir_all(&in_dir).unwrap();

    // deterministic inputs incl. a nested path for -f/-B cases
    let mut rng = 0xB16B00B5u64;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    std::fs::create_dir_all(in_dir.join("sub")).unwrap();
    for (name, size) in [
        ("f1.bin", 70000usize),
        ("f2.bin", 20000usize),
        ("sub/deep.bin", 9000usize),
    ] {
        std::fs::write(
            in_dir.join(name),
            (0..size).map(|_| (next() >> 33) as u8).collect::<Vec<u8>>(),
        )
        .unwrap();
    }
    let inputs: Vec<String> = ["f1.bin", "f2.bin", "sub/deep.bin"]
        .iter()
        .map(|n| in_dir.join(n).to_string_lossy().into_owned())
        .collect();
    let base = in_dir.to_string_lossy().into_owned();

    let cases: &[&[&str]] = &[
        // small slices forced into multiple volumes
        &["-s512B", "-r3", "-F2"],
        // percent spec + uniform/equal distribution schemes
        &["-s4K", "-r10%", "-duniform"],
        &["-s4K", "-r3", "-dequal"],
        // recorded-name formats and base-path handling
        &["-s4K", "-r3", "-fkeep"],
        &["-s4K", "-r3", "-fpath"],
        &["-s4K", "-r3", "-fcommon"],
        // comment packet
        &["-s4K", "-r3", "-c", "matrix comment"],
        // thread count must not alter bytes
        &["-s4K", "-r3", "-t1"],
        // recovery offset + first-file slice distribution
        &["-s4K", "-r3", "-e2"],
        &["-s4K", "-r3", "--slices-first-file", "2"],
        // explicit volume count over several recovery slices
        &["-s4K", "-r6", "-F3"],
        // byte-quantity and power specs
        &["-s4K", "-r2K"],
        &["-s4K", "-r0.5w"],
        // no index file, alternate volume naming
        &["-s4K", "-r3", "--noindex"],
        &["-s4K", "-r3", "--no-std-naming"],
        // forced unicode packets
        &["-s4K", "-r3", "--unicode"],
    ];

    let mut cases: Vec<Vec<String>> = cases
        .iter()
        .map(|c| c.iter().map(|s| s.to_string()).collect())
        .collect();
    // filepath-base with an absolute base dir
    cases.push(vec![
        "-s4K".into(),
        "-r3".into(),
        "-fpath".into(),
        "-B".into(),
        base.clone(),
    ]);
    // filepath-base at the filesystem root - the relative-path splitter
    // must not emit a spurious leading `..` for the empty component set
    cases.push(vec![
        "-s4K".into(),
        "-r3".into(),
        "-fpath".into(),
        "-B".into(),
        "/".into(),
    ]);

    for (i, opts) in cases.iter().enumerate() {
        // fresh output namespace per case
        let case_dir = dir.join(format!("c{i}"));
        std::fs::create_dir_all(&case_dir).unwrap();
        let mut args: Vec<String> = vec!["-q".into(), "-O".into()];
        args.extend(opts.iter().cloned());
        args.extend(["-o".into(), "j".into()]);
        args.extend(inputs.iter().cloned());

        let js_out = std::process::Command::new("node")
            .arg(&js)
            .args(&args)
            .current_dir(&case_dir)
            .output()
            .unwrap();
        let mut rs_args = args.clone();
        *rs_args.iter_mut().find(|a| *a == "j").unwrap() = "r".into();
        let rs_out = std::process::Command::new(&rust_bin)
            .args(&rs_args)
            .current_dir(&case_dir)
            .output()
            .unwrap();
        assert_cli_outputs_identical(
            &case_dir,
            "j",
            "r",
            &js_out,
            &rs_out,
            &format!("case {i} {opts:?}"),
        );
    }
}

/// Edge-size inputs vs the JS CLI: empty, 1-byte, slice-boundary sizes and
/// an unaligned tail must all produce byte-identical .par2 sets.
/// par2cmdline misreports several of these even for upstream JS output,
/// so the JS oracle is the arbiter here.
#[test]
fn cli_edge_inputs() {
    let Some(js) = js_cli() else {
        eprintln!("node/JS CLI unavailable - skipping CLI edge inputs");
        return;
    };
    let rust_bin = PathBuf::from(env!("CARGO_BIN_EXE_parpar"));
    let dir = std::env::temp_dir().join("e2e_cliedge");
    let _ = std::fs::remove_dir_all(&dir);
    let in_dir = dir.join("in");
    std::fs::create_dir_all(&in_dir).unwrap();

    for (name, size) in [
        ("empty.bin", 0usize),
        ("one.bin", 1),
        ("below.bin", 4095),
        ("exact.bin", 4096),
        ("over.bin", 4097),
        ("big.bin", 131_073),
    ] {
        let mut v = Vec::with_capacity(size);
        for i in 0..size {
            v.push((i * 37 % 251) as u8);
        }
        std::fs::write(in_dir.join(name), v).unwrap();
    }
    let inputs = [
        "in/empty.bin",
        "in/one.bin",
        "in/below.bin",
        "in/exact.bin",
        "in/over.bin",
        "in/big.bin",
    ];

    let js_args: Vec<String> = ["-q", "-O", "-s4K", "-r3", "-o", "j"]
        .iter()
        .map(|s| s.to_string())
        .chain(inputs.iter().map(|s| s.to_string()))
        .collect();
    let rs_args: Vec<String> = ["-q", "-O", "-s4K", "-r3", "-o", "r"]
        .iter()
        .map(|s| s.to_string())
        .chain(inputs.iter().map(|s| s.to_string()))
        .collect();
    let js_out = std::process::Command::new("node")
        .arg(&js)
        .args(&js_args)
        .current_dir(&dir)
        .output()
        .unwrap();
    let rs_out = std::process::Command::new(&rust_bin)
        .args(&rs_args)
        .current_dir(&dir)
        .output()
        .unwrap();
    assert_cli_outputs_identical(&dir, "j", "r", &js_out, &rs_out, "edge inputs");
}

/// Coarse pipeline performance requirement: an 8 MiB / 64 KiB-slice /
/// 8-recovery-slice generation through the native pipeline must finish
/// well under this bound on any supported host. Not a benchmark - the
/// floor catches pathological regressions (accidentally-serial stages,
/// quadratic paths) while staying far above real times (~1 s or less).
/// Kernel-level throughput floors live in parpar-gf16/parpar-hasher
/// perf_gate tests.
#[test]
fn pipeline_perf_smoke() {
    if cfg!(debug_assertions) {
        eprintln!("debug build - skipping pipeline perf smoke");
        return;
    }
    if std::env::var("PARPAR_PERF").map(|v| v == "0").unwrap_or(false) {
        eprintln!("PARPAR_PERF=0 - skipping pipeline perf smoke");
        return;
    }
    let dir = std::env::temp_dir().join("e2e_perf_smoke");
    let _ = std::fs::remove_dir_all(&dir);
    let in_dir = dir.join("in");
    std::fs::create_dir_all(&in_dir).unwrap();
    let mut rng = 0x5EEDu64;
    std::fs::write(
        in_dir.join("data.bin"),
        (0..8 << 20)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng >> 33) as u8
            })
            .collect::<Vec<u8>>(),
    )
    .unwrap();

    let t = std::time::Instant::now();
    let mut files = file_info_for(&in_dir, &["data.bin"]);
    generate_opts(
        native_shared(),
        &mut files,
        &dir.join("perf"),
        65536.0,
        None,
        8.0,
        MethodRef::Name("".into()),
        |_| {},
    )
    .unwrap();
    let el = t.elapsed().as_secs_f64();
    eprintln!("pipeline_perf_smoke: 8MiB gen in {el:.2}s");
    assert!(
        el < 15.0,
        "8 MiB generation took {el:.1}s - exceeds the 15 s bound"
    );
}
