//! WP-MG3: a test-process watchdog. A GPU test binary that is still running
//! `SVS_TEST_WATCHDOG_S` seconds (default 120) after the first device was requested
//! prints every thread's name and backtrace to stderr and aborts, so a hang becomes a
//! failure with evidence instead of a stuck `cargo test` (ptrace is not available here).
//!
//! The backtraces are taken inside a `SIGUSR2` handler on each thread (`tgkill`); that is
//! not async-signal-safe, which is acceptable for a process about to abort.
//!
//! Shared by the GPU test binaries of several crates (`#[path]`-included).

#![allow(dead_code)]

use std::sync::Once;
use std::time::Duration;

static START: Once = Once::new();

/// Writes straight to fd 2: libtest captures `eprintln!` of test threads and of threads
/// they spawn, and `std::thread::current()` panics on threads being torn down.
fn raw(msg: &str) {
    // SAFETY: writes a valid buffer to stderr.
    unsafe { libc::write(2, msg.as_ptr().cast(), msg.len()) };
}

extern "C" fn dump_this_thread(_: libc::c_int) {
    // SAFETY: gettid has no preconditions.
    let tid = unsafe { libc::syscall(libc::SYS_gettid) };
    let comm = std::fs::read_to_string(format!("/proc/self/task/{tid}/comm")).unwrap_or_default();
    let bt = std::backtrace::Backtrace::force_capture();
    raw(&format!("=== watchdog: thread {tid} {:?}\n{bt}\n", comm.trim()));
}

/// Starts the watchdog once per process (idempotent).
pub fn start() {
    START.call_once(|| {
        let secs = std::env::var("SVS_TEST_WATCHDOG_S")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(120);
        if secs == 0 {
            return;
        }
        std::thread::Builder::new()
            .name("svs-test-watchdog".into())
            .spawn(move || {
                std::thread::sleep(Duration::from_secs(secs));
                raw(&format!(
                    "=== watchdog: test process still running after {secs} s; thread dump:\n"
                ));
                // SAFETY: installs a plain handler; sigaction is called with a zeroed,
                // then filled, struct.
                unsafe {
                    let mut sa: libc::sigaction = std::mem::zeroed();
                    sa.sa_sigaction = dump_this_thread as *const () as usize;
                    libc::sigemptyset(&mut sa.sa_mask);
                    libc::sigaction(libc::SIGUSR2, &sa, std::ptr::null_mut());
                }
                // SAFETY: getpid/gettid have no preconditions.
                let (pid, me) = unsafe { (libc::getpid(), libc::syscall(libc::SYS_gettid)) };
                if let Ok(dir) = std::fs::read_dir("/proc/self/task") {
                    for e in dir.flatten() {
                        let Ok(tid) = e.file_name().to_string_lossy().parse::<libc::c_long>()
                        else {
                            continue;
                        };
                        if tid == me {
                            continue;
                        }
                        let comm =
                            std::fs::read_to_string(e.path().join("comm")).unwrap_or_default();
                        let wchan =
                            std::fs::read_to_string(e.path().join("wchan")).unwrap_or_default();
                        raw(&format!(
                            "=== watchdog: tid {tid} comm {:?} wchan {wchan:?}\n",
                            comm.trim()
                        ));
                        // SAFETY: signals a thread of this process.
                        unsafe { libc::syscall(libc::SYS_tgkill, pid, tid, libc::SIGUSR2) };
                        std::thread::sleep(Duration::from_millis(300));
                    }
                }
                std::thread::sleep(Duration::from_secs(1));
                raw("=== watchdog: aborting\n");
                std::process::abort();
            })
            .expect("watchdog thread");
    });
}
