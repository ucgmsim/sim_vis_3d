//! WP-MG3: a failing assertion inside an engine test makes the test fail promptly; it
//! does not hang the test binary (it did, intermittently: an engine dropped while
//! unwinding destroyed its Vulkan device while other tests' devices were in use, which
//! deadlocks the NVIDIA driver; see `GpuContext::shared_headless`).

mod common;

use common::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use svs_session::SessionHandle;

/// Aborts the process (a hang turned into a failure) unless dropped within `limit`;
/// dropping it while unwinding counts.
struct Deadline(Arc<AtomicBool>);

impl Deadline {
    fn new(limit: Duration) -> Deadline {
        let done = Arc::new(AtomicBool::new(false));
        let d = done.clone();
        std::thread::spawn(move || {
            let t0 = Instant::now();
            while t0.elapsed() < limit {
                if d.load(Ordering::Relaxed) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            let msg = b"failing.rs: the panicking engine test did not finish; aborting\n";
            // SAFETY: writes a valid buffer to stderr.
            unsafe { libc::write(2, msg.as_ptr().cast(), msg.len()) };
            std::process::abort();
        });
        Deadline(done)
    }
}

impl Drop for Deadline {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// The assertion fails while a decode worker is blocked inside the store and the engine
/// owns a device and a frame in flight: the test must still fail (should_panic) promptly.
#[test]
#[should_panic(expected = "deliberate failure")]
fn a_failing_assertion_fails_promptly_with_a_blocked_worker() {
    let _deadline = Deadline::new(Duration::from_secs(20));
    let store = Counting::analytic();
    let e = engine(store.clone(), Some(gpu()), options(2, [320, 200]));
    tick_until_ready(&e);
    store.set_open(false);
    submit(&e, vec![svs_session::Command::SetFrame { frame: 30 }]);
    e.tick(Instant::now());
    let t0 = Instant::now();
    while store.calls().iter().all(|c| c.frame != 30) && t0.elapsed() < Duration::from_secs(5) {
        e.tick(Instant::now());
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(e.status().ready && false, "deliberate failure");
}

/// Several engines with devices fail and finish side by side (the concurrent
/// create/destroy pattern that hung): each must fail promptly.
#[test]
fn engines_failing_side_by_side_all_finish() {
    let _deadline = Deadline::new(Duration::from_secs(60));
    let handles: Vec<_> = (0..4)
        .map(|_| {
            std::thread::spawn(|| {
                let store = Counting::analytic();
                let e = engine(store, Some(gpu()), options(2, [160, 100]));
                tick_until_ready(&e);
                panic!("deliberate failure");
            })
        })
        .collect();
    for h in handles {
        assert!(h.join().is_err(), "each thread panics");
    }
}
