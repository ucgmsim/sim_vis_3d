//! The decode worker pool (DESIGN.md §27.5): std threads calling the store off the render
//! thread, fed by one priority-ordered queue that the planner replaces on every plan.
//! Requests no longer wanted are removed from the queue before a worker sees them (they
//! never reach the store); results of requests that became unwanted while running are
//! discarded by the caller.

use crate::plan::{DataKey, Source};
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;
use svs_store::{SceneStore, StoreError, TexBuf, TexFrame};

/// A finished request.
pub(crate) struct Done {
    pub key: DataKey,
    pub result: Result<Decoded, StoreError>,
}

/// A decoded texture and what it cost.
#[derive(Clone)]
pub(crate) struct Decoded {
    pub frame: Arc<TexFrame>,
    pub values: u64,
    pub bytes: u64,
    pub decode_ms: f64,
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<DataKey>,
    in_flight: HashSet<DataKey>,
    shutdown: bool,
}

/// Counters of the pool (tests, benchmarks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PoolCounters {
    /// Requests handed to the store.
    pub started: u64,
    /// Requests removed from the queue unstarted because no plan wanted them any more.
    pub dropped: u64,
    /// Plan generation (incremented whenever the queue's content changes).
    pub generation: u64,
}

struct Shared {
    q: Mutex<Queue>,
    cv: Condvar,
    /// Signalled after every finished request (screenshot waits).
    progress: Condvar,
    progress_m: Mutex<u64>,
    started: AtomicU64,
    dropped: AtomicU64,
    generation: AtomicU64,
}

pub(crate) struct Pool {
    shared: Arc<Shared>,
    rx: Mutex<Receiver<Done>>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

fn fetch(store: &dyn SceneStore, key: &DataKey) -> Result<TexFrame, StoreError> {
    let (l, f, g) = (key.level, key.frame as usize, key.grid);
    // WP-MG2: grid 0 through the single-grid calls (what every store implements).
    match (key.source, g) {
        (Source::Volume, 0) => store.read_frame(l, f),
        (Source::Plane { axis, index, crop: Some(c) }, g) => {
            store.read_grid_plane_crop(g, axis, index as usize, f, l, c)
        }
        (Source::Plane { axis, index, crop: None }, 0) => {
            store.read_plane(axis, index as usize, f, l)
        }
        (Source::Static(what), 0) => store.read_static(what, l),
        (Source::Volume, g) => store.read_grid_frame(g, l, f),
        (Source::Plane { axis, index, crop: None }, g) => {
            store.read_grid_plane(g, axis, index as usize, f, l)
        }
        (Source::Static(what), g) => store.read_grid_static(g, what, l),
        (Source::Surface { crop: Some(c) }, _) => store.read_surface_crop(f, l, c),
        (Source::Surface { crop: None }, _) => store.read_surface(f, l),
    }
}

fn worker(shared: Arc<Shared>, store: Arc<dyn SceneStore>, tx: Sender<Done>) {
    loop {
        let key = {
            let mut q = shared.q.lock().expect("pool lock");
            loop {
                if q.shutdown {
                    return;
                }
                if let Some(k) = q.jobs.pop_front() {
                    q.in_flight.insert(k);
                    break k;
                }
                q = shared.cv.wait(q).expect("pool lock");
            }
        };
        shared.started.fetch_add(1, Ordering::Relaxed);
        let t = Instant::now();
        let result = fetch(&*store, &key).map(|frame| {
            let decode_ms = t.elapsed().as_secs_f64() * 1e3;
            let values = frame.buf.len() as u64;
            let bytes = match &frame.buf {
                TexBuf::Codes { .. } => values,
                TexBuf::F16(_) => 2 * values,
            };
            Decoded { frame: Arc::new(frame), values, bytes, decode_ms }
        });
        {
            // Under the queue lock so the planner never sees the key neither in flight
            // nor delivered.
            let mut q = shared.q.lock().expect("pool lock");
            q.in_flight.remove(&key);
            let _ = tx.send(Done { key, result });
        }
        *shared.progress_m.lock().expect("progress lock") += 1;
        shared.progress.notify_all();
    }
}

impl Pool {
    pub fn new(store: Arc<dyn SceneStore>, threads: usize) -> Pool {
        let shared = Arc::new(Shared {
            q: Mutex::new(Queue::default()),
            cv: Condvar::new(),
            progress: Condvar::new(),
            progress_m: Mutex::new(0),
            started: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            generation: AtomicU64::new(0),
        });
        let (tx, rx) = channel();
        let handles = (0..threads.max(1))
            .map(|n| {
                let (s, st, tx) = (shared.clone(), store.clone(), tx.clone());
                std::thread::Builder::new()
                    .name(format!("svs-decode-{n}"))
                    .spawn(move || worker(s, st, tx))
                    .expect("spawn decode worker")
            })
            .collect();
        Pool { shared, rx: Mutex::new(rx), threads: Mutex::new(handles) }
    }

    /// Replaces the queue with the wanted keys (in priority order) that are neither held
    /// (`have`) nor running; returns the finished requests delivered so far. Consistent:
    /// a key is always exactly one of queued, running, delivered (returned here or
    /// earlier) or absent.
    pub fn replan(&self, wanted: &[DataKey], have: impl Fn(&DataKey) -> bool) -> Vec<Done> {
        let mut q = self.shared.q.lock().expect("pool lock");
        let done: Vec<Done> = self.rx.lock().expect("rx lock").try_iter().collect();
        let delivered: HashSet<DataKey> = done.iter().map(|d| d.key).collect();
        let mut seen = HashSet::new();
        let jobs: VecDeque<DataKey> = wanted
            .iter()
            .filter(|k| seen.insert(**k))
            .filter(|k| !have(k) && !delivered.contains(k) && !q.in_flight.contains(k))
            .copied()
            .collect();
        if jobs != q.jobs {
            let keep: HashSet<&DataKey> = jobs.iter().collect();
            let dropped = q.jobs.iter().filter(|k| !keep.contains(k)).count() as u64;
            self.shared.dropped.fetch_add(dropped, Ordering::Relaxed);
            self.shared.generation.fetch_add(1, Ordering::Relaxed);
            q.jobs = jobs;
            self.shared.cv.notify_all();
        }
        done
    }

    /// Whether a key is queued or running.
    pub fn pending(&self) -> usize {
        let q = self.shared.q.lock().expect("pool lock");
        q.jobs.len() + q.in_flight.len()
    }

    /// Waits until a request finishes or `timeout` passes.
    pub fn wait_progress(&self, timeout: std::time::Duration) {
        let g = self.shared.progress_m.lock().expect("progress lock");
        let n = *g;
        let _ = self.shared.progress.wait_timeout_while(g, timeout, |c| *c == n);
    }

    pub fn counters(&self) -> PoolCounters {
        PoolCounters {
            started: self.shared.started.load(Ordering::Relaxed),
            dropped: self.shared.dropped.load(Ordering::Relaxed),
            generation: self.shared.generation.load(Ordering::Relaxed),
        }
    }

    pub fn shutdown(&self) {
        {
            let mut q = self.shared.q.lock().expect("pool lock");
            q.shutdown = true;
            q.jobs.clear();
        }
        self.shared.cv.notify_all();
        let handles: Vec<_> = std::mem::take(&mut *self.threads.lock().expect("threads lock"));
        for h in handles {
            let _ = h.join();
        }
    }
}

impl Drop for Pool {
    /// Signals the workers and detaches them (a worker blocked in the store must not hang
    /// the dropping thread); [`Pool::shutdown`] joins.
    fn drop(&mut self) {
        self.shared.q.lock().unwrap_or_else(|e| e.into_inner()).shutdown = true;
        self.shared.cv.notify_all();
    }
}
