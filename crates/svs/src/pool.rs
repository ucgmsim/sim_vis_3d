//! The decode worker pool: std threads calling the store off the render thread, fed by one
//! priority-ordered queue that the planner replaces on every plan. Requests no longer
//! wanted are removed from the queue before a worker sees them (they never reach the
//! store); results of requests that became unwanted while running are discarded by the
//! caller. One mutex guards the queue, the running keys and the finished results.

use crate::plan::{DataKey, Source};
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;
use svs_store::{Hdf5Store, StoreError, TexBuf, TexFrame};

/// What the workers call: one request read from the store ([`Hdf5Store`]; tests wrap it
/// to record or gate requests).
pub trait Fetch: Send + Sync {
    /// Reads one request.
    fn fetch(&self, key: &DataKey) -> Result<TexFrame, StoreError>;
}

impl Fetch for Hdf5Store {
    fn fetch(&self, key: &DataKey) -> Result<TexFrame, StoreError> {
        let (l, f, g) = (key.level, key.frame as usize, key.grid);
        match key.source {
            Source::Volume => self.read_grid_frame(g, l, f),
            Source::Plane { axis, index, crop } => {
                self.read_grid_plane(g, axis, index as usize, f, l, crop)
            }
            Source::Static(what) => self.read_grid_static(g, what, l),
            Source::Surface { crop } => self.read_surface(f, l, crop),
        }
    }
}

/// A finished request.
pub(crate) struct Done {
    pub(crate) key: DataKey,
    pub(crate) result: Result<Decoded, StoreError>,
}

/// A decoded texture and what it cost.
#[derive(Clone)]
pub(crate) struct Decoded {
    pub(crate) frame: Arc<TexFrame>,
    pub(crate) values: u64,
    pub(crate) bytes: u64,
    pub(crate) decode_ms: f64,
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<DataKey>,
    in_flight: HashSet<DataKey>,
    /// Finished and not yet collected by [`Pool::replan`].
    done: Vec<Done>,
    /// Requests finished since the start (screenshot waits).
    finished: u64,
    counters: PoolCounters,
    shutdown: bool,
}

/// Counters of the pool (tests, benchmarks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PoolCounters {
    /// Requests handed to the store.
    pub(crate) started: u64,
    /// Requests removed from the queue unstarted because no plan wanted them any more.
    pub dropped: u64,
    /// Plan generation (incremented whenever the queue's content changes).
    pub(crate) generation: u64,
}

struct Shared {
    q: Mutex<Queue>,
    /// Signalled when jobs arrive (workers wait on it).
    work: Condvar,
    /// Signalled after every finished request (screenshot waits).
    progress: Condvar,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.q.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub(crate) struct Pool {
    shared: Arc<Shared>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

fn worker(shared: Arc<Shared>, store: Arc<dyn Fetch>) {
    loop {
        let key = {
            let mut q = shared.lock();
            loop {
                if q.shutdown {
                    return;
                }
                if let Some(k) = q.jobs.pop_front() {
                    q.in_flight.insert(k);
                    q.counters.started += 1;
                    break k;
                }
                q = shared.work.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let t = Instant::now();
        let result = store.fetch(&key).map(|frame| {
            let decode_ms = t.elapsed().as_secs_f64() * 1e3;
            let values = frame.buf.len() as u64;
            let bytes = match &frame.buf {
                TexBuf::Codes { .. } => values,
                TexBuf::F16(_) => 2 * values,
            };
            Decoded { frame: Arc::new(frame), values, bytes, decode_ms }
        });
        {
            // One lock: the planner never sees the key neither in flight nor delivered.
            let mut q = shared.lock();
            q.in_flight.remove(&key);
            q.done.push(Done { key, result });
            q.finished += 1;
        }
        shared.progress.notify_all();
    }
}

impl Pool {
    pub(crate) fn new(store: Arc<dyn Fetch>, threads: usize) -> Pool {
        let shared = Arc::new(Shared {
            q: Mutex::new(Queue::default()),
            work: Condvar::new(),
            progress: Condvar::new(),
        });
        let handles = (0..threads.max(1))
            .map(|n| {
                let (s, st) = (shared.clone(), store.clone());
                std::thread::Builder::new()
                    .name(format!("svs-decode-{n}"))
                    .spawn(move || worker(s, st))
                    .expect("spawn decode worker")
            })
            .collect();
        Pool { shared, threads: Mutex::new(handles) }
    }

    /// Replaces the queue with the wanted keys (in priority order) that are neither held
    /// (`have`) nor running; returns the finished requests delivered so far. Consistent:
    /// a key is always exactly one of queued, running, delivered (returned here or
    /// earlier) or absent.
    pub(crate) fn replan(&self, wanted: &[DataKey], have: impl Fn(&DataKey) -> bool) -> Vec<Done> {
        let mut q = self.shared.lock();
        let done = std::mem::take(&mut q.done);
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
            q.counters.dropped += q.jobs.iter().filter(|k| !keep.contains(k)).count() as u64;
            q.counters.generation += 1;
            q.jobs = jobs;
            self.shared.work.notify_all();
        }
        done
    }

    /// Keys queued or running.
    pub(crate) fn pending(&self) -> usize {
        let q = self.shared.lock();
        q.jobs.len() + q.in_flight.len()
    }

    /// Waits until a request finishes or `timeout` passes.
    pub(crate) fn wait_progress(&self, timeout: std::time::Duration) {
        let q = self.shared.lock();
        let n = q.finished;
        let _ = self.shared.progress.wait_timeout_while(q, timeout, |q| q.finished == n);
    }

    pub(crate) fn counters(&self) -> PoolCounters {
        self.shared.lock().counters
    }

    pub(crate) fn shutdown(&self) {
        {
            let mut q = self.shared.lock();
            q.shutdown = true;
            q.jobs.clear();
        }
        self.shared.work.notify_all();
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
        self.shared.lock().shutdown = true;
        self.shared.work.notify_all();
    }
}
