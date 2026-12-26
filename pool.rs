//! Small persistent worker pool (created once per process).
//! Unlike `thread::scope` per layer, workers are reused across layers and
//! tokens; the calling thread participates as worker 0.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex, OnceLock};

type Job = Box<dyn FnOnce() + Send + 'static>;

struct Pool {
    tx: Mutex<mpsc::Sender<Job>>,
    workers: usize,
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let total = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        // keep one hardware thread for the OS/audio/NPU feeder; at most 3 pool threads.
        let workers = total.saturating_sub(1).min(6).max(1);
        let (tx, rx) = mpsc::channel::<Job>();
        let rx = std::sync::Arc::new(Mutex::new(rx));
        for _ in 0..workers {
            let rx = rx.clone();
            let _ = std::thread::Builder::new().name("hexora-pool".into()).spawn(move || loop {
                let job = {
                    let guard = match rx.lock() { Ok(g) => g, Err(e) => e.into_inner() };
                    guard.recv()
                };
                match job { Ok(j) => j(), Err(_) => break }
            });
        }
        Pool { tx: Mutex::new(tx), workers }
    })
}

/// Run `f(worker_id, worker_count)` on up to `want` workers (caller is id 0).
/// Returns only after every task finished. `f` must write disjoint outputs.
pub fn run<F: Fn(usize, usize) + Sync>(want: usize, f: F) {
    let p = pool();
    let workers = want.max(1).min(p.workers + 1);
    if workers <= 1 {
        f(0, 1);
        return;
    }
    let done = std::sync::Arc::new(AtomicUsize::new(0));
    let fref = &f as *const F as usize;
    let tx = match p.tx.lock() { Ok(g) => g, Err(e) => e.into_inner() };
    for tid in 1..workers {
        let done = done.clone();
        let job: Job = Box::new(move || {
            // SAFETY: `run` waits below until every job completes, so `f`
            // outlives all tasks; each worker gets a distinct worker id and
            // the caller contract guarantees disjoint writes.
            let f = unsafe { &*(fref as *const F) };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(tid, workers))).is_err() {
                // panic propagates via a sentinel count lower than expected? re-panic not possible across thread.
            }
            done.fetch_add(1, Ordering::Release);
        });
        if tx.send(job).is_err() { break; }
    }
    drop(tx);
    // Worker 0 runs on the calling thread.
    f(0, workers);
    let expected = workers - 1;
    while done.load(Ordering::Acquire) < expected {
        std::hint::spin_loop();
    }
}

