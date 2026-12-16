//! Ultra-low-latency spin-wait worker pool pinned to a single CCD's physical cores.
//!
//! Each inference barrier completes in ~200-400 ns during active inference by spinning
//! briefly before parking workers on a Condvar when idle between API requests.

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::affinity::pin_current_thread;

type TaskFn = unsafe fn(*const (), usize, usize, usize);

struct DispatchState {
    epoch: AtomicU64,
    active_workers: AtomicUsize,
    done_count: AtomicUsize,
    total_work: AtomicUsize,
    func: AtomicPtr<()>,
    ctx: AtomicPtr<()>,
    shutdown: AtomicBool,
    parked_count: AtomicUsize,
    park_lock: Mutex<()>,
    park_cv: Condvar,
}

pub struct CcdPool {
    cpus: Vec<usize>,
    state: Box<DispatchState>,
    handles: Vec<JoinHandle<()>>,
}

// Safety: `DispatchState` coordinates work synchronously inside `parallel_for` before returning.
unsafe impl Send for CcdPool {}
unsafe impl Sync for CcdPool {}

impl CcdPool {
    /// Creates a pool pinned to `cpus` (`cpus[0]` is reserved for the caller/coordinator thread,
    /// and `cpus[1..]` run dedicated OS worker threads).
    pub fn new(cpus: Vec<usize>) -> Self {
        assert!(!cpus.is_empty(), "CcdPool requires at least 1 CPU");
        let num_threads = cpus.len();
        let state = Box::new(DispatchState {
            epoch: AtomicU64::new(0),
            active_workers: AtomicUsize::new(num_threads),
            done_count: AtomicUsize::new(0),
            total_work: AtomicUsize::new(0),
            func: AtomicPtr::new(std::ptr::null_mut()),
            ctx: AtomicPtr::new(std::ptr::null_mut()),
            shutdown: AtomicBool::new(false),
            parked_count: AtomicUsize::new(0),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
        });
        let state_ptr = &*state as *const DispatchState as usize;

        let mut handles = Vec::with_capacity(num_threads.saturating_sub(1));
        for tid in 1..num_threads {
            let cpu = cpus[tid];
            let handle = thread::Builder::new()
                .name(format!("zen-ccd-w{tid}-cpu{cpu}"))
                .spawn(move || {
                    let _ = pin_current_thread(cpu);
                    let st = unsafe { &*(state_ptr as *const DispatchState) };
                    worker_loop(st, tid);
                })
                .expect("failed to spawn CCD worker thread");
            handles.push(handle);
        }

        Self {
            cpus,
            state,
            handles,
        }
    }

    pub fn num_threads(&self) -> usize {
        self.cpus.len()
    }

    pub fn cpus(&self) -> &[usize] {
        &self.cpus
    }

    /// Pins the calling thread to `cpus[0]` so every inference barrier keeps all threads on the CCD.
    pub fn pin_caller(&self) {
        let _ = pin_current_thread(self.cpus[0]);
    }

    /// Splits `0..total_work` evenly across up to `self.num_threads()` threads and executes `f(tid, start, end)`.
    pub fn parallel_for<F>(&self, total_work: usize, f: F)
    where
        F: Fn(usize, usize, usize) + Sync,
    {
        if total_work == 0 {
            return;
        }
        let n_threads = self.cpus.len().min(total_work);
        if n_threads <= 1 {
            f(0, 0, total_work);
            return;
        }

        unsafe fn trampoline<F: Fn(usize, usize, usize) + Sync>(
            ctx: *const (),
            tid: usize,
            total: usize,
            n_threads: usize,
        ) {
            let func = unsafe { &*(ctx as *const F) };
            let chunk = total.div_ceil(n_threads);
            let start = tid * chunk;
            let end = (start + chunk).min(total);
            if start < end {
                func(tid, start, end);
            }
        }

        let fn_ptr: TaskFn = trampoline::<F>;
        self.state.total_work.store(total_work, Ordering::Relaxed);
        self.state
            .active_workers
            .store(n_threads, Ordering::Relaxed);
        self.state.done_count.store(0, Ordering::Release);
        self.state
            .ctx
            .store(&f as *const F as *mut (), Ordering::Relaxed);
        self.state.func.store(fn_ptr as *mut (), Ordering::Relaxed);

        // Publish epoch and wake workers only if any are parked.
        let next_epoch = self.state.epoch.load(Ordering::Relaxed) + 1;
        self.state.epoch.store(next_epoch, Ordering::Release);
        if self.state.parked_count.load(Ordering::Acquire) > 0 {
            let _g = self.state.park_lock.lock().unwrap();
            self.state.park_cv.notify_all();
        }

        // Caller executes shard 0 on cpus[0].
        unsafe { fn_ptr(&f as *const F as *const (), 0, total_work, n_threads) };

        let expected_workers = n_threads - 1;
        while self.state.done_count.load(Ordering::Acquire) < expected_workers {
            std::hint::spin_loop();
        }
    }
}

fn worker_loop(st: &DispatchState, tid: usize) {
    let mut seen_epoch = 0u64;
    // Spin ~2 ms at ~5 GHz before parking so back-to-back layers never pay OS wakeup latency.
    const MAX_SPINS: u32 = 1_500_000;

    loop {
        let mut spins = 0u32;
        loop {
            if st.shutdown.load(Ordering::Acquire) {
                return;
            }
            let cur = st.epoch.load(Ordering::Acquire);
            if cur != seen_epoch {
                seen_epoch = cur;
                break;
            }
            spins += 1;
            if spins >= MAX_SPINS {
                let guard = st.park_lock.lock().unwrap();
                if st.epoch.load(Ordering::Acquire) == seen_epoch
                    && !st.shutdown.load(Ordering::Acquire)
                {
                    st.parked_count.fetch_add(1, Ordering::Release);
                    drop(st.park_cv.wait(guard).unwrap());
                    st.parked_count.fetch_sub(1, Ordering::Release);
                }
                spins = 0;
            } else {
                std::hint::spin_loop();
            }
        }

        let n_threads = st.active_workers.load(Ordering::Relaxed);
        if tid < n_threads {
            let total = st.total_work.load(Ordering::Relaxed);
            let ctx = st.ctx.load(Ordering::Relaxed);
            let fn_raw = st.func.load(Ordering::Relaxed);
            let func: TaskFn = unsafe { std::mem::transmute(fn_raw) };
            unsafe { func(ctx, tid, total, n_threads) };
            st.done_count.fetch_add(1, Ordering::Release);
        }
    }
}

impl Drop for CcdPool {
    fn drop(&mut self) {
        self.state.shutdown.store(true, Ordering::Release);
        {
            let _g = self.state.park_lock.lock().unwrap();
            self.state.park_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
