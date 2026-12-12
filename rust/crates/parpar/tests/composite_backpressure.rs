//! Regression test for composite-backend staging backpressure.
//!
//! Range backends only turn completed work into shared Progress events when
//! CompositeProc::add_input polls them. The completion below becomes pending
//! after that pre-add poll, so a purely event-driven retry loop would wait
//! forever. RecoveryGen must time out and retry the add, using the retry as
//! the poll which frees staging.

use parpar::par2::{GfCtx, GfOpts, ProcOpts, RecoveryGen};
use parpar_backend::composite::{CanAdd, CompositeProc, EventQueues, RangeBackend};
use parpar_backend::{
    BackendError, GfInfo, GfProc, HasherInput, HasherOutput, ProcEvent, Result, SliceBuf,
};
use parpar_hasher::{NativeHasherInput, NativeHasherOutput};
use std::collections::VecDeque;
use std::time::Duration;

struct OneSlotBackend {
    slice_size: usize,
    staged: bool,
    completion_pending: bool,
    drain_count: usize,
}

impl RangeBackend for OneSlotBackend {
    fn set_slice_size(&mut self, size: usize) {
        self.slice_size = size;
    }

    fn set_current_slice_size(&mut self, size: usize) -> Result<()> {
        self.slice_size = size;
        Ok(())
    }

    fn set_recovery_slices(&mut self, _exps: Option<&[u16]>, _count: usize) -> Result<()> {
        Ok(())
    }

    fn can_add(&mut self) -> CanAdd {
        if self.staged {
            CanAdd::Full
        } else {
            CanAdd::Ok
        }
    }

    fn add_input(&mut self, data: &[u8], _input_num: u16, _flush: bool) -> Result<()> {
        assert_eq!(data.len(), self.slice_size);
        if self.staged {
            return Err(BackendError::new("staging full"));
        }
        self.staged = true;
        Ok(())
    }

    fn end_input(&mut self) -> Result<()> {
        Ok(())
    }

    fn get_output(&mut self, _index: usize, out: &mut [u8]) -> Result<bool> {
        out.fill(0);
        Ok(true)
    }

    fn has_added(&self) -> bool {
        self.staged
    }

    fn discard_output(&mut self) {}

    fn deinit(&mut self) -> Result<()> {
        Ok(())
    }

    fn drain_progress(&mut self) -> Result<i64> {
        self.drain_count += 1;
        if self.completion_pending {
            self.completion_pending = false;
            self.staged = false;
            return Ok(1);
        }
        if self.drain_count == 2 {
            // First drain: initial accepted add. Second drain: the failed
            // submission's pre-add poll. Completion becomes ready just after
            // that poll, as it would when a real worker finishes concurrently.
            self.completion_pending = true;
        }
        Ok(0)
    }

    fn info(&mut self) -> GfInfo {
        GfInfo {
            cpu: None,
            ocl: Vec::new(),
        }
    }
}

struct CompositeTestCtx {
    queues: EventQueues,
    next_proc_id: usize,
}

impl CompositeTestCtx {
    fn new() -> Self {
        CompositeTestCtx {
            queues: EventQueues::default(),
            next_proc_id: 40_000,
        }
    }
}

impl GfCtx for CompositeTestCtx {
    type Proc = Box<dyn GfProc>;

    fn new_proc(
        &mut self,
        slice_size: u64,
        _cpu: Option<&parpar_backend::CpuSpec>,
        _ocl: &[parpar_backend::OclSpec],
        _staging: i32,
    ) -> Result<Self::Proc> {
        let proc_id = self.next_proc_id;
        self.next_proc_id += 1;
        self.queues.lock().unwrap().insert(proc_id, VecDeque::new());
        let backend = OneSlotBackend {
            slice_size: slice_size as usize,
            staged: false,
            completion_pending: false,
            drain_count: 0,
        };
        Ok(Box::new(CompositeProc::new(
            proc_id,
            self.queues.clone(),
            slice_size as usize,
            vec![(Box::new(backend), 0, slice_size as usize)],
        )?))
    }

    fn wait_for(&mut self, proc_id: usize) -> Result<ProcEvent> {
        loop {
            if let Some(ev) = self.try_wait_for(proc_id)? {
                return Ok(ev);
            }
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    fn try_wait_for(&mut self, proc_id: usize) -> Result<Option<ProcEvent>> {
        Ok(self
            .queues
            .lock()
            .unwrap()
            .get_mut(&proc_id)
            .and_then(|q| q.pop_front()))
    }

    fn new_output_hasher(&mut self, regions: u32) -> Result<Box<dyn HasherOutput>> {
        Ok(Box::new(NativeHasherOutput::new(regions)))
    }

    fn new_input_hasher(
        &mut self,
        slice_size: u64,
        block_out: Box<[u8]>,
    ) -> Result<Box<dyn HasherInput>> {
        Ok(Box::new(NativeHasherInput::new(slice_size, block_out)))
    }
}

fn run_backpressure_case() -> Result<()> {
    let mut gen = RecoveryGen::new(
        CompositeTestCtx::new(),
        64,
        [0; 16],
        GfOpts {
            hash_batch_size: 1,
            rec_data_size: 1,
        },
        ProcOpts::default(),
    );
    gen.set_recovery_slices(vec![1])?;
    let mk = || SliceBuf::new(vec![7u8; 64].into_boxed_slice(), 64);
    gen.process_data(0, mk())?;
    // This submission fills the one staging slot. Completion becomes pending
    // after the failed submission's pre-add poll; only a timed retry can
    // observe it and make progress.
    gen.process_data(1, mk())?;
    gen.close()
}

#[test]
fn recovery_gen_retries_composite_backpressure() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(run_backpressure_case());
    });
    let res = rx
        .recv_timeout(Duration::from_secs(3))
        .expect("composite backpressure retry deadlocked");
    res.unwrap();
}
