//! Unit tests for [`super::CommandStream`] state machine invariants.

use core::any::Any;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use super::CommandStream;
use crate::{
    buffer::{BufferDesc, BufferRef, DeviceBuffer},
    caps::DeviceCaps,
    device::ComputeDevice,
    dispatch::Dispatch,
    error::DeviceError,
    kernel::{ComputeKernel, KernelSpec},
    recorder::{CommandRecorder, Stage, Submission},
};

#[derive(Debug)]
struct MockSubmission {
    waited: Arc<AtomicBool>,
}

impl Submission for MockSubmission {
    fn wait(&mut self) -> Result<(), DeviceError> {
        self.waited.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn is_complete(&self) -> Result<bool, DeviceError> {
        Ok(self.waited.load(Ordering::SeqCst))
    }
}

#[derive(Debug)]
struct MockRecorder {
    waited: Arc<AtomicBool>,
}

impl CommandRecorder for MockRecorder {
    fn dispatch(
        &mut self,
        _kernel: &dyn ComputeKernel,
        _grid: Dispatch,
        _bindings: &[BufferRef<'_>],
        _params: &[u8],
    ) -> Result<(), DeviceError> {
        Ok(())
    }

    fn barrier(&mut self, _src: Stage, _dst: Stage) -> Result<(), DeviceError> {
        Ok(())
    }

    fn copy(&mut self, _src: BufferRef<'_>, _dst: BufferRef<'_>) -> Result<(), DeviceError> {
        Ok(())
    }

    fn submit(self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError> {
        Ok(Box::new(MockSubmission {
            waited: self.waited,
        }))
    }
}

#[derive(Debug)]
struct MockDevice {
    waited: Arc<AtomicBool>,
}

impl ComputeDevice for MockDevice {
    fn caps(&self) -> &DeviceCaps {
        static CAPS: std::sync::OnceLock<DeviceCaps> = std::sync::OnceLock::new();
        CAPS.get_or_init(crate::caps::stub_test_caps)
    }

    fn alloc(&self, _desc: &BufferDesc) -> crate::Result<Arc<dyn DeviceBuffer>> {
        Err(DeviceError::Unsupported("mock".to_owned()))
    }

    fn compile(&self, _spec: &KernelSpec<'_>) -> crate::Result<Arc<dyn ComputeKernel>> {
        Err(DeviceError::Unsupported("mock".to_owned()))
    }

    fn recorder(&self) -> crate::Result<Box<dyn CommandRecorder>> {
        Ok(Box::new(MockRecorder {
            waited: Arc::clone(&self.waited),
        }))
    }

    fn enqueue_read(
        &self,
        _buffer: &dyn DeviceBuffer,
        _offset: usize,
        _len: usize,
    ) -> crate::Result<crate::device::ReadbackTicket> {
        Err(DeviceError::Unsupported("mock".to_owned()))
    }

    fn poll_read(&self, _ticket: crate::device::ReadbackTicket) -> crate::Result<Option<Vec<u8>>> {
        Err(DeviceError::Unsupported("mock".to_owned()))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[test]
fn invalid_state_transitions_preserve_live_recording_and_submission() {
    let waited = Arc::new(AtomicBool::new(false));
    let dev: Arc<dyn ComputeDevice> = Arc::new(MockDevice {
        waited: Arc::clone(&waited),
    });
    let mut stream = CommandStream::recording(dev).expect("begin");
    assert!(stream.is_recording());

    // Calling `begin()` while already `Recording` must error WITHOUT dropping the recorder!
    assert!(stream.begin().is_err());
    assert!(
        stream.is_recording(),
        "failed begin() must preserve live Recording state"
    );

    // Submit puts the stream in `Submitted`.
    stream.submit_async().expect("submit_async");
    assert!(!stream.is_recording());
    assert!(stream.is_submitted());

    // Invalid calls while `Submitted` must NOT drop the in-flight submission!
    assert!(stream.begin().is_err());
    assert!(
        stream.is_submitted(),
        "failed begin() must preserve Submitted state"
    );
    assert!(stream.submit_async().is_err());
    assert!(
        stream.is_submitted(),
        "failed submit_async() must preserve Submitted state"
    );
    assert!(stream.submit_async_waiting_on_timeline(1, 1).is_err());
    assert!(
        stream.is_submitted(),
        "failed submit_async_waiting_on_timeline() must preserve Submitted state"
    );

    // Waiting on the preserved submission runs `MockSubmission::wait`.
    stream.wait().expect("wait");
    assert!(waited.load(Ordering::SeqCst));
}
