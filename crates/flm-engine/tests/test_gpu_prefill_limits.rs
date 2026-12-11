// verification-level: V5
//! Tests for GPU prefill limit handling.
#![cfg(test)]

use std::sync::Arc;

use flm_engine::{
    prefill::{PrefillChunkSize, prefill},
    state::SessionState,
};
use flm_model::{ModelConfig, model::Model};
use flm_testkit::TinyModelSpec;
use gpu_compute::{
    ReadbackTicket,
    buffer::{BufferDesc, DeviceBuffer},
    caps::{DeviceCaps, MemoryUsage},
    device::ComputeDevice,
    error::DeviceError,
    kernel::{ComputeKernel, KernelSpec},
    recorder::CommandRecorder,
};

#[derive(Debug)]
struct TestGpuDevice(flm_ops::CpuDevice);

impl ComputeDevice for TestGpuDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn name(&self) -> &'static str {
        "test-gpu"
    }
    fn caps(&self) -> &DeviceCaps {
        self.0.caps()
    }
    fn memory_usage(&self) -> Option<MemoryUsage> {
        self.0.memory_usage()
    }
    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.0.alloc(desc)
    }
    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.0.compile(spec)
    }
    fn compile_count(&self) -> usize {
        self.0.compile_count()
    }
    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        self.0.recorder()
    }
    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        self.0.enqueue_read(buffer, offset, len)
    }
    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.0.poll_read(ticket)
    }
}

#[test]
fn test_gpu_prefill_exceeding_max_position_embeddings_fails_loudly() -> flm_common::Result<()> {
    let spec = TinyModelSpec::default();
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.max_position_embeddings = 8;
    let device: Arc<dyn ComputeDevice> = Arc::new(TestGpuDevice(flm_ops::CpuDevice::new()));
    let model = Model::zeros(device, &config);
    let mut state = SessionState::from_config(&config);
    state.force_cpu = false;
    let mut logits = vec![0.0_f32; config.vocab_size];
    let overlong_tokens = [1_u32; 9];
    let res = prefill(
        &model,
        &overlong_tokens,
        &mut state,
        Some(PrefillChunkSize::DEFAULT),
        &mut logits,
    );
    assert!(
        matches!(res, Err(flm_common::Error::InvalidShape(_))),
        "expected GPU prefill exceeding max_position_embeddings to fail loudly with InvalidShape, got {res:?}"
    );
    assert_eq!(
        state.step, 0,
        "failed GPU prefill must not fall back to CPU"
    );
    Ok(())
}
