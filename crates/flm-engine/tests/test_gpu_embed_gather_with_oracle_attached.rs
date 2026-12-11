// verification-level: V4
//! Acceptance test for `L100.B.2`: single-token decode gathers the token embedding on the device
//! whenever the embedding table is device-resident, also when a prerouter oracle with a prepared
//! graph is attached.
//!
//! Before `L100.B.2` `prepare_gpu_token_embedding` gated the device gather on
//! `!oracle.has_graph`; `PrerouterOracle` always carries a graph, so every decode token paid a
//! host `dequant_row` plus a `hidden_size * 4` byte upload into `h_buf`. The test wraps the
//! Lavapipe device in a byte-counting `ComputeDevice` and asserts the host writes per token:
//! exactly one 4-byte write to `in_token_id_buf`, zero writes to `h_buf`. The device gather is
//! then recorded, submitted and compared against the host dequantized row.
#![cfg(test)]

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, PoisonError},
};

use flm_engine::{
    SessionState,
    decode::helpers::{
        DECODE_NEEDS_HOST_EMBEDDING_ROW, can_use_gpu_embed_gather, decode_uses_gpu_embed_gather,
        prepare_gpu_token_embedding,
    },
    decode_step,
    oracle::PrerouterOracle,
    state_machine::machine::record_gpu_embed_gather,
};
use flm_model::{ModelConfig, model::Model};
use flm_stream::{ResidencyManager, SlotPool, StreamOptions, VulkanSlotPool};
use flm_testkit::TinyModelSpec;
use gpu_compute::{
    BufferDesc, BufferHandle, CommandRecorder, CommandStream, ComputeDevice, ComputeKernel,
    DeviceBuffer, DeviceCaps, DeviceError, KernelSpec, MemoryUsage, ReadbackTicket, TypedBuffer,
    vulkan::Context,
};
use graph_device::{Deadline, GraphError, OracleTier, PreparedGraph, Ticket};

/// Seed for the model weights.
const TEST_SEED: u64 = 0x5EED_B002;
/// Token whose embedding row is gathered in the single-call test.
const TEST_TOKEN: u32 = 37;
/// Tokens decoded end to end while counting host writes.
const TEST_TOKENS: [u32; 3] = [17, 42, 5];
/// Sentinel filled into `h_buf` before the token-id staging.
const H_BUF_SENTINEL: f32 = -12_345.0;
/// Bytes of one `u32` token id.
const TOKEN_ID_BYTES: u64 = 4;
/// Ticket handed out by the idle graph.
const IDLE_TICKET_ID: u64 = 1;

/// Host-side write log for one device buffer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct WriteLog {
    /// Number of host write calls.
    calls: u64,
    /// Total bytes written by those calls.
    bytes: u64,
}

impl WriteLog {
    const fn since(self, baseline: Self) -> Self {
        Self {
            calls: self.calls - baseline.calls,
            bytes: self.bytes - baseline.bytes,
        }
    }
}

type WriteLedger = Arc<Mutex<BTreeMap<BufferHandle, WriteLog>>>;

/// `ComputeDevice` that forwards everything to the wrapped Lavapipe device and logs host writes
/// per buffer handle. `as_any` forwards too, so backend downcasts still see the Vulkan context.
#[derive(Debug)]
struct CountingDevice {
    inner: Arc<dyn ComputeDevice>,
    ledger: WriteLedger,
}

impl CountingDevice {
    fn new(inner: Arc<dyn ComputeDevice>) -> Self {
        Self {
            inner,
            ledger: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    fn write_log(&self, handle: BufferHandle) -> WriteLog {
        let ledger = self.ledger.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(log) = ledger.get(&handle).copied() {
            log
        } else {
            tracing::debug!(?handle, "no write log found for buffer handle in test");
            WriteLog::default()
        }
    }
}

impl ComputeDevice for CountingDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self.inner.as_any()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }

    fn memory_usage(&self) -> Option<MemoryUsage> {
        self.inner.memory_usage()
    }

    fn is_lost(&self) -> bool {
        self.inner.is_lost()
    }

    fn mark_lost(&self) -> Result<(), DeviceError> {
        self.inner.mark_lost()
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let inner = self.inner.alloc(desc)?;
        Ok(Arc::new(CountingBuffer {
            inner,
            ledger: Arc::clone(&self.ledger),
        }))
    }

    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.inner.compile(spec)
    }

    fn compile_count(&self) -> usize {
        self.inner.compile_count()
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        self.inner.recorder()
    }

    fn transfer_recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        self.inner.transfer_recorder()
    }

    fn queue_count(&self) -> usize {
        self.inner.queue_count()
    }

    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        self.inner.enqueue_read(buffer, offset, len)
    }

    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read(ticket)
    }

    fn poll_read_with_waker(
        &self,
        ticket: ReadbackTicket,
        waker: &core::task::Waker,
    ) -> Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read_with_waker(ticket, waker)
    }

    fn wait_read(&self, ticket: ReadbackTicket) -> Result<Vec<u8>, DeviceError> {
        self.inner.wait_read(ticket)
    }
}

/// `DeviceBuffer` that forwards to the wrapped Vulkan buffer and logs host writes.
#[derive(Debug)]
struct CountingBuffer {
    inner: Arc<dyn DeviceBuffer>,
    ledger: WriteLedger,
}

impl CountingBuffer {
    fn record(&self, bytes: usize) -> Result<(), DeviceError> {
        let bytes = u64::try_from(bytes).map_err(|err| DeviceError::Backend {
            message: format!("write length overflows u64: {err}"),
        })?;
        let handle = self.inner.handle();
        let mut ledger = self.ledger.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(log) = ledger.get_mut(&handle) {
            log.calls += 1;
            log.bytes += bytes;
        } else {
            ledger.insert(handle, WriteLog { calls: 1, bytes });
        }
        drop(ledger);
        Ok(())
    }
}

impl DeviceBuffer for CountingBuffer {
    fn as_any(&self) -> &dyn core::any::Any {
        self.inner.as_any()
    }

    fn handle(&self) -> BufferHandle {
        self.inner.handle()
    }

    fn size_bytes(&self) -> u64 {
        self.inner.size_bytes()
    }

    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
        self.record(data.len())?;
        self.inner.write_bytes(offset, data)
    }

    fn write_bytes_vectored(&self, offset: u64, slices: &[&[u8]]) -> Result<usize, DeviceError> {
        let written = self.inner.write_bytes_vectored(offset, slices)?;
        self.record(written)?;
        Ok(written)
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
        self.inner.read_bytes(offset, out)
    }

    fn host_ptr(&self, offset: u64) -> Option<*mut u8> {
        self.inner.host_ptr(offset)
    }

    fn raw_device_memory(&self) -> Option<u64> {
        self.inner.raw_device_memory()
    }
}

/// `PreparedGraph` that accepts submissions and never resolves them; it only has to exist so
/// `PrerouterOracle::has_graph` is `true`, the condition that used to force the host path.
#[derive(Debug)]
struct IdleGraph;

impl PreparedGraph for IdleGraph {
    fn submit(&self, _inputs: &[f32], _deadline: Option<Deadline>) -> Result<Ticket, GraphError> {
        Ticket::from_raw(IDLE_TICKET_ID).ok_or_else(|| GraphError::ExecutionFailed {
            reason: "zero ticket id".to_owned(),
        })
    }

    fn try_take(&self, _ticket: Ticket) -> Result<Option<Vec<f32>>, GraphError> {
        Ok(None)
    }

    fn is_ready(&self, _ticket: Ticket) -> Result<bool, GraphError> {
        Ok(false)
    }

    fn abort(&self, _ticket: Ticket) -> Result<(), GraphError> {
        Ok(())
    }
}

struct Fixture {
    counting: Arc<CountingDevice>,
    ctx: Arc<dyn ComputeDevice>,
    config: ModelConfig,
    model: Model,
}

/// Seeded tiny model on the counting Lavapipe device with a device-resident embedding table.
fn build_fixture() -> Result<Fixture, Box<dyn std::error::Error>> {
    let inner: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    let counting = Arc::new(CountingDevice::new(inner));
    let ctx: Arc<dyn ComputeDevice> = Arc::<CountingDevice>::clone(&counting);
    let spec = TinyModelSpec::default();
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let mut model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        TEST_SEED,
    );
    let packed =
        TypedBuffer::<u32>::storage_from_bytes(ctx.as_ref(), model.word_embeddings.w_q.as_bytes())?;
    model.word_embeddings = model
        .word_embeddings
        .clone()
        .with_device_weights(Arc::new(packed));
    Ok(Fixture {
        counting,
        ctx,
        config,
        model,
    })
}

fn oracle_with_graph() -> PrerouterOracle {
    let graph: Arc<dyn PreparedGraph> = Arc::new(IdleGraph);
    let oracle = PrerouterOracle::new(graph, OracleTier::Tier4CpuScalarReference);
    assert!(
        oracle.has_graph(),
        "fixture oracle must carry a prepared graph"
    );
    oracle
}

#[test]
fn test_prepare_gpu_token_embedding_stages_token_id_only_with_oracle_attached()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = build_fixture()?;
    let mut state = SessionState::from_config(&fixture.config).with_oracle(oracle_with_graph());
    let gpu = Arc::clone(state.ensure_gpu_state(&fixture.model)?);
    assert!(
        gpu.weights.word_embeddings().is_some(),
        "embedding table must be device-resident for this test"
    );
    assert!(
        !can_use_gpu_embed_gather(&fixture.model, &gpu, true),
        "the pre-L100.B.2 gate (needs_cpu_hidden = oracle.has_graph()) forced the host path"
    );
    const {
        assert!(!DECODE_NEEDS_HOST_EMBEDDING_ROW);
    };
    assert!(decode_uses_gpu_embed_gather(&fixture.model, &gpu));

    gpu.h_buf.fill(H_BUF_SENTINEL)?;
    let token_handle = gpu.in_token_id_buf.device_buffer().handle();
    let h_handle = gpu.h_buf.device_buffer().handle();
    let token_baseline = fixture.counting.write_log(token_handle);
    let h_baseline = fixture.counting.write_log(h_handle);
    let host_h_len_before = state.model_state.h.len();

    prepare_gpu_token_embedding(&fixture.model, TEST_TOKEN, &mut state, &gpu)?;

    assert_eq!(
        fixture
            .counting
            .write_log(token_handle)
            .since(token_baseline),
        WriteLog {
            calls: 1,
            bytes: TOKEN_ID_BYTES
        },
        "exactly one 4-byte host write to in_token_id_buf"
    );
    assert_eq!(
        fixture.counting.write_log(h_handle).since(h_baseline),
        WriteLog::default(),
        "zero host writes to h_buf"
    );
    assert_eq!(
        state.model_state.h.len(),
        host_h_len_before,
        "no host scratch is grown for a dequantized embedding row"
    );
    let mut staged_token = [0u32; 1];
    gpu.in_token_id_buf.read_into(&mut staged_token)?;
    assert_eq!(staged_token, [TEST_TOKEN]);
    let hidden_size = fixture.config.hidden_size;
    let mut h_after_staging = vec![0.0f32; hidden_size];
    gpu.h_buf.read_into(&mut h_after_staging)?;
    assert!(
        h_after_staging
            .iter()
            .all(|&v| v.to_bits() == H_BUF_SENTINEL.to_bits()),
        "h_buf must be untouched by the token-id staging"
    );

    // The recorded device gather must produce the row the host path would have uploaded.
    let mut cmd = CommandStream::recording(Arc::clone(&fixture.ctx))?;
    record_gpu_embed_gather(&fixture.model, &gpu, &mut cmd)?;
    cmd.submit_and_wait()?;
    let mut device_row = vec![0.0f32; hidden_size];
    gpu.h_buf.read_into(&mut device_row)?;
    let mut host_row = vec![0.0f32; hidden_size];
    fixture
        .model
        .word_embeddings
        .dequant_row(TEST_TOKEN as usize, &mut host_row);
    assert!(
        host_row.iter().any(|&v| v.to_bits() != 0.0f32.to_bits()),
        "seeded embedding row must be non-zero"
    );
    for (col, (&device, &host)) in device_row.iter().zip(&host_row).enumerate() {
        assert_eq!(
            device.to_bits(),
            host.to_bits(),
            "first-layer input differs from the host dequantized row at column {col}: {device} vs {host}"
        );
    }
    assert_eq!(
        fixture.counting.write_log(h_handle).since(h_baseline),
        WriteLog::default(),
        "the device gather performs no host writes to h_buf"
    );
    Ok(())
}

#[test]
fn test_decode_steps_with_oracle_never_upload_embedding_rows()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = build_fixture()?;
    let pool = VulkanSlotPool::from_options(fixture.ctx.as_ref(), &StreamOptions::default())?;
    let num_slots = pool.num_slots();
    let slot_pool: Arc<dyn SlotPool> = Arc::new(pool);
    let mut state = SessionState::from_config(&fixture.config)
        .with_oracle(oracle_with_graph())
        .with_slot_pool(slot_pool)
        .with_residency(ResidencyManager::new(num_slots));
    let gpu = Arc::clone(state.ensure_gpu_state(&fixture.model)?);
    assert!(decode_uses_gpu_embed_gather(&fixture.model, &gpu));
    let token_handle = gpu.in_token_id_buf.device_buffer().handle();
    let h_handle = gpu.h_buf.device_buffer().handle();
    drop(gpu);

    let mut logits = vec![0.0f32; fixture.config.vocab_size];
    let mut token_baseline = fixture.counting.write_log(token_handle);
    let mut h_baseline = fixture.counting.write_log(h_handle);
    for (i, &token) in TEST_TOKENS.iter().enumerate() {
        decode_step(&fixture.model, token, &mut state, &mut logits)?;
        let token_log = fixture.counting.write_log(token_handle);
        let h_log = fixture.counting.write_log(h_handle);
        assert_eq!(
            token_log.since(token_baseline),
            WriteLog {
                calls: 1,
                bytes: TOKEN_ID_BYTES
            },
            "decode step {i}: exactly one 4-byte host write to in_token_id_buf"
        );
        assert_eq!(
            h_log.since(h_baseline),
            WriteLog::default(),
            "decode step {i}: zero host writes to h_buf"
        );
        token_baseline = token_log;
        h_baseline = h_log;
    }
    Ok(())
}
