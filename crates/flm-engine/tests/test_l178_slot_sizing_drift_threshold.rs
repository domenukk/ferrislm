// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L178.B.1`:
//! 1. `is_significant_slot_shortfall` tolerates `<= 5%` (`>= 19/20`) post-trunk live memory probe
//!    drift (including the on-device `1693 -> 1683` `0.59%` drift case) without firing false
//!    thrash warnings, while flagging `> 5%` shortfalls (`< 95%`).
//! 2. Real `Engine` (`init_streaming_resources`) execution under `set_simulated_mem_available`
//!    with a custom `tracing` subscriber capturing `WARN` and `INFO` events proves `0` thrash
//!    warnings on `< 5%` post-trunk drift vs `1` thrash warning on `> 5%` shortfall.
#![cfg(test)]

use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

use flm_engine::{
    Engine, StreamOptions,
    stream_init::{
        SLOT_SHORTFALL_THRASH_WARN_DEN, SLOT_SHORTFALL_THRASH_WARN_NUM, derive_policy_for_model,
        is_significant_slot_shortfall, model_layer_expert_counts,
    },
};
use flm_model::{Model, ModelConfig};
use flm_stream::set_simulated_mem_available;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::ComputeDevice;
use tracing::{
    Event, Level, Metadata, Subscriber,
    field::{Field, Visit},
    span::{Attributes, Id, Record},
};

const EDGE0_8B_CONFIG_REL: &str = "../../models/edge0-8b/config.json";
const MIB_BYTES: u64 = 1024 * 1024;
const DESKTOP_POST_POOL_HEADROOM_BYTES: u64 = 768 * MIB_BYTES;
const SEARCH_LOW_BYTES: u64 = 256 * MIB_BYTES;
const SEARCH_HIGH_BYTES: u64 = 8 * 1024 * MIB_BYTES;
const BINARY_SEARCH_STEPS: usize = 48;

const DEVICE_REQUESTED_SLOTS: usize = 1693;
const DEVICE_REALISED_DRIFT_SLOTS: usize = 1683;
const DEVICE_REALISED_SHORTFALL_SLOTS: usize = 1200;
const EDGE0_8B_TOTAL_EXPERTS: usize = 2944;

const TEST_NUM_HIDDEN_LAYERS: usize = 9;
const TEST_EXPERTS_PER_LAYER: usize = 16;
const TEST_EXPERTS_PER_TOK: usize = 2;
const TEST_VOCAB_SIZE: usize = 512;
const TEST_HIDDEN_SIZE: usize = 128;
const TEST_INTERMEDIATE_SIZE: usize = 256;

const REQUESTED_TEST_SLOTS: usize = 100;
const TARGET_SUB_FIVE_PCT_SLOTS: usize = 97;
const TARGET_SIGNIFICANT_SHORTFALL_SLOTS: usize = 60;

const THRASH_WARN_SUBSTRING: &str =
    "Expert slot pool sized below the requested count; expert cache will thrash";
const DRIFT_INFO_SUBSTRING: &str =
    "Expert slot pool adjusted within 5% post-trunk live memory drift";

struct SimMemResetGuard;

impl Drop for SimMemResetGuard {
    fn drop(&mut self) {
        set_simulated_mem_available(None);
    }
}

#[derive(Default)]
struct MessageVisitor {
    message: String,
}

impl Visit for MessageVisitor {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message.push_str(value);
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" && self.message.is_empty() {
            self.message = format!("{value:?}");
        }
    }
}

#[derive(Clone, Default)]
struct CapturedLogSubscriber {
    events: Arc<Mutex<Vec<(Level, String)>>>,
}

impl CapturedLogSubscriber {
    fn snapshot(&self) -> Vec<(Level, String)> {
        match self.events.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }
}

impl Subscriber for CapturedLogSubscriber {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let mut visitor = MessageVisitor::default();
        event.record(&mut visitor);
        let level = *event.metadata().level();
        match self.events.lock() {
            Ok(mut guard) => guard.push((level, visitor.message)),
            Err(poisoned) => poisoned.into_inner().push((level, visitor.message)),
        }
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

fn compact_moe_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let config_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(EDGE0_8B_CONFIG_REL);
    let mut config = ModelConfig::from_file(&config_path)?;
    config.num_hidden_layers = TEST_NUM_HIDDEN_LAYERS;
    config.num_experts = TEST_EXPERTS_PER_LAYER;
    config.num_experts_per_tok = TEST_EXPERTS_PER_TOK;
    config.vocab_size = TEST_VOCAB_SIZE;
    config.hidden_size = TEST_HIDDEN_SIZE;
    config.moe_intermediate_size = TEST_INTERMEDIATE_SIZE;
    config.intermediate_size = TEST_INTERMEDIATE_SIZE;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 2;
    config.head_dim = 32;
    Ok(config)
}

fn estimate_desktop_post_trunk_slots(
    model: &Model,
    sim_avail_bytes: u64,
    total_ram_bytes: u64,
    total_experts: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    set_simulated_mem_available(Some(sim_avail_bytes));
    let policy = derive_policy_for_model(
        model,
        flm_common::policy::MemoryPressure::Normal,
        &flm_common::policy::MemoryConfig::default(),
    )?;
    let live_avail =
        flm_common::memory_budget::plannable_live_memory_bytes(sim_avail_bytes, total_ram_bytes);
    let state_floor = policy
        .floor
        .recurrent_state_bytes
        .saturating_add(policy.floor.activation_arena_bytes)
        .saturating_add(policy.floor.io_staging_bytes);
    let context_reserve = flm_common::memory_budget::context_floor_reserve_bytes(
        model.spec(),
        live_avail,
        policy.quant.kv,
    );
    let runtime_reserve = state_floor.saturating_add(context_reserve);
    let slot_budget_bytes = live_avail
        .saturating_sub(runtime_reserve.saturating_add(DESKTOP_POST_POOL_HEADROOM_BYTES))
        .min(live_avail >> 1);
    let slot_bytes_u64 = u64::try_from(model.expert_bundle_bytes())?;
    let raw_slots = usize::try_from(slot_budget_bytes.div_euclid(slot_bytes_u64))?;
    Ok(raw_slots.min(total_experts))
}

fn find_simulated_bytes_for_target_slots(
    model: &Model,
    target_slots: usize,
    total_ram_bytes: u64,
    total_experts: usize,
) -> u64 {
    let mut lo = SEARCH_LOW_BYTES;
    let mut hi = SEARCH_HIGH_BYTES;
    for _ in 0..BINARY_SEARCH_STEPS {
        let mid = lo + ((hi - lo) >> 1);
        match estimate_desktop_post_trunk_slots(model, mid, total_ram_bytes, total_experts) {
            Ok(slots) if slots >= target_slots => {
                hi = mid;
            }
            Ok(_) => {
                lo = mid.saturating_add(1);
            }
            Err(err) => {
                tracing::trace!(error = %err, mid, "sim_avail_bytes below minimum policy floor");
                lo = mid.saturating_add(1);
            }
        }
    }
    hi
}

#[test]
fn is_significant_slot_shortfall_exact_boundary_and_device_case() {
    assert_eq!(SLOT_SHORTFALL_THRASH_WARN_NUM, 19);
    assert_eq!(SLOT_SHORTFALL_THRASH_WARN_DEN, 20);

    // On-device evidence: pre-trunk requested=1693, post-trunk realised=1683 (0.59% drift) -> false.
    assert!(!is_significant_slot_shortfall(
        DEVICE_REQUESTED_SLOTS,
        DEVICE_REALISED_DRIFT_SLOTS,
        EDGE0_8B_TOTAL_EXPERTS
    ));
    // Genuine shortfall: requested=1693, realised=1200 (29.1% drop) -> true.
    assert!(is_significant_slot_shortfall(
        DEVICE_REQUESTED_SLOTS,
        DEVICE_REALISED_SHORTFALL_SLOTS,
        EDGE0_8B_TOTAL_EXPERTS
    ));

    // Exact 5% boundary on 100 slots: 95 (95.0%) is tolerated, 94 (94.0%) warns.
    assert!(!is_significant_slot_shortfall(
        100,
        95,
        EDGE0_8B_TOTAL_EXPERTS
    ));
    assert!(is_significant_slot_shortfall(
        100,
        94,
        EDGE0_8B_TOTAL_EXPERTS
    ));

    // Exact 5% boundary on 1693 slots: ceil(1693 * 19 / 20) = 1609 tolerated, 1608 warns.
    assert!(!is_significant_slot_shortfall(
        DEVICE_REQUESTED_SLOTS,
        1609,
        EDGE0_8B_TOTAL_EXPERTS
    ));
    assert!(is_significant_slot_shortfall(
        DEVICE_REQUESTED_SLOTS,
        1608,
        EDGE0_8B_TOTAL_EXPERTS
    ));

    // Requested slots above total_experts clamp target to total_experts.
    assert!(!is_significant_slot_shortfall(
        EDGE0_8B_TOTAL_EXPERTS * 2,
        2850,
        EDGE0_8B_TOTAL_EXPERTS
    ));
    assert!(is_significant_slot_shortfall(
        EDGE0_8B_TOTAL_EXPERTS * 2,
        2500,
        EDGE0_8B_TOTAL_EXPERTS
    ));
}

#[test]
fn engine_init_streaming_resources_suppresses_thrash_warn_within_five_percent_drift()
-> Result<(), Box<dyn std::error::Error>> {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let _sim_reset = SimMemResetGuard;

    let device: Arc<dyn ComputeDevice> = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(vk_err) => {
            tracing::info!(error = %vk_err, "Vulkan unavailable; using WgpuDevice for slot drift test");
            Arc::new(gpu_compute::wgpu::WgpuDevice::new()?)
        }
    };

    let config = compact_moe_config()?;
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let probe_engine = Engine::with_dummy(Arc::clone(&device), &config, Arc::clone(&tokenizer))?;
    let total_experts: usize = model_layer_expert_counts(&probe_engine.model).iter().sum();
    assert!(
        total_experts > REQUESTED_TEST_SLOTS,
        "compact MoE fixture must have more total experts ({total_experts}) than requested_slots ({REQUESTED_TEST_SLOTS})"
    );
    let total_ram_bytes = flm_stream::read_mem_total_bytes()?;

    // Case 1: <= 5% post-trunk drift (requested = 100, realised = 97 -> 3.0% drift).
    let drift_sim_bytes = find_simulated_bytes_for_target_slots(
        &probe_engine.model,
        TARGET_SUB_FIVE_PCT_SLOTS,
        total_ram_bytes,
        total_experts,
    );
    set_simulated_mem_available(Some(drift_sim_bytes));
    let mut drift_opts = StreamOptions::default();
    drift_opts.set_explicit_slots(REQUESTED_TEST_SLOTS);

    let drift_subscriber = CapturedLogSubscriber::default();
    let drift_engine = tracing::subscriber::with_default(drift_subscriber.clone(), || {
        Engine::with_dummy_and_stream_options(
            Arc::clone(&device),
            &config,
            Arc::clone(&tokenizer),
            drift_opts,
        )
    })?;
    assert!(
        drift_engine.stream_options.slots >= 95
            && drift_engine.stream_options.slots < REQUESTED_TEST_SLOTS,
        "expected sub-5% realised slot drift in 95..{REQUESTED_TEST_SLOTS}, got {}",
        drift_engine.stream_options.slots
    );
    let drift_events = drift_subscriber.snapshot();
    let drift_thrash_warns = drift_events
        .iter()
        .filter(|(lvl, msg)| *lvl == Level::WARN && msg.contains(THRASH_WARN_SUBSTRING))
        .count();
    let drift_info_count = drift_events
        .iter()
        .filter(|(lvl, msg)| *lvl == Level::INFO && msg.contains(DRIFT_INFO_SUBSTRING))
        .count();
    assert_eq!(
        drift_thrash_warns, 0,
        "sub-5% post-trunk drift must emit 0 thrash warnings, events: {drift_events:?}"
    );
    assert_eq!(
        drift_info_count, 1,
        "sub-5% post-trunk drift must emit 1 drift info message, events: {drift_events:?}"
    );

    // Case 2: > 5% genuine memory shortfall (requested = 100, realised = 60 -> 40.0% drop).
    let shortfall_sim_bytes = find_simulated_bytes_for_target_slots(
        &probe_engine.model,
        TARGET_SIGNIFICANT_SHORTFALL_SLOTS,
        total_ram_bytes,
        total_experts,
    );
    set_simulated_mem_available(Some(shortfall_sim_bytes));
    let mut shortfall_opts = StreamOptions::default();
    shortfall_opts.set_explicit_slots(REQUESTED_TEST_SLOTS);

    let shortfall_subscriber = CapturedLogSubscriber::default();
    let shortfall_engine = tracing::subscriber::with_default(shortfall_subscriber.clone(), || {
        Engine::with_dummy_and_stream_options(device, &config, tokenizer, shortfall_opts)
    })?;
    assert!(
        shortfall_engine.stream_options.slots < 95,
        "expected > 5% slot shortfall (< 95), got {}",
        shortfall_engine.stream_options.slots
    );
    let shortfall_events = shortfall_subscriber.snapshot();
    let shortfall_thrash_warns = shortfall_events
        .iter()
        .filter(|(lvl, msg)| *lvl == Level::WARN && msg.contains(THRASH_WARN_SUBSTRING))
        .count();
    assert_eq!(
        shortfall_thrash_warns, 1,
        "> 5% slot shortfall must emit exactly 1 thrash warning, events: {shortfall_events:?}"
    );

    Ok(())
}
