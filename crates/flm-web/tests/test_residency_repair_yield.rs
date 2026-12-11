// verification-level: V5
//! Acceptance test for L67.1.4: Sequential, `await`-driven residency repair for the browser.
//!
//! Acceptance: browser test — a decode step with a forced cold slot completes and yields
//! at least once to the event loop (observable via a postMessage served mid-step).
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::JsCast;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::*;

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test_configure!(run_in_dedicated_worker);

use flm_common::GenerationConfig;
use flm_engine::Engine;
use flm_model::{Model, ModelConfig};
use flm_stream::StreamOptions;
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use flm_web::WebLocalBackend;
use futures::future::LocalBoxFuture;
use gpu_compute::ComputeDevice;

const TEST_NUM_EXPERTS: usize = 4;
const TEST_EXPERTS_PER_TOKEN: usize = 2;
const TEST_SLOT_CAPACITY: usize = 2;
const TEST_INITIAL_TOKEN: u32 = 1;
const EXPECTED_EMPTY_RESIDENCY_COUNT: usize = 0;
#[cfg(target_arch = "wasm32")]
const PING_MESSAGE_PAYLOAD: &str = "ping";

fn run_cold_slot_residency_repair_yields_to_event_loop() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        let probe_backend = WebLocalBackend::new();
        let device = match probe_backend.get_or_init_device().await {
            Ok(dev) => dev,
            Err(err) => {
                tracing::warn!(
                    "Skipping wasm_test_cold_slot_residency_repair_yields_to_event_loop: device unavailable: {err}"
                );
                return;
            }
        };

        let spec = TinyModelSpec {
            num_experts: TEST_NUM_EXPERTS,
            ..TinyModelSpec::default()
        };
        let cfg_json = spec.config_json_string();
        let mut config = match ModelConfig::from_json_str(&cfg_json) {
            Ok(cfg) => cfg,
            Err(err) => panic!("TinyModelSpec config parse failed: {err}"),
        };
        config.num_experts_per_tok = TEST_EXPERTS_PER_TOKEN;
        let comp_dev: Arc<dyn ComputeDevice> = device;
        let model = Arc::new(Model::zeros(comp_dev, &config));
        let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());

        let stream_options = StreamOptions {
            slots: TEST_SLOT_CAPACITY,
            prefetch_depth: 0,
            ..StreamOptions::default()
        };

        let engine = Engine::with_stream_options(
            Arc::clone(&model),
            tokenizer,
            GenerationConfig::default(),
            stream_options,
        )
        .expect("engine construction must succeed");

        let mut session = match engine.create_session() {
            Ok(sess) => sess,
            Err(err) => panic!("create_session failed: {err}"),
        };

        // Force cold slot misses by evicting all resident slots before the decode step
        let initial_resident = session
            .coordinator()
            .map_or(0, |coord| coord.residency().num_resident());
        assert!(
            initial_resident > 0,
            "Engine preloading should have initially populated slots"
        );

        if let Some(coord) = session.coordinator_mut() {
            let evicted_count = coord
                .residency_mut()
                .evict_cold_experts(initial_resident, u32::MAX);
            assert_eq!(
                evicted_count, initial_resident,
                "All initial resident experts must be evicted"
            );
            assert_eq!(
                coord.residency().num_resident(),
                EXPECTED_EMPTY_RESIDENCY_COUNT,
                "Residency manager must be empty to guarantee forced cold slot miss"
            );
            coord.set_mode(flm_stream::StreamMode::Verify);
        }

        // Set up postMessage observation: message must be served mid-step during await-driven repair
        let post_message_served = Arc::new(AtomicBool::new(false));
        let flag_clone = Arc::clone(&post_message_served);

        #[cfg(target_arch = "wasm32")]
        let channel_guard = {
            let channel = match web_sys::MessageChannel::new() {
                Ok(ch) => ch,
                Err(err) => panic!("MessageChannel::new failed: {err:?}"),
            };
            let cb: Box<dyn FnMut(web_sys::MessageEvent)> =
                Box::new(move |ev: web_sys::MessageEvent| {
                    drop(ev);
                    flag_clone.store(true, Ordering::SeqCst);
                });
            let onmessage_callback = wasm_bindgen::closure::Closure::wrap(cb);
            channel
                .port1()
                .set_onmessage(Some(onmessage_callback.as_ref().unchecked_ref()));
            let ping_val = wasm_bindgen::JsValue::from_str(PING_MESSAGE_PAYLOAD);
            match channel.port2().post_message(&ping_val) {
                Ok(()) => (),
                Err(err) => panic!("post_message failed: {err:?}"),
            }
            (channel, onmessage_callback)
        };

        #[cfg(not(target_arch = "wasm32"))]
        let task_handle = tokio::spawn(async move {
            flag_clone.store(true, Ordering::SeqCst);
        });

        // Before the decode step, the posted message has NOT yet been processed by the event loop
        assert!(
            !post_message_served.load(Ordering::SeqCst),
            "postMessage must not be served before the decode step executes"
        );

        let mut logits = vec![f32::NAN; config.vocab_size];
        if let Err(err) = engine
            .decode_step_async(TEST_INITIAL_TOKEN, &mut session, &mut logits)
            .await
        {
            panic!("decode_step_async failed: {err}");
        }

        // Assert that the postMessage was served mid-step while awaiting residency repair
        assert!(
            post_message_served.load(Ordering::SeqCst),
            "postMessage must be served mid-step during await-driven residency repair"
        );

        // Assert that event loop yields and sync repairs were recorded
        let Some(coord) = session.coordinator() else {
            panic!("Session must retain coordinator");
        };
        let metrics = coord.residency().metrics();
        assert!(
            metrics.event_loop_yields() > 0,
            "metrics.event_loop_yields must be > 0 (got {})",
            metrics.event_loop_yields()
        );
        assert!(
            metrics.sync_repairs > 0,
            "metrics.sync_repairs must be > 0 (got {})",
            metrics.sync_repairs
        );
        assert!(
            logits.iter().all(|x| x.is_finite()),
            "Decode step must overwrite NAN sentinel buffer with finite GPU output logits"
        );

        #[cfg(target_arch = "wasm32")]
        drop(channel_guard);

        #[cfg(not(target_arch = "wasm32"))]
        {
            let task_res = task_handle.await;
            match task_res {
                Ok(()) => (),
                Err(err) => panic!("task failed: {err}"),
            }
        }
    })
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test(async)]
fn wasm_test_cold_slot_residency_repair_yields_to_event_loop() -> LocalBoxFuture<'static, ()> {
    run_cold_slot_residency_repair_yields_to_event_loop()
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn wasm_test_cold_slot_residency_repair_yields_to_event_loop() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build current-thread tokio runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&rt, run_cold_slot_residency_repair_yields_to_event_loop());
}
