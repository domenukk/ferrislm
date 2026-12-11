// verification-level: V5
//! Integration tests for `L162.C.3`:
//! 1. Batched speculative draft-verify (`M = K + 1`) over an HTTP `LayerRangePipeline`
//!    (`forward_multi_step_logits` + `verify_speculative_draft_batch`), verifying single-RPC
//!    batching per range boundary, greedy verification, bonus token emission on full acceptance,
//!    and in-place `rollback_to` on partial draft rejection with bit-identical parity against
//!    single-token greedy decoding.
//! 2. Proportional VRAM cluster auto-placement (`solve_cluster_layer_split` &
//!    `build_auto_split_layer_range_pipeline`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::JoinHandle,
};

use flm_common::{Error, Result, policy::ExecutionPolicy};
use flm_config::placement::{ClusterRoutingMode, LayerRangeSpec};
use flm_engine::{
    Model, ModelConfig, decode_step,
    device::{
        ActivationDType, CONTENT_TYPE_OCTET_STREAM, DevicePlacementPlan, HEADER_ACTIVATION_DTYPE,
        HEADER_BATCH_TOKENS, HEADER_END_LAYER, HEADER_EXECUTED_DEVICE, HEADER_FLM_RING_HOPS,
        HEADER_FLM_SESSION, HEADER_HIDDEN_SIZE, HEADER_SEQ_POS, HEADER_START_LAYER,
        LAYER_RANGE_FORWARD_PATH, LayerRange, LayerRangeExecutor, LayerRangePipeline,
        LayerRangeWireHeader, LocalLayerRangeExecutor, RemoteLayerRangeRequest, RingHopSpec,
        SplitMode,
    },
    speculative::tree_verifier::argmax_logits,
    state_machine::drivers::build_seeded_random_model,
};
use flm_runtime::{
    layer_range_placement::{
        ClusterNodeCapacity, LayerRangePlacementError, build_auto_split_layer_range_pipeline,
        remote_layer_count, solve_cluster_layer_split,
    },
    remote_layer_range::{RemoteLayerRangeDevice, RemotePeerAuth, forward_ring_hop},
};

const FIXTURE_NUM_LAYERS: usize = 4;
const FIXTURE_SPLIT_LAYER: usize = 2;
const FIXTURE_HIDDEN_SIZE: usize = 64;
const FIXTURE_VOCAB_SIZE: usize = 64;
const FIXTURE_SEED: u64 = 0x162C_0003;
const PROMPT_TOKENS: [u32; 3] = [3, 7, 11];
const DRAFT_DEPTH_K: usize = 4;
const BATCH_TOKENS_M: usize = DRAFT_DEPTH_K + 1;
const REJECTED_DRAFT_INDEX: usize = 2;
const EXPECTED_ALL_ACCEPTED_COUNT: usize = 4;
const EXPECTED_ALL_ACCEPTED_TOTAL: usize = 5;
const EXPECTED_PARTIAL_ACCEPTED_COUNT: usize = 2;
const EXPECTED_PARTIAL_ACCEPTED_TOTAL: usize = 3;
const SINGLE_RPC_COUNT: usize = 1;

const CLUSTER_NUM_LAYERS_32: usize = 32;
const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;
const VRAM_8_GIB: u64 = 8 * BYTES_PER_GIB;
const VRAM_16_GIB: u64 = 16 * BYTES_PER_GIB;
const VRAM_24_GIB: u64 = 24 * BYTES_PER_GIB;
const SPLIT_8: usize = 8;
const SPLIT_16: usize = 16;

const PEER_URL_ALPHA: &str = "http://192.168.1.42:8080";
const PEER_URL_BETA: &str = "http://192.168.1.43:8080";
const LOOPBACK_BIND_ADDR: &str = "127.0.0.1:0";
const HEADER_CONTENT_LENGTH: &str = "content-length";

fn fixture_config() -> Result<ModelConfig> {
    let mut config =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    config.num_hidden_layers = FIXTURE_NUM_LAYERS;
    config.layer_group_size = 1;
    config.hidden_size = FIXTURE_HIDDEN_SIZE;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 4;
    config.head_dim = 16;
    config.intermediate_size = 128;
    config.moe_intermediate_size = 64;
    config.moe_shared_expert_intermediate_size = 64;
    config.num_experts = 4;
    config.num_experts_per_tok = 2;
    config.vocab_size = FIXTURE_VOCAB_SIZE;
    config.max_position_embeddings = 128;
    Ok(config)
}

fn build_fixture_model_and_engine() -> Result<(Arc<Model>, flm_engine::Engine, ExecutionPolicy)> {
    let device = flm_engine::device::create_cpu_device();
    let cfg = fixture_config()?;
    let model = Arc::new(build_seeded_random_model(device, &cfg, FIXTURE_SEED));
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> =
        Arc::new(flm_tokenizer::BpeTokenizer::dummy());
    let engine = flm_engine::Engine::new(
        Arc::clone(&model),
        tokenizer,
        flm_common::GenerationConfig::default(),
    )?
    .with_force_cpu(true);
    let policy = engine.policy.clone();
    Ok((model, engine, policy))
}

/// Deterministic loopback HTTP/1.1 worker serving `POST /v1/flm/layer-range/forward` over a
/// [`LocalLayerRangeExecutor`] while recording every RPC's `(seq_pos, batch_tokens)`.
struct HttpLayerRangeWorker {
    addr: SocketAddr,
    rpc_count: Arc<AtomicUsize>,
    recorded_calls: Arc<Mutex<Vec<(usize, usize)>>>,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl HttpLayerRangeWorker {
    fn spawn(executor: Arc<LocalLayerRangeExecutor>) -> Result<Self> {
        let listener = TcpListener::bind(LOOPBACK_BIND_ADDR)?;
        let addr = listener.local_addr()?;
        let rpc_count = Arc::new(AtomicUsize::new(0));
        let recorded_calls = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(AtomicBool::new(false));

        let thread_rpc = Arc::clone(&rpc_count);
        let thread_calls = Arc::clone(&recorded_calls);
        let thread_shutdown = Arc::clone(&shutdown);
        let accept_thread = std::thread::spawn(move || {
            for incoming in listener.incoming() {
                if thread_shutdown.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(stream) = incoming else {
                    break;
                };
                let conn_exec = Arc::clone(&executor);
                let conn_rpc = Arc::clone(&thread_rpc);
                let conn_calls = Arc::clone(&thread_calls);
                let conn_shutdown = Arc::clone(&thread_shutdown);
                std::thread::spawn(move || {
                    handle_worker_connection(
                        stream,
                        &conn_exec,
                        &conn_rpc,
                        &conn_calls,
                        &conn_shutdown,
                    );
                });
            }
        });

        Ok(Self {
            addr,
            rpc_count,
            recorded_calls,
            shutdown,
            accept_thread: Some(accept_thread),
        })
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn reset_counters(&self) -> Result<()> {
        self.rpc_count.store(0, Ordering::SeqCst);
        self.recorded_calls
            .lock()
            .map_err(|e| Error::Compute(format!("recorded_calls lock poisoned: {e}")))?
            .clear();
        Ok(())
    }

    fn rpc_count(&self) -> usize {
        self.rpc_count.load(Ordering::SeqCst)
    }

    fn recorded_calls(&self) -> Result<Vec<(usize, usize)>> {
        Ok(self
            .recorded_calls
            .lock()
            .map_err(|e| Error::Compute(format!("recorded_calls lock poisoned: {e}")))?
            .clone())
    }
}

impl Drop for HttpLayerRangeWorker {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Err(err) = TcpStream::connect(self.addr) {
            tracing::debug!(%err, "wake connect on HttpLayerRangeWorker drop");
        }
        if let Some(handle) = self.accept_thread.take()
            && let Err(err) = handle.join()
        {
            tracing::debug!(?err, "HttpLayerRangeWorker accept thread join");
        }
    }
}

fn parse_header_usize(headers: &BTreeMap<String, String>, key: &str) -> Result<usize> {
    let raw = headers
        .get(key)
        .ok_or_else(|| Error::InvalidShape(format!("missing header {key}")))?;
    raw.parse::<usize>()
        .map_err(|e| Error::InvalidShape(format!("invalid header {key}: {e}")))
}

fn handle_worker_connection(
    stream: TcpStream,
    executor: &Arc<LocalLayerRangeExecutor>,
    rpc_count: &Arc<AtomicUsize>,
    recorded_calls: &Arc<Mutex<Vec<(usize, usize)>>>,
    shutdown: &Arc<AtomicBool>,
) {
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    while !shutdown.load(Ordering::SeqCst) {
        let mut request_line = String::new();
        match reader.read_line(&mut request_line) {
            Ok(0) => break,
            Err(err) => {
                tracing::debug!(%err, "worker read_line request_line ended");
                break;
            }
            Ok(_) => {}
        }
        if request_line.trim().is_empty() {
            continue;
        }
        if !request_line.contains(LAYER_RANGE_FORWARD_PATH) {
            break;
        }
        let mut headers: BTreeMap<String, String> = BTreeMap::new();
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => return,
                Err(err) => {
                    tracing::debug!(%err, "worker read_line header ended");
                    return;
                }
                Ok(_) => {}
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
            }
        }
        let Ok(content_len) = parse_header_usize(&headers, HEADER_CONTENT_LENGTH) else {
            return;
        };
        let mut body = vec![0_u8; content_len];
        if reader.read_exact(&mut body).is_err() {
            return;
        }

        let Some(dtype_str) = headers.get(HEADER_ACTIVATION_DTYPE) else {
            return;
        };
        let Ok(dtype) = ActivationDType::parse(dtype_str) else {
            return;
        };
        let Ok(batch_tokens) = parse_header_usize(&headers, HEADER_BATCH_TOKENS) else {
            return;
        };
        let Ok(hidden_size) = parse_header_usize(&headers, HEADER_HIDDEN_SIZE) else {
            return;
        };
        let Ok(start_layer) = parse_header_usize(&headers, HEADER_START_LAYER) else {
            return;
        };
        let Ok(end_layer) = parse_header_usize(&headers, HEADER_END_LAYER) else {
            return;
        };
        let Ok(seq_pos) = parse_header_usize(&headers, HEADER_SEQ_POS) else {
            return;
        };

        let wire = LayerRangeWireHeader {
            dtype,
            batch_tokens,
            hidden_size,
            start_layer,
            end_layer,
            seq_pos,
        };
        let Ok(mut req) = wire.decode_request(&body) else {
            return;
        };
        req.session_id = headers.get(HEADER_FLM_SESSION).cloned();
        req.capture_speculative_snapshots = headers
            .get(flm_engine::device::HEADER_FLM_SPEC_SNAPSHOTS)
            .is_some_and(|v| v.trim() == flm_engine::device::HEADER_FLM_SPEC_SNAPSHOTS_ENABLED);

        rpc_count.fetch_add(1, Ordering::SeqCst);
        match recorded_calls.lock() {
            Ok(mut guard) => guard.push((req.seq_pos, req.batch_tokens)),
            Err(err) => {
                tracing::debug!(%err, "recorded_calls lock poisoned");
                return;
            }
        }

        let downstream_hops: Vec<RingHopSpec> = match headers.get(HEADER_FLM_RING_HOPS) {
            Some(raw) if !raw.trim().is_empty() => {
                let Ok(hops) = serde_json::from_str::<Vec<RingHopSpec>>(raw) else {
                    return;
                };
                hops
            }
            _ => Vec::new(),
        };
        let local_start = req.start_layer;
        let exec_res = executor.forward_layer_range(&req).and_then(|local_resp| {
            let Some((next_hop, remaining)) = downstream_hops.split_first() else {
                return Ok(local_resp);
            };
            let next_req = RemoteLayerRangeRequest {
                start_layer: next_hop.start_layer,
                end_layer: next_hop.end_layer,
                seq_pos: req.seq_pos,
                batch_tokens: req.batch_tokens,
                hidden_size: req.hidden_size,
                hidden_state: local_resp.hidden_state,
                session_id: req.session_id.clone(),
                tokens: req.tokens.clone(),
                capture_speculative_snapshots: req.capture_speculative_snapshots,
            };
            let mut chain_resp =
                forward_ring_hop(next_hop, &next_req, remaining).map_err(Error::from)?;
            chain_resp.start_layer = local_start;
            Ok(chain_resp)
        });

        match exec_res {
            Ok(resp) => {
                let mut resp_body = Vec::new();
                dtype.encode(&resp.hidden_state, &mut resp_body);
                let header_block = format!(
                    "HTTP/1.1 200 OK\r\n\
                     content-type: {CONTENT_TYPE_OCTET_STREAM}\r\n\
                     content-length: {}\r\n\
                     {HEADER_ACTIVATION_DTYPE}: {}\r\n\
                     {HEADER_BATCH_TOKENS}: {}\r\n\
                     {HEADER_HIDDEN_SIZE}: {}\r\n\
                     {HEADER_START_LAYER}: {}\r\n\
                     {HEADER_END_LAYER}: {}\r\n\
                     {HEADER_EXECUTED_DEVICE}: {}\r\n\
                     \r\n",
                    resp_body.len(),
                    dtype.as_str(),
                    batch_tokens,
                    hidden_size,
                    resp.start_layer,
                    resp.end_layer,
                    resp.device
                );
                if writer.write_all(header_block.as_bytes()).is_err() {
                    return;
                }
                if writer.write_all(&resp_body).is_err() {
                    return;
                }
                if writer.flush().is_err() {
                    return;
                }
            }
            Err(err) => {
                let msg = err.to_string();
                let header_block = format!(
                    "HTTP/1.1 400 Bad Request\r\ncontent-length: {}\r\n\r\n{msg}",
                    msg.len()
                );
                if writer.write_all(header_block.as_bytes()).is_err() {
                    return;
                }
                return;
            }
        }
    }
}

const MLA_ABSORBED_VS_EXPANDED_MAX_ABS_TOLERANCE: f32 = 1.0e-5_f32;

fn assert_logits_bit_identical(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    assert!(
        expected.iter().any(|v| v.abs() > 0.0),
        "{context}: expected logits are all zero"
    );
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{context}: logit[{idx}] differs: actual {a} ({:#010x}) vs expected {e} ({:#010x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

/// Asserts that `actual` (`M >= MLA_CROSSOVER_QUERY_COUNT = 4`, `MlaForm::Expanded`) and
/// `expected` (`M = 1 < 4`, `MlaForm::Absorbed`) match within floating-point matmul associativity
/// tolerance (`<= 1e-5`) and produce the exact same greedy `argmax_logits` token.
fn assert_logits_close_within_tolerance(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    assert!(
        expected.iter().any(|v| v.abs() > 0.0),
        "{context}: expected logits are all zero"
    );
    let mut max_abs_diff = 0.0_f32;
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
        assert!(
            diff <= MLA_ABSORBED_VS_EXPANDED_MAX_ABS_TOLERANCE,
            "{context}: logit[{idx}] abs diff {diff} exceeds tolerance {MLA_ABSORBED_VS_EXPANDED_MAX_ABS_TOLERANCE}: actual {a} ({:#010x}) vs expected {e} ({:#010x})",
            a.to_bits(),
            e.to_bits()
        );
    }
    assert!(
        max_abs_diff <= MLA_ABSORBED_VS_EXPANDED_MAX_ABS_TOLERANCE,
        "{context}: max_abs_diff {max_abs_diff} exceeds tolerance {MLA_ABSORBED_VS_EXPANDED_MAX_ABS_TOLERANCE}"
    );
    assert_eq!(
        argmax_logits(actual),
        argmax_logits(expected),
        "{context}: argmax token mismatch"
    );
}

fn build_two_node_http_pipeline(
    model: &Arc<Model>,
    policy: &ExecutionPolicy,
    worker_url: &str,
) -> Result<LayerRangePipeline> {
    let range_local = LayerRange {
        start: 0,
        end: FIXTURE_SPLIT_LAYER,
        device: 0,
    };
    let range_remote = LayerRange {
        start: FIXTURE_SPLIT_LAYER,
        end: FIXTURE_NUM_LAYERS,
        device: 1,
    };
    let local_exec: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(model),
        range_local,
        policy.clone(),
    )?);
    let remote_exec: Arc<dyn LayerRangeExecutor> = Arc::new(RemoteLayerRangeDevice::new(
        worker_url,
        range_remote,
        FIXTURE_HIDDEN_SIZE,
        ActivationDType::F32,
        &RemotePeerAuth::None,
    )?);
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![range_local, range_remote],
        embed_device: 0,
        head_device: 1,
    };
    LayerRangePipeline::new(Arc::clone(model), plan, vec![local_exec, remote_exec])
}

fn build_local_ref_pipeline(
    model: &Arc<Model>,
    policy: &ExecutionPolicy,
) -> Result<LayerRangePipeline> {
    let range_local = LayerRange {
        start: 0,
        end: FIXTURE_SPLIT_LAYER,
        device: 0,
    };
    let range_remote = LayerRange {
        start: FIXTURE_SPLIT_LAYER,
        end: FIXTURE_NUM_LAYERS,
        device: 1,
    };
    let ref_exec0: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(model),
        range_local,
        policy.clone(),
    )?);
    let ref_exec1: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(model),
        range_remote,
        policy.clone(),
    )?);
    let ref_plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![range_local, range_remote],
        embed_device: 0,
        head_device: 1,
    };
    LayerRangePipeline::new(Arc::clone(model), ref_plan, vec![ref_exec0, ref_exec1])
}

fn reset_and_prefill_pipeline(pipeline: &mut LayerRangePipeline) -> Result<Vec<f32>> {
    pipeline.begin_sequence();
    let mut logits = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
    let stages = pipeline.forward(&PROMPT_TOKENS, &mut logits)?;
    assert_ne!(stages.len(), 0);
    Ok(logits)
}

fn forward_single_token(pipeline: &mut LayerRangePipeline, tok: u32) -> Result<Vec<f32>> {
    let mut logits = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
    let stages = pipeline.forward(&[tok], &mut logits)?;
    assert_ne!(stages.len(), 0);
    Ok(logits)
}

fn collect_greedy_reference_steps(
    ref_pipeline: &mut LayerRangePipeline,
    first_tok: u32,
    steps: usize,
) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
    let mut greedy_tokens = Vec::with_capacity(steps);
    let mut greedy_step_logits = Vec::with_capacity(steps);
    let mut cur_tok = first_tok;
    for _ in 0..steps {
        let step_logits = forward_single_token(ref_pipeline, cur_tok)?;
        let next_tok = argmax_logits(&step_logits);
        greedy_tokens.push(next_tok);
        greedy_step_logits.push(step_logits);
        cur_tok = next_tok;
    }
    Ok((greedy_tokens, greedy_step_logits))
}

fn assert_negative_shape_checks(
    http_pipeline: &mut LayerRangePipeline,
    first_tok: u32,
    second_tok: u32,
    draft_tokens: &[u32],
) {
    let empty_err = http_pipeline
        .forward_multi_step_logits(&[], &mut [])
        .expect_err("empty tokens must be rejected");
    assert!(matches!(empty_err, Error::InvalidShape(_)));

    let mut single_step_buf = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
    let bad_multi_logits_err = http_pipeline
        .forward_multi_step_logits(&[first_tok, second_tok], &mut single_step_buf)
        .expect_err("mis-sized all_step_logits_out must be rejected");
    assert!(matches!(bad_multi_logits_err, Error::InvalidShape(_)));

    let mut short_logits = [0.0_f32; 4];
    let bad_verify_logits_err = http_pipeline
        .verify_speculative_draft_batch(first_tok, draft_tokens, &mut short_logits)
        .expect_err("mis-sized target_logits_out must be rejected");
    assert!(matches!(bad_verify_logits_err, Error::InvalidShape(_)));
}

#[test]
fn test_speculative_draft_verify_batch_over_http_layer_range_pipeline() -> Result<()> {
    let (model, _engine, policy) = build_fixture_model_and_engine()?;
    let range_remote = LayerRange {
        start: FIXTURE_SPLIT_LAYER,
        end: FIXTURE_NUM_LAYERS,
        device: 1,
    };
    let worker_exec = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&model),
        range_remote,
        policy.clone(),
    )?);
    let worker = HttpLayerRangeWorker::spawn(worker_exec)?;

    // Build single-token greedy reference sequence using a local pipeline
    let mut ref_pipeline = build_local_ref_pipeline(&model, &policy)?;
    let prefill_logits = reset_and_prefill_pipeline(&mut ref_pipeline)?;
    let first_tok = argmax_logits(&prefill_logits);
    let (greedy_tokens, greedy_step_logits) =
        collect_greedy_reference_steps(&mut ref_pipeline, first_tok, 6)?;

    // =========================================================================
    // Case A: All K = 4 draft tokens match the greedy target model
    // =========================================================================
    let mut http_pipeline = build_two_node_http_pipeline(&model, &policy, &worker.base_url())?;
    let http_prefill_logits = reset_and_prefill_pipeline(&mut http_pipeline)?;
    let ref_prefill_accepted = reset_and_prefill_pipeline(&mut ref_pipeline)?;
    assert_logits_bit_identical(
        &http_prefill_logits,
        &prefill_logits,
        "HTTP prefill vs reference",
    );
    assert_logits_bit_identical(
        &ref_prefill_accepted,
        &prefill_logits,
        "Local reference reset prefill vs initial reference",
    );

    worker.reset_counters()?;
    let draft_all_match: [u32; DRAFT_DEPTH_K] = [
        greedy_tokens[0],
        greedy_tokens[1],
        greedy_tokens[2],
        greedy_tokens[3],
    ];
    let mut ref_target_logits_a = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
    let ref_verify_a = ref_pipeline.verify_speculative_draft_batch(
        first_tok,
        &draft_all_match,
        &mut ref_target_logits_a,
    )?;

    let mut target_logits_a = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
    let verify_a = http_pipeline.verify_speculative_draft_batch(
        first_tok,
        &draft_all_match,
        &mut target_logits_a,
    )?;

    // Exactly 1 HTTP RPC was made for the entire M = 5 token batch!
    assert_eq!(worker.rpc_count(), SINGLE_RPC_COUNT);
    assert_eq!(
        worker.recorded_calls()?,
        vec![(PROMPT_TOKENS.len(), BATCH_TOKENS_M)]
    );
    assert_eq!(verify_a, ref_verify_a);
    assert_eq!(verify_a.draft_accepted_count, EXPECTED_ALL_ACCEPTED_COUNT);
    assert_eq!(verify_a.accepted_tokens.len(), EXPECTED_ALL_ACCEPTED_TOTAL);
    assert_eq!(verify_a.accepted_tokens, &greedy_tokens[..5]);
    assert_eq!(
        verify_a.committed_seq_pos,
        PROMPT_TOKENS.len() + BATCH_TOKENS_M
    );
    assert_eq!(http_pipeline.seq_pos(), verify_a.committed_seq_pos);
    assert_logits_bit_identical(
        &target_logits_a,
        &ref_target_logits_a,
        "Case A HTTP vs in-process local reference bonus step logits",
    );
    assert_logits_close_within_tolerance(
        &target_logits_a,
        &greedy_step_logits[4],
        "Case A bonus step logits vs single-token greedy step 4",
    );
    assert_eq!(
        argmax_logits(&target_logits_a),
        argmax_logits(&greedy_step_logits[4])
    );

    // Subsequent step from the bonus token (`greedy_tokens[4]`) must match local reference
    // bit-identically and single-token step 5 within MLA Absorbed-vs-Expanded tolerance.
    let bonus_tok = verify_a.accepted_tokens[4];
    let ref_after_bonus_logits = forward_single_token(&mut ref_pipeline, bonus_tok)?;
    let after_bonus_logits = forward_single_token(&mut http_pipeline, bonus_tok)?;
    assert_logits_bit_identical(
        &after_bonus_logits,
        &ref_after_bonus_logits,
        "Case A HTTP vs in-process local reference step after bonus token",
    );
    assert_logits_close_within_tolerance(
        &after_bonus_logits,
        &greedy_step_logits[5],
        "Case A step after bonus token vs single-token greedy step 5",
    );
    assert_eq!(
        argmax_logits(&after_bonus_logits),
        argmax_logits(&greedy_step_logits[5])
    );

    // =========================================================================
    // Case B: Draft token at index 2 is deliberately wrong / rejected
    // =========================================================================
    let http_prefill_rejected = reset_and_prefill_pipeline(&mut http_pipeline)?;
    let ref_prefill_rejected = reset_and_prefill_pipeline(&mut ref_pipeline)?;
    assert_logits_bit_identical(
        &http_prefill_rejected,
        &ref_prefill_rejected,
        "Case B HTTP vs local reference prefill",
    );

    worker.reset_counters()?;
    let vocab_u32 = u32::try_from(FIXTURE_VOCAB_SIZE)
        .map_err(|e| Error::Config(format!("vocab_size u32: {e}")))?;
    let corrupted_tok = (greedy_tokens[REJECTED_DRAFT_INDEX] + 1) % vocab_u32;
    let draft_mismatch_at_2: [u32; DRAFT_DEPTH_K] = [
        greedy_tokens[0],
        greedy_tokens[1],
        corrupted_tok,
        (greedy_tokens[3] + 3) % vocab_u32,
    ];
    let mut ref_target_logits_b = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
    let ref_verify_b = ref_pipeline.verify_speculative_draft_batch(
        first_tok,
        &draft_mismatch_at_2,
        &mut ref_target_logits_b,
    )?;

    let mut target_logits_b = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
    let verify_b = http_pipeline.verify_speculative_draft_batch(
        first_tok,
        &draft_mismatch_at_2,
        &mut target_logits_b,
    )?;

    // Exactly 1 HTTP RPC was made for the M = 5 batch
    assert_eq!(worker.rpc_count(), SINGLE_RPC_COUNT);
    assert_eq!(
        worker.recorded_calls()?,
        vec![(PROMPT_TOKENS.len(), BATCH_TOKENS_M)]
    );
    assert_eq!(verify_b, ref_verify_b);
    assert_eq!(
        verify_b.draft_accepted_count,
        EXPECTED_PARTIAL_ACCEPTED_COUNT
    );
    assert_eq!(
        verify_b.accepted_tokens.len(),
        EXPECTED_PARTIAL_ACCEPTED_TOTAL
    );
    assert_eq!(verify_b.accepted_tokens, &greedy_tokens[..3]);

    // Pipeline rolled back cleanly to start_seq_pos (3) + 1 (last_token) + 2 (accepted drafts) = 6
    let expected_committed_pos = PROMPT_TOKENS.len() + 1 + REJECTED_DRAFT_INDEX;
    assert_eq!(verify_b.committed_seq_pos, expected_committed_pos);
    assert_eq!(http_pipeline.seq_pos(), expected_committed_pos);
    assert_eq!(ref_pipeline.seq_pos(), expected_committed_pos);
    assert_eq!(
        http_pipeline.token_history(),
        &[
            PROMPT_TOKENS[0],
            PROMPT_TOKENS[1],
            PROMPT_TOKENS[2],
            first_tok,
            greedy_tokens[0],
            greedy_tokens[1],
        ]
    );
    assert_logits_bit_identical(
        &target_logits_b,
        &ref_target_logits_b,
        "Case B HTTP vs in-process local reference corrected step 2 logits",
    );
    assert_logits_close_within_tolerance(
        &target_logits_b,
        &greedy_step_logits[2],
        "Case B corrected step 2 logits vs single-token greedy step 2",
    );
    assert_eq!(
        argmax_logits(&target_logits_b),
        argmax_logits(&greedy_step_logits[2])
    );

    // Subsequent decode step from the corrected token (`greedy_tokens[2]`) must truncate the
    // worker's KV cache from 8 back to 6 and produce 0-ULP bit-identical logits vs local
    // reference pipeline and match single-token step 3 within MLA tolerance + exact argmax token!
    let corrected_tok = verify_b.accepted_tokens[2];
    let ref_after_rollback_logits = forward_single_token(&mut ref_pipeline, corrected_tok)?;
    let after_rollback_logits = forward_single_token(&mut http_pipeline, corrected_tok)?;
    assert_eq!(
        worker.recorded_calls()?,
        vec![
            (PROMPT_TOKENS.len(), BATCH_TOKENS_M),
            (expected_committed_pos, 1),
        ]
    );
    assert_logits_bit_identical(
        &after_rollback_logits,
        &ref_after_rollback_logits,
        "Case B HTTP vs in-process local reference subsequent decode step after rollback",
    );
    assert_logits_close_within_tolerance(
        &after_rollback_logits,
        &greedy_step_logits[3],
        "Case B subsequent decode step after rollback vs single-token greedy step 3",
    );
    assert_eq!(argmax_logits(&after_rollback_logits), greedy_tokens[3]);

    assert_negative_shape_checks(
        &mut http_pipeline,
        first_tok,
        greedy_tokens[0],
        &draft_all_match,
    );

    Ok(())
}

fn peer_cap(url: &str, usable_vram_bytes: u64) -> ClusterNodeCapacity {
    ClusterNodeCapacity {
        url: url.to_owned(),
        usable_vram_bytes,
        token_ref: None,
    }
}

#[test]
fn test_solve_cluster_layer_split_proportional_vram() -> Result<()> {
    // 1. 32 layers across 16 GiB head + 16 GiB peer -> local 0..16, remote 16..32
    let split_equal = solve_cluster_layer_split(
        CLUSTER_NUM_LAYERS_32,
        VRAM_16_GIB,
        &[peer_cap(PEER_URL_ALPHA, VRAM_16_GIB)],
    )
    .map_err(Error::from)?;
    assert_eq!(
        split_equal.routing_mode,
        ClusterRoutingMode::LayerRangePipeline
    );
    assert_eq!(split_equal.remote.len(), 1);
    assert_eq!(
        split_equal.remote[0].layers,
        LayerRangeSpec {
            start: SPLIT_16,
            end: CLUSTER_NUM_LAYERS_32,
        }
    );
    assert_eq!(remote_layer_count(&split_equal), SPLIT_16);

    // 2. 32 layers across 8 GiB head + 24 GiB peer -> local 0..8, remote 8..32
    let split_asymmetric = solve_cluster_layer_split(
        CLUSTER_NUM_LAYERS_32,
        VRAM_8_GIB,
        &[peer_cap(PEER_URL_ALPHA, VRAM_24_GIB)],
    )
    .map_err(Error::from)?;
    assert_eq!(split_asymmetric.remote.len(), 1);
    assert_eq!(
        split_asymmetric.remote[0].layers,
        LayerRangeSpec {
            start: SPLIT_8,
            end: CLUSTER_NUM_LAYERS_32,
        }
    );
    assert_eq!(
        remote_layer_count(&split_asymmetric),
        CLUSTER_NUM_LAYERS_32 - SPLIT_8
    );

    // 3. 32 layers across 8 GiB head + 8 GiB peer 1 + 16 GiB peer 2 -> remote 8..16 and 16..32
    let split_three_nodes = solve_cluster_layer_split(
        CLUSTER_NUM_LAYERS_32,
        VRAM_8_GIB,
        &[
            peer_cap(PEER_URL_ALPHA, VRAM_8_GIB),
            peer_cap(PEER_URL_BETA, VRAM_16_GIB),
        ],
    )
    .map_err(Error::from)?;
    assert_eq!(split_three_nodes.remote.len(), 2);
    assert_eq!(
        split_three_nodes.remote[0].layers,
        LayerRangeSpec {
            start: SPLIT_8,
            end: SPLIT_16,
        }
    );
    assert_eq!(
        split_three_nodes.remote[1].layers,
        LayerRangeSpec {
            start: SPLIT_16,
            end: CLUSTER_NUM_LAYERS_32,
        }
    );

    // 4. Head-minimum-1-layer guarantee when local_vram_bytes is 0 -> local 0..1, remote 1..32
    let split_min_local = solve_cluster_layer_split(
        CLUSTER_NUM_LAYERS_32,
        0,
        &[peer_cap(PEER_URL_ALPHA, VRAM_24_GIB)],
    )
    .map_err(Error::from)?;
    assert_eq!(
        split_min_local.remote[0].layers,
        LayerRangeSpec {
            start: 1,
            end: CLUSTER_NUM_LAYERS_32,
        }
    );

    // 5. Negative cases: empty peers, insufficient layers, zero peer VRAM, invalid URL
    let no_peers_err = solve_cluster_layer_split(CLUSTER_NUM_LAYERS_32, VRAM_16_GIB, &[])
        .expect_err("empty peers must fail");
    assert!(matches!(
        no_peers_err,
        LayerRangePlacementError::NoRemotePeers
    ));

    let too_few_layers_err =
        solve_cluster_layer_split(1, VRAM_16_GIB, &[peer_cap(PEER_URL_ALPHA, VRAM_16_GIB)])
            .expect_err("1 layer across head + 1 peer must fail");
    assert!(matches!(
        too_few_layers_err,
        LayerRangePlacementError::InsufficientLayers {
            num_layers: 1,
            min_required: 2
        }
    ));

    let zero_vram_err = solve_cluster_layer_split(
        CLUSTER_NUM_LAYERS_32,
        VRAM_16_GIB,
        &[peer_cap(PEER_URL_ALPHA, 0)],
    )
    .expect_err("zero peer VRAM must fail");
    assert!(matches!(
        zero_vram_err,
        LayerRangePlacementError::ZeroClusterVram
    ));

    let invalid_url_err = solve_cluster_layer_split(
        CLUSTER_NUM_LAYERS_32,
        VRAM_16_GIB,
        &[peer_cap("ftp://invalid-peer", VRAM_16_GIB)],
    )
    .expect_err("invalid peer URL must fail");
    assert!(matches!(
        invalid_url_err,
        LayerRangePlacementError::InvalidPeerConfig { .. }
    ));

    // 6. End-to-end build_auto_split_layer_range_pipeline over a real HTTP worker matches
    //    unpartitioned single-device decode bit-identically
    let (model, engine, policy) = build_fixture_model_and_engine()?;
    let worker_range = LayerRange {
        start: FIXTURE_SPLIT_LAYER,
        end: FIXTURE_NUM_LAYERS,
        device: 1,
    };
    let worker_exec = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&model),
        worker_range,
        policy.clone(),
    )?);
    let worker = HttpLayerRangeWorker::spawn(worker_exec)?;

    let (placement, mut auto_pipeline) = build_auto_split_layer_range_pipeline(
        Arc::clone(&model),
        &policy,
        VRAM_16_GIB,
        &[ClusterNodeCapacity {
            url: worker.base_url(),
            usable_vram_bytes: VRAM_16_GIB,
            token_ref: None,
        }],
        ActivationDType::F32,
    )
    .map_err(Error::from)?;

    assert_eq!(placement.remote.len(), 1);
    assert_eq!(
        placement.remote[0].layers,
        LayerRangeSpec {
            start: FIXTURE_SPLIT_LAYER,
            end: FIXTURE_NUM_LAYERS,
        }
    );

    let mut session = engine.create_session()?;
    for &tok in &PROMPT_TOKENS {
        let mut expected_logits = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
        decode_step(&model, tok, &mut session, &mut expected_logits)?;

        let mut actual_logits = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
        let stages = auto_pipeline.forward(&[tok], &mut actual_logits)?;
        assert_ne!(stages.len(), 0);

        assert_logits_bit_identical(
            &actual_logits,
            &expected_logits,
            "build_auto_split_layer_range_pipeline vs unpartitioned decode_step",
        );
    }

    Ok(())
}

#[test]
fn test_peer_to_peer_daisy_chain_ring_forwarding_over_multi_shard_cluster() -> Result<()> {
    let (model, _engine, policy) = build_fixture_model_and_engine()?;
    // 4-node ring: Node 0 (local 0..1) -> Worker 1 (1..2) -> Worker 2 (2..3) -> Worker 3 (3..4)
    let ranges: Vec<LayerRange> = (0..4)
        .map(|i| LayerRange {
            start: i,
            end: i + 1,
            device: i,
        })
        .collect();
    let w1 = HttpLayerRangeWorker::spawn(Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&model),
        ranges[1],
        policy.clone(),
    )?))?;
    let w2 = HttpLayerRangeWorker::spawn(Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&model),
        ranges[2],
        policy.clone(),
    )?))?;
    let w3 = HttpLayerRangeWorker::spawn(Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&model),
        ranges[3],
        policy.clone(),
    )?))?;

    let exec0: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&model),
        ranges[0],
        policy.clone(),
    )?);
    let mut executors = vec![exec0];
    for (w, &r) in [(&w1, &ranges[1]), (&w2, &ranges[2]), (&w3, &ranges[3])] {
        executors.push(Arc::new(RemoteLayerRangeDevice::new(
            &w.base_url(),
            r,
            FIXTURE_HIDDEN_SIZE,
            ActivationDType::F32,
            &RemotePeerAuth::None,
        )?));
    }
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges,
        embed_device: 0,
        head_device: 0,
    };
    let mut ring_pipeline = LayerRangePipeline::new(Arc::clone(&model), plan, executors)?;
    let mut ref_pipeline = build_local_ref_pipeline(&model, &policy)?;

    let ring_prefill = reset_and_prefill_pipeline(&mut ring_pipeline)?;
    let ref_prefill = reset_and_prefill_pipeline(&mut ref_pipeline)?;
    assert_logits_bit_identical(
        &ring_prefill,
        &ref_prefill,
        "4-node daisy-chain ring prefill",
    );
    assert_eq!((w1.rpc_count(), w2.rpc_count(), w3.rpc_count()), (1, 1, 1));

    let first_tok = argmax_logits(&ref_prefill);
    let (greedy_tokens, _) = collect_greedy_reference_steps(&mut ref_pipeline, first_tok, 5)?;
    let ref_prefill_reset = reset_and_prefill_pipeline(&mut ref_pipeline)?;
    assert_logits_bit_identical(&ref_prefill_reset, &ref_prefill, "ref reset prefill");
    w1.reset_counters()?;
    w2.reset_counters()?;
    w3.reset_counters()?;

    let draft_batch: [u32; DRAFT_DEPTH_K] = [
        greedy_tokens[0],
        greedy_tokens[1],
        greedy_tokens[2],
        greedy_tokens[3],
    ];
    let mut ring_logits = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
    let mut ref_logits = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
    let ring_verify =
        ring_pipeline.verify_speculative_draft_batch(first_tok, &draft_batch, &mut ring_logits)?;
    let ref_verify =
        ref_pipeline.verify_speculative_draft_batch(first_tok, &draft_batch, &mut ref_logits)?;
    assert_eq!(ring_verify.accepted_tokens, ref_verify.accepted_tokens);
    assert_eq!(
        ring_verify.draft_accepted_count,
        ref_verify.draft_accepted_count
    );
    assert_eq!(ring_verify.committed_seq_pos, ref_verify.committed_seq_pos);
    assert_logits_bit_identical(
        &ring_logits,
        &ref_logits,
        "4-node daisy-chain ring speculative verify",
    );
    assert_eq!((w1.rpc_count(), w2.rpc_count(), w3.rpc_count()), (1, 1, 1));
    Ok(())
}

#[test]
fn test_sixteen_phone_cluster_pipeline_scaling_with_q8_0_and_speculative_verify() -> Result<()> {
    const CLUSTER_NODES_16: usize = 16;
    const PHONE_VRAM_12_GIB: u64 = 12 * BYTES_PER_GIB;

    let (_, _, policy) = build_fixture_model_and_engine()?;
    let mut cfg = fixture_config()?;
    cfg.num_hidden_layers = CLUSTER_NODES_16;
    cfg.layer_group_size = 1;
    let model = Arc::new(build_seeded_random_model(
        flm_engine::device::create_cpu_device(),
        &cfg,
        FIXTURE_SEED,
    ));

    let peers: Vec<ClusterNodeCapacity> = (1..CLUSTER_NODES_16)
        .map(|node_idx| ClusterNodeCapacity {
            url: format!("http://192.168.10.{}:8080", 100 + node_idx),
            usable_vram_bytes: PHONE_VRAM_12_GIB,
            token_ref: None,
        })
        .collect();
    let placement = solve_cluster_layer_split(CLUSTER_NODES_16, PHONE_VRAM_12_GIB, &peers)
        .map_err(Error::from)?;
    assert_eq!(placement.remote.len(), CLUSTER_NODES_16 - 1);
    for (idx, peer_cfg) in placement.remote.iter().enumerate() {
        let expected_layer = idx + 1;
        assert_eq!(
            peer_cfg.layers,
            LayerRangeSpec {
                start: expected_layer,
                end: expected_layer + 1,
            }
        );
    }

    let mut ranges = Vec::with_capacity(CLUSTER_NODES_16);
    let mut executors: Vec<Arc<dyn LayerRangeExecutor>> = Vec::with_capacity(CLUSTER_NODES_16);
    for stage_idx in 0..CLUSTER_NODES_16 {
        let range = LayerRange {
            start: stage_idx,
            end: stage_idx + 1,
            device: stage_idx,
        };
        ranges.push(range);
        executors.push(Arc::new(LocalLayerRangeExecutor::new(
            Arc::clone(&model),
            range,
            policy.clone(),
        )?));
    }
    let mut pipeline_16 = LayerRangePipeline::new(
        Arc::clone(&model),
        DevicePlacementPlan {
            split_mode: SplitMode::Layer,
            ranges,
            embed_device: 0,
            head_device: 0,
        },
        executors,
    )?;
    let full_range = LayerRange {
        start: 0,
        end: CLUSTER_NODES_16,
        device: 0,
    };
    let ref_exec: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&model),
        full_range,
        policy,
    )?);
    let mut pipeline_ref = LayerRangePipeline::new(
        Arc::clone(&model),
        DevicePlacementPlan {
            split_mode: SplitMode::Layer,
            ranges: vec![full_range],
            embed_device: 0,
            head_device: 0,
        },
        vec![ref_exec],
    )?;

    let prefill_16 = reset_and_prefill_pipeline(&mut pipeline_16)?;
    let prefill_ref = reset_and_prefill_pipeline(&mut pipeline_ref)?;
    assert_logits_bit_identical(&prefill_16, &prefill_ref, "16-phone pipeline prefill");

    let first_tok = argmax_logits(&prefill_ref);
    let (greedy_tokens, _) = collect_greedy_reference_steps(&mut pipeline_ref, first_tok, 5)?;
    let prefill_ref_reset = reset_and_prefill_pipeline(&mut pipeline_ref)?;
    assert_logits_bit_identical(&prefill_ref_reset, &prefill_ref, "16-phone ref reset");

    let vocab_u32 = u32::try_from(FIXTURE_VOCAB_SIZE)
        .map_err(|e| Error::Config(format!("vocab_size u32: {e}")))?;
    let draft: [u32; DRAFT_DEPTH_K] = [
        greedy_tokens[0],
        greedy_tokens[1],
        (greedy_tokens[2] + 1) % vocab_u32,
        greedy_tokens[3],
    ];
    let mut logits_16 = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
    let mut logits_ref = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
    let verify_16 =
        pipeline_16.verify_speculative_draft_batch(first_tok, &draft, &mut logits_16)?;
    let verify_ref =
        pipeline_ref.verify_speculative_draft_batch(first_tok, &draft, &mut logits_ref)?;
    assert_eq!(verify_16.accepted_tokens, verify_ref.accepted_tokens);
    assert_eq!(verify_16.committed_seq_pos, verify_ref.committed_seq_pos);
    assert_logits_bit_identical(&logits_16, &logits_ref, "16-phone speculative verify");

    let next_tok = verify_16.accepted_tokens[2];
    let post_16 = forward_single_token(&mut pipeline_16, next_tok)?;
    let post_ref = forward_single_token(&mut pipeline_ref, next_tok)?;
    assert_logits_bit_identical(&post_16, &post_ref, "16-phone post-rollback");
    Ok(())
}
