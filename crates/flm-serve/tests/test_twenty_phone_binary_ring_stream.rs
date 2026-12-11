// verification-level: V5
//! Live 20-phone integration suite for persistent binary WebSocket one-way ring streaming
//! (`FLMR` v1) with 1-hop `Tail Phone (19) -> Head Phone (0)` direct return across both
//! `LayerRangePipeline` and `StrataPipelineBackend`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    net::SocketAddr,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use axum::{Router, routing::post};
use flm_common::{GenerationConfig, policy::ExecutionPolicy};
use flm_config::placement::{
    ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode, LayerRangeSpec, PipelineTopology,
    PlacementConfig, RingTransportMode, WireActivationDType,
};
use flm_engine::{
    ComputeDevice, Engine, Model, ModelConfig, decode_step,
    device::{
        ActivationDType, DevicePlacementPlan, LAYER_RANGE_FORWARD_PATH, LayerRange,
        LayerRangeExecutor, LayerRangePipeline, LocalLayerRangeExecutor, RemoteLayerRangeRequest,
        RingHopSpec, SplitMode,
    },
    speculative::tree_verifier::argmax_logits,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::strata::{
    StrataExpertFormat, StrataGgufValue, StrataModel, StrataModelOpenOptions,
    SyntheticStrataOptions, build_synthetic_strata_pack_files,
    gguf_header::{GGUF_V3_DEFAULT_ALIGNMENT, GGUF_V3_MAGIC, GGUF_V3_VERSION},
    parse_gguf_v3_header_from_byte_source,
    session::{StrataLoadOptions, argmax_tie_lowest, probe_strata_device_profile},
};
use flm_runtime::{
    layer_range_placement::build_layer_range_pipeline_with_return,
    remote_layer_range::{RemoteLayerRangeDevice, RemotePeerAuth},
    ring_stream::{
        BinaryRingTelemetry, BinaryRingWsPool, DirectReturnEndpoint, DirectReturnTarget,
        LAYER_RANGE_RETURN_PATH, LAYER_RANGE_STREAM_PATH, LayerRangeBinaryForwardFrame,
        LayerRangeBinaryResultFrame, LocalDirectReturnListener, RingStreamError,
        STRATA_SHARD_STREAM_PATH, WsPeerTarget, http_to_ws_endpoint,
    },
};
use flm_safetensors::SliceSource;
use flm_serve::{
    AppState, InferenceBackend, ServeConfig, StrataBackend,
    api::{
        layer_range::{LayerRangeServingBackend, handle_layer_range_forward},
        strata_shard::{
            StrataLayerRangeWorker, StrataPipelineOptions, StrataShardServingBackend,
            build_strata_pipeline_backend,
        },
    },
    build_router,
};
use flm_testkit::MockBackend;
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
/// `(prefill_logits, greedy_tokens, per_step_decode_logits)` of the monolithic reference.
type MonolithicRef = (Vec<f32>, Vec<u32>, Vec<Vec<f32>>);

const TWENTY_PHONES: usize = 20;
const MODEL_HIDDEN: usize = 64;
const MODEL_VOCAB: usize = 96;
const MODEL_SEED: u64 = 0x5190_2026_0001;
const BASE_STRATA_LAYERS: usize = 4;
const STRATA_EXPAND: usize = 5;
const RING_BEARER: &str = "p1-binary-ring-20-phone-secret";
const MIN_QUANT_COSINE: f64 = 0.99;

struct LiveRingNode {
    addr: SocketAddr,
    state: Arc<AppState>,
    stop_tx: Option<oneshot::Sender<()>>,
    task: Option<JoinHandle<()>>,
}

impl LiveRingNode {
    async fn spawn(backend: Arc<dyn InferenceBackend>, mut cfg: ServeConfig) -> TestResult<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        "127.0.0.1".clone_into(&mut cfg.host);
        cfg.port = addr.port();
        let state = Arc::new(AppState::new(backend, cfg));
        let app = build_router(Arc::clone(&state));
        let (tx, rx) = oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let srv = axum::serve(listener, app).with_graceful_shutdown(async move {
                if let Err(err) = rx.await {
                    tracing::trace!(error = %err, "shutdown channel dropped");
                }
            });
            if let Err(err) = srv.await {
                tracing::debug!(error = %err, "LiveRingNode exited");
            }
        });
        Ok(Self {
            addr,
            state,
            stop_tx: Some(tx),
            task: Some(task),
        })
    }

    async fn spawn_phone0(api_key: &str) -> TestResult<Self> {
        let cfg = ServeConfig {
            api_key: Some(api_key.to_owned()),
            ..ServeConfig::default()
        };
        Self::spawn(Arc::new(MockBackend::new("ring-worker")), cfg).await
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn one_way(&self) -> u64 {
        self.state.one_way_forward_frames.load(Ordering::Relaxed)
    }

    fn reverse_relays(&self) -> u64 {
        self.state.reverse_relay_frames.load(Ordering::Relaxed)
    }

    fn tail_deliveries(&self) -> u64 {
        self.state.direct_tail_deliveries.load(Ordering::Relaxed)
    }

    fn reset_counters(&self) {
        self.state
            .one_way_forward_frames
            .store(0, Ordering::Relaxed);
        self.state.reverse_relay_frames.store(0, Ordering::Relaxed);
        self.state
            .direct_tail_deliveries
            .store(0, Ordering::Relaxed);
    }
}

impl Drop for LiveRingNode {
    fn drop(&mut self) {
        if let Some(tx) = self.stop_tx.take()
            && tx.send(()) == Err(())
        {
            tracing::trace!("LiveRingNode already stopped");
        }
        if let Some(handle) = self.task.take() {
            handle.abort();
        }
    }
}

fn peer_entry(name: &str, url: &str, layers: Option<LayerRangeSpec>) -> ClusterPeerConfig {
    ClusterPeerConfig {
        name: name.to_owned(),
        url: url.to_owned(),
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles::pipeline_only(),
        layer_range: layers,
    }
}

fn single_layer(idx: usize) -> LayerRangeSpec {
    LayerRangeSpec {
        start: idx,
        end: idx + 1,
    }
}

fn build_twenty_layer_model() -> TestResult<(Arc<Model>, ExecutionPolicy)> {
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.num_hidden_layers = TWENTY_PHONES;
    cfg.layer_group_size = 4;
    cfg.first_k_dense_replace = 18;
    cfg.hidden_size = MODEL_HIDDEN;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 16;
    cfg.intermediate_size = 128;
    cfg.moe_intermediate_size = 64;
    cfg.moe_shared_expert_intermediate_size = 64;
    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 2;
    cfg.kv_lora_rank = 16;
    cfg.q_lora_rank = 32;
    cfg.qk_nope_head_dim = 8;
    cfg.qk_rope_head_dim = 8;
    cfg.v_head_dim = 16;
    cfg.vocab_size = MODEL_VOCAB;
    cfg.max_position_embeddings = 256;
    let dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let model = Arc::new(build_seeded_random_model(dev, &cfg, MODEL_SEED));
    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let mut eng =
        Engine::new(Arc::clone(&model), tok, GenerationConfig::default())?.with_force_cpu(true);
    eng.policy.quant.kv = flm_common::KvPrecision::F32;
    Ok((model, eng.policy))
}

fn monolithic_ref(
    model: &Arc<Model>,
    prompt: &[u32],
    decode_steps: usize,
) -> TestResult<MonolithicRef> {
    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let mut eng =
        Engine::new(Arc::clone(model), tok, GenerationConfig::default())?.with_force_cpu(true);
    eng.policy.quant.kv = flm_common::KvPrecision::F32;
    let mut session = eng.create_session()?;
    let mut prefill_logits = vec![0.0_f32; MODEL_VOCAB];
    for &t in prompt {
        decode_step(model, t, &mut session, &mut prefill_logits)?;
    }
    let mut cur = argmax_logits(&prefill_logits);
    let mut tokens = vec![cur];
    let mut step_logits = Vec::with_capacity(decode_steps);
    for _ in 0..decode_steps {
        let mut out = vec![0.0_f32; MODEL_VOCAB];
        decode_step(model, cur, &mut session, &mut out)?;
        cur = argmax_logits(&out);
        tokens.push(cur);
        step_logits.push(out);
    }
    Ok((prefill_logits, tokens, step_logits))
}

async fn spawn_twenty_workers(
    model: &Arc<Model>,
    policy: &ExecutionPolicy,
    head_return_url: Option<&str>,
    api_key: Option<&str>,
) -> TestResult<Vec<LiveRingNode>> {
    let base: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new("ring-worker"));
    let mut workers = Vec::with_capacity(TWENTY_PHONES);
    let mut next_nb: Option<(String, usize)> = None;
    for l in (0..TWENTY_PHONES).rev() {
        let range = LayerRange {
            start: l,
            end: l + 1,
            device: l,
        };
        let exec = Arc::new(
            LocalLayerRangeExecutor::new(Arc::clone(model), range, policy.clone())?.with_cpu_only(),
        );
        let serving: Arc<dyn InferenceBackend> =
            Arc::new(LayerRangeServingBackend::new(Arc::clone(&base), exec));
        let mut peers = Vec::new();
        if let Some((ref url, nl)) = next_nb {
            peers.push(peer_entry(
                &format!("p-{nl:02}"),
                url,
                Some(single_layer(nl)),
            ));
        }
        if let Some(ret) = head_return_url {
            peers.push(peer_entry("head-00", ret, None));
        }
        let cfg = ServeConfig {
            api_key: api_key.map(str::to_owned),
            cluster_peers: peers,
            ..ServeConfig::default()
        };
        let node = LiveRingNode::spawn(serving, cfg).await?;
        next_nb = Some((node.base_url(), l));
        workers.push(node);
    }
    workers.reverse();
    Ok(workers)
}

fn build_authed_pipeline(
    model: Arc<Model>,
    urls: &[String],
    dtype: ActivationDType,
    mode: RingTransportMode,
    direct_return: Option<&DirectReturnEndpoint>,
    telemetry: &Arc<BinaryRingTelemetry>,
    session_id: &str,
) -> TestResult<LayerRangePipeline> {
    let auth = RemotePeerAuth::Bearer(RING_BEARER.to_owned());
    let mut ranges = Vec::with_capacity(urls.len());
    let mut execs: Vec<Arc<dyn LayerRangeExecutor>> = Vec::with_capacity(urls.len());
    for (i, url) in urls.iter().enumerate() {
        let range = LayerRange {
            start: i,
            end: i + 1,
            device: i,
        };
        let mut dev = RemoteLayerRangeDevice::new(url, range, MODEL_HIDDEN, dtype, &auth)?
            .with_ring_transport(mode)
            .with_shared_telemetry(Arc::clone(telemetry));
        if let Some(ep) = direct_return {
            dev = dev.with_direct_return(ep.clone());
        }
        ranges.push(range);
        execs.push(Arc::new(dev));
    }
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges,
        embed_device: 0,
        head_device: urls.len() - 1,
    };
    Ok(LayerRangePipeline::new(model, plan, execs)?
        .with_topology(PipelineTopology::Ring)
        .with_session_id(session_id))
}

async fn spawn_twenty_strata_workers(
    model: &Arc<StrataModel>,
    inner: &Arc<dyn InferenceBackend>,
    head_return_url: &str,
    api_key: Option<&str>,
) -> TestResult<Vec<LiveRingNode>> {
    let mut workers = Vec::with_capacity(TWENTY_PHONES);
    let mut next_nb: Option<(String, usize)> = None;
    for l in (0..TWENTY_PHONES).rev() {
        let w = Arc::new(StrataLayerRangeWorker::new(Arc::clone(model), l..l + 1)?);
        let serving: Arc<dyn InferenceBackend> =
            Arc::new(StrataShardServingBackend::new(Arc::clone(inner), w));
        let mut peers = vec![peer_entry("head-00", head_return_url, None)];
        if let Some((ref url, nl)) = next_nb {
            peers.push(peer_entry(
                &format!("sp-{nl:02}"),
                url,
                Some(single_layer(nl)),
            ));
        }
        let cfg = ServeConfig {
            api_key: api_key.map(str::to_owned),
            cluster_peers: peers,
            ..ServeConfig::default()
        };
        let node = LiveRingNode::spawn(serving, cfg).await?;
        next_nb = Some((node.base_url(), l));
        workers.push(node);
    }
    workers.reverse();
    Ok(workers)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let d = (na * nb).sqrt();
    if d > 0.0 { dot / d } else { 0.0 }
}

fn assert_bit_exact(want: &[f32], got: &[f32], label: &str) {
    assert_eq!(want.len(), got.len(), "{label}: length mismatch");
    assert!(want.iter().any(|v| v.abs() > 1e-5), "{label}: zero logits");
    for (i, (&w, &g)) in want.iter().zip(got.iter()).enumerate() {
        assert_eq!(w.to_bits(), g.to_bits(), "{label}: logit[{i}] {w} vs {g}");
    }
}

fn push_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn push_gguf_val(out: &mut Vec<u8>, val: &StrataGgufValue) -> TestResult {
    match val {
        StrataGgufValue::UInt(v) => {
            out.extend_from_slice(&10_u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        StrataGgufValue::Float(v) => {
            out.extend_from_slice(&6_u32.to_le_bytes());
            let narrowed = flm_common::sampling::f64_to_f32_lossy(*v, f32::NAN);
            if narrowed.is_nan() {
                return Err(format!("GGUF float KV {v} does not fit f32").into());
            }
            out.extend_from_slice(&narrowed.to_le_bytes());
        }
        StrataGgufValue::Bool(v) => {
            out.extend_from_slice(&7_u32.to_le_bytes());
            out.push(u8::from(*v));
        }
        StrataGgufValue::String(s) => {
            out.extend_from_slice(&8_u32.to_le_bytes());
            push_gguf_str(out, s);
        }
        StrataGgufValue::UIntArray(items) => {
            out.extend_from_slice(&9_u32.to_le_bytes());
            out.extend_from_slice(&10_u32.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for &x in items {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        StrataGgufValue::BoolArray(items) => {
            out.extend_from_slice(&9_u32.to_le_bytes());
            out.extend_from_slice(&7_u32.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for &b in items {
                out.push(u8::from(b));
            }
        }
        other => return Err(format!("unexpected GGUF KV: {other:?}").into()),
    }
    Ok(())
}

fn write_twenty_layer_strata_pack(dir: &Path, seed: u64) -> TestResult {
    let mut files = build_synthetic_strata_pack_files(SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed,
        nvfp4_ple: false,
    })?;
    let skel = files.remove("model-skeleton.gguf").ok_or("missing skel")?;
    let hdr = parse_gguf_v3_header_from_byte_source(&SliceSource::new(skel.clone()), "skel")?;
    let base = usize::try_from(hdr.data_offset)?;
    let mut meta: BTreeMap<String, StrataGgufValue> = hdr.metadata.into_iter().collect();
    meta.insert(
        "qwen4exp.block_count".to_owned(),
        StrataGgufValue::UInt(TWENTY_PHONES as u64),
    );
    meta.insert(
        "qwen4exp.attention.recurrent_layers".to_owned(),
        StrataGgufValue::BoolArray([true, true, true, false].repeat(STRATA_EXPAND)),
    );
    meta.insert(
        "qwen4exp.attention.compress_ratios".to_owned(),
        StrataGgufValue::UIntArray([0_u64, 0, 0, 4].repeat(STRATA_EXPAND)),
    );
    meta.insert(
        "qwen4exp.ple.layers".to_owned(),
        StrataGgufValue::UIntArray(vec![1]),
    );

    let (mut tensors, mut globals) = (Vec::new(), Vec::new());
    let mut per_base = vec![Vec::new(); BASE_STRATA_LAYERS];
    for t in hdr.tensors.values() {
        let (s, n) = (
            base + usize::try_from(t.rel_offset)?,
            usize::try_from(t.byte_len)?,
        );
        let raw = skel.get(s..s + n).ok_or("tensor OOB")?.to_vec();
        if let Some((i_s, suf)) = t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
            per_base[i_s.parse::<usize>()?].push((
                suf.to_owned(),
                t.dims.clone(),
                t.ggml_type,
                raw,
            ));
        } else {
            globals.push((t.name.clone(), t.dims.clone(), t.ggml_type, raw));
        }
    }
    for rep in 0..STRATA_EXPAND {
        for (bi, grp) in per_base.iter().enumerate() {
            let nl = rep * BASE_STRATA_LAYERS + bi;
            for (suf, dims, gt, raw) in grp {
                if rep > 0 && suf.starts_with("ple_") {
                    continue;
                }
                let mut c = raw.clone();
                if *gt == 0 && suf.ends_with("norm.weight") && c.len() >= 4 {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                        + f32::from(u16::try_from(rep)?) * 0.015;
                    c[..4].copy_from_slice(&v.to_le_bytes());
                }
                tensors.push((format!("blk.{nl}.{suf}"), dims.clone(), *gt, c));
            }
        }
    }
    tensors.extend(globals);

    let align = usize::try_from(GGUF_V3_DEFAULT_ALIGNMENT)?;
    let mut gguf = Vec::new();
    gguf.extend_from_slice(GGUF_V3_MAGIC);
    gguf.extend_from_slice(&GGUF_V3_VERSION.to_le_bytes());
    gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    gguf.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (k, v) in &meta {
        push_gguf_str(&mut gguf, k);
        push_gguf_val(&mut gguf, v)?;
    }
    let (mut off, mut offs) = (0usize, Vec::with_capacity(tensors.len()));
    for (name, dims, gt, data) in &tensors {
        off = off.next_multiple_of(align);
        offs.push(off);
        push_gguf_str(&mut gguf, name);
        gguf.extend_from_slice(&(u32::try_from(dims.len())?).to_le_bytes());
        for &d in dims {
            gguf.extend_from_slice(&d.to_le_bytes());
        }
        gguf.extend_from_slice(&gt.to_le_bytes());
        gguf.extend_from_slice(&(off as u64).to_le_bytes());
        off += data.len();
    }
    let ds = gguf.len().next_multiple_of(align);
    gguf.resize(ds + off, 0);
    for ((_, _, _, data), o) in tensors.iter().zip(offs) {
        gguf[ds + o..ds + o + data.len()].copy_from_slice(data);
    }
    files.insert("model-skeleton.gguf".to_owned(), gguf);
    for name in ["latent_dense_q8.bin", "latent_dense_q4.bin", "labels.bin"] {
        let b = files.remove(name).ok_or("missing bin")?;
        files.insert(name.to_owned(), b.repeat(STRATA_EXPAND));
    }
    let exp_bin = files.remove("experts.bin").ok_or("missing experts.bin")?;
    let exp_txt = String::from_utf8(
        files
            .remove("native_experts.txt")
            .ok_or("missing manifest")?,
    )?;
    let (mut hdr_line, mut rows) = (String::new(), Vec::new());
    for line in exp_txt.lines().map(str::trim) {
        if line.starts_with('#') {
            hdr_line = line.to_owned();
        } else if !line.is_empty() {
            let c: Vec<&str> = line.split_whitespace().collect();
            rows.push((
                c[1].parse::<u32>()?,
                c[2].parse::<u32>()?,
                c[3].parse::<usize>()?,
                c[4].parse::<usize>()?,
            ));
        }
    }
    let mut manifest = format!("{hdr_line}\n");
    for rep in 0..STRATA_EXPAND {
        for (bi, &(gu, d, o, blob)) in rows.iter().enumerate() {
            let nl = rep * BASE_STRATA_LAYERS + bi;
            writeln!(manifest, "{nl} {gu} {d} {} {blob}", rep * exp_bin.len() + o)?;
            let sc = files
                .get(&format!("scales/l{bi}.f32"))
                .ok_or("missing scale")?
                .clone();
            files.insert(format!("scales/l{nl}.f32"), sc);
        }
    }
    files.insert("experts.bin".to_owned(), exp_bin.repeat(STRATA_EXPAND));
    files.insert("native_experts.txt".to_owned(), manifest.into_bytes());
    std::fs::create_dir_all(dir)?;
    for (rel, bytes) in files {
        let full = dir.join(rel);
        if let Some(p) = full.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(full, bytes)?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_twenty_phone_binary_direct_return_f32_bf16_q8_parity_and_zero_reverse_hops()
-> TestResult {
    let (model, policy) = build_twenty_layer_model()?;
    let prompt = [3_u32, 11, 19, 27, 35, 43];
    let (mono_prefill, mono_tokens, mono_decodes) = monolithic_ref(&model, &prompt, 3)?;

    let phone0 = LiveRingNode::spawn_phone0(RING_BEARER).await?;
    let head_ret = phone0
        .state
        .direct_return_endpoint(Some(RING_BEARER.to_owned()))?;
    let workers =
        spawn_twenty_workers(&model, &policy, Some(&phone0.base_url()), Some(RING_BEARER)).await?;
    let urls: Vec<String> = workers.iter().map(LiveRingNode::base_url).collect();
    let telemetry = Arc::new(BinaryRingTelemetry::new());
    let tel_c = Arc::clone(&telemetry);

    tokio::task::spawn_blocking(move || -> TestResult {
        let mut f32_pipe = build_authed_pipeline(
            Arc::clone(&model),
            &urls,
            ActivationDType::F32,
            RingTransportMode::Auto,
            Some(&head_ret),
            &tel_c,
            "p1-direct-f32",
        )?;
        let mut got_p = vec![0.0_f32; MODEL_VOCAB];
        f32_pipe.forward(&prompt, &mut got_p)?;
        assert_bit_exact(&mono_prefill, &got_p, "20-phone BinaryDirect F32 prefill");
        for (step, want) in mono_decodes.iter().enumerate() {
            let mut got_d = vec![0.0_f32; MODEL_VOCAB];
            f32_pipe.forward(&[mono_tokens[step]], &mut got_d)?;
            assert_bit_exact(want, &got_d, &format!("F32 decode {step}"));
        }
        for (dtype, label) in [
            (ActivationDType::Bf16, "bf16"),
            (ActivationDType::Q8_0, "q8_0"),
        ] {
            let mut qp = build_authed_pipeline(
                Arc::clone(&model),
                &urls,
                dtype,
                RingTransportMode::Auto,
                Some(&head_ret),
                &tel_c,
                label,
            )?;
            let mut q_pre = vec![0.0_f32; MODEL_VOCAB];
            qp.forward(&prompt, &mut q_pre)?;
            let pre_cos = cosine_sim(&mono_prefill, &q_pre);
            assert!(
                pre_cos > MIN_QUANT_COSINE,
                "{label} prefill cosine {pre_cos:.6} <= {MIN_QUANT_COSINE}"
            );
            // Also verify bit-exact parity vs HTTP ring of the identical quantized wire dtype!
            let dummy_tel = Arc::new(BinaryRingTelemetry::new());
            let mut http_q = build_authed_pipeline(
                Arc::clone(&model),
                &urls,
                dtype,
                RingTransportMode::Http,
                None,
                &dummy_tel,
                &format!("{label}-http-ref"),
            )?;
            let mut want_q_pre = vec![0.0_f32; MODEL_VOCAB];
            http_q.forward(&prompt, &mut want_q_pre)?;
            assert_bit_exact(
                &want_q_pre,
                &q_pre,
                &format!("{label} BinaryDirect vs HTTP prefill"),
            );

            let mut q_dec = vec![0.0_f32; MODEL_VOCAB];
            let mut want_q_dec = vec![0.0_f32; MODEL_VOCAB];
            qp.forward(&[mono_tokens[0]], &mut q_dec)?;
            http_q.forward(&[mono_tokens[0]], &mut want_q_dec)?;
            assert_bit_exact(
                &want_q_dec,
                &q_dec,
                &format!("{label} BinaryDirect vs HTTP decode"),
            );
            let dec_cos = cosine_sim(&mono_decodes[0], &q_dec);
            assert!(
                dec_cos > MIN_QUANT_COSINE,
                "{label} decode cosine {dec_cos:.6} <= {MIN_QUANT_COSINE}"
            );
        }
        Ok(())
    })
    .await??;

    let passes = 8_u64;
    let snap = telemetry.snapshot();
    assert_eq!(snap.ws_forward_frames, passes);
    assert_eq!(snap.direct_return_frames, passes);
    assert_eq!(snap.ws_chained_result_frames, 0);
    assert_eq!(snap.http_fallback_requests, 0);
    assert_eq!(
        phone0.state.direct_return_registry.delivered_frames(),
        passes
    );
    for (idx, w) in workers.iter().take(TWENTY_PHONES - 1).enumerate() {
        assert_eq!(w.one_way(), passes, "worker {idx} one_way_forward_frames");
        assert_eq!(w.reverse_relays(), 0, "worker {idx} reverse_relay_frames");
        assert_eq!(w.tail_deliveries(), 0);
    }
    assert_eq!(workers[TWENTY_PHONES - 1].tail_deliveries(), passes);
    assert_eq!(workers[TWENTY_PHONES - 1].reverse_relays(), 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_twenty_phone_binary_one_way_wavefront_prefill_and_speculative_batch() -> TestResult {
    let (model, policy) = build_twenty_layer_model()?;
    let prompt: Vec<u32> = (0_u32..14).map(|i| i * 5 + 2).collect();
    let (mono_prefill, mono_tokens, mono_decodes) = monolithic_ref(&model, &prompt, 8)?;

    let local_ret = LocalDirectReturnListener::bind_loopback()?;
    let ret_ep = local_ret.endpoint().clone();
    let workers = spawn_twenty_workers(
        &model,
        &policy,
        Some(local_ret.http_peer_url()),
        Some(RING_BEARER),
    )
    .await?;
    let urls: Vec<String> = workers.iter().map(LiveRingNode::base_url).collect();

    // (A) Concurrent 5-chunk micro-batch wavefront streamed back-to-back around the one-way ring.
    let (model_a, urls_a, ret_a, prompt_a, mp_a) = (
        Arc::clone(&model),
        urls.clone(),
        ret_ep.clone(),
        prompt.clone(),
        mono_prefill.clone(),
    );
    tokio::task::spawn_blocking(move || -> TestResult {
        let auth = RemotePeerAuth::Bearer(RING_BEARER.to_owned());
        let r0 = LayerRange {
            start: 0,
            end: 1,
            device: 0,
        };
        let entry =
            RemoteLayerRangeDevice::new(&urls_a[0], r0, MODEL_HIDDEN, ActivationDType::F32, &auth)?
                .with_ring_transport(RingTransportMode::BinaryDirect)
                .with_direct_return(ret_a);
        let hops: Vec<RingHopSpec> = urls_a
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, u)| RingHopSpec {
                endpoint: u.clone(),
                start_layer: i,
                end_layer: i + 1,
                dtype: ActivationDType::F32,
                bearer_token: Some(RING_BEARER.to_owned()),
            })
            .collect();
        let (mut reqs, mut pos) = (Vec::new(), 0usize);
        for chunk in prompt_a.chunks(3) {
            let mut h = vec![0.0_f32; chunk.len() * MODEL_HIDDEN];
            model_a.word_embeddings.embed_gather(chunk, None, &mut h)?;
            reqs.push(RemoteLayerRangeRequest {
                start_layer: 0,
                end_layer: 1,
                seq_pos: pos,
                batch_tokens: chunk.len(),
                hidden_size: MODEL_HIDDEN,
                hidden_state: h,
                session_id: Some("ring-wavefront".to_owned()),
                tokens: None,
                capture_speculative_snapshots: false,
            });
            pos += chunk.len();
        }
        let outs = entry.forward_chain_wavefront(&reqs, &hops)?;
        let last = outs.last().ok_or("empty wavefront output")?;
        let row = &last.hidden_state[last.hidden_state.len() - MODEL_HIDDEN..];
        let (mut normed, mut logits) = (vec![0.0_f32; MODEL_HIDDEN], vec![0.0_f32; MODEL_VOCAB]);
        model_a.norm.forward(row, &mut normed);
        model_a.project_final_head(&normed, &mut logits);
        assert_bit_exact(&mp_a, &logits, "20-phone one-way concurrent wavefront");
        let rt = entry.ring_telemetry();
        assert_eq!((rt.direct_return_frames, rt.http_fallback_requests), (5, 0));
        Ok(())
    })
    .await??;

    for w in workers.iter().take(TWENTY_PHONES - 1) {
        assert_eq!((w.one_way(), w.reverse_relays()), (5, 0));
    }
    assert_eq!(workers[TWENTY_PHONES - 1].tail_deliveries(), 5);

    // (B) `forward_prefill_pipelined` + batched `verify_speculative_draft_batch` (greedy exact).
    let tel = Arc::new(BinaryRingTelemetry::new());
    let tel_b = Arc::clone(&tel);
    let expected_tokens = mono_tokens.clone();
    let (pre_out, collected, step7) = tokio::task::spawn_blocking(move || -> TestResult<_> {
        let mut pipe = build_authed_pipeline(
            Arc::clone(&model),
            &urls,
            ActivationDType::F32,
            RingTransportMode::BinaryDirect,
            Some(&ret_ep),
            &tel_b,
            "pipelined-spec",
        )?;
        let mut pre = vec![0.0_f32; MODEL_VOCAB];
        pipe.forward_prefill_pipelined(&prompt, 3, &mut pre)?;
        let mut target_logits = vec![0.0_f32; MODEL_VOCAB];
        let mut seq = vec![mono_tokens[0]];

        let bad = (mono_tokens[3] + 1).rem_euclid(u32::try_from(MODEL_VOCAB)?);
        let r1 = pipe.verify_speculative_draft_batch(
            mono_tokens[0],
            &[mono_tokens[1], mono_tokens[2], bad, mono_tokens[4]],
            &mut target_logits,
        )?;
        assert_eq!(r1.draft_accepted_count, 2);
        seq.extend_from_slice(&r1.accepted_tokens);

        let last = *seq.last().ok_or("empty seq")?;
        let r2 = pipe.verify_speculative_draft_batch(
            last,
            &[
                mono_tokens[4],
                mono_tokens[5],
                mono_tokens[6],
                mono_tokens[7],
            ],
            &mut target_logits,
        )?;
        assert_eq!(r2.draft_accepted_count, 4);
        seq.extend_from_slice(&r2.accepted_tokens);

        pipe.rollback_to(prompt.len() + 7)?;
        let mut s7 = vec![0.0_f32; MODEL_VOCAB];
        pipe.forward(&[mono_tokens[7]], &mut s7)?;
        Ok((pre, seq, s7))
    })
    .await??;

    assert_bit_exact(&mono_prefill, &pre_out, "forward_prefill_pipelined F32");
    assert_eq!(collected, expected_tokens);
    assert_bit_exact(&mono_decodes[7], &step7, "post-speculative step 7");
    assert_eq!(tel.snapshot().http_fallback_requests, 0);
    assert!(workers.iter().all(|w| w.reverse_relays() == 0));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_twenty_phone_strata_binary_direct_return_parity() -> TestResult {
    let tmp = tempfile::tempdir()?;
    write_twenty_layer_strata_pack(tmp.path(), 0x57AA_2020)?;
    let model = Arc::new(StrataModel::open(
        tmp.path(),
        StrataModelOpenOptions {
            device_profile: probe_strata_device_profile(None),
            ..StrataModelOpenOptions::default()
        },
    )?);
    let inner: Arc<dyn InferenceBackend> = Arc::new(StrataBackend::load(
        tmp.path(),
        StrataLoadOptions::default(),
    )?);

    let phone0 = LiveRingNode::spawn_phone0(RING_BEARER).await?;
    let ret_ep = phone0
        .state
        .direct_return_endpoint(Some(RING_BEARER.to_owned()))?;
    let authed_w =
        spawn_twenty_strata_workers(&model, &inner, &phone0.base_url(), Some(RING_BEARER)).await?;
    let unauth = BinaryRingWsPool::new()
        .send_one_way(
            &WsPeerTarget::new(
                &http_to_ws_endpoint(&authed_w[0].base_url(), STRATA_SHARD_STREAM_PATH)?,
                None,
            ),
            vec![0],
        )
        .await;
    assert!(matches!(
        unauth,
        Err(RingStreamError::UpgradeRejected { status: 401, .. })
    ));
    drop(authed_w);

    let workers = spawn_twenty_strata_workers(&model, &inner, &phone0.base_url(), None).await?;
    let peers: Vec<ClusterPeerConfig> = workers
        .iter()
        .enumerate()
        .map(|(i, w)| peer_entry(&format!("sp-{i:02}"), &w.base_url(), Some(single_layer(i))))
        .collect();

    let prompt_ids = model.tokenizer().encode("Hello world ring test")?;
    let vocab = model.geometry().n_vocab;
    let mut ms = model.new_session_state()?;
    let (mut mp, mut md0, mut md1) = (vec![0.0; vocab], vec![0.0; vocab], vec![0.0; vocab]);
    model.prefill_tokens(&mut ms, &prompt_ids, &mut mp, None)?;
    let tok0 = argmax_tie_lowest(&mp);
    model.decode_token(&mut ms, tok0, &mut md0, None)?;
    let tok1 = argmax_tie_lowest(&md0);
    model.decode_token(&mut ms, tok1, &mut md1, None)?;

    let (t_f32, t_q8) = tokio::task::spawn_blocking(move || -> TestResult<_> {
        let make = |dt: WireActivationDType, mode: RingTransportMode| {
            build_strata_pipeline_backend(
                Arc::clone(&model),
                &PlacementConfig {
                    routing_mode: ClusterRoutingMode::LayerRangePipeline,
                    activation_dtype: dt,
                    topology: PipelineTopology::Ring,
                    ring_transport: mode,
                    peers: peers.clone(),
                    ..PlacementConfig::default()
                },
                StrataPipelineOptions {
                    prefill_chunk_tokens: Some(2),
                    direct_return: Some(ret_ep.clone()),
                    ..StrataPipelineOptions::default()
                },
            )
        };
        let b_f32 = make(WireActivationDType::F32, RingTransportMode::Auto)?
            .with_ring_transport(RingTransportMode::BinaryDirect);
        assert_bit_exact(
            &mp,
            &b_f32.forward_prefill_tokens(&prompt_ids, Some("sf"))?,
            "strata pre",
        );
        assert_bit_exact(
            &md0,
            &b_f32.forward_decode_token(tok0, Some("sf"))?,
            "strata d0",
        );
        assert_bit_exact(
            &md1,
            &b_f32.forward_decode_token(tok1, Some("sf"))?,
            "strata d1",
        );

        let b_q8 = make(WireActivationDType::Auto, RingTransportMode::Auto)?;
        assert_eq!(b_q8.resolved_activation_dtype(), ActivationDType::Q8_0);
        assert!(
            cosine_sim(&mp, &b_q8.forward_prefill_tokens(&prompt_ids, Some("sq"))?)
                > MIN_QUANT_COSINE
        );
        assert!(cosine_sim(&md0, &b_q8.forward_decode_token(tok0, Some("sq"))?) > MIN_QUANT_COSINE);
        Ok((b_f32.ring_telemetry(), b_q8.ring_telemetry()))
    })
    .await??;

    for s in [t_f32, t_q8] {
        assert!(s.direct_return_frames >= 4);
        assert_eq!(s.ws_chained_result_frames, 0);
        assert_eq!(s.http_fallback_requests, 0);
    }
    let total = t_f32.direct_return_frames + t_q8.direct_return_frames;
    for w in workers.iter().take(TWENTY_PHONES - 1) {
        assert_eq!(w.one_way(), total);
        assert_eq!(w.reverse_relays(), 0);
    }
    assert_eq!(workers[TWENTY_PHONES - 1].tail_deliveries(), total);
    Ok(())
}

/// Asserts SSRF `return_ws_url` targets are rejected and the local canary is never dialled.
async fn assert_ssrf_return_urls_rejected(
    pool: &BinaryRingWsPool,
    w0_peer: &WsPeerTarget<'_>,
    head_addr: SocketAddr,
    payload: &[u8],
) -> TestResult {
    let canary = TcpListener::bind("127.0.0.1:0").await?;
    let canary_addr = canary.local_addr()?;
    let canary_hit = Arc::new(AtomicBool::new(false));
    let hit_c = Arc::clone(&canary_hit);
    let canary_task = tokio::spawn(async move {
        match canary.accept().await {
            Ok((_s, _a)) => hit_c.store(true, Ordering::SeqCst),
            Err(err) => tracing::trace!(error = %err, "canary listener closed"),
        }
    });
    for (i, (evil, code)) in [
        (
            format!("ws://198.51.100.77:9000{LAYER_RANGE_RETURN_PATH}"),
            403_u16,
        ),
        (
            format!("ws://{canary_addr}{LAYER_RANGE_RETURN_PATH}"),
            403_u16,
        ),
        (format!("ws://{head_addr}/v1/admin"), 400_u16),
    ]
    .into_iter()
    .enumerate()
    {
        let rid = 0xBAD0_u128 + (i as u128);
        let f = LayerRangeBinaryForwardFrame {
            request_id: rid,
            ring_depth: 0,
            dtype: ActivationDType::F32,
            origin_start_layer: 0,
            start_layer: 0,
            end_layer: 1,
            seq_pos: 0,
            batch_tokens: 1,
            hidden_size: u32::try_from(MODEL_HIDDEN)?,
            session_id: Some("ssrf".to_owned()),
            tokens: None,
            downstream_hops: Vec::new(),
            direct_return: Some(DirectReturnTarget {
                return_ws_url: evil,
                bearer_token: None,
                return_ticket: 77,
            }),
            control: flm_runtime::ring_stream::RingFrameControl::default(),
            stage_telemetry: flm_runtime::ring_stream::RingStageTelemetry::default(),
            payload: payload.to_vec(),
        }
        .encode()?;
        let r = pool
            .request_multiplexed(w0_peer, rid, f, Duration::from_secs(5))
            .await;
        assert!(
            matches!(r, Err(RingStreamError::PeerError { status_code, .. }) if status_code == code)
        );
    }
    assert!(!canary_hit.load(Ordering::SeqCst));
    canary_task.abort();
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_twenty_phone_binary_direct_return_security_and_fallbacks() -> TestResult {
    let (model, policy) = build_twenty_layer_model()?;
    let prompt = [5_u32, 12, 23, 34];
    let (mono_prefill, _, _) = monolithic_ref(&model, &prompt, 1)?;

    let phone0 = LiveRingNode::spawn_phone0(RING_BEARER).await?;
    let head_ret = phone0
        .state
        .direct_return_endpoint(Some(RING_BEARER.to_owned()))?;
    let workers =
        spawn_twenty_workers(&model, &policy, Some(&phone0.base_url()), Some(RING_BEARER)).await?;
    let urls: Vec<String> = workers.iter().map(LiveRingNode::base_url).collect();
    let pool = BinaryRingWsPool::new();
    let w0_ws = http_to_ws_endpoint(&urls[0], LAYER_RANGE_STREAM_PATH)?;

    // (a) Unauthenticated upgrade rejected with 401.
    for u in [&w0_ws, head_ret.return_ws_url()] {
        let r = pool
            .send_one_way(&WsPeerTarget::new(u, None), vec![0])
            .await;
        assert!(matches!(
            r,
            Err(RingStreamError::UpgradeRejected { status: 401, .. })
        ));
    }

    // (b) Forged `return_ticket` rejected with 403 without evicting legitimate waiter.
    let (tgt, mut guard) = head_ret.issue_target(0x00CA_FE01)?;
    let ret_peer = WsPeerTarget::new(&tgt.return_ws_url, Some(RING_BEARER));
    let mk_res = |ticket: u128, val: f32| {
        LayerRangeBinaryResultFrame {
            request_id: 0x00CA_FE01,
            return_ticket: ticket,
            dtype: ActivationDType::F32,
            start_layer: 0,
            end_layer: 20,
            batch_tokens: 1,
            hidden_size: 1,
            device: 19,
            payload: val.to_le_bytes().to_vec(),
        }
        .encode()
    };
    let bad_t = pool
        .request_multiplexed(
            &ret_peer,
            0x00CA_FE01,
            mk_res(tgt.return_ticket ^ 1, 9.0)?,
            Duration::from_secs(5),
        )
        .await;
    assert!(matches!(
        bad_t,
        Err(RingStreamError::PeerError {
            status_code: 403,
            ..
        })
    ));
    assert_eq!(phone0.state.direct_return_registry.rejected_tickets(), 1);
    let good_bytes = mk_res(tgt.return_ticket, 3.0)?;
    pool.send_one_way(&ret_peer, good_bytes.clone()).await?;
    assert_eq!(guard.recv().await?, good_bytes);

    // (c) SSRF `return_ws_url` rejected (3rd-party IP, local canary port, bad path); canary untouched!
    let mut payload = Vec::new();
    ActivationDType::F32.encode(&vec![0.1_f32; MODEL_HIDDEN], &mut payload);
    let w0_peer = WsPeerTarget::new(&w0_ws, Some(RING_BEARER));
    assert_ssrf_return_urls_rejected(&pool, &w0_peer, phone0.addr, &payload).await?;

    // (d) Mid-ring unregistered neighbor (`Phone 2 -> Phone 9`) sends 403 straight to `Phone 0`!
    let (mid_tgt, mid_guard) = head_ret.issue_target(0x00BE_EF04)?;
    let hop = |idx: usize| RingHopSpec {
        endpoint: urls[idx].clone(),
        start_layer: idx,
        end_layer: idx + 1,
        dtype: ActivationDType::F32,
        bearer_token: Some(RING_BEARER.to_owned()),
    };
    let rogue = LayerRangeBinaryForwardFrame {
        request_id: 0x00BE_EF04,
        ring_depth: 0,
        dtype: ActivationDType::F32,
        origin_start_layer: 0,
        start_layer: 0,
        end_layer: 1,
        seq_pos: 0,
        batch_tokens: 1,
        hidden_size: u32::try_from(MODEL_HIDDEN)?,
        session_id: Some("rogue".to_owned()),
        tokens: None,
        downstream_hops: vec![hop(1), hop(2), hop(9)],
        direct_return: Some(mid_tgt),
        control: flm_runtime::ring_stream::RingFrameControl::default(),
        stage_telemetry: flm_runtime::ring_stream::RingStageTelemetry::default(),
        payload,
    }
    .encode()?;
    let mid_err = pool
        .send_one_way_await_return(&w0_peer, rogue, mid_guard, Duration::from_secs(5))
        .await;
    assert!(matches!(
        mid_err,
        Err(RingStreamError::PeerError {
            status_code: 403,
            ..
        })
    ));

    // (e) `BinaryChain` (no return URL) succeeds across all 20 phones with 0 HTTP fallbacks!
    workers.iter().for_each(LiveRingNode::reset_counters);
    let chain_tel = Arc::new(BinaryRingTelemetry::new());
    let chain_tel_c = Arc::clone(&chain_tel);
    let model_e = Arc::clone(&model);
    let mp_c = mono_prefill.clone();
    tokio::task::spawn_blocking(move || -> TestResult {
        let mut chain_pipe = build_authed_pipeline(
            model_e,
            &urls,
            ActivationDType::F32,
            RingTransportMode::BinaryChain,
            None,
            &chain_tel_c,
            "chain-20",
        )?;
        let mut out = vec![0.0_f32; MODEL_VOCAB];
        chain_pipe.forward(&prompt, &mut out)?;
        assert_bit_exact(&mp_c, &out, "BinaryChain 20-phone F32");
        Ok(())
    })
    .await??;
    assert_eq!(chain_tel.snapshot().ws_chained_result_frames, 1);
    assert_eq!(chain_tel.snapshot().http_fallback_requests, 0);
    assert_eq!(workers[1].reverse_relays(), 1);
    assert_eq!(workers[TWENTY_PHONES - 1].tail_deliveries(), 0);

    // (f) Clean `Auto -> Http` fallback when worker exposes only `POST /v1/flm/layer-range/forward`.
    let full_range = LayerRange {
        start: 0,
        end: TWENTY_PHONES,
        device: 0,
    };
    let http_exec = Arc::new(
        LocalLayerRangeExecutor::new(Arc::clone(&model), full_range, policy.clone())?
            .with_cpu_only(),
    );
    let http_app = Router::new()
        .route(LAYER_RANGE_FORWARD_PATH, post(handle_layer_range_forward))
        .with_state(Arc::new(AppState::new(
            Arc::new(LayerRangeServingBackend::new(
                Arc::new(MockBackend::new("ring-worker")),
                http_exec,
            )),
            ServeConfig::default(),
        )));
    let hl = TcpListener::bind("127.0.0.1:0").await?;
    let ha = hl.local_addr()?;
    let htask = tokio::spawn(async move {
        if let Err(err) = axum::serve(hl, http_app).await {
            tracing::debug!(error = %err, "http-only server stopped");
        }
    });
    let fb_tel = Arc::new(BinaryRingTelemetry::new());
    let fb_tel_c = Arc::clone(&fb_tel);
    let fb_cfg = PlacementConfig {
        routing_mode: ClusterRoutingMode::LayerRangePipeline,
        topology: PipelineTopology::Ring,
        ring_transport: RingTransportMode::Auto,
        peers: vec![peer_entry(
            "http-only",
            &format!("http://{ha}"),
            Some(LayerRangeSpec {
                start: 0,
                end: TWENTY_PHONES,
            }),
        )],
        ..PlacementConfig::default()
    };
    tokio::task::spawn_blocking(move || -> TestResult {
        let mut fb_pipe = build_layer_range_pipeline_with_return(
            model,
            &policy,
            &fb_cfg,
            Some(ActivationDType::F32),
            Some(&head_ret),
            Some(fb_tel_c),
        )?;
        let mut out = vec![0.0_f32; MODEL_VOCAB];
        fb_pipe.forward(&prompt, &mut out)?;
        assert_bit_exact(&mono_prefill, &out, "Auto -> Http fallback");
        Ok(())
    })
    .await??;
    assert_eq!(fb_tel.snapshot().http_fallback_requests, 1);
    assert_eq!(fb_tel.snapshot().direct_return_frames, 0);
    htask.abort();
    Ok(())
}
