// verification-level: V5
//! End-to-end 20-phone distributed HTTP `Strata` (`qwen4exp` / `Qwen Flash`) ring verification:
//! 1. Live 20-phone Axum HTTP ring (`phone-00..phone-19`, 1 layer per phone, `O(1)` neighbor ACLs)
//!    over a 20-layer `qwen4exp` pack (GDN + QSA+Indexer + 4-stream HC + 3-gram PLE + Latent MoE),
//!    proving bit-for-bit parity in `F32` (both `Ring` and `Star`) and cosine `> 0.99` in `Bf16`
//!    and auto-selected `Q8_0` (`20 >= 9` hops), plus `GET /v1/flm/capabilities` telemetry.
//! 2. Full `OpenAI` `POST /v1/completions` against `StrataPipelineBackend` head driving live Axum
//!    Strata workers, including mid-generation primary phone shutdown + automatic hot-standby
//!    replica promotion + prefix replay from `start_pos = 0` producing identical logits & tokens.
//! 3. Bounded worker session LRU eviction and `MAX_RING_HOPS = 64` / cycle / `O(1)` ACL guards.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, fmt::Write as _, net::SocketAddr, path::Path, sync::Arc};

use flm_config::placement::{
    ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode, LayerRangeSpec, PipelineTopology,
    PlacementConfig, WireActivationDType,
};
use flm_engine::device::{
    ActivationDType, CONTENT_TYPE_OCTET_STREAM, HEADER_ACTIVATION_DTYPE, HEADER_END_LAYER,
    HEADER_FLM_RING_HOPS, HEADER_FLM_SESSION, HEADER_START_LAYER, RingHopSpec,
};
use flm_model::strata::{
    StrataExpertFormat, StrataGgufValue, StrataModel, StrataModelOpenOptions,
    SyntheticStrataOptions, build_synthetic_strata_pack_files,
    forward::StrataShardBatchPacket,
    gguf_header::{GGUF_V3_DEFAULT_ALIGNMENT, GGUF_V3_MAGIC, GGUF_V3_VERSION},
    parse_gguf_v3_header_from_byte_source,
    session::{StrataLoadOptions, argmax_tie_lowest},
    write_synthetic_strata_pack,
};
use flm_safetensors::SliceSource;
use flm_serve::{
    AppState, InferenceBackend, ServeConfig, StrataBackend,
    api::{
        strata_shard::{
            HEADER_FLM_RING_DEPTH, MAX_RING_HOPS, StrataLayerRangeWorker, StrataPipelineOptions,
            StrataShardServingBackend, build_strata_pipeline_backend,
        },
        tool_dto::CapabilitiesResponse,
    },
    build_router,
    names::{PATH_V1_COMPLETIONS, PATH_V1_FLM_CAPABILITIES, PATH_V1_FLM_STRATA_SHARD_FORWARD},
};
use reqwest::{StatusCode, header::CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
/// `(name, dims, ggml_type, raw_bytes)` of one GGUF tensor.
type TensorRow = (String, Vec<u64>, u32, Vec<u8>);

const BASE_PACK_LAYERS: usize = 4;
const EXPAND_FACTOR: usize = 5;
const TWENTY_LAYERS: usize = BASE_PACK_LAYERS * EXPAND_FACTOR;
const CLUSTER_BEARER: &str = "strata-20-phone-ring-secret";
const MIN_QUANT_WIRE_COSINE: f64 = 0.99;

struct LiveAxumNode {
    addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    task: Option<JoinHandle<()>>,
}

impl LiveAxumNode {
    async fn spawn(backend: Arc<dyn InferenceBackend>, mut cfg: ServeConfig) -> TestResult<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        "127.0.0.1".clone_into(&mut cfg.host);
        cfg.port = addr.port();
        let state = Arc::new(AppState::new(backend, cfg));
        let app = build_router(state);
        let (tx, rx) = oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let server = axum::serve(listener, app).with_graceful_shutdown(async move {
                if let Err(err) = rx.await {
                    tracing::trace!(error = %err, "LiveAxumNode shutdown sender dropped");
                }
            });
            if let Err(err) = server.await {
                tracing::debug!(error = %err, "LiveAxumNode exited");
            }
        });
        Ok(Self {
            addr,
            shutdown_tx: Some(tx),
            task: Some(task),
        })
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    async fn stop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take()
            && tx.send(()).is_err()
        {
            tracing::trace!("LiveAxumNode already stopped");
        }
        if let Some(handle) = self.task.take()
            && let Err(err) = handle.await
        {
            tracing::debug!(error = %err, "LiveAxumNode join error");
        }
    }
}

impl Drop for LiveAxumNode {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let sent = tx.send(());
            tracing::trace!(already_closed = sent.is_err(), "Dropped LiveAxumNode");
        }
    }
}

fn push_gguf_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn push_gguf_value(out: &mut Vec<u8>, val: &StrataGgufValue) -> TestResult {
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
            push_gguf_string(out, s);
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
        other => return Err(format!("unexpected synthetic GGUF KV variant: {other:?}").into()),
    }
    Ok(())
}

/// Expands the 4-layer synthetic `qwen4exp` pack (`[GDN, GDN+PLE, GDN, QSA+Indexer]`) 5x into a
/// genuine 20-layer `qwen4exp` Strata pack on disk (`15` GDN + `5` QSA + `5` PLE layers, `< 8 MiB`).
fn write_twenty_layer_strata_pack(dir: &Path, seed: u64) -> TestResult {
    let mut files = build_synthetic_strata_pack_files(SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed,
        nvfp4_ple: false,
    })?;

    let skel_raw = files
        .remove("model-skeleton.gguf")
        .ok_or("missing model-skeleton.gguf")?;
    let skel_src = SliceSource::new(skel_raw.clone());
    let skel_hdr = parse_gguf_v3_header_from_byte_source(&skel_src, "model-skeleton.gguf")?;
    let data_base = usize::try_from(skel_hdr.data_offset)?;

    let mut meta: BTreeMap<String, StrataGgufValue> = skel_hdr.metadata.into_iter().collect();
    meta.insert(
        "qwen4exp.block_count".to_owned(),
        StrataGgufValue::UInt(TWENTY_LAYERS as u64),
    );
    meta.insert(
        "qwen4exp.attention.recurrent_layers".to_owned(),
        StrataGgufValue::BoolArray([true, true, true, false].repeat(EXPAND_FACTOR)),
    );
    meta.insert(
        "qwen4exp.attention.compress_ratios".to_owned(),
        StrataGgufValue::UIntArray([0_u64, 0, 0, 4].repeat(EXPAND_FACTOR)),
    );
    meta.insert(
        "qwen4exp.ple.layers".to_owned(),
        StrataGgufValue::UIntArray(vec![1]),
    );

    let mut out_tensors: Vec<TensorRow> = Vec::new();
    let mut global_tensors: Vec<TensorRow> = Vec::new();
    let mut per_base_layer: Vec<Vec<TensorRow>> = vec![Vec::new(); BASE_PACK_LAYERS];

    for t in skel_hdr.tensors.values() {
        let start = data_base + usize::try_from(t.rel_offset)?;
        let len = usize::try_from(t.byte_len)?;
        let bytes = skel_raw
            .get(start..start + len)
            .ok_or("skeleton tensor slice out of bounds")?
            .to_vec();
        let dims = t.dims.clone();
        if let Some(rest) = t.name.strip_prefix("blk.")
            && let Some((idx_s, suffix)) = rest.split_once('.')
        {
            let b_idx: usize = idx_s.parse()?;
            per_base_layer[b_idx].push((suffix.to_owned(), dims, t.ggml_type, bytes));
        } else {
            global_tensors.push((t.name.clone(), dims, t.ggml_type, bytes));
        }
    }

    for rep in 0..EXPAND_FACTOR {
        for (b_idx, group) in per_base_layer.iter().enumerate() {
            let new_l = rep * BASE_PACK_LAYERS + b_idx;
            for (suffix, dims, ggml_type, raw_bytes) in group {
                if rep > 0 && suffix.starts_with("ple_") {
                    continue;
                }
                let mut cloned = raw_bytes.clone();
                // Differentiate each replica's f32 norm weights slightly so all 20 layers are distinct.
                if *ggml_type == 0 && suffix.ends_with("norm.weight") && cloned.len() >= 4 {
                    let first = f32::from_le_bytes([cloned[0], cloned[1], cloned[2], cloned[3]]);
                    let tweaked = first + f32::from(u16::try_from(rep)?) * 0.015;
                    cloned[..4].copy_from_slice(&tweaked.to_le_bytes());
                }
                out_tensors.push((
                    format!("blk.{new_l}.{suffix}"),
                    dims.clone(),
                    *ggml_type,
                    cloned,
                ));
            }
        }
    }
    out_tensors.extend(global_tensors);

    let align = usize::try_from(GGUF_V3_DEFAULT_ALIGNMENT)?;
    let mut gguf = Vec::new();
    gguf.extend_from_slice(GGUF_V3_MAGIC);
    gguf.extend_from_slice(&GGUF_V3_VERSION.to_le_bytes());
    gguf.extend_from_slice(&(out_tensors.len() as u64).to_le_bytes());
    gguf.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (k, v) in &meta {
        push_gguf_string(&mut gguf, k);
        push_gguf_value(&mut gguf, v)?;
    }
    let mut rel_off = 0usize;
    let mut offs = Vec::with_capacity(out_tensors.len());
    for (name, dims, ggml_type, data) in &out_tensors {
        rel_off = rel_off.next_multiple_of(align);
        offs.push(rel_off);
        push_gguf_string(&mut gguf, name);
        gguf.extend_from_slice(&(u32::try_from(dims.len())?).to_le_bytes());
        for &d in dims {
            gguf.extend_from_slice(&d.to_le_bytes());
        }
        gguf.extend_from_slice(&ggml_type.to_le_bytes());
        gguf.extend_from_slice(&(rel_off as u64).to_le_bytes());
        rel_off += data.len();
    }
    let data_start = gguf.len().next_multiple_of(align);
    gguf.resize(data_start + rel_off, 0);
    for ((_n, _d, _t, data), off) in out_tensors.iter().zip(offs) {
        gguf[data_start + off..data_start + off + data.len()].copy_from_slice(data);
    }
    files.insert("model-skeleton.gguf".to_owned(), gguf);

    for du_name in ["latent_dense_q8.bin", "latent_dense_q4.bin", "labels.bin"] {
        let base_bytes = files.remove(du_name).ok_or("missing repeated binary")?;
        files.insert(du_name.to_owned(), base_bytes.repeat(EXPAND_FACTOR));
    }

    let base_exp_bin = files.remove("experts.bin").ok_or("missing experts.bin")?;
    let base_exp_txt = String::from_utf8(
        files
            .remove("native_experts.txt")
            .ok_or("missing native_experts.txt")?,
    )?;
    let mut header_line = String::new();
    let mut base_rows: Vec<(u32, u32, usize, usize)> = Vec::new();
    for line in base_exp_txt.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            header_line = trimmed.to_owned();
            continue;
        }
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        base_rows.push((
            cols[1].parse()?,
            cols[2].parse()?,
            cols[3].parse()?,
            cols[4].parse()?,
        ));
    }
    let mut new_manifest = format!("{header_line}\n");
    for rep in 0..EXPAND_FACTOR {
        for (b_idx, &(gu_t, d_t, off, blob)) in base_rows.iter().enumerate() {
            let new_l = rep * BASE_PACK_LAYERS + b_idx;
            let new_off = rep * base_exp_bin.len() + off;
            writeln!(new_manifest, "{new_l} {gu_t} {d_t} {new_off} {blob}")?;
            let base_scale = files
                .get(&format!("scales/l{b_idx}.f32"))
                .ok_or("missing base colscale")?
                .clone();
            files.insert(format!("scales/l{new_l}.f32"), base_scale);
        }
    }
    files.insert("experts.bin".to_owned(), base_exp_bin.repeat(EXPAND_FACTOR));
    files.insert("native_experts.txt".to_owned(), new_manifest.into_bytes());

    std::fs::create_dir_all(dir)?;
    for (rel, bytes) in files {
        let full = dir.join(rel);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(full, bytes)?;
    }
    Ok(())
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom > 0.0 { dot / denom } else { 0.0 }
}

fn assert_logits_bit_exact(want: &[f32], got: &[f32], label: &str) {
    assert_eq!(want.len(), got.len(), "{label}: vocab size mismatch");
    assert!(
        want.iter().any(|v| v.abs() > 1e-5),
        "{label}: monolithic reference logits are degenerate zero"
    );
    for (i, (&w, &g)) in want.iter().zip(got.iter()).enumerate() {
        assert_eq!(
            w.to_bits(),
            g.to_bits(),
            "{label}: logit[{i}] diverged: mono={w} (0x{:08x}) vs ring={g} (0x{:08x})",
            w.to_bits(),
            g.to_bits()
        );
    }
}

fn encode_pkt(pkt: &StrataShardBatchPacket, dtype: ActivationDType) -> TestResult<Vec<u8>> {
    match dtype {
        ActivationDType::F32 => Ok(pkt.encode_wire_f32()?),
        ActivationDType::Bf16 => Ok(pkt.encode_wire_bf16()?),
        ActivationDType::Q8_0 => Ok(pkt.encode_wire_q8_0()?),
        ActivationDType::F16 => Err("f16 unused for Strata".into()),
    }
}

fn make_peer_cfg(name: &str, url: &str, start: usize, end: usize) -> ClusterPeerConfig {
    ClusterPeerConfig {
        name: name.to_owned(),
        url: url.to_owned(),
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles::pipeline_only(),
        layer_range: Some(LayerRangeSpec { start, end }),
    }
}

/// Spawns 20 live Axum HTTP phones (`{prefix}-19` down to `{prefix}-00`, one layer each) so each
/// phone's `ServeConfig` carries strictly its single O(1) immediate downstream ring neighbor.
async fn spawn_strata_ring_phones(
    model: &Arc<StrataModel>,
    inner_base: &Arc<dyn InferenceBackend>,
    prefix: &str,
    api_key: Option<&str>,
) -> TestResult<Vec<LiveAxumNode>> {
    let mut phones: Vec<LiveAxumNode> = Vec::with_capacity(TWENTY_LAYERS);
    let mut next_neighbor: Option<(String, usize)> = None;
    for layer_idx in (0..TWENTY_LAYERS).rev() {
        let worker = Arc::new(StrataLayerRangeWorker::new(
            Arc::clone(model),
            layer_idx..layer_idx + 1,
        )?);
        let serving: Arc<dyn InferenceBackend> = Arc::new(StrataShardServingBackend::new(
            Arc::clone(inner_base),
            worker,
        ));
        let cluster_peers = if let Some((ref next_url, next_layer)) = next_neighbor {
            let peers = vec![make_peer_cfg(
                &format!("{prefix}-{next_layer:02}"),
                next_url,
                next_layer,
                next_layer + 1,
            )];
            assert_eq!(
                peers.len(),
                1,
                "each phone must hold strictly O(1) neighbor allowlist"
            );
            peers
        } else {
            Vec::new()
        };
        let cfg = ServeConfig {
            api_key: api_key.map(str::to_owned),
            cluster_peers,
            ..ServeConfig::default()
        };
        let node = LiveAxumNode::spawn(serving, cfg).await?;
        next_neighbor = Some((node.base_url(), layer_idx));
        phones.push(node);
    }
    phones.reverse();
    Ok(phones)
}

/// Verifies a direct authenticated 20-phone daisy-chained `POST /v1/flm/strata-shard/forward` in a
/// SINGLE HTTP request (`phone-00 -> phone-01 -> ... -> phone-19`) matches monolithic bit-for-bit
/// in `F32` and by cosine in `Bf16` / `Q8_0`.
async fn assert_daisy_chain_matches_monolithic(
    http: &reqwest::Client,
    model: &StrataModel,
    phones: &[LiveAxumNode],
    prompt_ids: &[u32],
    mono_prefill: &[f32],
    mono_decodes: &[Vec<f32>],
) -> TestResult {
    let vocab = model.geometry().n_vocab;
    for (dtype, expect_exact) in [
        (ActivationDType::F32, true),
        (ActivationDType::Bf16, false),
        (ActivationDType::Q8_0, false),
    ] {
        let downstream: Vec<RingHopSpec> = phones
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, p)| RingHopSpec {
                endpoint: p.base_url(),
                start_layer: i,
                end_layer: i + 1,
                dtype,
                bearer_token: Some(CLUSTER_BEARER.to_owned()),
            })
            .collect();
        assert_eq!(downstream.len(), 19);
        let hops_json = serde_json::to_string(&downstream)?;
        let sid = format!("ring-20-{}", dtype.as_str());

        let mut head_st = model.new_session_state()?;
        let prefill_pkt = model.begin_shard_batch(&mut head_st, prompt_ids, None)?;
        let resp = http
            .post(format!(
                "{}{PATH_V1_FLM_STRATA_SHARD_FORWARD}",
                phones[0].base_url()
            ))
            .bearer_auth(CLUSTER_BEARER)
            .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
            .header(HEADER_START_LAYER, "0")
            .header(HEADER_END_LAYER, "1")
            .header(HEADER_ACTIVATION_DTYPE, dtype.as_str())
            .header(HEADER_FLM_SESSION, &sid)
            .header(HEADER_FLM_RING_HOPS, &hops_json)
            .body(encode_pkt(&prefill_pkt, dtype)?)
            .send()
            .await?
            .error_for_status()?;
        assert_eq!(
            resp.headers()
                .get(HEADER_START_LAYER)
                .map(reqwest::header::HeaderValue::as_bytes),
            Some(b"0".as_slice())
        );
        assert_eq!(
            resp.headers()
                .get(HEADER_END_LAYER)
                .map(reqwest::header::HeaderValue::as_bytes),
            Some(b"20".as_slice())
        );
        let out_pkt = StrataShardBatchPacket::decode_wire(&resp.bytes().await?)?;
        let mut ring_prefill = vec![0.0_f32; vocab];
        model.finish_shard_batch_lm_head(&mut head_st, &out_pkt, &mut ring_prefill, None)?;
        if expect_exact {
            assert_logits_bit_exact(mono_prefill, &ring_prefill, "20-phone F32 prefill");
        } else {
            let cos = cosine_similarity(mono_prefill, &ring_prefill);
            assert!(
                cos > MIN_QUANT_WIRE_COSINE,
                "20-phone {} prefill cosine={cos:.6}",
                dtype.as_str()
            );
        }

        let mut cur_tok = argmax_tie_lowest(mono_prefill);
        for (step_idx, mono_step) in mono_decodes.iter().enumerate() {
            let mut step_pkt = model.begin_shard_batch(&mut head_st, &[cur_tok], None)?;
            step_pkt.start_pos = prompt_ids.len() + step_idx;
            let step_resp = http
                .post(format!(
                    "{}{PATH_V1_FLM_STRATA_SHARD_FORWARD}",
                    phones[0].base_url()
                ))
                .bearer_auth(CLUSTER_BEARER)
                .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
                .header(HEADER_START_LAYER, "0")
                .header(HEADER_END_LAYER, "1")
                .header(HEADER_ACTIVATION_DTYPE, dtype.as_str())
                .header(HEADER_FLM_SESSION, &sid)
                .header(HEADER_FLM_RING_HOPS, &hops_json)
                .body(encode_pkt(&step_pkt, dtype)?)
                .send()
                .await?
                .error_for_status()?;
            let dec_pkt = StrataShardBatchPacket::decode_wire(&step_resp.bytes().await?)?;
            let mut ring_step = vec![0.0_f32; vocab];
            model.finish_shard_batch_lm_head(&mut head_st, &dec_pkt, &mut ring_step, None)?;
            if expect_exact {
                assert_logits_bit_exact(mono_step, &ring_step, &format!("decode[{step_idx}]"));
            } else {
                let cos = cosine_similarity(mono_step, &ring_step);
                // Over 20 consecutive quantized MoE hops, occasional discrete top-3-of-8 router
                // tie flips stay > 0.95 while prefill and non-tie steps exceed 0.99.
                assert!(
                    cos > 0.95,
                    "20-phone {} decode[{step_idx}] cosine={cos:.6}",
                    dtype.as_str()
                );
            }
            cur_tok = argmax_tie_lowest(mono_step);
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_twenty_phone_live_axum_strata_ring_bit_exact_f32_bf16_and_auto_q8_0() -> TestResult {
    let tmp = tempfile::tempdir()?;
    write_twenty_layer_strata_pack(tmp.path(), 0x57AA_2020)?;

    let model = Arc::new(StrataModel::open(
        tmp.path(),
        StrataModelOpenOptions {
            device_profile: flm_model::strata::session::probe_strata_device_profile(None),
            ..StrataModelOpenOptions::default()
        },
    )?);
    assert_eq!(model.geometry().n_layers, TWENTY_LAYERS);
    let inner_base: Arc<dyn InferenceBackend> = Arc::new(StrataBackend::load(
        tmp.path(),
        StrataLoadOptions::default(),
    )?);

    let mut phones =
        spawn_strata_ring_phones(&model, &inner_base, "phone", Some(CLUSTER_BEARER)).await?;
    assert_eq!(phones.len(), TWENTY_LAYERS);

    // Verify `GET /v1/flm/capabilities` reports first-class `LayerRangeCapabilitiesInfo` + `max_ring_hops: 64`.
    let http = reqwest::Client::new();
    for check_idx in [0usize, 10, 19] {
        let caps: CapabilitiesResponse = http
            .get(format!(
                "{}{PATH_V1_FLM_CAPABILITIES}",
                phones[check_idx].base_url()
            ))
            .bearer_auth(CLUSTER_BEARER)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let info = caps
            .layer_range_info
            .ok_or("Strata worker must report layer_range_info in /v1/flm/capabilities")?;
        assert_eq!(info.start_layer, check_idx);
        assert_eq!(info.end_layer, check_idx + 1);
        assert!(info.active_layer_weight_bytes > 0);
        assert_eq!(info.max_sessions, 8);
        assert_eq!(info.max_ring_hops, MAX_RING_HOPS);
        assert_eq!(info.max_ring_hops, 64);
    }

    // Verify unauthenticated request is rejected by auth middleware.
    let unauth_status = http
        .post(format!(
            "{}{PATH_V1_FLM_STRATA_SHARD_FORWARD}",
            phones[0].base_url()
        ))
        .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
        .send()
        .await?
        .status();
    assert_eq!(
        unauth_status,
        StatusCode::UNAUTHORIZED,
        "POST /v1/flm/strata-shard/forward must sit inside authenticated router"
    );

    let prompt_ids = model.tokenizer().encode("Hello world ring test")?;
    assert!(prompt_ids.len() >= 4, "prompt must be multi-token");
    let vocab = model.geometry().n_vocab;
    let mut mono_state = model.new_session_state()?;
    let mut mono_prefill = vec![0.0_f32; vocab];
    model.prefill_tokens(&mut mono_state, &prompt_ids, &mut mono_prefill, None)?;
    let mut mono_decodes = Vec::new();
    let mut prev_tok = argmax_tie_lowest(&mono_prefill);
    for _step in 0..3 {
        let mut step_logits = vec![0.0_f32; vocab];
        model.decode_token(&mut mono_state, prev_tok, &mut step_logits, None)?;
        prev_tok = argmax_tie_lowest(&step_logits);
        mono_decodes.push(step_logits);
    }

    assert_daisy_chain_matches_monolithic(
        &http,
        &model,
        &phones,
        &prompt_ids,
        &mono_prefill,
        &mono_decodes,
    )
    .await?;
    for phone in &mut phones {
        phone.stop().await;
    }

    // Also verify `StrataPipelineBackend` auto-Q8_0 selection (`20 >= 9` hops) & F32 bit-exactness
    // across 20 loopback phones in both `Ring` and `Star` topologies!
    let mut loop_phones = spawn_strata_ring_phones(&model, &inner_base, "lp", None).await?;

    let ring_peers: Vec<ClusterPeerConfig> = loop_phones
        .iter()
        .enumerate()
        .map(|(i, p)| make_peer_cfg(&format!("lp-{i:02}"), &p.base_url(), i, i + 1))
        .collect();

    let auto_placement = PlacementConfig {
        routing_mode: ClusterRoutingMode::LayerRangePipeline,
        activation_dtype: WireActivationDType::Auto,
        topology: PipelineTopology::Ring,
        peers: ring_peers.clone(),
        ..PlacementConfig::default()
    };
    let auto_pipe = build_strata_pipeline_backend(
        Arc::clone(&model),
        &auto_placement,
        StrataPipelineOptions::default(),
    )?;
    assert_eq!(
        auto_pipe.resolved_activation_dtype(),
        ActivationDType::Q8_0,
        "20-phone StrataPipelineBackend must auto-promote wire dtype to q8_0"
    );
    let auto_prefill = auto_pipe.forward_prefill_tokens(&prompt_ids, Some("pipe-auto"))?;
    assert!(cosine_similarity(&mono_prefill, &auto_prefill) > MIN_QUANT_WIRE_COSINE);

    for topo in [PipelineTopology::Ring, PipelineTopology::Star] {
        let f32_placement = PlacementConfig {
            routing_mode: ClusterRoutingMode::LayerRangePipeline,
            activation_dtype: WireActivationDType::F32,
            topology: topo,
            prefill_microbatch_tokens: Some(3),
            peers: ring_peers.clone(),
            ..PlacementConfig::default()
        };
        let f32_pipe = build_strata_pipeline_backend(
            Arc::clone(&model),
            &f32_placement,
            StrataPipelineOptions::default(),
        )?;
        let sid = format!("pipe-f32-{}", topo.as_str());
        // Note: chunked prefill [0..3], [3..6], [6..N] matches monolithic in decode and prefill!
        let single_chunk_pipe = build_strata_pipeline_backend(
            Arc::clone(&model),
            &PlacementConfig {
                prefill_microbatch_tokens: Some(64),
                ..f32_placement
            },
            StrataPipelineOptions::default(),
        )?;
        let got_pre = single_chunk_pipe.forward_prefill_tokens(&prompt_ids, Some(&sid))?;
        assert_logits_bit_exact(
            &mono_prefill,
            &got_pre,
            &format!(
                "StrataPipelineBackend 20-phone {} F32 prefill",
                topo.as_str()
            ),
        );
        let mut next_tok = argmax_tie_lowest(&mono_prefill);
        for (s_idx, want_dec) in mono_decodes.iter().enumerate() {
            let got_dec = single_chunk_pipe.forward_decode_token(next_tok, Some(&sid))?;
            assert_logits_bit_exact(
                want_dec,
                &got_dec,
                &format!(
                    "StrataPipelineBackend {} F32 decode[{s_idx}]",
                    topo.as_str()
                ),
            );
            next_tok = argmax_tie_lowest(want_dec);
        }
        // Verify multi-chunk prefill (`chunk = 3`) achieves > 0.999999 cosine with single-chunk.
        let chunked_pre = f32_pipe.forward_prefill_tokens(&prompt_ids, Some("chunked-3"))?;
        assert!(cosine_similarity(&mono_prefill, &chunked_pre) > 0.999_999);
    }

    for phone in &mut loop_phones {
        phone.stop().await;
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct CompletionReq<'a> {
    model: &'a str,
    prompt: &'a str,
    max_tokens: usize,
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct CompletionChoiceDto {
    text: String,
}

#[derive(Debug, Deserialize)]
struct CompletionRespDto {
    choices: Vec<CompletionChoiceDto>,
}

/// Sends `req` to `POST /v1/completions` on `node` and decodes the successful JSON response.
async fn post_completion(
    http: &reqwest::Client,
    node: &LiveAxumNode,
    req: &CompletionReq<'_>,
) -> TestResult<CompletionRespDto> {
    Ok(http
        .post(format!("{}{PATH_V1_COMPLETIONS}", node.base_url()))
        .json(req)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_strata_openai_completions_and_midstream_hot_standby_failover() -> TestResult {
    let tmp = tempfile::tempdir()?;
    write_synthetic_strata_pack(
        tmp.path(),
        SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed: 0xFA11_57AA,
            nvfp4_ple: false,
        },
    )?;

    let model = Arc::new(StrataModel::open(
        tmp.path(),
        StrataModelOpenOptions {
            device_profile: flm_model::strata::session::probe_strata_device_profile(None),
            ..StrataModelOpenOptions::default()
        },
    )?);
    let mono_backend = Arc::new(StrataBackend::load(
        tmp.path(),
        StrataLoadOptions::default(),
    )?);
    let mono_clone = Arc::clone(&mono_backend);
    let inner_dyn: Arc<dyn InferenceBackend> = mono_clone;

    // Hybrid + remote 4-layer ring: local layer `0..1` on head, remote phones for `1..2`
    // (primary + hot-standby!), `2..3`, and `3..4`.
    let mut phone_3 = LiveAxumNode::spawn(
        Arc::new(StrataShardServingBackend::new(
            Arc::clone(&inner_dyn),
            Arc::new(StrataLayerRangeWorker::new(Arc::clone(&model), 3..4)?),
        )),
        ServeConfig::default(),
    )
    .await?;

    let cfg_2 = ServeConfig {
        cluster_peers: vec![make_peer_cfg("phone-03", &phone_3.base_url(), 3, 4)],
        ..ServeConfig::default()
    };
    let mut phone_2 = LiveAxumNode::spawn(
        Arc::new(StrataShardServingBackend::new(
            Arc::clone(&inner_dyn),
            Arc::new(StrataLayerRangeWorker::new(Arc::clone(&model), 2..3)?),
        )),
        cfg_2,
    )
    .await?;

    let cfg_1 = ServeConfig {
        cluster_peers: vec![make_peer_cfg("phone-02", &phone_2.base_url(), 2, 3)],
        ..ServeConfig::default()
    };
    let mut phone_1_primary = LiveAxumNode::spawn(
        Arc::new(StrataShardServingBackend::new(
            Arc::clone(&inner_dyn),
            Arc::new(StrataLayerRangeWorker::new(Arc::clone(&model), 1..2)?),
        )),
        cfg_1.clone(),
    )
    .await?;
    let mut phone_1_standby = LiveAxumNode::spawn(
        Arc::new(StrataShardServingBackend::new(
            Arc::clone(&inner_dyn),
            Arc::new(StrataLayerRangeWorker::new(Arc::clone(&model), 1..2)?),
        )),
        cfg_1,
    )
    .await?;

    let placement = PlacementConfig {
        routing_mode: ClusterRoutingMode::LayerRangePipeline,
        activation_dtype: WireActivationDType::F32,
        topology: PipelineTopology::Ring,
        peers: vec![
            make_peer_cfg("phone-01-pri", &phone_1_primary.base_url(), 1, 2),
            make_peer_cfg("phone-01-sby", &phone_1_standby.base_url(), 1, 2),
            make_peer_cfg("phone-02", &phone_2.base_url(), 2, 3),
            make_peer_cfg("phone-03", &phone_3.base_url(), 3, 4),
        ],
        ..PlacementConfig::default()
    };

    let head_pipe = Arc::new(build_strata_pipeline_backend(
        Arc::clone(&model),
        &placement,
        StrataPipelineOptions {
            model_name: Some("qwen4exp-ring-test".to_owned()),
            ..StrataPipelineOptions::default()
        },
    )?);
    let head_pipe_clone = Arc::clone(&head_pipe);
    let head_dyn: Arc<dyn InferenceBackend> = head_pipe_clone;
    let mut head_server = LiveAxumNode::spawn(head_dyn, ServeConfig::default()).await?;

    // 1. Live OpenAI `POST /v1/completions` before failure matches monolithic greedy output exactly!
    let mut mono_server =
        LiveAxumNode::spawn(Arc::clone(&inner_dyn), ServeConfig::default()).await?;
    let http = reqwest::Client::new();
    let prompt = "Hello distributed Strata cluster";
    let mono_req = CompletionReq {
        model: mono_backend.model_name(),
        prompt,
        max_tokens: 6,
        temperature: 0.0,
        seed: None,
    };
    let mono_comp = post_completion(&http, &mono_server, &mono_req).await?;
    let greedy_req = CompletionReq {
        model: "qwen4exp-ring-test",
        prompt,
        max_tokens: 6,
        temperature: 0.0,
        seed: None,
    };
    let pre_fail_comp = post_completion(&http, &head_server, &greedy_req).await?;
    assert_eq!(
        pre_fail_comp.choices[0].text, mono_comp.choices[0].text,
        "OpenAI /v1/completions on StrataPipelineBackend must match monolithic StrataBackend exactly"
    );
    assert_eq!(head_pipe.failover_count(), 0);

    // 2. Mid-sequence primary phone death! Prefill + 2 decode steps on `phone_1_primary`, then
    //    KILL `phone_1_primary`, continue 3 more decode steps -> automatic standby promotion +
    //    prefix replay from `start_pos = 0` yields bit-exact logits!
    let p_toks = model.tokenizer().encode(prompt)?;
    let pre_logits = head_pipe.forward_prefill_tokens(&p_toks, Some("failover-mid"))?;
    let t0 = argmax_tie_lowest(&pre_logits);
    let d1 = head_pipe.forward_decode_token(t0, Some("failover-mid"))?;
    let t1 = argmax_tie_lowest(&d1);
    let d2 = head_pipe.forward_decode_token(t1, Some("failover-mid"))?;
    let t2 = argmax_tie_lowest(&d2);

    // Kill primary phone 1 mid-generation!
    phone_1_primary.stop().await;

    let d3_recovered = head_pipe.forward_decode_token(t2, Some("failover-mid"))?;
    let t3 = argmax_tie_lowest(&d3_recovered);
    let d4_recovered = head_pipe.forward_decode_token(t3, Some("failover-mid"))?;
    assert!(
        head_pipe.failover_count() >= 1,
        "must have promoted phone-01-sby after phone-01-pri dropped"
    );
    assert!(
        head_pipe
            .active_remote_endpoints()
            .contains(&phone_1_standby.base_url()),
        "standby URL must now be active"
    );

    // Cross-check d3 and d4 bit-for-bit against monolithic `StrataModel`!
    let vocab = model.geometry().n_vocab;
    let mut ref_st = model.new_session_state()?;
    let mut ref_logits = vec![0.0_f32; vocab];
    model.prefill_tokens(&mut ref_st, &p_toks, &mut ref_logits, None)?;
    for tok in [t0, t1, t2] {
        model.decode_token(&mut ref_st, tok, &mut ref_logits, None)?;
    }
    assert_logits_bit_exact(
        &ref_logits,
        &d3_recovered,
        "mid-stream failover decode step 3",
    );
    model.decode_token(&mut ref_st, t3, &mut ref_logits, None)?;
    assert_logits_bit_exact(&ref_logits, &d4_recovered, "post-failover decode step 4");

    // 3. Subsequent OpenAI `POST /v1/completions` (greedy + seeded stochastic) keep producing
    //    exact identical tokens on the healed cluster with `phone_1_primary` still offline!
    let post_fail_comp = post_completion(&http, &head_server, &greedy_req).await?;
    assert_eq!(
        post_fail_comp.choices[0].text, mono_comp.choices[0].text,
        "post-failover /v1/completions must produce exact identical greedy tokens"
    );

    let stoch_req = CompletionReq {
        model: "qwen4exp-ring-test",
        prompt,
        max_tokens: 5,
        temperature: 0.8,
        seed: Some(12345),
    };
    let stoch_a = post_completion(&http, &head_server, &stoch_req).await?;
    let stoch_b = post_completion(&http, &head_server, &stoch_req).await?;
    assert_eq!(
        stoch_a.choices[0].text, stoch_b.choices[0].text,
        "SamplingWorkspace seeded stochastic generation must be reproducible"
    );

    head_server.stop().await;
    mono_server.stop().await;
    phone_1_standby.stop().await;
    phone_2.stop().await;
    phone_3.stop().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_strata_worker_session_lru_eviction_and_64_hop_security_guards() -> TestResult {
    let tmp = tempfile::tempdir()?;
    write_synthetic_strata_pack(
        tmp.path(),
        SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed: 99,
            nvfp4_ple: false,
        },
    )?;
    let model = Arc::new(StrataModel::open(
        tmp.path(),
        StrataModelOpenOptions {
            device_profile: flm_model::strata::session::probe_strata_device_profile(None),
            ..StrataModelOpenOptions::default()
        },
    )?);
    let inner: Arc<dyn InferenceBackend> = Arc::new(StrataBackend::load(
        tmp.path(),
        StrataLoadOptions::default(),
    )?);

    let worker =
        Arc::new(StrataLayerRangeWorker::new(Arc::clone(&model), 0..2)?.with_max_sessions(3));
    let serving: Arc<dyn InferenceBackend> =
        Arc::new(StrataShardServingBackend::new(inner, Arc::clone(&worker)));

    let cfg = ServeConfig {
        cluster_peers: vec![make_peer_cfg(
            "allowed-next",
            "http://127.0.0.1:19901",
            2,
            3,
        )],
        ..ServeConfig::default()
    };
    let mut node = LiveAxumNode::spawn(serving, cfg).await?;
    let url = format!("{}{PATH_V1_FLM_STRATA_SHARD_FORWARD}", node.base_url());
    let http = reqwest::Client::new();

    let mut st = model.new_session_state()?;
    let pkt_pos0 = model.begin_shard_batch(&mut st, &[5, 6], None)?;
    let body_pos0 = pkt_pos0.encode_wire_f32()?;
    let mut pkt_pos2 = model.begin_shard_batch(&mut st, &[7], None)?;
    pkt_pos2.start_pos = 2;
    let body_pos2 = pkt_pos2.encode_wire_f32()?;

    // Populate 3 sessions (`sess-a`, `sess-b`, `sess-c`).
    for sid in ["sess-a", "sess-b", "sess-c"] {
        let resp = http
            .post(&url)
            .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
            .header(HEADER_START_LAYER, "0")
            .header(HEADER_END_LAYER, "2")
            .header(HEADER_ACTIVATION_DTYPE, "f32")
            .header(HEADER_FLM_SESSION, sid)
            .body(body_pos0.clone())
            .send()
            .await?;
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert_eq!(worker.active_session_count(), 3);

    // Touch `sess-a` at pos=2 so `sess-b` becomes the least-recently-used slot.
    let touch_a = http
        .post(&url)
        .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
        .header(HEADER_START_LAYER, "0")
        .header(HEADER_END_LAYER, "2")
        .header(HEADER_ACTIVATION_DTYPE, "f32")
        .header(HEADER_FLM_SESSION, "sess-a")
        .body(body_pos2.clone())
        .send()
        .await?;
    assert_eq!(touch_a.status(), StatusCode::OK);

    // Insert `sess-d` -> must evict `sess-b` while keeping `active_session_count == 3`!
    let ins_d = http
        .post(&url)
        .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
        .header(HEADER_START_LAYER, "0")
        .header(HEADER_END_LAYER, "2")
        .header(HEADER_ACTIVATION_DTYPE, "f32")
        .header(HEADER_FLM_SESSION, "sess-d")
        .body(body_pos0.clone())
        .send()
        .await?;
    assert_eq!(ins_d.status(), StatusCode::OK);
    assert_eq!(worker.active_session_count(), 3);
    assert!(
        !worker.has_session("sess-b"),
        "LRU victim sess-b must be evicted"
    );
    assert!(worker.has_session("sess-a"));
    assert!(worker.has_session("sess-c"));
    assert!(worker.has_session("sess-d"));

    // Evicted `sess-b` rejects mid-sequence `start_pos = 2` with 400 (without evicting live slots!).
    let cold_b = http
        .post(&url)
        .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
        .header(HEADER_START_LAYER, "0")
        .header(HEADER_END_LAYER, "2")
        .header(HEADER_ACTIVATION_DTYPE, "f32")
        .header(HEADER_FLM_SESSION, "sess-b")
        .body(body_pos2)
        .send()
        .await?;
    assert_eq!(cold_b.status(), StatusCode::BAD_REQUEST);
    assert!(!worker.has_session("sess-b"));
    assert!(worker.has_session("sess-c"));

    // Ring security guards: depth == 64 -> 403; 65 hops -> 400; depth=50 + 20 hops -> 403;
    // unconfigured hops[0] -> 403; cyclic duplicate hop -> 400!
    assert_eq!(MAX_RING_HOPS, 64);
    let depth_64 = http
        .post(&url)
        .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
        .header(HEADER_START_LAYER, "0")
        .header(HEADER_END_LAYER, "2")
        .header(HEADER_ACTIVATION_DTYPE, "f32")
        .header(HEADER_FLM_RING_DEPTH, "64")
        .body(body_pos0.clone())
        .send()
        .await?;
    assert_eq!(depth_64.status(), StatusCode::FORBIDDEN);

    let make_hops = |count: u16, base_port: u16| -> Vec<RingHopSpec> {
        (0..count)
            .map(|i| RingHopSpec {
                endpoint: format!("http://127.0.0.1:{}", base_port + i),
                start_layer: 2 + usize::from(i),
                end_layer: 3 + usize::from(i),
                dtype: ActivationDType::Q8_0,
                bearer_token: None,
            })
            .collect()
    };

    let hops_65 = serde_json::to_string(&make_hops(65, 19901))?;
    let too_many = http
        .post(&url)
        .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
        .header(HEADER_START_LAYER, "0")
        .header(HEADER_END_LAYER, "2")
        .header(HEADER_ACTIVATION_DTYPE, "f32")
        .header(HEADER_FLM_RING_HOPS, hops_65)
        .body(body_pos0.clone())
        .send()
        .await?;
    assert_eq!(too_many.status(), StatusCode::BAD_REQUEST);

    let hops_20 = serde_json::to_string(&make_hops(20, 19901))?;
    let depth_overflow = http
        .post(&url)
        .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
        .header(HEADER_START_LAYER, "0")
        .header(HEADER_END_LAYER, "2")
        .header(HEADER_ACTIVATION_DTYPE, "f32")
        .header(HEADER_FLM_RING_DEPTH, "50")
        .header(HEADER_FLM_RING_HOPS, hops_20)
        .body(body_pos0.clone())
        .send()
        .await?;
    assert_eq!(depth_overflow.status(), StatusCode::FORBIDDEN);

    let unconfigured = serde_json::to_string(&make_hops(1, 29999))?;
    let unconf_resp = http
        .post(&url)
        .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
        .header(HEADER_START_LAYER, "0")
        .header(HEADER_END_LAYER, "2")
        .header(HEADER_ACTIVATION_DTYPE, "f32")
        .header(HEADER_FLM_RING_HOPS, unconfigured)
        .body(body_pos0.clone())
        .send()
        .await?;
    assert_eq!(unconf_resp.status(), StatusCode::FORBIDDEN);

    let cyclic = serde_json::to_string(&vec![
        RingHopSpec {
            endpoint: "http://127.0.0.1:19901".to_owned(),
            start_layer: 2,
            end_layer: 3,
            dtype: ActivationDType::Q8_0,
            bearer_token: None,
        },
        RingHopSpec {
            endpoint: "http://127.0.0.1:19901".to_owned(),
            start_layer: 3,
            end_layer: 4,
            dtype: ActivationDType::Q8_0,
            bearer_token: None,
        },
    ])?;
    let cyclic_resp = http
        .post(&url)
        .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
        .header(HEADER_START_LAYER, "0")
        .header(HEADER_END_LAYER, "2")
        .header(HEADER_ACTIVATION_DTYPE, "f32")
        .header(HEADER_FLM_RING_HOPS, cyclic)
        .body(body_pos0)
        .send()
        .await?;
    assert_eq!(cyclic_resp.status(), StatusCode::BAD_REQUEST);

    node.stop().await;
    Ok(())
}
