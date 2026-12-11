//! Fixture builders, pure-Rust quantizers, live Axum shard server helpers, and `qwen4exp`
//! sidecar `mtp-*.gguf` generator for `test_pooled_speculation_qwen4exp_mtp_and_lap_overlap`.

use flm_serve::api::strata_shard::StrataPipelineBackend;

use super::*;

pub(super) struct LiveAxumServer {
    addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    task: Option<JoinHandle<()>>,
}

impl LiveAxumServer {
    pub(super) async fn spawn(
        backend: Arc<dyn InferenceBackend>,
        mut cfg: ServeConfig,
    ) -> TestResult<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        "127.0.0.1".clone_into(&mut cfg.host);
        cfg.port = addr.port();
        let app = build_router(Arc::new(AppState::new(backend, cfg)));
        let (tx, rx) = oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let srv = axum::serve(listener, app).with_graceful_shutdown(async move {
                if let Err(err) = rx.await {
                    tracing::trace!(error = %err, "shutdown sender dropped");
                }
            });
            if let Err(err) = srv.await {
                tracing::debug!(error = %err, "test server exited");
            }
        });
        Ok(Self {
            addr,
            shutdown_tx: Some(tx),
            task: Some(task),
        })
    }

    pub(super) fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub(super) fn peer_cfg(&self, name: &str, start: usize, end: usize) -> ClusterPeerConfig {
        make_peer_cfg(name, self.url(), start, end)
    }
}

impl Drop for LiveAxumServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take()
            && let Err(_closed) = tx.send(())
        {
            tracing::trace!("server already closed");
        }
        if let Some(handle) = self.task.take() {
            handle.abort();
        }
    }
}

#[derive(Debug)]
pub(super) struct TimedStageExecutor {
    pub(super) inner: Arc<LocalLayerRangeExecutor>,
    pub(super) timing_ms: (f32, f32),
}

impl LayerRangeExecutor for TimedStageExecutor {
    fn served_range(&self) -> LayerRange {
        self.inner.served_range()
    }

    fn forward_layer_range(
        &self,
        req: &RemoteLayerRangeRequest,
    ) -> flm_common::Result<RemoteLayerRangeResponse> {
        self.inner.forward_layer_range(req)
    }

    fn ring_hop_spec(&self, start_layer: usize, end_layer: usize) -> Option<RingHopSpec> {
        Some(RingHopSpec {
            endpoint: "http://127.0.0.1:9/v1/flm/layer-range/forward".to_owned(),
            start_layer,
            end_layer,
            dtype: ActivationDType::F32,
            bearer_token: None,
        })
    }

    fn latest_network_share(&self) -> Option<(f32, f32)> {
        Some(self.timing_ms)
    }

    fn save_checkpoint_slot(&self, session_id: Option<&str>, slot: u16) -> flm_common::Result<()> {
        self.inner.save_checkpoint_slot(session_id, slot)
    }

    fn load_checkpoint_slot(
        &self,
        session_id: Option<&str>,
        slot: u16,
    ) -> flm_common::Result<bool> {
        self.inner.load_checkpoint_slot(session_id, slot)
    }

    fn drop_checkpoint_slot(&self, session_id: Option<&str>, slot: u16) -> flm_common::Result<()> {
        self.inner.drop_checkpoint_slot(session_id, slot)
    }

    fn rollback_session(&self, session_id: Option<&str>, seq_pos: usize) -> flm_common::Result<()> {
        self.inner.rollback_session(session_id, seq_pos)
    }

    fn reset_session(&self, session_id: Option<&str>) -> flm_common::Result<()> {
        self.inner.reset_session(session_id)
    }
}

const fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let top = bits.wrapping_add(0x7fff + lsb) >> 16;
    let [b0, b1, _, _] = top.to_le_bytes();
    u16::from_le_bytes([b0, b1])
}

fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff).cast_signed() - 127 + 15;
    let mant = b & 0x007f_ffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let e_u16 = u16::from_le_bytes([exp.to_le_bytes()[0], 0]);
    let m_u16 = u16::from_le_bytes([
        (mant >> 13).to_le_bytes()[0],
        ((mant >> 13).to_le_bytes()[1]) & 0x03,
    ]);
    sign | (e_u16 << 10) | m_u16
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = f32::from(bits & 0x03ff) * (1.0 / 16_777_216.0);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn quantize_affine4_group(src: &[f32], dst_words: &mut [u32]) -> (u16, u16) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in src {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let raw_scale = if hi > lo { (hi - lo) / 15.0 } else { 0.0 };
    let s_bits = f32_to_bf16_bits(raw_scale);
    let b_bits = f32_to_bf16_bits(lo);
    let s = bf16_bits_to_f32(s_bits);
    let b = bf16_bits_to_f32(b_bits);
    let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
    for (wi, word) in dst_words.iter_mut().enumerate() {
        let mut packed = 0_u32;
        for nib in 0..8_usize {
            let val = src.get(wi * 8 + nib).copied().unwrap_or(b);
            let q_f = ((val - b) * inv_s).round().clamp(0.0, 15.0);
            let q = (0_u32..=15_u32)
                .find(|&cand| {
                    let [c0, _, _, _] = cand.to_le_bytes();
                    (f32::from(c0) - q_f).abs() < 0.51
                })
                .unwrap_or(15);
            packed |= q << (nib * 4);
        }
        *word = packed;
    }
    (s_bits, b_bits)
}

pub(super) fn quantize_affine4_f32(
    in_features: usize,
    out_features: usize,
    rows_f32: &[f32],
) -> QuantLinear {
    let template = QuantLinear::zeros_with_group_size(in_features, out_features, SMALL_GROUP);
    let mut scales = template.scales.as_slice().to_vec();
    let mut biases = template.biases.as_slice().to_vec();
    let wpr = in_features.div_euclid(8);
    let gpr = in_features.div_euclid(SMALL_GROUP);
    let mut w_q = vec![0_u32; out_features * wpr];
    let s_u16: &mut [u16] = bytemuck::cast_slice_mut(&mut scales);
    let b_u16: &mut [u16] = bytemuck::cast_slice_mut(&mut biases);
    for r in 0..out_features {
        for g in 0..gpr {
            let c0 = r * in_features + g * SMALL_GROUP;
            let w0 = r * wpr + g * (SMALL_GROUP.div_euclid(8));
            if let (Some(src), Some(dw), Some(sd), Some(bd)) = (
                rows_f32.get(c0..c0 + SMALL_GROUP),
                w_q.get_mut(w0..w0 + SMALL_GROUP.div_euclid(8)),
                s_u16.get_mut(r * gpr + g),
                b_u16.get_mut(r * gpr + g),
            ) {
                let (sb, bb) = quantize_affine4_group(src, dw);
                *sd = sb;
                *bd = bb;
            }
        }
    }
    QuantLinear::new(in_features, out_features, SMALL_GROUP, w_q, scales, biases)
}

pub(super) fn build_sparse_spiked_linear(
    in_features: usize,
    out_features: usize,
    spiked_rows: &[(usize, &[f32])],
) -> QuantLinear {
    let template = QuantLinear::zeros_with_group_size(in_features, out_features, SMALL_GROUP);
    let mut scales = template.scales.as_slice().to_vec();
    let mut biases = template.biases.as_slice().to_vec();
    let wpr = in_features.div_euclid(8);
    let mut w_q = vec![0x8888_8888_u32; out_features * wpr];
    let s_u16: &mut [u16] = bytemuck::cast_slice_mut(&mut scales);
    let b_u16: &mut [u16] = bytemuck::cast_slice_mut(&mut biases);
    s_u16.fill(f32_to_bf16_bits(0.01));
    b_u16.fill(f32_to_bf16_bits(-0.08));
    for &(r, vals) in spiked_rows {
        if let (Some(dw), Some(sd), Some(bd)) = (
            w_q.get_mut(r * wpr..(r + 1) * wpr),
            s_u16.get_mut(r),
            b_u16.get_mut(r),
        ) {
            let (sb, bb) = quantize_affine4_group(vals, dw);
            *sd = sb;
            *bd = bb;
        }
    }
    QuantLinear::new(in_features, out_features, SMALL_GROUP, w_q, scales, biases)
}

pub(super) fn strata_open_opts() -> StrataModelOpenOptions {
    StrataModelOpenOptions {
        device_profile: flm_model::strata::session::probe_strata_device_profile(None),
        ..StrataModelOpenOptions::default()
    }
}

pub(super) fn small_model_config(num_layers: usize, vocab: usize) -> TestResult<ModelConfig> {
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.num_hidden_layers = num_layers;
    cfg.layer_group_size = 1;
    cfg.hidden_size = SMALL_H;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 16;
    cfg.intermediate_size = 128;
    cfg.moe_intermediate_size = 64;
    cfg.moe_shared_expert_intermediate_size = 64;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.vocab_size = vocab;
    cfg.max_position_embeddings = 256;
    cfg.eos_token_id = flm_common::TokenId(u32::try_from(vocab.saturating_sub(1)).unwrap_or(63));
    Ok(cfg)
}

pub(super) fn default_f32_policy(model: &Arc<Model>) -> TestResult<ExecutionPolicy> {
    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let mut eng = Engine::new(Arc::clone(model), tok, GenerationConfig::default())?;
    eng.policy.quant.kv = KvPrecision::F32;
    Ok(eng.policy)
}

pub(super) fn build_noop_layer_from_template() -> TestResult<DecoderLayer> {
    let cfg = small_model_config(1, SMALL_V)?;
    let mut m = build_seeded_random_model(create_cpu_device(), &cfg, 0x1010);
    let mut layer = m.layers.remove(0);
    layer.input_layernorm = RmsNorm::unity(SMALL_H);
    layer.post_attention_layernorm = RmsNorm::unity(SMALL_H);
    layer.attention = AttentionModule::Kda(KdaAttention::new(
        KdaProjections {
            q_proj: QuantLinear::zeros(SMALL_H, SMALL_H),
            k_proj: QuantLinear::zeros(SMALL_H, SMALL_H),
            v_proj: QuantLinear::zeros(SMALL_H, SMALL_H),
            f_proj: QuantLinear::zeros(SMALL_H, SMALL_H),
            b_proj: QuantLinear::zeros(SMALL_H, 4),
            g_proj: QuantLinear::zeros(SMALL_H, SMALL_H),
            o_proj: QuantLinear::zeros(SMALL_H, SMALL_H),
        },
        KdaCpuWeights {
            q_conv_weight: vec![0.0; SMALL_H * 4],
            k_conv_weight: vec![0.0; SMALL_H * 4],
            v_conv_weight: vec![0.0; SMALL_H * 4],
            a_log: vec![0.0; 4],
            dt_bias: vec![0.0; SMALL_H],
            o_norm: RmsNorm::unity(16),
        },
    ));
    layer.mlp = MlpModule::Dense(Box::new(DenseMlp::new(
        QuantLinear::zeros(SMALL_H, 128),
        QuantLinear::zeros(SMALL_H, 128),
        QuantLinear::zeros(128, SMALL_H),
    )));
    Ok(layer)
}

pub(super) fn build_custom_model(
    num_layers: usize,
    vocab: usize,
    word_emb: QuantLinear,
    layers: Vec<DecoderLayer>,
    lm_head: QuantLinear,
) -> TestResult<Model> {
    let plan_cfg = small_model_config(num_layers, SMALL_V)?;
    let template = build_seeded_random_model(create_cpu_device(), &plan_cfg, 0x2020);
    let cfg = small_model_config(num_layers, vocab)?;
    Ok(Model::new(
        create_cpu_device(),
        cfg,
        template.plans,
        word_emb,
        layers,
        RmsNorm::unity(SMALL_H),
        lm_head,
    ))
}

pub(super) fn build_aligned_cyclic_model(cycle: &[u32], include_mtp: bool) -> TestResult<Model> {
    let mut emb_f32 = vec![0.0_f32; SMALL_V * SMALL_H];
    let mut head_f32 = vec![-0.5_f32; SMALL_V * SMALL_H];
    for tok in 0..SMALL_V {
        let slot = cycle
            .iter()
            .position(|&c| c as usize == tok)
            .unwrap_or_else(|| tok.rem_euclid(cycle.len()));
        for d in 0..SMALL_H {
            if let Some(dst) = emb_f32.get_mut(tok * SMALL_H + d) {
                *dst = if d.rem_euclid(cycle.len()) == slot {
                    1.0
                } else {
                    -0.2
                };
            }
        }
    }
    for slot in 0..cycle.len() {
        let next_tok = cycle
            .get((slot + 1).rem_euclid(cycle.len()))
            .copied()
            .unwrap_or(1) as usize;
        for d in 0..SMALL_H {
            if let Some(dst) = head_f32.get_mut(next_tok * SMALL_H + d) {
                *dst = if d.rem_euclid(cycle.len()) == slot {
                    2.0
                } else {
                    -0.5
                };
            }
        }
    }
    for eos_r in [0_usize, 1, 2, SMALL_V - 1] {
        if let Some(row_s) = head_f32.get_mut(eos_r * SMALL_H..(eos_r + 1) * SMALL_H) {
            row_s.fill(-4.0);
        }
    }
    let noop = build_noop_layer_from_template()?;
    let layers = vec![noop.clone(), noop.clone(), noop.clone(), noop.clone()];
    let mut model = build_custom_model(
        4,
        SMALL_V,
        quantize_affine4_f32(SMALL_H, SMALL_V, &emb_f32),
        layers,
        quantize_affine4_f32(SMALL_H, SMALL_V, &head_f32),
    )?;
    if include_mtp {
        let mut eh_f32 = vec![0.0_f32; SMALL_H * (2 * SMALL_H)];
        for d in 0..SMALL_H {
            if let Some(slot) = eh_f32.get_mut(d * (2 * SMALL_H) + d) {
                *slot = 1.0;
            }
        }
        let mtp = NativeMtpModule {
            flavor: MtpFlavor::QwenMtp,
            predictor_index: 0,
            enorm: RmsNorm::unity(SMALL_H),
            hnorm: RmsNorm::unity(SMALL_H),
            eh_proj: quantize_affine4_f32(2 * SMALL_H, SMALL_H, &eh_f32),
            decoder_layer: noop,
            extra_decoder_layers: Vec::new(),
            head_norm: RmsNorm::unity(SMALL_H),
            shared_head: None,
        };
        model = model.with_mtp_layers(vec![mtp]);
    }
    Ok(model)
}

fn lcg_signed(state: &mut u64, amp: f32) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(7);
    let b = state.to_le_bytes();
    (f32::from(u16::from_le_bytes([b[6], b[7]])) / 32_768.0 - 1.0) * amp
}

pub(super) fn attach_random_mtp(model: Model, seed: u64) -> TestResult<Model> {
    let h = model.config.hidden_size;
    let mut s = seed;
    let mut eh = vec![0.0_f32; h * (2 * h)];
    for val in &mut eh {
        *val = lcg_signed(&mut s, 0.25);
    }
    let dec_layer = model.layers.first().cloned().ok_or("empty layers")?;
    let mtp = NativeMtpModule {
        flavor: MtpFlavor::QwenMtp,
        predictor_index: 0,
        enorm: RmsNorm::unity(h),
        hnorm: RmsNorm::unity(h),
        eh_proj: quantize_affine4_f32(2 * h, h, &eh),
        decoder_layer: dec_layer,
        extra_decoder_layers: Vec::new(),
        head_norm: RmsNorm::unity(h),
        shared_head: None,
    };
    Ok(model.with_mtp_layers(vec![mtp]))
}

pub(super) fn greedy_decode_monolithic(
    model: &Arc<Model>,
    tokenizer: &dyn Tokenizer,
    prompt_tokens: &[u32],
    budget: usize,
) -> TestResult<Vec<u32>> {
    let policy = default_f32_policy(model)?;
    let mut session = SessionState::for_model_with_policy(model, &policy);
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    model.forward(prompt_tokens, &mut session.model_state, &mut logits)?;
    let eos_id = model.config.eos_token_id.0;
    let mut out = Vec::with_capacity(budget);
    for step in 0..budget {
        let tok = argmax_mtp_logits(&logits);
        if tok == eos_id || tokenizer.is_eos(tok) {
            break;
        }
        out.push(tok);
        if step + 1 < budget {
            model.forward(&[tok], &mut session.model_state, &mut logits)?;
        }
    }
    Ok(out)
}

pub(super) fn build_timed_pipeline_backend(
    model: &Arc<Model>,
    tokenizer: &Arc<dyn Tokenizer>,
    timing_ms: (f32, f32),
) -> TestResult<LayerRangePipelineBackend> {
    let mut eng = Engine::new(
        Arc::clone(model),
        Arc::clone(tokenizer),
        GenerationConfig::default(),
    )?
    .with_force_cpu(true);
    eng.policy.quant.kv = KvPrecision::F32;
    let r0 = LayerRange {
        start: 0,
        end: 2,
        device: 0,
    };
    let r1 = LayerRange {
        start: 2,
        end: 4,
        device: 1,
    };
    let e0: Arc<dyn LayerRangeExecutor> = Arc::new(TimedStageExecutor {
        inner: Arc::new(LocalLayerRangeExecutor::new(
            Arc::clone(model),
            r0,
            eng.policy.clone(),
        )?),
        timing_ms,
    });
    let e1: Arc<dyn LayerRangeExecutor> = Arc::new(TimedStageExecutor {
        inner: Arc::new(LocalLayerRangeExecutor::new(
            Arc::clone(model),
            r1,
            eng.policy.clone(),
        )?),
        timing_ms,
    });
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![r0, r1],
        embed_device: 0,
        head_device: 0,
    };
    let pipe = LayerRangePipeline::new(Arc::clone(model), plan, vec![e0, e1])?
        .with_topology(PipelineTopology::Star);
    Ok(LayerRangePipelineBackend::new(
        Arc::new(eng),
        pipe,
        "timed-spec".to_owned(),
        ChatTemplateStyle::ChatMl,
        ModelDescriptor::unknown(),
    )
    .with_lap_overlap_mode(SpeculativeLapOverlapMode::Off))
}

fn make_peer_cfg(name: &str, url: String, start: usize, end: usize) -> ClusterPeerConfig {
    ClusterPeerConfig {
        name: name.to_owned(),
        url,
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles::pipeline_only(),
        layer_range: Some(LayerRangeSpec { start, end }),
    }
}

pub(super) fn collect_greedy(
    b: &dyn InferenceBackend,
    prompt: &str,
    n: usize,
) -> TestResult<Vec<u32>> {
    let mut toks = Vec::with_capacity(n);
    b.generate_stream(prompt, None, Some(n), None, true, &mut |piece, tok| {
        if tok != 0 || (!piece.is_empty() && toks.len() < n) {
            toks.push(tok);
        }
        Ok(true)
    })?;
    Ok(toks)
}

pub(super) async fn spawn_layer_range_cluster(
    model: &Arc<Model>,
    tokenizer: &Arc<dyn Tokenizer>,
    num_workers: usize,
) -> TestResult<(LayerRangePipelineBackend, Vec<LiveAxumServer>)> {
    let (head, servers, _) = spawn_layer_range_cluster_with_topology(
        model,
        tokenizer,
        num_workers,
        PipelineTopology::Star,
    )
    .await?;
    Ok((head, servers))
}

pub(super) async fn spawn_layer_range_ring_nodes(
    model: &Arc<Model>,
    policy: &ExecutionPolicy,
    num_workers: usize,
) -> TestResult<(
    Vec<ClusterPeerConfig>,
    Vec<LiveAxumServer>,
    Vec<Arc<LocalLayerRangeExecutor>>,
)> {
    let total_layers = model.layers.len();
    let per_worker = total_layers.div_euclid(num_workers);
    let (mut servers, mut peers, mut locals) = (
        Vec::with_capacity(num_workers),
        Vec::with_capacity(num_workers),
        Vec::with_capacity(num_workers),
    );
    let mut next_peer: Option<ClusterPeerConfig> = None;
    for wi in (0..num_workers).rev() {
        let start = wi * per_worker;
        let end = if wi + 1 == num_workers {
            total_layers
        } else {
            (wi + 1) * per_worker
        };
        let range = LayerRange {
            start,
            end,
            device: 0,
        };
        let local = Arc::new(
            LocalLayerRangeExecutor::new(Arc::clone(model), range, policy.clone())?.with_cpu_only(),
        );
        let exec: Arc<dyn LayerRangeExecutor> = local.clone();
        let label = format!("lr-worker-{wi}");
        let mut cfg = ServeConfig::default();
        if let Some(dn) = next_peer.clone() {
            cfg.cluster_peers = vec![dn];
        }
        let srv = LiveAxumServer::spawn(
            Arc::new(LayerRangeServingBackend::new(
                Arc::new(MockBackend::new(&label)),
                exec,
            )),
            cfg,
        )
        .await?;
        let peer_cfg = srv.peer_cfg(&label, start, end);
        next_peer = Some(peer_cfg.clone());
        peers.push(peer_cfg);
        servers.push(srv);
        locals.push(local);
    }
    peers.reverse();
    servers.reverse();
    locals.reverse();
    Ok((peers, servers, locals))
}

pub(super) async fn spawn_layer_range_cluster_with_topology(
    model: &Arc<Model>,
    tokenizer: &Arc<dyn Tokenizer>,
    num_workers: usize,
    topology: PipelineTopology,
) -> TestResult<(
    LayerRangePipelineBackend,
    Vec<LiveAxumServer>,
    Vec<Arc<LocalLayerRangeExecutor>>,
)> {
    let mut eng = Engine::new(
        Arc::clone(model),
        Arc::clone(tokenizer),
        GenerationConfig::default(),
    )?
    .with_force_cpu(true);
    eng.policy.quant.kv = KvPrecision::F32;
    let (peers, servers, locals) =
        spawn_layer_range_ring_nodes(model, &eng.policy, num_workers).await?;
    let placement = PlacementConfig {
        activation_dtype: WireActivationDType::F32,
        topology,
        peers,
        ..PlacementConfig::default()
    };
    let eng = Arc::new(eng);
    let model_for_pipe = Arc::clone(model);
    let eng_for_pipe = Arc::clone(&eng);
    let pipeline = tokio::task::spawn_blocking(move || {
        build_layer_range_pipeline_with_options(
            model_for_pipe,
            &eng_for_pipe.policy,
            &placement,
            Some(ActivationDType::F32),
        )
    })
    .await??;
    let head = LayerRangePipelineBackend::new(
        eng,
        pipeline,
        "head-overlap".to_owned(),
        ChatTemplateStyle::ChatMl,
        ModelDescriptor::unknown(),
    );
    Ok((head, servers, locals))
}

pub(super) async fn spawn_strata_two_worker_pipeline(
    model: &Arc<StrataModel>,
) -> TestResult<(StrataPipelineBackend, [LiveAxumServer; 2])> {
    let n_layers = model.geometry().n_layers;
    let w0 = Arc::new(StrataLayerRangeWorker::new(Arc::clone(model), 0..2)?);
    let w1 = Arc::new(StrataLayerRangeWorker::new(Arc::clone(model), 2..n_layers)?);
    let b0: Arc<dyn InferenceBackend> = Arc::new(StrataShardServingBackend::new(
        Arc::new(MockBackend::new("s0")),
        w0,
    ));
    let b1: Arc<dyn InferenceBackend> = Arc::new(StrataShardServingBackend::new(
        Arc::new(MockBackend::new("s1")),
        w1,
    ));
    let s0 = LiveAxumServer::spawn(b0, ServeConfig::default()).await?;
    let s1 = LiveAxumServer::spawn(b1, ServeConfig::default()).await?;
    let placement = PlacementConfig {
        activation_dtype: WireActivationDType::F32,
        topology: PipelineTopology::Star,
        peers: vec![
            make_peer_cfg("strata-0", s0.url(), 0, 2),
            make_peer_cfg("strata-1", s1.url(), 2, n_layers),
        ],
        ..PlacementConfig::default()
    };
    let m_clone = Arc::clone(model);
    let pipe = tokio::task::spawn_blocking(move || {
        build_strata_pipeline_backend(
            m_clone,
            &placement,
            StrataPipelineOptions {
                dtype_override: Some(ActivationDType::F32),
                ..StrataPipelineOptions::default()
            },
        )
    })
    .await??;
    Ok((pipe, [s0, s1]))
}

pub(super) fn verify_hybrid_kda_attention_checkpoint_slots(
    tokenizer: &Arc<dyn Tokenizer>,
) -> TestResult {
    let cfg = small_model_config(4, SMALL_V)?;
    let mut raw_model = build_seeded_random_model(create_cpu_device(), &cfg, 0x4DA0_7788);
    let h = cfg.hidden_size;
    let seeded_lin = |in_f: usize, out_f: usize, seed: u64| -> QuantLinear {
        let mut s = seed;
        let mut vals = vec![0.0_f32; in_f * out_f];
        for v in &mut vals {
            *v = lcg_signed(&mut s, 0.15);
        }
        quantize_affine4_f32(in_f, out_f, &vals)
    };
    for (l_idx, base) in [(0_usize, 0x1100_u64), (2_usize, 0x2200_u64)] {
        let conv: Vec<f32> = (0..h * 4)
            .map(|i| 0.18 + f32::from(i.rem_euclid(7).to_le_bytes()[0]) * 0.03)
            .collect();
        let kda = KdaAttention::new(
            KdaProjections {
                q_proj: seeded_lin(h, h, base + 1),
                k_proj: seeded_lin(h, h, base + 2),
                v_proj: seeded_lin(h, h, base + 3),
                f_proj: seeded_lin(h, h, base + 4),
                b_proj: seeded_lin(h, 4, base + 5),
                g_proj: seeded_lin(h, h, base + 6),
                o_proj: seeded_lin(h, h, base + 7),
            },
            KdaCpuWeights {
                q_conv_weight: conv.clone(),
                k_conv_weight: conv.clone(),
                v_conv_weight: conv,
                a_log: vec![-0.2_f32; 4],
                dt_bias: vec![0.05_f32; h],
                o_norm: RmsNorm::unity(16),
            },
        );
        if let Some(layer) = raw_model.layers.get_mut(l_idx) {
            layer.attention = AttentionModule::Kda(kda);
        }
    }
    let hybrid = Arc::new(raw_model);
    let mut eng = Engine::new(
        Arc::clone(&hybrid),
        Arc::clone(tokenizer),
        GenerationConfig::default(),
    )?
    .with_force_cpu(true);
    eng.policy.quant.kv = KvPrecision::F32;

    let r0 = LayerRange {
        start: 0,
        end: 2,
        device: 0,
    };
    let r1 = LayerRange {
        start: 2,
        end: 4,
        device: 1,
    };
    let w0 = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&hybrid),
        r0,
        eng.policy.clone(),
    )?);
    let w1 = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&hybrid),
        r1,
        eng.policy.clone(),
    )?);
    let exec0: Arc<dyn LayerRangeExecutor> = w0.clone();
    let exec1: Arc<dyn LayerRangeExecutor> = w1.clone();
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![r0, r1],
        embed_device: 0,
        head_device: 0,
    };
    let pipe = LayerRangePipeline::new(Arc::clone(&hybrid), plan, vec![exec0, exec1])?
        .with_session_id("multi-turn-sess");
    let backend = LayerRangePipelineBackend::new(
        Arc::new(eng),
        pipe,
        "hybrid-ckpt".to_owned(),
        ChatTemplateStyle::ChatMl,
        ModelDescriptor::unknown(),
    );

    let sys_prefix = "system: use exact tools; workspace=/repo;";
    let sys_tokens = tokenizer.encode(sys_prefix, true)?;
    backend.generate_stream(sys_prefix, None, Some(0), None, true, &mut |_, _| Ok(true))?;
    backend.save_checkpoint_slot(0)?;
    for slot in 1_u16..=4_u16 {
        backend.save_checkpoint_slot(slot)?;
    }
    assert_eq!(
        w0.checkpoint_slot_count(Some("multi-turn-sess"))?,
        MAX_CHECKPOINT_SLOTS_PER_SESSION
    );
    assert_eq!(
        w1.checkpoint_slot_count(Some("multi-turn-sess"))?,
        MAX_CHECKPOINT_SLOTS_PER_SESSION
    );

    // Overwrite live worker KV + KDA SSM + conv state with an unrelated sequence from seq_pos = 0.
    backend.generate_stream(
        "unrelated noisy request clobbering every stateful layer",
        None,
        Some(6),
        None,
        true,
        &mut |_, _| Ok(true),
    )?;

    // Resume pinned slot 0 without re-prefilling `sys_prefix` -> must match monolithic bit-for-bit!
    let turn2_suffix = tokenizer.encode(" user: inspect main.rs", false)?;
    let mut resumed = Vec::new();
    let ret = backend.continue_from_checkpoint_slot(0, &turn2_suffix, 8, &mut |_, tok| {
        resumed.push(tok);
        Ok(true)
    })?;
    assert_eq!(ret, resumed);
    let mut full_prompt = sys_tokens;
    full_prompt.extend_from_slice(&turn2_suffix);
    assert_eq!(
        resumed,
        greedy_decode_monolithic(&hybrid, tokenizer.as_ref(), &full_prompt, 8)?
    );

    backend.drop_checkpoint_slot(CHECKPOINT_DROP_ALL_SLOTS)?;
    assert_eq!(w0.checkpoint_slot_count(Some("multi-turn-sess"))?, 0);
    assert!(!backend.load_checkpoint_slot(0)?);
    Ok(())
}

fn encode_q8_0_rows(in_cols: usize, out_rows: usize, vals: &[f32]) -> Vec<u8> {
    let bpr = in_cols.div_euclid(Q8_BLOCK);
    let mut out = Vec::with_capacity(out_rows * bpr * Q8_BLOCK_BYTES);
    for r in 0..out_rows {
        for b in 0..bpr {
            let base = r * in_cols + b * Q8_BLOCK;
            let blk = vals.get(base..base + Q8_BLOCK).unwrap_or(&[]);
            let amax = blk.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
            let d_bits = f32_to_f16_bits(amax / 127.0);
            let d = f16_bits_to_f32(d_bits);
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&d_bits.to_le_bytes());
            for i in 0..Q8_BLOCK {
                let v = blk.get(i).copied().unwrap_or(0.0);
                let q = flm_engine::device::round_clamped_f32_to_i8(v * inv_d);
                out.push(q.to_le_bytes()[0]);
            }
        }
    }
    out
}

pub(super) fn read_strata_output_row_f32(
    pack_dir: &Path,
    geom: &StrataGeometry,
    target_tok: u32,
) -> TestResult<Vec<f32>> {
    let raw = fs::read(pack_dir.join("model-skeleton.gguf"))?;
    let src = SliceSource::from_slice(&raw);
    let hdr = flm_model::strata::parse_gguf_v3_header_from_byte_source(&src, "skeleton")?;
    let out_t = hdr
        .tensors
        .get("output.weight")
        .ok_or("missing output.weight")?;
    let h = geom.n_embd;
    let bpr = h.div_euclid(Q8_BLOCK);
    let rb = bpr * Q8_BLOCK_BYTES;
    let off = usize::try_from(out_t.file_offset)? + (target_tok as usize) * rb;
    let mut row = Vec::with_capacity(h);
    for bi in 0..bpr {
        let bo = off + bi * Q8_BLOCK_BYTES;
        let blk = raw.get(bo..bo + Q8_BLOCK_BYTES).ok_or("short q8_0 row")?;
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for &qb in &blk[2..] {
            row.push(f32::from(i8::from_le_bytes([qb])) * d);
        }
    }
    Ok(row)
}

pub(super) fn write_qwen4exp_mtp_sidecar_gguf(
    path: &Path,
    geom: &StrataGeometry,
    dominant_stream_row: &[f32],
) -> TestResult {
    write_qwen4exp_mtp_sidecar_gguf_col(path, geom, dominant_stream_row, 0)
}

pub(super) fn write_qwen4exp_mtp_sidecar_gguf_col(
    path: &Path,
    geom: &StrataGeometry,
    dominant_stream_row: &[f32],
    embed_col: usize,
) -> TestResult {
    let (l, h, hcd, lr, sff) = (
        geom.n_layers,
        geom.n_embd,
        geom.hc_dim(),
        geom.hc_low_rank,
        geom.n_ff_shared,
    );
    let (q_dim, kv_dim, ikd) = (
        geom.n_head * geom.head_dim,
        geom.n_head_kv * geom.head_dim,
        geom.idx_key_dim,
    );
    let p = format!("blk.{l}.");
    let f32_b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let bf16_b = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| f32_to_bf16_bits(x).to_le_bytes())
            .collect()
    };

    let mut eh_vals = vec![0.0_f32; h * (2 * h)];
    for r in 0..h {
        let mag = dominant_stream_row.get(r).copied().unwrap_or(0.0);
        if let Some(slot) = eh_vals.get_mut(r * (2 * h) + embed_col.min(h - 1)) {
            *slot = mag * 4.0;
        }
    }
    let f1 = |s: &str, n: usize, v: f32| {
        (
            format!("{p}{s}"),
            GgufTensorType::F32,
            vec![n as u64],
            f32_b(&vec![v; n]),
        )
    };
    let b2 = |s: &str, n0: usize, n1: usize, v: f32| {
        (
            format!("{p}{s}"),
            GgufTensorType::BF16,
            vec![n0 as u64, n1 as u64],
            bf16_b(&vec![v; n0 * n1]),
        )
    };
    let q2 = |s: &str, n0: usize, n1: usize, v: f32| {
        (
            format!("{p}{s}"),
            GgufTensorType::Q8_0,
            vec![n0 as u64, n1 as u64],
            encode_q8_0_rows(n0, n1, &vec![v; n0 * n1]),
        )
    };
    let (n_exp, eff) = (4_usize, 32_usize);
    let mut tensors = vec![
        f1("nextn.enorm.weight", h, 1.0),
        f1("nextn.hnorm.weight", h, 1.0),
        (
            format!("{p}nextn.eh_proj.weight"),
            GgufTensorType::Q8_0,
            vec![(2 * h) as u64, h as u64],
            encode_q8_0_rows(2 * h, h, &eh_vals),
        ),
        // Scale norm gain so untrained tiny fixture (`FIX_H=64`, `[-0.2, 0.2]`) produces peaked
        // logits (`p_top1 > STRATA_MTP_MIN_FIRST_STEP_PROB`) rather than a flat `~0.116` softmax.
        f1("nextn.hc_head_norm.weight", hcd, 3.0),
        b2("nextn.hc_head_down.weight", hcd, lr, 0.0),
        b2("nextn.hc_head_up.weight", lr, hcd, 0.0),
    ];
    for hp in ["hc_attn_", "hc_ffn_"] {
        tensors.extend([
            f1(&format!("{hp}norm.weight"), hcd, 1.0),
            b2(&format!("{hp}down.weight"), hcd, lr, 0.01),
            b2(&format!("{hp}up.weight"), lr, hcd, 0.01),
            b2(&format!("{hp}inject.weight"), hcd, geom.hc_count, 0.0),
        ]);
    }
    for (s, n0, n1, v) in [
        ("attn_q.weight", h, 2 * q_dim, 0.01),
        ("attn_k.weight", h, kv_dim, 0.01),
        ("attn_v.weight", h, kv_dim, 0.0),
        ("attn_output.weight", q_dim, h, 0.0),
        ("ffn_gate_shexp.weight", h, sff, 0.01),
        ("ffn_up_shexp.weight", h, sff, 0.01),
        ("ffn_down_shexp.weight", sff, h, 0.0),
    ] {
        tensors.push(q2(s, n0, n1, v));
    }
    for (s, n) in [
        ("attn_q_norm.weight", geom.head_dim),
        ("attn_k_norm.weight", geom.head_dim),
        ("indexer.q_norm.weight", ikd),
        ("indexer.k_norm.weight", ikd),
    ] {
        tensors.push(f1(s, n, 1.0));
    }
    for (s, n0, n1, v) in [
        ("indexer.q_proj.weight", h, geom.idx_q_heads * ikd, 0.01),
        ("indexer.k_proj.weight", h, ikd, 0.01),
        ("ffn_gate_inp.weight", h, n_exp, 0.02),
    ] {
        tensors.push(b2(s, n0, n1, v));
    }
    for (s, n0, n1, v) in [
        ("ffn_gate_exps.weight", h, eff, 0.01),
        ("ffn_up_exps.weight", h, eff, 0.01),
        ("ffn_down_exps.weight", eff, h, 0.0),
    ] {
        tensors.push((
            format!("{p}{s}"),
            GgufTensorType::Q8_0,
            vec![n0 as u64, n1 as u64, n_exp as u64],
            encode_q8_0_rows(n0, n1 * n_exp, &vec![v; n0 * n1 * n_exp]),
        ));
    }
    tensors.push((
        format!("{p}ffn_gate_inp_shexp.weight"),
        GgufTensorType::BF16,
        vec![h as u64],
        bf16_b(&vec![0.0; h]),
    ));
    let meta = [(
        "general.architecture",
        GgufMetadataValue::String("qwen4exp".to_owned()),
    )];
    let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = tensors
        .iter()
        .map(|(n, t, d, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    fs::write(
        path,
        build_gguf_v3_bytes(&meta, &refs, GGUF_DEFAULT_ALIGNMENT)?,
    )?;
    Ok(())
}

pub(super) fn build_gdn_shared_norm_mtp_gguf_bytes(geom: &StrataGeometry) -> TestResult<Vec<u8>> {
    let (l, h, hcd, lr, sff) = (
        geom.n_layers,
        geom.n_embd,
        geom.hc_dim(),
        geom.hc_low_rank,
        geom.n_ff_shared,
    );
    let (cc, vd, vh) = (geom.ssm_conv_channels, geom.ssm_value_dim, geom.ssm_v_heads);
    let p = format!("blk.{l}.");
    let f32_b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let bf16_b = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| f32_to_bf16_bits(x).to_le_bytes())
            .collect()
    };
    let f1 = |s: &str, n: usize, v: f32| {
        (
            format!("{p}{s}"),
            GgufTensorType::F32,
            vec![n as u64],
            f32_b(&vec![v; n]),
        )
    };
    let b2 = |s: &str, n0: usize, n1: usize, v: f32| {
        (
            format!("{p}{s}"),
            GgufTensorType::BF16,
            vec![n0 as u64, n1 as u64],
            bf16_b(&vec![v; n0 * n1]),
        )
    };
    let q2 = |s: &str, n0: usize, n1: usize, v: f32| {
        (
            format!("{p}{s}"),
            GgufTensorType::Q8_0,
            vec![n0 as u64, n1 as u64],
            encode_q8_0_rows(n0, n1, &vec![v; n0 * n1]),
        )
    };
    let mut eh_vals = vec![0.0_f32; h * (2 * h)];
    for d in 0..h {
        if let Some(slot) = eh_vals.get_mut(d * (2 * h) + d) {
            *slot = 0.75;
        }
    }
    let mut tensors = vec![
        f1("nextn.enorm.weight", h, 1.0),
        f1("nextn.hnorm.weight", h, 1.0),
        (
            format!("{p}nextn.eh_proj.weight"),
            GgufTensorType::Q8_0,
            vec![(2 * h) as u64, h as u64],
            encode_q8_0_rows(2 * h, h, &eh_vals),
        ),
        f1("nextn.shared_head_norm.weight", h, 1.0),
        q2("attn_qkv.weight", h, cc, 0.03),
        q2("attn_gate.weight", h, vd, 0.02),
        q2("ssm_out.weight", vd, h, 0.02),
        b2("ssm_alpha.weight", h, vh, 0.04),
        b2("ssm_beta.weight", h, vh, 0.05),
        (
            format!("{p}ssm_conv1d.weight"),
            GgufTensorType::F32,
            vec![geom.ssm_d_conv as u64, cc as u64],
            f32_b(&vec![0.12; geom.ssm_d_conv * cc]),
        ),
        f1("ssm_norm.weight", geom.ssm_state_size, 1.0),
        f1("ssm_dt.bias", vh, 0.05),
        f1("ssm_a", vh, -0.25),
        (
            format!("{p}ffn_gate_inp_shexp.weight"),
            GgufTensorType::BF16,
            vec![h as u64],
            bf16_b(&vec![0.1; h]),
        ),
        q2("ffn_gate_shexp.weight", h, sff, 0.02),
        q2("ffn_up_shexp.weight", h, sff, 0.02),
        q2("ffn_down_shexp.weight", sff, h, 0.01),
    ];
    for hp in ["hc_attn_", "hc_ffn_"] {
        tensors.extend([
            f1(&format!("{hp}norm.weight"), hcd, 1.0),
            b2(&format!("{hp}down.weight"), hcd, lr, 0.02),
            b2(&format!("{hp}up.weight"), lr, hcd, 0.02),
            b2(&format!("{hp}inject.weight"), hcd, geom.hc_count, 0.05),
        ]);
    }
    let meta = [(
        "general.architecture",
        GgufMetadataValue::String("qwen4exp".to_owned()),
    )];
    let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = tensors
        .iter()
        .map(|(n, t, d, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    Ok(build_gguf_v3_bytes(&meta, &refs, GGUF_DEFAULT_ALIGNMENT)?)
}

pub(super) fn monolithic_strata_greedy(
    model: &StrataModel,
    prompt_tokens: &[u32],
    budget: usize,
) -> TestResult<Vec<u32>> {
    let mut state = model.new_session_state()?;
    let mut logits = vec![0.0_f32; model.geometry().n_vocab];
    model.prefill_tokens(&mut state, prompt_tokens, &mut logits, None)?;
    let mut out = Vec::with_capacity(budget);
    for step in 0..budget {
        let tok = argmax_tie_lowest(&logits);
        if model.tokenizer().is_stop_token(tok) {
            break;
        }
        out.push(tok);
        if step + 1 < budget {
            model.decode_token(&mut state, tok, &mut logits, None)?;
        }
    }
    Ok(out)
}
