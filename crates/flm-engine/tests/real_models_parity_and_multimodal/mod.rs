use super::*;

#[test]
fn test_l102_c1_dense_mlp_geglu_parity() -> TestResult {
    let device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let kernels = KernelRegistry::new(Arc::clone(&device))?;
    let (gate, gate_s, gate_b) = build_test_quant_linear(
        GEGLU_TEST_HIDDEN,
        GEGLU_TEST_INTER,
        GEGLU_TEST_GROUP_SIZE,
        SEED_GATE_PROJ,
    );
    let (up, up_s, up_b) = build_test_quant_linear(
        GEGLU_TEST_HIDDEN,
        GEGLU_TEST_INTER,
        GEGLU_TEST_GROUP_SIZE,
        SEED_UP_PROJ,
    );
    let (down, down_s, down_b) = build_test_quant_linear(
        GEGLU_TEST_INTER,
        GEGLU_TEST_HIDDEN,
        GEGLU_TEST_GROUP_SIZE,
        SEED_DOWN_PROJ,
    );

    let mlp_geglu = DenseMlp::new(gate.clone(), up.clone(), down.clone()).with_geglu(true);
    let mlp_swiglu = DenseMlp::new(gate, up, down).with_geglu(false);

    let x_in: Vec<f32> = (0..GEGLU_TEST_HIDDEN)
        .map(|i| {
            (f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * SIN_INPUT_STEP)
                .sin()
        })
        .collect();
    let mut cpu_geglu_out = vec![0.0_f32; GEGLU_TEST_HIDDEN];
    let mut cpu_swiglu_out = vec![0.0_f32; GEGLU_TEST_HIDDEN];
    mlp_geglu.forward(&x_in, &mut cpu_geglu_out);
    mlp_swiglu.forward(&x_in, &mut cpu_swiglu_out);
    assert_ne!(cpu_geglu_out, cpu_swiglu_out);

    let gate_wq = TypedBuffer::<u32>::storage_from_bytes(
        device.as_ref(),
        mlp_geglu.gate_proj.w_q.as_bytes(),
    )?;
    let gate_sc = TypedBuffer::<f32>::storage_from(device.as_ref(), &gate_s)?;
    let gate_bi = TypedBuffer::<f32>::storage_from(device.as_ref(), &gate_b)?;

    let up_wq =
        TypedBuffer::<u32>::storage_from_bytes(device.as_ref(), mlp_geglu.up_proj.w_q.as_bytes())?;
    let up_sc = TypedBuffer::<f32>::storage_from(device.as_ref(), &up_s)?;
    let up_bi = TypedBuffer::<f32>::storage_from(device.as_ref(), &up_b)?;

    let down_wq = TypedBuffer::<u32>::storage_from_bytes(
        device.as_ref(),
        mlp_geglu.down_proj.w_q.as_bytes(),
    )?;
    let down_sc = TypedBuffer::<f32>::storage_from(device.as_ref(), &down_s)?;
    let down_bi = TypedBuffer::<f32>::storage_from(device.as_ref(), &down_b)?;

    let in_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &x_in)?;
    let out_buf = TypedBuffer::<f32>::storage(device.as_ref(), GEGLU_TEST_HIDDEN)?;
    let gate_scratch = TypedBuffer::<f32>::storage(device.as_ref(), GEGLU_TEST_INTER)?;
    let up_scratch = TypedBuffer::<f32>::storage(device.as_ref(), GEGLU_TEST_INTER)?;
    let expert_idx = TypedBuffer::<u32>::storage_from(device.as_ref(), &[0_u32])?;

    let mut cmd = gpu_compute::CommandStream::new(Arc::clone(&device));
    cmd.reset()?;
    let mlp_kernels = DenseMlpKernels::from(&kernels);
    let bindings = DenseMlpRecordBindings {
        in_x: &in_buf,
        expert_indices: &expert_idx,
        out_y: &out_buf,
        proj: DenseMlpProjBindings {
            gate: flm_model::modules::ProjBindings::base(QuantProjBindings::separate_f32(
                &gate_wq, &gate_sc, &gate_bi,
            )),
            up: flm_model::modules::ProjBindings::base(QuantProjBindings::separate_f32(
                &up_wq, &up_sc, &up_bi,
            )),
            down: flm_model::modules::ProjBindings::base(QuantProjBindings::separate_f32(
                &down_wq, &down_sc, &down_bi,
            )),
        },
        scratch: DenseMlpScratchBindings {
            gate_buf: &gate_scratch,
            up_buf: &up_scratch,
            act_buf: None,
            lora_scratch: None,
        },
    };
    mlp_geglu.record(&mut cmd, &mlp_kernels, &bindings)?;
    cmd.submit_async()?;
    cmd.wait()?;
    let mut gpu_geglu_out = vec![0.0_f32; GEGLU_TEST_HIDDEN];
    out_buf.read_into(&mut gpu_geglu_out)?;

    flm_testkit::tolerance::assert_rel_l2(
        &gpu_geglu_out,
        &cpu_geglu_out,
        flm_testkit::tolerance::TOL_QMV_CPU_GPU_F32,
    );
    for (idx, (&cpu_v, &gpu_v)) in cpu_geglu_out.iter().zip(gpu_geglu_out.iter()).enumerate() {
        let diff = (cpu_v - gpu_v).abs();
        assert!(
            diff <= DENSE_MLP_QUANT_PARITY_TOLERANCE,
            "DenseMlp GeGLU record vs CPU mismatch at index {idx}: cpu={cpu_v}, gpu={gpu_v}, diff={diff}"
        );
    }
    Ok(())
}

#[test]
fn test_l102_c1_gqa_qkv_bias_and_rope_scaling_parity() -> TestResult {
    let device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let kernels = KernelRegistry::new(Arc::clone(&device))?;
    let x_in: Vec<f32> = (0..GEGLU_TEST_HIDDEN)
        .map(|i| {
            (f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * SIN_INPUT_STEP)
                .sin()
        })
        .collect();
    let in_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &x_in)?;

    let q_proj = QuantLinear::zeros_with_group_size(
        GEGLU_TEST_HIDDEN,
        GEGLU_TEST_HIDDEN,
        GEGLU_TEST_GROUP_SIZE,
    );
    let k_proj = QuantLinear::zeros_with_group_size(
        GEGLU_TEST_HIDDEN,
        GEGLU_TEST_HIDDEN,
        GEGLU_TEST_GROUP_SIZE,
    );
    let v_proj = QuantLinear::zeros_with_group_size(
        GEGLU_TEST_HIDDEN,
        GEGLU_TEST_HIDDEN,
        GEGLU_TEST_GROUP_SIZE,
    );
    let (o_proj, o_s, o_b) = build_test_quant_linear(
        GEGLU_TEST_HIDDEN,
        GEGLU_TEST_HIDDEN,
        GEGLU_TEST_GROUP_SIZE,
        SEED_O_PROJ,
    );
    let gqa_cfg = GqaConfig {
        num_heads: 1,
        num_kv_heads: 1,
        head_dim: GEGLU_TEST_HIDDEN,
        softcap: 0.0,
        sliding_window: 0,
        rope_theta: TEST_ROPE_THETA,
        rope_style: RopeStyle::Neox,
        attn_output_gate: false,
        partial_rotary_factor: TEST_PARTIAL_ROTARY,
    };
    let q_bias = vec![TEST_Q_BIAS_VAL; GEGLU_TEST_HIDDEN];
    let k_bias = vec![TEST_K_BIAS_VAL; GEGLU_TEST_HIDDEN];
    let v_bias = vec![TEST_V_BIAS_VAL; GEGLU_TEST_HIDDEN];
    let gqa = GqaAttention::new(
        gqa_cfg,
        GqaProjections {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm: None,
            k_norm: None,
        },
    )
    .with_qkv_biases(Some(q_bias), Some(k_bias), Some(v_bias))
    .with_rope_spec(&RopeSpec {
        theta: TEST_ROPE_THETA,
        style: RopeStyle::Neox,
        partial_rotary_factor: TEST_PARTIAL_ROTARY,
        scaling: RopeScaling::Linear {
            factor: TEST_ROPE_SCALE_FACTOR,
        },
    });

    let mut cache = GqaKvCache::new(1, GEGLU_TEST_HIDDEN);
    let mut attn_out = vec![0.0_f32; GEGLU_TEST_HIDDEN];
    gqa.try_forward(&x_in, 0, &mut cache, &mut attn_out)?;
    assert!(attn_out.iter().any(|&v| v.abs() > MIN_NONZERO_ATTN_MAG));

    let zero_wq =
        TypedBuffer::<u32>::storage_from_bytes(device.as_ref(), gqa.q_proj.w_q.as_bytes())?;
    let zero_groups = GEGLU_TEST_HIDDEN * GEGLU_TEST_HIDDEN.div_euclid(GEGLU_TEST_GROUP_SIZE);
    let zero_sc = TypedBuffer::<f32>::storage_from(device.as_ref(), &vec![0.0_f32; zero_groups])?;
    let zero_bi = TypedBuffer::<f32>::storage_from(device.as_ref(), &vec![0.0_f32; zero_groups])?;
    let o_wq = TypedBuffer::<u32>::storage_from_bytes(device.as_ref(), gqa.o_proj.w_q.as_bytes())?;
    let o_sc = TypedBuffer::<f32>::storage_from(device.as_ref(), &o_s)?;
    let o_bi = TypedBuffer::<f32>::storage_from(device.as_ref(), &o_b)?;
    let q_scratch = TypedBuffer::<f32>::storage(device.as_ref(), GEGLU_TEST_HIDDEN)?;
    let k_scratch = TypedBuffer::<f32>::storage(device.as_ref(), GEGLU_TEST_HIDDEN)?;
    let v_scratch = TypedBuffer::<f32>::storage(device.as_ref(), GEGLU_TEST_HIDDEN)?;
    let attn_scratch = TypedBuffer::<f32>::storage(device.as_ref(), GEGLU_TEST_HIDDEN)?;
    let gqa_out_buf = TypedBuffer::<f32>::storage(device.as_ref(), GEGLU_TEST_HIDDEN)?;
    let max_seq_len = 1usize;
    let kv_cache_buf =
        TypedBuffer::<f32>::storage(device.as_ref(), 2 * max_seq_len * GEGLU_TEST_HIDDEN)?;
    let k_slice = kv_cache_buf.try_slice(0..max_seq_len * GEGLU_TEST_HIDDEN)?;
    let v_slice = kv_cache_buf
        .try_slice(max_seq_len * GEGLU_TEST_HIDDEN..2 * max_seq_len * GEGLU_TEST_HIDDEN)?;
    let zero_proj = flm_model::modules::ProjBindings::base(QuantProjBindings::separate_f32(
        &zero_wq, &zero_sc, &zero_bi,
    ));
    let gqa_bindings = GqaRecordBindings {
        in_x: &in_buf,
        out_y: &gqa_out_buf,
        proj: GqaProjBindings {
            q: zero_proj,
            k: zero_proj,
            v: zero_proj,
            o: flm_model::modules::ProjBindings::base(QuantProjBindings::separate_f32(
                &o_wq, &o_sc, &o_bi,
            )),
        },
        scratch: GqaScratchBindings {
            q: &q_scratch,
            k: &k_scratch,
            v: &v_scratch,
            attn_out: &attn_scratch,
        },
        cache: GqaCacheBindings {
            kv_cache: &kv_cache_buf,
            k_slice: &k_slice,
            v_slice: &v_slice,
        },
        norm: GqaNormBindings::default(),
        lora_scratch: None,
    };
    let gqa_kernels = GqaRecordKernels::from_registry(&kernels, gqa.rope_style);
    let mut cmd = gpu_compute::CommandStream::new(Arc::clone(&device));
    cmd.reset()?;
    gqa.record(
        &mut cmd,
        &gqa_kernels,
        &gqa_bindings,
        GqaRecordParams {
            pos: 0,
            seq_len: 1,
            max_seq_len,
            cache_precision: None,
        },
    )?;
    cmd.submit_async()?;
    cmd.wait()?;
    let mut gpu_attn_out = vec![0.0_f32; GEGLU_TEST_HIDDEN];
    gqa_out_buf.read_into(&mut gpu_attn_out)?;
    for (idx, (&cpu_v, &gpu_v)) in attn_out.iter().zip(gpu_attn_out.iter()).enumerate() {
        let diff = (cpu_v - gpu_v).abs();
        assert!(
            diff <= PARITY_TOLERANCE,
            "GqaAttention QKV bias GPU record vs CPU mismatch at index {idx}: cpu={cpu_v}, gpu={gpu_v}, diff={diff}"
        );
    }
    assert_ne!(NormKind::GemmaRmsNorm, NormKind::RmsNorm);
    Ok(())
}

#[test]
fn test_multimodal_prompt_plan_with_real_jpeg_and_audio_e2e() -> TestResult {
    verify_gpu_serial_guard_mutual_exclusion();

    let root = models_root_dir();
    let tiny_dir = root.join(TINY_MODEL_SUBDIR);
    if !tiny_dir.join(MODEL_SAFETENSORS_FILENAME).exists() {
        return Ok(());
    }

    let serial = GpuSerialGuard::acquire();
    serial.assert_held();
    let device: Arc<dyn ComputeDevice> = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            assert!(
                !require_gpu_enabled(),
                "FLM_REQUIRE_GPU=1 Vulkan initialization failed in multimodal e2e test: {err}"
            );
            Arc::new(CpuDevice::new())
        }
    };
    let engine = Engine::load(device, &tiny_dir)?;
    let hidden_dim = engine.model.config.hidden_size;
    let vocab_size = engine.model.config.vocab_size;

    let edge0_jpeg = root.join(LABEL_EDGE0_8B).join(EDGE0_8B_JPEG_FILENAME);
    let jpeg_bytes = if edge0_jpeg.is_file() {
        std::fs::read(&edge0_jpeg)?
    } else {
        FALLBACK_JPEG_HEADER.to_vec()
    };
    let media_ref = MediaRef::from_bytes(&jpeg_bytes);
    let prompt_tokens = engine.tokenizer.encode(PROMPT_FRANCE_COMPLETION, true)?;
    let mut plan = PromptPlan::from_tokens(vec![prompt_tokens[0]]);
    let grid = flm_tokenizer::MediaGrid::new(
        MULTIMODAL_GRID_FRAMES,
        MULTIMODAL_GRID_HW,
        MULTIMODAL_GRID_HW,
    );
    let slot = flm_tokenizer::MediaSlot::new(
        media_ref.as_bytes(),
        flm_tokenizer::MediaKind::Image,
        grid,
        flm_tokenizer::MediaSource::StoreRef(media_ref.as_bytes()),
    )
    .with_placeholder_id(MULTIMODAL_PLACEHOLDER_ID);
    let slot_id = plan.add_media_slot(slot);
    plan.push_media_segment(slot_id, flm_tokenizer::MediaKind::Image, grid);
    for &tok in prompt_tokens.iter().skip(1) {
        plan.push_token(tok);
    }
    assert_eq!(plan.media().len(), 1);
    let num_media_rows = plan.media()[0].grid.token_count();
    let media_emb: Vec<f32> = (0..num_media_rows * hidden_dim)
        .map(|i| {
            let step = f32::from(match u16::try_from(i % MULTIMODAL_SIN_MOD).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            (step * MULTIMODAL_SIN_FREQ).sin() * MULTIMODAL_SIN_AMP
        })
        .collect();

    let mut session = engine.create_session()?;
    let mut logits = vec![0.0_f32; vocab_size];
    engine.prefill_plan_with_media(
        &plan,
        &[media_emb.as_slice()],
        &mut session,
        Some(PrefillChunkSize::new(MULTIMODAL_PREFILL_CHUNK)?),
        &mut logits,
    )?;
    assert!(logits.iter().all(|v| v.is_finite()));

    let mut generated_ids = Vec::with_capacity(MAX_NEW_TOKENS_BAILING);
    for _step in 0..MAX_NEW_TOKENS_BAILING {
        let next_tok = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(idx, _)| {
                u32::try_from(idx).expect("vocab index fits in u32")
            });
        generated_ids.push(next_tok);
        flm_engine::decode::decode_step(&engine.model, next_tok, &mut session, &mut logits)?;
    }
    let decoded_text = engine.tokenizer.decode(&generated_ids, true)?;
    drop(session);
    drop(logits);
    drop(engine);
    drop(serial);
    assert_clean_english_output(TINY_MODEL_SUBDIR, PROMPT_FRANCE_COMPLETION, &decoded_text);
    Ok(())
}

#[test]
fn test_qwen35_08b_and_qwen25_05b_real_english_and_gpu_parity() -> TestResult {
    if !real_weights_enabled() {
        return Ok(());
    }
    let serial = GpuSerialGuard::acquire();
    let mut verified_qwen35_08b = false;
    for (label, env_var, candidates, include_math, expect_thinking) in [
        (
            LABEL_QWEN35_08B,
            ENV_QWEN35_08B_DIR,
            CANDIDATES_QWEN35_08B,
            false,
            true,
        ),
        (
            LABEL_QWEN25_05B,
            ENV_QWEN25_05B_DIR,
            CANDIDATES_QWEN25_05B,
            true,
            false,
        ),
    ] {
        let Some(resolved_dir) = resolve_checkpoint_candidates(Some(env_var), candidates) else {
            continue;
        };
        if label == LABEL_QWEN35_08B {
            verified_qwen35_08b = true;
        }
        let dir: &Path = resolved_dir.as_path();
        let device = select_test_gpu_device(&serial)?;
        let backend = flm_engine::backend_kind_of(device.as_ref());
        eprintln!(
            "[{label} @ {}] Loading on backend={backend:?} ({})",
            dir.display(),
            device.name()
        );
        let gpu_engine = Engine::load(device, dir)?;
        let cpu_engine = Engine::new(
            Arc::clone(&gpu_engine.model),
            Arc::clone(&gpu_engine.tokenizer),
            gpu_engine.default_gen_config.clone(),
        )?
        .with_force_cpu(true);
        let cfg = greedy_generation_config(MAX_NEW_TOKENS_SHORT);
        let chat_template = ChatTemplate::for_model_dir(dir)?;
        assert_eq!(chat_template.supports_thinking, expect_thinking);

        let france_msgs = [ChatMessage::new(ChatRole::User, PROMPT_FRANCE_CHAT)];
        let on_rendered = chat_template
            .clone()
            .with_thinking(ThinkingOption::On)
            .render(&france_msgs, true)?;
        assert_eq!(on_rendered.contains(THINK_OPEN_TAG), expect_thinking);

        let chat_france = chat_template.render(&france_msgs, true)?;
        let turn1_messages = [
            ChatMessage::new(ChatRole::System, PROMPT_PERSONA_HELPFUL_ASSISTANT),
            ChatMessage::new(ChatRole::User, PROMPT_TEST_CHAT),
        ];
        let chat_test = chat_template.render(&turn1_messages, true)?;
        if expect_thinking {
            assert!(chat_test.ends_with(EMPTY_THINK_SUFFIX));
        } else {
            assert!(!chat_test.contains(THINK_OPEN_TAG));
        }
        let chat_math =
            chat_template.render(&[ChatMessage::new(ChatRole::User, PROMPT_MATH_CHAT)], true)?;
        let mut prompts: Vec<(&str, Option<&str>)> = vec![
            (PROMPT_FRANCE_COMPLETION, None),
            (chat_france.as_str(), Some(EXPECTED_PARIS)),
            (chat_test.as_str(), None),
        ];
        if include_math {
            prompts.push((chat_math.as_str(), Some(EXPECTED_FOUR)));
        }
        for (prompt, expected_opt) in prompts {
            let t0 = Instant::now();
            let cpu_out = generate_single_line_completion(&cpu_engine, prompt, &cfg)?;
            let cpu_ms = t0.elapsed().as_secs_f64() * MS_PER_SEC;
            let t1 = Instant::now();
            let gpu_out = generate_single_line_completion(&gpu_engine, prompt, &cfg)?;
            let gpu_ms = t1.elapsed().as_secs_f64() * MS_PER_SEC;
            eprintln!(
                "[{label}] prompt_len={}B cpu={cpu_ms:.1}ms gpu={gpu_ms:.1}ms out={gpu_out:?}",
                prompt.len()
            );
            assert_clean_english_output(label, prompt, &cpu_out);
            assert_clean_english_output(label, prompt, &gpu_out);
            assert!(
                !cpu_out.contains(FORBIDDEN_HTTP_SUBSTR)
                    && !cpu_out.contains(FORBIDDEN_YAHOO_SUBSTR)
            );
            assert!(
                !cpu_out
                    .to_ascii_lowercase()
                    .contains(FORBIDDEN_PROVIDE_USER_MESSAGE_SUBSTR)
            );
            if let Some(expected) = expected_opt {
                assert!(cpu_out.contains(expected), "{label} CPU got {cpu_out:?}");
                assert!(gpu_out.contains(expected), "{label} GPU got {gpu_out:?}");
                assert_eq!(
                    cpu_out.replace("**", "\""),
                    gpu_out.replace("**", "\""),
                    "{label} GPU and CPU greedy English outputs must match for {prompt:?}"
                );
            } else {
                let cpu_norm = cpu_out.replace("**", "\"");
                let gpu_norm = gpu_out.replace("**", "\"");
                let common_chars = cpu_norm
                    .chars()
                    .zip(gpu_norm.chars())
                    .take_while(|(a, b)| a == b)
                    .count();
                assert!(
                    common_chars
                        >= cpu_norm
                            .len()
                            .min(gpu_norm.len())
                            .min(PREFIX_PARITY_MIN_CHARS),
                    "{label} GPU and CPU greedy prefix diverged early: cpu={cpu_out:?} gpu={gpu_out:?}"
                );
            }
        }
        drop(cpu_engine);
        run_three_slice_ffi_flow(label, &gpu_engine, &chat_template, &cfg)?;
        run_multi_turn_gpu_chat(label, &gpu_engine, &chat_template, &cfg, include_math)?;
        drop(gpu_engine);
    }
    drop(serial);
    if require_gpu_enabled() {
        assert!(
            verified_qwen35_08b,
            "FLM_REQUIRE_GPU=1 expected {LABEL_QWEN35_08B} ({CANDIDATES_QWEN35_08B:?}) under {:?}",
            models_root_dir()
        );
    }
    Ok(())
}
