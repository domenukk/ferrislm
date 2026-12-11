use std::sync::Arc;

use flm_stream::{
    PrefetchCoordinator, ResidencyManager, StreamOptions,
    slots::{SlotPool, VulkanSlotPool},
};

use super::{
    attach_engine_resources, render_chat_template, render_prompt_once,
    resolve_request_thinking_option, should_add_generation_prompt,
};

#[test]
fn attach_engine_resources_attaches_shared_engine_resources() {
    let Ok(ctx) = gpu_compute::vulkan::Context::new() else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan context required"
        );
        flm_testkit::gpu::warn_no_gpu();
        return;
    };
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 1024,
    };
    let config = flm_model::ModelConfig::from_json_str(&spec.config_json_string()).expect("config");
    let Ok(engine) = flm_engine::Engine::with_dummy(
        Arc::new(ctx),
        &config,
        Arc::new(flm_tokenizer::BpeTokenizer::dummy()),
    ) else {
        return;
    };
    let mut state = flm_engine::SessionState::for_model_with_policy(&engine.model, &engine.policy);
    state.configure_iswa_ring_layouts(&engine.model, 0, false);
    state.assert_kv_budget_parity(&engine.model, &engine.policy);
    let slot_pool: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::new_host(4, 4096).expect("pool"));
    state.coordinator = Some(PrefetchCoordinator::with_optional_io(
        ResidencyManager::new(4),
        None,
        slot_pool,
        &StreamOptions::default(),
    ));
    attach_engine_resources(&mut state, &engine).expect("attach_engine_resources");
    assert!(state.coordinator.is_some());
}

#[test]
fn zero_token_system_warmup_omits_generation_prompt_for_prefix_extension() {
    use flm_tokenizer::{
        ChatMessage, ChatRole, CheckpointTemplateSource,
        chat_template::{ChatTemplate, ThinkingOption},
    };

    let sys = ChatMessage::new(ChatRole::System, "Wave Zone 0 shared system instructions.");
    let usr = ChatMessage::new(ChatRole::User, "Summarize task payload.");
    let warmup_msgs = [sys.clone()];
    let child_msgs = [sys, usr];

    let warmup_add_gen = should_add_generation_prompt(Some(0), false, &warmup_msgs);
    let child_add_gen = should_add_generation_prompt(Some(64), false, &child_msgs);
    let user_zero_add_gen = should_add_generation_prompt(Some(0), false, &child_msgs);

    assert!(
        !warmup_add_gen,
        "System-only max_tokens=0 Zone-0 warmup must omit trailing assistant generation prompt"
    );
    assert!(child_add_gen);
    assert!(user_zero_add_gen);

    let tpl = ChatTemplate::resolve(&CheckpointTemplateSource::from_model_type("qwen3_5"))
        .expect("resolve ChatMl template")
        .with_thinking(ThinkingOption::Off);
    let warmup_rendered =
        render_chat_template(&tpl, &warmup_msgs, warmup_add_gen).expect("render warmup");
    let child_rendered =
        render_chat_template(&tpl, &child_msgs, child_add_gen).expect("render child");

    assert!(
        child_rendered.starts_with(&warmup_rendered),
        "child prompt {child_rendered:?} must strictly extend Zone-0 warmup {warmup_rendered:?}"
    );
}

#[test]
fn enable_thinking_none_honors_checkpoint_template_default_and_explicit_overrides() {
    use flm_agent::{Message, Role};
    use flm_engine::{DevicePreference, Engine, select_compute_device};
    use flm_tokenizer::{
        CheckpointTemplateSource,
        chat_template::{ChatTemplate, ThinkingOption},
    };

    use crate::types::GenerateRequest;

    const QWEN3_MODEL_TYPE: &str = "qwen3";
    const GEMMA4_MODEL_TYPE: &str = "gemma4";
    const LLAMA_MODEL_TYPE: &str = "llama";
    const CHATML_THINK_OPEN_TAIL: &str = "<|im_start|>assistant\n<think>\n";
    const CHATML_THINK_EMPTY_TAIL: &str = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const GEMMA4_THINK_HEADER_MARKER: &str = "<|think|>";
    const TEST_PROMPT: &str = "hello";

    let qwen_tpl =
        ChatTemplate::resolve(&CheckpointTemplateSource::from_model_type(QWEN3_MODEL_TYPE))
            .expect("resolve qwen3 template");
    assert_eq!(
        resolve_request_thinking_option(&qwen_tpl, None),
        ThinkingOption::On
    );
    assert_eq!(
        resolve_request_thinking_option(&qwen_tpl, Some(false)),
        ThinkingOption::Off
    );
    assert_eq!(
        resolve_request_thinking_option(&qwen_tpl, Some(true)),
        ThinkingOption::On
    );

    let gemma_tpl = ChatTemplate::resolve(&CheckpointTemplateSource::from_model_type(
        GEMMA4_MODEL_TYPE,
    ))
    .expect("resolve gemma4 template");
    assert_eq!(
        resolve_request_thinking_option(&gemma_tpl, None),
        ThinkingOption::Off
    );
    assert_eq!(
        resolve_request_thinking_option(&gemma_tpl, Some(false)),
        ThinkingOption::Off
    );
    assert_eq!(
        resolve_request_thinking_option(&gemma_tpl, Some(true)),
        ThinkingOption::On
    );

    let llama_tpl =
        ChatTemplate::resolve(&CheckpointTemplateSource::from_model_type(LLAMA_MODEL_TYPE))
            .expect("resolve llama template");
    assert_eq!(
        resolve_request_thinking_option(&llama_tpl, None),
        ThinkingOption::Off
    );
    assert_eq!(
        resolve_request_thinking_option(&llama_tpl, Some(true)),
        ThinkingOption::Off
    );

    let cpu_dev = select_compute_device(DevicePreference::Cpu).expect("CPU device");
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 2048,
    };
    let build_req = |enable_thinking: Option<bool>| GenerateRequest {
        messages: vec![Message::new(Role::User, TEST_PROMPT)],
        enable_thinking,
        ..GenerateRequest::default()
    };

    let mut qwen_cfg =
        flm_model::ModelConfig::from_json_str(&spec.config_json_string()).expect("qwen config");
    qwen_cfg.model_type = Some(QWEN3_MODEL_TYPE.to_owned());
    let qwen_engine = Engine::with_dummy(
        Arc::clone(&cpu_dev),
        &qwen_cfg,
        Arc::new(flm_tokenizer::BpeTokenizer::dummy()),
    )
    .expect("qwen cpu engine");

    let qwen_auto = render_prompt_once(&qwen_engine, &build_req(None)).expect("qwen None render");
    assert!(
        qwen_auto.text.ends_with(CHATML_THINK_OPEN_TAIL),
        "qwen3 enable_thinking=None must preserve opt-out <think> default: {:?}",
        qwen_auto.text
    );
    let qwen_off =
        render_prompt_once(&qwen_engine, &build_req(Some(false))).expect("qwen Off render");
    assert!(
        qwen_off.text.ends_with(CHATML_THINK_EMPTY_TAIL),
        "qwen3 enable_thinking=Some(false) must force empty think block: {:?}",
        qwen_off.text
    );
    let qwen_on = render_prompt_once(&qwen_engine, &build_req(Some(true))).expect("qwen On render");
    assert!(
        qwen_on.text.ends_with(CHATML_THINK_OPEN_TAIL),
        "qwen3 enable_thinking=Some(true) must open <think>: {:?}",
        qwen_on.text
    );

    let mut gemma_cfg =
        flm_model::ModelConfig::from_json_str(&spec.config_json_string()).expect("gemma config");
    gemma_cfg.model_type = Some(GEMMA4_MODEL_TYPE.to_owned());
    let gemma_engine = Engine::with_dummy(
        cpu_dev,
        &gemma_cfg,
        Arc::new(flm_tokenizer::BpeTokenizer::dummy()),
    )
    .expect("gemma cpu engine");

    let gemma_auto =
        render_prompt_once(&gemma_engine, &build_req(None)).expect("gemma None render");
    assert!(
        !gemma_auto.text.contains(GEMMA4_THINK_HEADER_MARKER),
        "gemma4 enable_thinking=None must honor opt-in Off default: {:?}",
        gemma_auto.text
    );
    let gemma_off =
        render_prompt_once(&gemma_engine, &build_req(Some(false))).expect("gemma Off render");
    assert!(
        !gemma_off.text.contains(GEMMA4_THINK_HEADER_MARKER),
        "gemma4 enable_thinking=Some(false) must stay Off: {:?}",
        gemma_off.text
    );
    let gemma_on =
        render_prompt_once(&gemma_engine, &build_req(Some(true))).expect("gemma On render");
    assert!(
        gemma_on.text.contains(GEMMA4_THINK_HEADER_MARKER),
        "gemma4 enable_thinking=Some(true) must enable <|think|>: {:?}",
        gemma_on.text
    );
}
