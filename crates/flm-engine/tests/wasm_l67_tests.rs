// verification-level: V5
//! WASM tests for Engine and CPU MoE fallback execution under Sequential parallelism (`L67.0.6`).
#![cfg(target_arch = "wasm32")]
#![cfg(test)]

mod wasm_tests {
    use std::sync::Arc;

    use wasm_bindgen_test::*;
    wasm_bindgen_test_configure!(run_in_browser);

    use flm_common::plan::Parallelism;
    use flm_engine::Engine;
    use flm_model::ModelConfig;

    const TEST_NUM_LAYERS: usize = 1;
    const TEST_HIDDEN_SIZE: usize = 64;
    const TEST_ATTENTION_HEADS: usize = 4;
    const TEST_KV_HEADS: usize = 4;
    const TEST_HEAD_DIM: usize = 16;
    const TEST_INTERMEDIATE_SIZE: usize = 128;
    const TEST_MOE_INTERMEDIATE_SIZE: usize = 64;
    const TEST_NUM_EXPERTS: usize = 4;
    const TEST_EXPERTS_PER_TOKEN: usize = 2;
    const TEST_VOCAB_SIZE: usize = 64;
    const TEST_MAX_POSITION_EMBEDDINGS: usize = 128;
    const MAX_NEW_TOKENS: usize = 1;

    #[wasm_bindgen_test]
    fn test_l67_0_6_wasm_engine_cpu_moe_fallback_no_thread_spawn() {
        let cap = Parallelism::host();
        assert_eq!(cap, Parallelism::Sequential);
        assert_eq!(cap.worker_count(), 1);
        assert!(!cap.supports_threads());
        assert_eq!(cap.effective_pool_threads(4), 0);

        let mut config =
            ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
                .expect("TinyModelSpec config must parse");
        config.num_hidden_layers = TEST_NUM_LAYERS;
        config.hidden_size = TEST_HIDDEN_SIZE;
        config.num_attention_heads = TEST_ATTENTION_HEADS;
        config.num_key_value_heads = TEST_KV_HEADS;
        config.head_dim = TEST_HEAD_DIM;
        config.intermediate_size = TEST_INTERMEDIATE_SIZE;
        config.moe_intermediate_size = TEST_MOE_INTERMEDIATE_SIZE;
        config.moe_shared_expert_intermediate_size = TEST_MOE_INTERMEDIATE_SIZE;
        config.num_experts = TEST_NUM_EXPERTS;
        config.num_experts_per_tok = TEST_EXPERTS_PER_TOKEN;
        config.vocab_size = TEST_VOCAB_SIZE;
        config.max_position_embeddings = TEST_MAX_POSITION_EMBEDDINGS;

        let device = Arc::new(flm_ops::CpuDevice::new());
        let tokenizer = Arc::new(flm_tokenizer::BpeTokenizer::dummy());

        let engine = Engine::with_dummy(device, &config, tokenizer)
            .expect("Engine::with_dummy initialization")
            .with_force_cpu(true);

        let prompt = [1u32, 2u32, 3u32];
        let mut generator = engine
            .generator(&prompt, None, Some(MAX_NEW_TOKENS), None, true)
            .expect("Engine::generator");

        let token = generator.next();
        assert!(
            token.is_some(),
            "Expected generated token from CPU MoE fallback"
        );
        let token_res = token.expect("Token result");
        assert!(
            token_res.is_ok(),
            "Token generation succeeded without error"
        );
    }
}
