use super::logits_offer_a_choice;

const EOS: u32 = 3;

fn excluded(tok: u32) -> bool {
    tok == EOS
}

#[test]
fn real_logits_offer_a_choice() {
    let logits = [0.1, 2.5, -1.0, 7.0, 0.3];
    assert!(logits_offer_a_choice(&logits, excluded));
}

#[test]
fn all_zero_logits_left_by_a_restore_are_rejected() {
    let logits = [0.0_f32; 32];
    assert!(!logits_offer_a_choice(&logits, excluded));
}

#[test]
fn uniform_logits_are_rejected() {
    let logits = [1.25_f32; 16];
    assert!(!logits_offer_a_choice(&logits, excluded));
}

#[test]
fn one_hot_fast_argmax_buffer_is_rejected() {
    let mut logits = [f32::NEG_INFINITY; 16];
    logits[7] = 1.0;
    assert!(!logits_offer_a_choice(&logits, excluded));
}

#[test]
fn one_hot_fast_argmax_buffer_on_eos_is_rejected() {
    let mut logits = [f32::NEG_INFINITY; 16];
    logits[EOS as usize] = 1.0;
    assert!(!logits_offer_a_choice(&logits, excluded));
}

#[test]
fn only_eos_differs_from_otherwise_uniform_logits_is_rejected() {
    let mut logits = [0.0_f32; 16];
    logits[EOS as usize] = 9.0;
    assert!(!logits_offer_a_choice(&logits, excluded));
}

#[test]
fn nan_and_inf_entries_are_ignored_but_real_choices_survive() {
    let logits = [f32::NAN, f32::INFINITY, 0.5, f32::NEG_INFINITY, -0.5];
    assert!(logits_offer_a_choice(&logits, excluded));
}

#[test]
fn empty_logits_are_rejected() {
    assert!(!logits_offer_a_choice(&[], excluded));
}

#[test]
fn build_inline_multimodal_plan_for_request_preserves_tools_and_thinking() -> flm_common::Result<()>
{
    use std::{collections::HashMap, sync::Arc};

    use flm_agent::{Message, Role, ToolName, ToolSpec};
    use flm_engine::Engine;
    use flm_model::ModelConfig;
    use flm_tokenizer::{BpeTokenizer, MediaRef};

    let b2u = flm_tokenizer::bpe_constants::bytes_to_unicode();
    let mut vocab: HashMap<String, u32> = HashMap::with_capacity(320);
    for (idx, ch) in b2u.into_iter().enumerate() {
        let id = u32::try_from(idx).expect("byte index fits in u32");
        vocab.insert(ch.to_string(), id);
    }
    vocab.insert("<|vision_start|>".to_owned(), 256);
    vocab.insert("<|vision_end|>".to_owned(), 257);
    vocab.insert("<|image_pad|>".to_owned(), 258);
    vocab.insert("<|im_start|>".to_owned(), 259);
    vocab.insert("<|im_end|>".to_owned(), 260);
    vocab.insert("<|endoftext|>".to_owned(), 261);
    let tokenizer = Arc::new(BpeTokenizer::from_vocab(vocab, Some(261), None));

    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 320,
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.model_type = Some("qwen3_5".to_owned());
    let model = flm_model::Model::zeros(flm_engine::create_cpu_device(), &config);
    let engine = Engine::new(
        Arc::new(model),
        tokenizer,
        flm_common::GenerationConfig::default(),
    )?
    .with_force_cpu(true);

    let img_ref = MediaRef::from_bytes(b"\x89PNG\r\n\x1a\ntiny-tool-mm-payload");
    let tool = ToolSpec::from_schema::<flm_agent::ListModelsArgs>(
        ToolName::new("list_models"),
        "List available local models",
    );
    let base_req = crate::types::GenerateRequest {
        messages: vec![Message::new(
            Role::User,
            format!(
                "[Image: shot.png (image/png, sha256={})] Check",
                img_ref.to_hex()
            ),
        )],
        enable_thinking: Some(false),
        ..crate::types::GenerateRequest::default()
    };
    let mut tools_and_think_req = base_req.clone();
    tools_and_think_req.enable_thinking = Some(true);
    tools_and_think_req.tools = vec![tool];

    let plan_base =
        crate::worker::chat_conv::build_inline_multimodal_plan_for_request(&engine, &base_req)
            .map_err(|err| flm_common::Error::Config(err.to_string()))?
            .ok_or_else(|| flm_common::Error::Config("expected base multimodal plan".to_owned()))?;
    let plan_rich = crate::worker::chat_conv::build_inline_multimodal_plan_for_request(
        &engine,
        &tools_and_think_req,
    )
    .map_err(|err| flm_common::Error::Config(err.to_string()))?
    .ok_or_else(|| flm_common::Error::Config("expected rich multimodal plan".to_owned()))?;

    assert!(
        plan_rich.ids().len() > plan_base.ids().len(),
        "recovery multimodal plan must preserve tools and thinking tokens ({} vs {})",
        plan_rich.ids().len(),
        plan_base.ids().len()
    );
    let decoded_rich = engine.tokenizer.decode(plan_rich.ids(), false)?;
    assert!(
        decoded_rich.contains("list_models"),
        "recovery multimodal plan must include tool declaration: {decoded_rich:?}"
    );
    Ok(())
}
