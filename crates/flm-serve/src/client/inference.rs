//! [`crate::InferenceBackend`] implementation for [`super::RemoteBackend`].
//!
//! Enforces `docs/design/application_surface.md` §15.2, `docs/design/serve.md` §16.6: unified inference backend interface for remote targets.

#![forbid(unsafe_code)]

use flm_common::GenerationConfig;

use crate::{
    api::tool_dto::DeviceInfoReport,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    client::backend::RemoteBackend,
    names,
};

impl InferenceBackend for RemoteBackend {
    fn model_name(&self) -> &str {
        self.model_name()
    }

    /// The remote protocol carries no chat-template declaration and `flm-tokenizer` has no
    /// neutral style, so the adapter returns any configured style or refuses local templating.
    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        if let Some(style) = self.config().chat_template_style {
            Ok(style)
        } else {
            Err(ChatTemplateStyleError::Undeclared {
                model: self.model_name().to_owned(),
            })
        }
    }

    /// The remote's weights are not visible to this client; every field is unknown.
    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn encode(&self, prompt: &str, add_special: bool) -> Result<Vec<u32>, String> {
        #[cfg(target_arch = "wasm32")]
        {
            tracing::debug!(
                prompt_len = prompt.len(),
                add_special,
                "Synchronous encode called on wasm32"
            );
            Err(
                "Synchronous encode is unsupported on wasm32; use async tokenize endpoint"
                    .to_owned(),
            )
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            self.execute_sync_tokenize(prompt, add_special)
        }
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        #[cfg(target_arch = "wasm32")]
        {
            tracing::debug!(
                token_count = tokens.len(),
                "Synchronous decode called on wasm32"
            );
            Err(
                "Synchronous decode is unsupported on wasm32; use async detokenize endpoint"
                    .to_owned(),
            )
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            self.execute_sync_detokenize(tokens)
        }
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        prompt: &str,
        config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        #[cfg(target_arch = "wasm32")]
        {
            let cb_ptr = std::ptr::from_mut(callback);
            tracing::debug!(
                prompt_len = prompt.len(),
                has_config = config.is_some(),
                max_tokens = ?max_tokens,
                seed = ?seed,
                greedy,
                ?cb_ptr,
                "Synchronous generate_stream called on wasm32"
            );
            Err(
                "Synchronous generate_stream is unsupported on wasm32; use stream_chat_events"
                    .to_owned(),
            )
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            self.execute_sync_generate(prompt, config, max_tokens, seed, greedy, callback)
        }
    }

    fn has_constrained_decoding(&self) -> bool {
        true
    }

    fn supports_reasoning(&self) -> bool {
        true
    }

    fn supports_tools(&self) -> bool {
        true
    }

    fn max_context_length(&self) -> Option<usize> {
        None
    }

    fn quantization_method(&self) -> &str {
        names::QUANTIZATION_4BIT_AFFINE
    }

    fn adapter_name(&self) -> String {
        let endpoint = self.config().endpoint_url.as_str();
        let mut name = String::with_capacity(names::REMOTE_ADAPTER_PREFIX.len() + endpoint.len());
        name.push_str(names::REMOTE_ADAPTER_PREFIX);
        name.push_str(endpoint);
        name
    }

    fn execution_path(&self) -> &'static str {
        names::EXECUTION_PATH_REMOTE_HTTP
    }

    fn device_info(&self) -> DeviceInfoReport {
        DeviceInfoReport::from_backend(self)
    }
}
