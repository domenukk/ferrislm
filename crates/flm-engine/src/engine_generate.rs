#![forbid(unsafe_code)]
//! High-level streaming, constrained, and speculative text generation methods on [`Engine`].

use flm_common::{GenerationConfig, Result};

use crate::{
    AsyncTokenGenerator, Drafter, Engine, GpuCompletion, NativePollCompletion, SamplingOptions,
    SchemaConstraint, SpeculativeExecutionParams, SpeculativeOptions, SpeculativeTokenGenerator,
    TokenGenerator, prefill,
    speculative::{
        DEFAULT_TIER0_SPECULATIVE_MAX_K, Tier0PromptNgramDrafter,
        is_tier0_speculative_default_enabled, tier0_depth_controller,
    },
};

impl Engine {
    /// Create a streaming token generator initialized with a prompt and an optional schema constraint.
    ///
    /// # Errors
    /// Returns an error if session creation, prefill, or EOS token resolution fails.
    pub fn generator_with_constraint(
        &self,
        prompt_tokens: &[u32],
        cfg_override: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        constraint: Option<SchemaConstraint>,
    ) -> Result<TokenGenerator<'_>> {
        let mut g = self.generator(prompt_tokens, cfg_override, max_tokens, seed, greedy)?;
        if let Some(c) = constraint {
            g = g.with_schema_constraint(c);
        }
        Ok(g)
    }

    /// Create an asynchronous streaming token generator for web / async environments.
    ///
    /// # Errors
    /// Returns an error if session creation, prefill, or EOS token resolution fails.
    pub fn generator_async(
        &self,
        prompt_tokens: &[u32],
        cfg_override: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
    ) -> Result<AsyncTokenGenerator<'_>> {
        self.generator_async_with_waiter(
            prompt_tokens,
            cfg_override,
            max_tokens,
            seed,
            greedy,
            NativePollCompletion::new(),
        )
    }

    /// Create an asynchronous streaming token generator with a custom [`GpuCompletion`].
    ///
    /// # Errors
    /// Returns an error if session creation, prefill, or EOS token resolution fails.
    pub fn generator_async_with_waiter<W: GpuCompletion>(
        &self,
        prompt_tokens: &[u32],
        cfg_override: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        waiter: W,
    ) -> Result<AsyncTokenGenerator<'_, W>> {
        let config = cfg_override.unwrap_or(&self.default_gen_config);
        let max_gen = max_tokens.or(config.max_new_tokens).unwrap_or(128);
        let mut session = self.create_session()?;
        let mut logits = vec![0.0f32; self.model.config.vocab_size];
        prefill(
            &self.model,
            prompt_tokens,
            &mut session,
            Some(self.prefill_chunk_size),
            &mut logits,
        )?;
        let options =
            SamplingOptions::from_generation_config(config, seed, greedy).with_resolved_seed();
        let steady_options = options.for_step(false, self.first_token_greedy());
        session.set_cpu_logits_required(crate::sampling::InlineSamplingPlan::requires_host_logits(
            &steady_options,
        ));
        Ok(AsyncTokenGenerator::new(
            self,
            session,
            logits,
            max_gen,
            options,
            self.eos_token_id()?,
            waiter,
        ))
    }
    /// Stream generated text tokens to a callback until completion or cancellation.
    ///
    /// # Errors
    /// Returns an error if tokenization, generation, or token callback fails.
    pub fn generate_stream<F>(
        &self,
        prompt: &str,
        cfg_override: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        on_token: F,
    ) -> Result<String>
    where
        F: FnMut(&str, u32) -> Result<bool>,
    {
        self.generate_stream_constrained(
            prompt,
            SpeculativeOptions {
                cfg_override,
                max_tokens,
                seed,
                greedy,
            },
            None,
            on_token,
        )
    }

    /// Stream generated text tokens constrained by an optional [`SchemaConstraint`] (`L143.C.1`).
    ///
    /// # Errors
    /// Returns an error if tokenization, constrained generation, or token callback fails.
    pub fn generate_stream_constrained<F>(
        &self,
        prompt: &str,
        options: SpeculativeOptions<'_>,
        constraint: Option<SchemaConstraint>,
        mut on_token: F,
    ) -> Result<String>
    where
        F: FnMut(&str, u32) -> Result<bool>,
    {
        let prompt_tokens = self.tokenizer.encode(prompt, true)?;
        tracing::debug!(prompt = %prompt, ?prompt_tokens, "Encoded prompt tokens");
        if prompt_tokens.is_empty() {
            return Ok(String::new());
        }
        let mut generated_ids = Vec::new();
        let mut stream_decoder = flm_tokenizer::Utf8StreamDecoder::new();
        if constraint.is_none() && is_tier0_speculative_default_enabled() {
            let generator = self
                .tier0_speculative_generator(
                    &prompt_tokens,
                    DEFAULT_TIER0_SPECULATIVE_MAX_K,
                    options,
                )?
                .with_flush_on_exhaustion(false);
            for token_res in generator {
                let token = token_res?;
                generated_ids.push(token);
                let token_bytes = self.tokenizer.decode_bytes(&[token], false)?;
                if !on_token(&stream_decoder.push_bytes(&token_bytes), token)? {
                    break;
                }
            }
        } else {
            let generator = self.generator_with_constraint(
                &prompt_tokens,
                options.cfg_override,
                options.max_tokens,
                options.seed,
                options.greedy,
                constraint,
            )?;
            for token_res in generator {
                let token = token_res?;
                generated_ids.push(token);
                let token_bytes = self.tokenizer.decode_bytes(&[token], false)?;
                if !on_token(&stream_decoder.push_bytes(&token_bytes), token)? {
                    break;
                }
            }
        }
        let tail = stream_decoder.finish();
        if !tail.is_empty() {
            on_token(&tail, self.eos_token_id()?)?;
        }
        self.tokenizer.decode(&generated_ids, true)
    }

    /// Run full text generation given a prompt string constrained by a JSON schema.
    ///
    /// # Errors
    /// Returns an error if tokenization or constrained generation fails.
    pub fn generate_with_constraint(
        &self,
        prompt: &str,
        cfg_override: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        constraint: SchemaConstraint,
    ) -> Result<String> {
        let prompt_tokens = self.tokenizer.encode(prompt, true)?;
        if prompt_tokens.is_empty() {
            return Ok(String::new());
        }
        let generator = self
            .generator(&prompt_tokens, cfg_override, max_tokens, None, false)?
            .with_schema_constraint(constraint);
        self.tokenizer
            .decode(&generator.collect::<Result<Vec<u32>>>()?, true)
    }

    /// Run full text generation given a prompt string.
    ///
    /// # Errors
    /// Returns an error if tokenization or generation fails.
    pub fn generate(
        &self,
        prompt: &str,
        cfg_override: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
    ) -> Result<String> {
        self.generate_stream(prompt, cfg_override, max_tokens, None, false, |_, _| {
            Ok(true)
        })
    }

    /// Create a speculative streaming token generator initialized with a prompt and drafter (`docs/design/numerics_and_quant.md` §6.10).
    ///
    /// # Errors
    /// Returns an error if session creation or prefill fails.
    pub fn speculative_generator<'a>(
        &'a self,
        prompt_tokens: &[u32],
        drafter: Box<dyn Drafter + 'a>,
        max_k: usize,
        options: SpeculativeOptions<'_>,
    ) -> Result<SpeculativeTokenGenerator<'a>> {
        let config = options.cfg_override.unwrap_or(&self.default_gen_config);
        let max_gen = options.max_tokens.or(config.max_new_tokens).unwrap_or(128);
        let mut session = self.create_session()?;
        let mut logits = vec![0.0f32; self.model.config.vocab_size];
        prefill(
            &self.model,
            prompt_tokens,
            &mut session,
            Some(self.prefill_chunk_size),
            &mut logits,
        )?;
        let sampling_options =
            SamplingOptions::from_generation_config(config, options.seed, options.greedy)
                .with_resolved_seed();
        let params = SpeculativeExecutionParams {
            drafter,
            max_k,
            sampling_options,
            eos_id: self.eos_token_id()?,
            max_gen,
        };
        Ok(SpeculativeTokenGenerator::new(
            self, session, logits, params,
        ))
    }

    /// Create a default zero-VRAM Tier-0 (`PromptLookup` + `NgramSessionCache`) speculative token
    /// generator governed by [`crate::SpeculativeDepthController`] and single-pass `M = K + 1`
    /// verification (`L190.C`).
    ///
    /// # Errors
    /// Returns an error if session creation, prefill, or EOS resolution fails.
    pub fn tier0_speculative_generator<'a>(
        &'a self,
        prompt_tokens: &[u32],
        max_k: usize,
        options: SpeculativeOptions<'_>,
    ) -> Result<SpeculativeTokenGenerator<'a>> {
        let effective_k = max_k.max(1);
        let drafter: Box<dyn Drafter + 'a> = Box::new(Tier0PromptNgramDrafter::default());
        let generator = self.speculative_generator(prompt_tokens, drafter, effective_k, options)?;
        Ok(generator.with_depth_controller(tier0_depth_controller(effective_k)))
    }
}
