//! Asynchronous token generator stream for web and async environments.

use crate::{
    sampling::SamplingOptions,
    state::SessionState,
    state_machine::{
        adapter::{GpuCompletion, NativePollCompletion},
        drivers::decode_step_async_with_waiter,
    },
};

/// Streaming async token generator for web and async environments.
#[derive(Debug)]
pub struct AsyncTokenGenerator<'a, W: GpuCompletion = NativePollCompletion> {
    engine: &'a crate::Engine,
    session: SessionState,
    logits: Vec<f32>,
    remaining_tokens: usize,
    options: SamplingOptions,
    eos_id: u32,
    is_first: bool,
    finished: bool,
    waiter: W,
}

impl<'a, W: GpuCompletion> AsyncTokenGenerator<'a, W> {
    /// Create a new async token generator.
    #[must_use]
    pub const fn new(
        engine: &'a crate::Engine,
        session: SessionState,
        logits: Vec<f32>,
        remaining_tokens: usize,
        options: SamplingOptions,
        eos_id: u32,
        waiter: W,
    ) -> Self {
        Self {
            engine,
            session,
            logits,
            remaining_tokens,
            options,
            eos_id,
            is_first: true,
            finished: false,
            waiter,
        }
    }

    /// Borrow the session state.
    #[must_use]
    pub const fn session(&self) -> &SessionState {
        &self.session
    }

    /// Mutably borrow the session state.
    pub const fn session_mut(&mut self) -> &mut SessionState {
        &mut self.session
    }

    /// Generated token history.
    #[must_use]
    pub fn token_history(&self) -> &[u32] {
        &self.session.token_history
    }

    /// Number of tokens remaining in budget.
    #[must_use]
    pub const fn remaining_tokens(&self) -> usize {
        self.remaining_tokens
    }

    /// Asynchronously generate the next token.
    pub async fn next_token(&mut self) -> Option<flm_common::Result<u32>> {
        if self.finished || self.remaining_tokens == 0 {
            return None;
        }

        let step_opts = self
            .options
            .for_step(self.is_first, self.engine.first_token_greedy());

        let token = match self.session.sample_token_step_with_workspace(
            &mut self.logits,
            &self.session.token_history,
            &step_opts,
            None,
            None,
        ) {
            Ok(t) => t,
            Err(e) => {
                self.finished = true;
                self.session.handle_nan_poisoning();
                return Some(Err(e));
            }
        };

        self.is_first = false;
        self.remaining_tokens -= 1;

        if token == self.eos_id || self.engine.tokenizer.is_eos(token) {
            self.finished = true;
            return None;
        }

        let next_options = self
            .options
            .for_step(false, self.engine.first_token_greedy());
        self.session.set_cpu_logits_required(
            crate::sampling::InlineSamplingPlan::requires_host_logits(&next_options),
        );
        self.session.set_sampling_options(next_options);

        if let Err(e) = decode_step_async_with_waiter(
            &self.engine.model,
            token,
            &mut self.session,
            &mut self.logits,
            &self.waiter,
        )
        .await
        {
            self.finished = true;
            if matches!(e, flm_common::Error::NanPoisoning(_)) {
                self.session.handle_nan_poisoning();
            }
            return Some(Err(e));
        }

        Some(Ok(token))
    }
}
