//! `TerminalExecutionSink` implementation for `TerminalSessionHub`.

use super::{Arc, Path, PathBuf, TerminalChunk, TerminalSessionHub};

impl flm_agent::TerminalExecutionSink for TerminalSessionHub {
    fn begin_block(
        &self,
        origin: flm_agent::TerminalExecutionOrigin,
        engine: flm_agent::terminal::TerminalEngineKind,
        command: &str,
        cwd: &Path,
    ) -> flm_agent::CommandBlockId {
        let raw_id = self
            .next_block_id
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let block_id = flm_agent::CommandBlockId(raw_id);
        let raw_ts = crate::types::current_timestamp_millis();
        let started_at_ms = match u64::try_from(raw_ts).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 1,
        };
        let effective_cwd = if cwd == Path::new(".") {
            self.shared_cwd.get()
        } else {
            cwd.to_path_buf()
        };
        let block = flm_agent::TerminalCommandBlock::new(
            block_id,
            engine,
            command.to_owned(),
            origin.clone(),
            (started_at_ms, 0),
            (Vec::new(), Vec::new()),
            (None, Vec::new()),
        );
        {
            let mut blocks_guard = match self.blocks.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            blocks_guard.push(block);
        }
        {
            let session_guard = match self.active_session.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let header = format!("$ {command}\n");
            let written_hdr = session_guard.scrollback.append(&header);
            tracing::trace!(
                ?written_hdr,
                "appended command header to terminal scrollback"
            );
            session_guard.persist_best_effort();
        }
        self.emit_chat_event(&crate::events::ChatEvent::TerminalBlockStarted {
            block_id,
            origin,
            command: command.to_owned(),
            cwd: effective_cwd,
        });
        block_id
    }

    fn append_chunk(&self, block_id: flm_agent::CommandBlockId, text: &str, is_stderr: bool) {
        if text.is_empty() {
            return;
        }
        let seq = self
            .next_seq
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        {
            let mut blocks_guard = match self.blocks.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(block) = blocks_guard.iter_mut().find(|b| b.id == block_id) {
                if is_stderr {
                    block.stderr_bytes.extend_from_slice(text.as_bytes());
                } else {
                    block.stdout_bytes.extend_from_slice(text.as_bytes());
                }
            }
        }
        {
            let mut session_guard = match self.active_session.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let written_chunk = session_guard.scrollback.append(text);
            if text.ends_with('\n') {
                tracing::trace!(?written_chunk, "appended terminal chunk");
            } else {
                let written_nl = session_guard.scrollback.append("\n");
                tracing::trace!(
                    ?written_chunk,
                    ?written_nl,
                    "appended terminal chunk with newline"
                );
            }
            session_guard.push_bounded_chunk(TerminalChunk::plain(seq, text.to_owned(), is_stderr));
            session_guard.persist_best_effort();
        }
        self.emit_chat_event(&crate::events::ChatEvent::TerminalOutputDelta {
            block_id,
            seq,
            text: text.to_owned(),
            is_stderr,
        });
    }

    fn finish_block(
        &self,
        block_id: flm_agent::CommandBlockId,
        status: flm_agent::TerminalBlockStatus,
        duration_ms: Option<u64>,
        ending_cwd: &Path,
    ) {
        {
            let was_removed = match self.cancellation_hooks.write() {
                Ok(mut g) => g.remove(&block_id).is_some(),
                Err(poisoned) => poisoned.into_inner().remove(&block_id).is_some(),
            };
            tracing::trace!(
                block_id = ?block_id,
                was_removed,
                "removed terminal block completion hook"
            );
        }

        if ending_cwd != Path::new(".")
            && ending_cwd.is_dir()
            && let Err(err) = self.shared_cwd.set(ending_cwd)
        {
            tracing::warn!(
                "failed to update shared cwd to {}: {err}",
                ending_cwd.display()
            );
        }

        let mut diagnostic_slices = Vec::new();
        {
            let mut blocks_guard = match self.blocks.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(block) = blocks_guard.iter_mut().find(|b| b.id == block_id) {
                let stderr_str = block.stderr_lossy().into_owned();
                let stdout_str = block.stdout_lossy().into_owned();
                diagnostic_slices = flm_agent::TerminalTracebackSlicer::slice(&stderr_str);
                if diagnostic_slices.is_empty() && !stdout_str.is_empty() {
                    diagnostic_slices = flm_agent::TerminalTracebackSlicer::slice(&stdout_str);
                }
                block.duration_ms = match duration_ms.as_ref() {
                    Some(&val) => val,
                    None => 0,
                };
                block.exit_code = status.exit_code();
                block.diagnostics.clone_from(&diagnostic_slices);
            }
        }

        self.emit_chat_event(&crate::events::ChatEvent::TerminalBlockFinished {
            block_id,
            status,
            duration_ms,
            diagnostic_slices,
        });
    }

    fn register_cancellation_hook(
        &self,
        block_id: flm_agent::CommandBlockId,
        cancel_fn: Arc<dyn Fn() + Send + Sync>,
    ) {
        let mut hooks = match self.cancellation_hooks.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        hooks.insert(block_id, cancel_fn);
    }

    fn interrupt_block(&self, block_id: flm_agent::CommandBlockId) -> bool {
        let hook_opt = {
            let mut hooks = match self.cancellation_hooks.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            hooks.remove(&block_id)
        };
        if let Some(hook) = hook_opt {
            hook();
            let end_cwd = self.shared_cwd.get();
            self.finish_block(
                block_id,
                flm_agent::TerminalBlockStatus::Cancelled,
                None,
                &end_cwd,
            );
            true
        } else {
            false
        }
    }

    fn is_shared_with_agent(&self) -> bool {
        Self::is_shared_with_agent(self)
    }

    fn set_share_with_agent(&self, shared: bool) {
        Self::set_share_with_agent(self, shared);
    }

    fn current_cwd(&self) -> PathBuf {
        self.shared_cwd.get()
    }

    fn blocks(&self) -> Vec<flm_agent::TerminalCommandBlock> {
        Self::blocks(self)
    }

    fn block(
        &self,
        block_id: flm_agent::CommandBlockId,
    ) -> Option<flm_agent::TerminalCommandBlock> {
        Self::block(self, block_id)
    }

    fn last_agent_seen_block_id(&self) -> u64 {
        self.last_agent_seen_block_id
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    fn advance_agent_seen_block_id(&self, seen_id: u64) {
        let prev = self
            .last_agent_seen_block_id
            .fetch_max(seen_id, std::sync::atomic::Ordering::SeqCst);
        tracing::trace!(prev, seen_id, "advanced last_agent_seen_block_id");
    }

    fn send_terminal_input(
        &self,
        block_id: Option<flm_agent::CommandBlockId>,
        stdin_text: Option<&str>,
        signal: Option<flm_agent::TerminalControlSignal>,
    ) -> Result<flm_agent::TerminalSendInputOutcome, flm_agent::terminal::TerminalError> {
        if Self::is_shared_with_agent(self) {
            let bridge_opt = match self.live_bridge.read() {
                Ok(g) => g.clone(),
                Err(poisoned) => poisoned.into_inner().clone(),
            };
            if let Some(bridge) = bridge_opt
                && let Some(outcome) = bridge.send_live_input(stdin_text, signal)?
            {
                return Ok(outcome);
            }
        }
        let resolved_id = block_id.or_else(|| Self::blocks(self).last().map(|b| b.id));
        if let Some(sig) = signal
            && let Some(id) = resolved_id
        {
            let interrupted = self.interrupt_block(id);
            return Ok(flm_agent::TerminalSendInputOutcome {
                block_id: Some(id.as_u64()),
                sent_bytes: 0,
                signal_sent: Some(sig.as_str().to_owned()),
                block_status: Some("cancelled".to_owned()),
                delivered: interrupted,
            });
        }
        Err(flm_agent::terminal::TerminalError::ExecutionFailed(
            "no active interactive PTY or running terminal block accepting stdin".to_owned(),
        ))
    }
}
