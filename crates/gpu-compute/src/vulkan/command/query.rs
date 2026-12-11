//! Query pool for GPU timestamp profiling.

use std::sync::Arc;

use ash::vk;

use crate::vulkan::{Error, Result, context::Inner};

/// A GPU query pool for timestamp profiling.
pub struct QueryPool {
    pub(crate) ctx: Arc<Inner>,
    pub(crate) pool: vk::QueryPool,
    pub(crate) count: u32,
    pub(crate) timestamp_period: f32,
}

impl std::fmt::Debug for QueryPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueryPool")
            .field("count", &self.count)
            .field("timestamp_period", &self.timestamp_period)
            .finish_non_exhaustive()
    }
}

impl QueryPool {
    /// Creates a new timestamp query pool capable of holding `count` timestamps.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnsupportedFeature`] if timestamps are not supported,
    /// or [`Error::Vulkan`] if query pool allocation fails.
    pub(crate) fn new(ctx: &Arc<Inner>, count: u32) -> Result<Self> {
        ctx.check_not_lost()?;
        if !ctx
            .info
            .enabled_features
            .contains(crate::vulkan::context::Feature::TIMESTAMPS)
        {
            return Err(Error::UnsupportedFeature(
                crate::vulkan::context::Feature::TIMESTAMPS,
            ));
        }

        let create_info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(count);

        // SAFETY: device is valid.
        let pool = unsafe { ctx.device.create_query_pool(&create_info, None)? };

        Ok(Self {
            ctx: Arc::clone(ctx),
            pool,
            count,
            timestamp_period: ctx.info.timestamp_period,
        })
    }

    /// Returns the raw Vulkan query pool handle.
    #[must_use]
    pub const fn raw(&self) -> vk::QueryPool {
        self.pool
    }

    /// Returns the capacity (number of queries) of this pool.
    #[must_use]
    pub const fn count(&self) -> u32 {
        self.count
    }

    /// Resets the queries in the specified range on the host.
    ///
    /// Uses `vkResetQueryPool` when the logical device enables `hostQueryReset` (Vulkan 1.2+ or
    /// `VK_EXT_host_query_reset`), and falls back to submitting a one-shot `vkCmdResetQueryPool`
    /// command buffer otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the context is lost, [`Error::OutOfBounds`] if the range
    /// overflows `self.count`, or a Vulkan error if the fallback command buffer reset fails.
    pub fn reset_host(&self, first: u32, count: u32) -> Result<()> {
        self.ctx.check_not_lost()?;
        let end = first.checked_add(count).ok_or(Error::OutOfBounds {
            offset: first as usize,
            requested: count as usize,
            len: self.count as usize,
        })?;
        if end > self.count {
            return Err(Error::OutOfBounds {
                offset: first as usize,
                requested: count as usize,
                len: self.count as usize,
            });
        }
        if count == 0 {
            return Ok(());
        }
        if self.ctx.has_host_query_reset {
            // SAFETY: Context is not lost, range is validated, and logical device enabled `hostQueryReset`.
            unsafe {
                self.ctx.device.reset_query_pool(self.pool, first, count);
            }
            return Ok(());
        }
        let submit = self.ctx.submit.lock().map_err(|_err| Error::DeviceLost)?;
        let device = &self.ctx.device;
        let cmd = submit.command_buffer;
        // SAFETY: Holding `submit` mutex ensures exclusive access to the reusable command buffer.
        unsafe { device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())? };
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` was just reset above.
        unsafe { device.begin_command_buffer(cmd, &begin_info)? };
        // SAFETY: `cmd` is recording and `(first..first+count)` is inside `self.count`.
        unsafe { device.cmd_reset_query_pool(cmd, self.pool, first, count) };
        // SAFETY: `cmd` is recording and balanced with `begin_command_buffer`.
        unsafe { device.end_command_buffer(cmd)? };
        // SAFETY: Fence is owned by `submit` and reset prior to submission.
        unsafe { device.reset_fences(&[submit.fence])? };
        let cmds = [cmd];
        let submit_info = vk::SubmitInfo::default().command_buffers(&cmds);
        // SAFETY: Queue, fence, and command buffer are exclusively locked under `submit`.
        unsafe { device.queue_submit(submit.queue, &[submit_info], submit.fence)? };
        let timeout_ns = match u64::try_from(self.ctx.timeout.as_nanos()) {
            Ok(ns) => ns,
            Err(err) => {
                tracing::trace!(error = %err, "query pool reset timeout exceeds u64; clamping");
                u64::MAX
            }
        };
        // SAFETY: Waiting on the fence submitted just above.
        unsafe { device.wait_for_fences(&[submit.fence], true, timeout_ns)? };
        drop(submit);
        Ok(())
    }

    /// Retrieves query results as raw GPU tick values.
    ///
    /// This call blocks until query results are available (uses `WAIT` and `64_BIT`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the context is lost, or a Vulkan error on failure.
    pub fn get_results_ticks(&self) -> Result<Vec<u64>> {
        self.ctx.check_not_lost()?;
        let mut results = vec![0u64; self.count as usize];
        // SAFETY: Results slice has capacity for self.count elements and pool is valid.
        unsafe {
            self.ctx.device.get_query_pool_results(
                self.pool,
                0,
                &mut results,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
        }
        Ok(results)
    }

    /// Retrieves query results converted to elapsed time in milliseconds.
    ///
    /// Returns timestamps in milliseconds relative to the GPU's timestamp epoch.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the context is lost, or a Vulkan error on failure.
    pub fn get_results_ms(&self) -> Result<Vec<f64>> {
        let ticks = self.get_results_ticks()?;
        let period_ns = f64::from(self.timestamp_period);
        // ticks * period_ns * 1e-6 converts nanoseconds to milliseconds
        Ok(ticks
            .iter()
            .map(|&t| ticks_to_f64(t) * period_ns * 1e-6)
            .collect())
    }
}

impl Drop for QueryPool {
    fn drop(&mut self) {
        if !self.ctx.is_lost() {
            // SAFETY: Destroying query pool owned by this struct.
            unsafe {
                self.ctx.device.destroy_query_pool(self.pool, None);
            }
        }
    }
}

impl super::CommandList {
    /// Records a command to reset a range of queries in a [`QueryPool`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if context is lost.
    pub fn reset_query_pool(&mut self, pool: &QueryPool, first: u32, count: u32) -> Result<()> {
        self.ctx.check_not_lost()?;
        let end = first.checked_add(count).ok_or(Error::OutOfBounds {
            offset: first as usize,
            requested: count as usize,
            len: pool.count as usize,
        })?;
        if end > pool.count {
            return Err(Error::OutOfBounds {
                offset: first as usize,
                requested: count as usize,
                len: pool.count as usize,
            });
        }
        if count == 0 {
            return Ok(());
        }
        // SAFETY: Command buffer is recording, pool is valid, and range is in bounds.
        unsafe {
            self.ctx
                .device
                .cmd_reset_query_pool(self.command_buffer, pool.pool, first, count);
        }
        Ok(())
    }

    /// Records a timestamp query at the specified pipeline stage.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if context is lost, or [`Error::OutOfBounds`] if query is
    /// out of range.
    pub fn write_timestamp(
        &mut self,
        pool: &QueryPool,
        stage: super::Stage,
        query: u32,
    ) -> Result<()> {
        self.ctx.check_not_lost()?;
        if query >= pool.count {
            return Err(Error::OutOfBounds {
                offset: query as usize,
                requested: 1,
                len: pool.count as usize,
            });
        }
        let (vk_stage, _) = stage.to_vk();
        // SAFETY: Command buffer is recording, pool is valid, query index is within pool capacity.
        unsafe {
            self.ctx
                .device
                .cmd_write_timestamp(self.command_buffer, vk_stage, pool.pool, query);
        }
        Ok(())
    }

    /// Records an automatic timestamp write tagged with a human-readable label.
    ///
    /// # Errors
    ///
    /// Returns an error if timestamp recording is unsupported, pool creation fails, or limit
    /// reached.
    pub fn timestamp(&mut self, label: &str) -> Result<u32> {
        self.ctx.check_not_lost()?;
        if !self
            .ctx
            .info
            .enabled_features
            .contains(crate::vulkan::context::Feature::TIMESTAMPS)
        {
            return Err(Error::UnsupportedFeature(
                crate::vulkan::context::Feature::TIMESTAMPS,
            ));
        }

        if let Some(pool) = self.timestamp_pool.as_ref() {
            if self.timestamp_labels.is_empty() {
                // SAFETY: Command buffer is recording and pool must be reset for new recording.
                unsafe {
                    self.ctx.device.cmd_reset_query_pool(
                        self.command_buffer,
                        pool.pool,
                        0,
                        super::MAX_AUTO_TIMESTAMPS,
                    );
                }
            }
        } else {
            let pool = QueryPool::new(&self.ctx, super::MAX_AUTO_TIMESTAMPS)?;
            // SAFETY: Command buffer is recording and newly created pool is reset.
            unsafe {
                self.ctx.device.cmd_reset_query_pool(
                    self.command_buffer,
                    pool.pool,
                    0,
                    super::MAX_AUTO_TIMESTAMPS,
                );
            }
            self.timestamp_pool = Some(pool);
        }

        let idx = u32::try_from(self.timestamp_labels.len()).map_err(|err| {
            Error::CommandListState(format!("Timestamp label count exceeds u32: {err}"))
        })?;
        if idx >= super::MAX_AUTO_TIMESTAMPS {
            return Err(Error::CommandListState(format!(
                "maximum auto-timestamps ({}) exceeded in single command list",
                super::MAX_AUTO_TIMESTAMPS
            )));
        }

        let Some(pool) = self.timestamp_pool.as_ref() else {
            return Err(Error::CommandListState(
                "timestamp pool initialization failed".to_owned(),
            ));
        };
        // SAFETY: Command buffer is recording and idx is within pool capacity.
        unsafe {
            self.ctx.device.cmd_write_timestamp(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                pool.pool,
                idx,
            );
        }

        self.timestamp_labels.push(label.to_owned());
        Ok(idx)
    }

    /// Retrieves all labeled timestamp results in milliseconds.
    ///
    /// Must be called after the command list has been submitted and execution has finished.
    ///
    /// Returns a list of `(label, time_in_ms)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CommandListState`] if the list has not been submitted or no timestamps
    /// recorded.
    pub fn timestamp_results_ms(&self) -> Result<Vec<(String, f64)>> {
        let pool = self.timestamp_pool.as_ref().ok_or_else(|| {
            Error::CommandListState("no timestamps were recorded in this command list".to_owned())
        })?;

        if !self.is_submitted() && !self.is_ended() {
            return Err(Error::CommandListState(
                "cannot read timestamp results: command list has not been submitted".to_owned(),
            ));
        }

        let count = u32::try_from(self.timestamp_labels.len()).map_err(|err| {
            Error::CommandListState(format!("Timestamp label count exceeds u32: {err}"))
        })?;
        if count == 0 {
            return Ok(Vec::new());
        }

        let mut ticks = vec![0u64; count as usize];
        // SAFETY: Buffer has capacity for count results and pool is valid.
        unsafe {
            self.ctx.device.get_query_pool_results(
                pool.pool,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
        }

        let period_ms = f64::from(pool.timestamp_period) * 1e-6;
        let results = self
            .timestamp_labels
            .iter()
            .cloned()
            .zip(ticks.iter().map(|&t| ticks_to_f64(t) * period_ms))
            .collect();

        Ok(results)
    }

    /// Calculates the elapsed duration in milliseconds between two recorded labels.
    ///
    /// # Errors
    ///
    /// Returns an error if either label was not found or timestamp results cannot be read.
    pub fn timestamp_duration_ms(&self, start_label: &str, end_label: &str) -> Result<f64> {
        let results = self.timestamp_results_ms()?;
        let start = results
            .iter()
            .find(|(lbl, _)| lbl == start_label)
            .map(|(_, t)| *t)
            .ok_or_else(|| {
                Error::CommandListState(format!("timestamp label '{start_label}' not found"))
            })?;
        let end = results
            .iter()
            .find(|(lbl, _)| lbl == end_label)
            .map(|(_, t)| *t)
            .ok_or_else(|| {
                Error::CommandListState(format!("timestamp label '{end_label}' not found"))
            })?;

        Ok(end - start)
    }

    /// Returns elapsed time deltas (in milliseconds) between consecutive recorded timestamp labels.
    ///
    /// # Errors
    ///
    /// Returns an error if timestamp results cannot be read.
    pub fn timestamp_deltas_ms(&self) -> Result<Vec<(String, f64)>> {
        let results = self.timestamp_results_ms()?;
        if results.len() < 2 {
            return Ok(Vec::new());
        }
        let mut deltas = Vec::with_capacity(results.len() - 1);
        for pair in results.windows(2) {
            if let [prev, curr] = pair {
                let label = format!("{}_to_{}", prev.0, curr.0);
                let delta = curr.1 - prev.1;
                deltas.push((label, delta));
            }
        }
        Ok(deltas)
    }
}

/// Converts a 64-bit hardware timestamp counter into `f64` without `as` casts.
fn ticks_to_f64(ticks: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = ticks.to_be_bytes();
    let hi = u32::from_be_bytes([b0, b1, b2, b3]);
    let lo = u32::from_be_bytes([b4, b5, b6, b7]);
    f64::from(hi).mul_add(4_294_967_296.0, f64::from(lo))
}
