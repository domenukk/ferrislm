#![forbid(unsafe_code)]
//! Host device bridge integration and live device policy routing for [`ChatApp`].
//!
//! Evaluates hardware battery/thermal preservation routing (`DeviceStatusPolicy`) and
//! motion-aware hands-free auto-TTS when initiating turns (`L71.D.2`, `docs/agent/mobile_and_system_tools.md` §3.2).

use std::sync::Arc;

use flm_agent::tools::device::{
    HostDeviceBridge, ModelRoutingDecision, MotionActivityState, register_all_device_tools,
    should_auto_enable_tts,
};

use crate::{app::ChatApp, error::ChatError};

/// Evaluation outcome from probing hardware device telemetry at turn start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnDeviceEvaluation {
    /// Decision on model selection and speculative prefetch pausing based on thermal/battery telemetry.
    pub routing: ModelRoutingDecision,
    /// Whether TTS should be automatically enabled for this turn based on motion state.
    pub auto_tts_enabled: bool,
    /// Physical motion activity state detected from device sensors.
    pub motion_state: MotionActivityState,
}

impl ChatApp {
    /// Registers a [`HostDeviceBridge`], mounting all 8 native device tools
    /// (`calendar_query`, `calendar_create`, `contacts_search`, `device_location`,
    /// `device_status`, `media_ocr`, `external_intent`, and `health_summary`) into the
    /// active [`flm_agent::ToolRegistry`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if tool registration fails.
    pub fn register_host_device_bridge(
        &self,
        bridge: Arc<dyn HostDeviceBridge>,
    ) -> Result<(), ChatError> {
        {
            let mut tools_guard = match self.inner.tools.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let mut new_registry = (**tools_guard).clone();
            match self.inner.policy.try_read() {
                Ok(live_policy) => new_registry.update_live_policy(live_policy.clone()),
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "Skipped syncing live permission policy while registering host device bridge"
                    );
                }
            }
            register_all_device_tools(&mut new_registry, Arc::clone(&bridge)).map_err(|err| {
                ChatError::Internal {
                    details: format!("failed to register device tools: {err}"),
                }
            })?;
            *tools_guard = Arc::new(new_registry);
        }

        {
            let mut bridge_guard = match self.inner.host_device_bridge.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *bridge_guard = Some(bridge);
        }
        Ok(())
    }

    /// Accesses the currently registered [`HostDeviceBridge`], if any.
    #[must_use]
    pub fn host_device_bridge(&self) -> Option<Arc<dyn HostDeviceBridge>> {
        let guard = match self.inner.host_device_bridge.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    }

    /// Probes device status and motion sensors, evaluating model downgrade and auto-TTS policies.
    ///
    /// If a [`HostDeviceBridge`] is registered, queries telemetry and updates
    /// internal active routing and auto-TTS flags.
    #[must_use]
    pub fn evaluate_turn_device_policy(
        &self,
        requested_model: &str,
    ) -> Option<TurnDeviceEvaluation> {
        let bridge = self.host_device_bridge()?;
        let status = match bridge.probe_device_status() {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!("device status probe failed: {err}");
                return None;
            }
        };
        let location_and_motion = match bridge.query_location_and_motion(false) {
            Ok(lm) => Some(lm),
            Err(err) => {
                tracing::debug!("device location/motion query failed: {err}");
                None
            }
        };
        let motion_state =
            location_and_motion.map_or(MotionActivityState::Unknown, |lm| lm.motion_state);

        let routing = flm_agent::tools::device::DeviceStatusPolicy::select_autonomous_model(
            &status,
            requested_model,
        );

        let tts_mode = self
            .inner
            .config_service
            .hot_reload()
            .current_snapshot()
            .config
            .voice
            .tts_response_mode;
        let auto_tts = should_auto_enable_tts(motion_state, tts_mode);

        match self.inner.active_device_routing.write() {
            Ok(mut g) => *g = Some(routing.clone()),
            Err(poisoned) => *poisoned.into_inner() = Some(routing.clone()),
        }
        self.inner
            .active_auto_tts_enabled
            .store(auto_tts, std::sync::atomic::Ordering::SeqCst);

        Some(TurnDeviceEvaluation {
            routing,
            auto_tts_enabled: auto_tts,
            motion_state,
        })
    }

    /// Returns the most recently evaluated [`ModelRoutingDecision`], if any.
    #[must_use]
    pub fn active_device_routing(&self) -> Option<ModelRoutingDecision> {
        let guard = match self.inner.active_device_routing.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    }

    /// Returns whether hands-free auto-TTS is active for the current device state.
    #[must_use]
    pub fn is_auto_tts_enabled(&self) -> bool {
        self.inner
            .active_auto_tts_enabled
            .load(std::sync::atomic::Ordering::SeqCst)
    }
}
