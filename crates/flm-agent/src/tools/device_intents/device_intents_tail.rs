//! Submodule `device_intents_tail` extracted from `device_intents.rs` (`L113.B`).

pub(super) use super::*;

const DEFAULT_INBOUND_AI_INTENT_HANDLER: &str = "os_inbound_ai_intent";
const DEFAULT_SYSTEM_CALLER: &str = "system_caller";

impl MobileIntentRuntimeHandle {
    /// Returns `true` when outbound Android intents, broadcast subscriptions, AI intent replies,
    /// iOS Shortcuts, or iOS Live Activities are queued awaiting native host plugin dispatch.
    #[must_use]
    pub fn has_pending_outbound(&self) -> bool {
        let g = self.lock_inner();
        !g.pending_android_intents.is_empty()
            || !g.pending_broadcast_subscriptions.is_empty()
            || !g.pending_ai_intent_replies.is_empty()
            || !g.pending_ios_shortcuts.is_empty()
            || !g.pending_ios_live_activities.is_empty()
    }

    /// Creates a new [`MobileIntentRuntimeHandle`] initialized with handlers discovered from the host OS.
    #[must_use]
    pub fn new() -> Self {
        Self::with_installed_packages(Self::default_installed_packages())
    }

    /// Creates a new [`MobileIntentRuntimeHandle`] seeded with an explicit list of [`ResolvedIntentHandlerDto`] packages.
    #[must_use]
    pub fn with_installed_packages(installed_handlers: Vec<ResolvedIntentHandlerDto>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(MobileIntentRuntimeState {
                installed_handlers,
                subscriptions: Vec::new(),
                buffered_broadcasts: VecDeque::new(),
                pending_ai_intents: BTreeMap::new(),
                completed_ai_replies: BTreeMap::new(),
                pending_android_intents: Vec::new(),
                pending_broadcast_subscriptions: Vec::new(),
                pending_ai_intent_replies: Vec::new(),
                pending_ios_shortcuts: Vec::new(),
                pending_ios_live_activities: Vec::new(),
                live_activities: BTreeMap::new(),
                pending_intent_waiters: BTreeMap::new(),
                completed_intent_results: BTreeMap::new(),
                activity_responder: None,
                shortcut_responder: None,
                inbox: None,
                owner_run_id: DEFAULT_OWNER_RUN_ID.to_owned(),
            })),
            next_seq: Arc::new(AtomicU64::new(1)),
            clock: Arc::new(crate::tools::SystemClock),
        }
    }

    /// Creates a [`MobileIntentRuntimeHandle`] pre-populated with demo Android packages (`com.google.android.apps.maps`, `com.termux`) for explicit test fixtures.
    #[must_use]
    pub fn with_seeded_demo_packages() -> Self {
        Self::with_installed_packages(vec![
            ResolvedIntentHandlerDto {
                package_name: "com.google.android.apps.maps".to_owned(),
                component_name: "com.google.android.maps.MapsActivity".to_owned(),
                label: "Google Maps".to_owned(),
                supported_actions: vec!["android.intent.action.VIEW".to_owned()],
                exported: true,
            },
            ResolvedIntentHandlerDto {
                package_name: "com.termux".to_owned(),
                component_name: "com.termux.app.RunCommandService".to_owned(),
                label: "Termux RunCommand".to_owned(),
                supported_actions: vec!["com.termux.RUN_COMMAND".to_owned()],
                exported: true,
            },
        ])
    }

    /// Returns the default list of installed intent handlers discovered on the current host.
    #[must_use]
    pub fn default_installed_packages() -> Vec<ResolvedIntentHandlerDto> {
        Self::discover_host_handlers()
    }

    /// Probes the current host (`FLM_INSTALLED_INTENT_PACKAGES`, `PATH` binaries, desktop entries, or Android `/data/data/com.termux`)
    /// to discover genuinely installed intent handlers without fabricating unverified mobile packages.
    #[must_use]
    pub fn discover_host_handlers() -> Vec<ResolvedIntentHandlerDto> {
        let mut handlers = Vec::new();
        let mut seen_packages = std::collections::BTreeSet::new();

        Self::discover_env_packages(&mut handlers, &mut seen_packages);
        Self::discover_termux_packages(&mut handlers, &mut seen_packages);
        Self::discover_desktop_application_entries(&mut handlers, &mut seen_packages);
        Self::discover_path_opener_binaries(&mut handlers, &mut seen_packages);

        handlers
    }

    fn discover_env_packages(
        handlers: &mut Vec<ResolvedIntentHandlerDto>,
        seen: &mut std::collections::BTreeSet<String>,
    ) {
        let Ok(raw_env) = std::env::var("FLM_INSTALLED_INTENT_PACKAGES") else {
            return;
        };
        for entry in raw_env.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let mut parts = entry.splitn(3, ':');
            let Some(pkg_raw) = parts.next() else {
                continue;
            };
            let pkg = pkg_raw.trim();
            if pkg.is_empty() || !seen.insert(pkg.to_owned()) {
                continue;
            }
            let component = parts
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map_or_else(|| format!("{pkg}.MainActivity"), str::to_owned);
            let action = parts
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map_or_else(|| "android.intent.action.VIEW".to_owned(), str::to_owned);
            handlers.push(ResolvedIntentHandlerDto {
                package_name: pkg.to_owned(),
                component_name: component,
                label: pkg.to_owned(),
                supported_actions: vec![action],
                exported: true,
            });
        }
    }

    fn discover_termux_packages(
        handlers: &mut Vec<ResolvedIntentHandlerDto>,
        seen: &mut std::collections::BTreeSet<String>,
    ) {
        if (std::env::var_os("TERMUX_VERSION").is_some()
            || std::path::Path::new("/data/data/com.termux/files/usr/bin").is_dir())
            && seen.insert("com.termux".to_owned())
        {
            handlers.push(ResolvedIntentHandlerDto {
                package_name: "com.termux".to_owned(),
                component_name: "com.termux.app.RunCommandService".to_owned(),
                label: "Termux RunCommand".to_owned(),
                supported_actions: vec!["com.termux.RUN_COMMAND".to_owned()],
                exported: true,
            });
        }
    }

    fn parse_desktop_entry_fields(path: &std::path::Path, stem: &str) -> (String, String) {
        let Ok(content) = std::fs::read_to_string(path) else {
            return (stem.to_owned(), stem.to_owned());
        };
        let mut found_name = None;
        let mut found_exec = None;
        for line in content.lines() {
            let trimmed = line.trim();
            if found_name.is_none()
                && let Some(rest) = trimmed.strip_prefix("Name=")
                && !rest.trim().is_empty()
            {
                found_name = Some(rest.trim().to_owned());
            } else if found_exec.is_none()
                && let Some(rest) = trimmed.strip_prefix("Exec=")
                && !rest.trim().is_empty()
            {
                found_exec = Some(rest.split_whitespace().next().unwrap_or(stem).to_owned());
            }
            if found_name.is_some() && found_exec.is_some() {
                break;
            }
        }
        (
            found_name.unwrap_or_else(|| stem.to_owned()),
            found_exec.unwrap_or_else(|| stem.to_owned()),
        )
    }

    fn discover_desktop_application_entries(
        handlers: &mut Vec<ResolvedIntentHandlerDto>,
        seen: &mut std::collections::BTreeSet<String>,
    ) {
        for dir_path in ["/usr/share/applications", "/usr/local/share/applications"] {
            let Ok(entries) = std::fs::read_dir(dir_path) else {
                continue;
            };
            for entry in entries.flatten() {
                if handlers.len() >= 16 {
                    break;
                }
                let path = entry.path();
                if path.extension().and_then(std::ffi::OsStr::to_str) != Some("desktop") {
                    continue;
                }
                let Some(stem) = path.file_stem().and_then(std::ffi::OsStr::to_str) else {
                    continue;
                };
                if stem.is_empty() || !seen.insert(stem.to_owned()) {
                    continue;
                }
                let (label, exec_cmd) = Self::parse_desktop_entry_fields(&path, stem);
                handlers.push(ResolvedIntentHandlerDto {
                    package_name: stem.to_owned(),
                    component_name: exec_cmd,
                    label,
                    supported_actions: vec!["android.intent.action.VIEW".to_owned()],
                    exported: true,
                });
            }
        }
    }

    fn discover_path_opener_binaries(
        handlers: &mut Vec<ResolvedIntentHandlerDto>,
        seen: &mut std::collections::BTreeSet<String>,
    ) {
        let Some(path_os) = std::env::var_os("PATH") else {
            return;
        };
        for bin_name in ["xdg-open", "gio", "open"] {
            if std::env::split_paths(&path_os)
                .map(|dir| dir.join(bin_name))
                .any(|full| full.is_file())
            {
                let pkg = format!("host.opener.{bin_name}");
                if seen.insert(pkg.clone()) {
                    handlers.push(ResolvedIntentHandlerDto {
                        package_name: pkg,
                        component_name: bin_name.to_owned(),
                        label: format!("Host Opener ({bin_name})"),
                        supported_actions: vec!["android.intent.action.VIEW".to_owned()],
                        exported: true,
                    });
                }
            }
        }
    }

    /// Replaces the installed intent handler list (for Android `PackageManager` sync and tests).
    pub fn set_installed_packages(&self, handlers: Vec<ResolvedIntentHandlerDto>) {
        self.lock_inner().installed_handlers = handlers;
    }

    /// Returns a snapshot of the currently registered intent handlers.
    #[must_use]
    pub fn installed_handlers(&self) -> Vec<ResolvedIntentHandlerDto> {
        self.lock_inner().installed_handlers.clone()
    }

    /// Returns the process-wide shared [`MobileIntentRuntimeHandle`] instance so FFI calls from
    /// Android (`BroadcastReceiver`, `ACTION_PROCESS_TEXT`, `ACTION_SEND`, `com.ferrislm.action.AI_INTENT`)
    /// and iOS (`Shortcuts`, `ActivityKit`, `ferrislm://`) synchronize directly with `ChatApp`.
    #[must_use]
    pub fn shared() -> Self {
        static GLOBAL: std::sync::OnceLock<MobileIntentRuntimeHandle> = std::sync::OnceLock::new();
        GLOBAL.get_or_init(Self::new).clone()
    }

    /// Connects this handle (and every clone sharing its state, including [`Self::shared`]) to
    /// the run-scoped [`AgentInbox`] so async `IntentId` (`int_*`) and `SubscriptionId` (`evt_*`)
    /// events wake parked agent runs automatically.
    #[must_use]
    pub fn with_inbox(self, inbox: AgentInbox, owner_run_id: impl Into<String>) -> Self {
        self.attach_inbox(inbox, owner_run_id);
        self
    }

    /// Attaches or replaces the run-scoped [`AgentInbox`] on the shared runtime state in place.
    pub fn attach_inbox(&self, inbox: AgentInbox, owner_run_id: impl Into<String>) {
        let mut guard = self.lock_inner();
        guard.inbox = Some(inbox);
        guard.owner_run_id = owner_run_id.into();
    }

    /// Returns `true` when an [`AgentInbox`] is attached to this shared runtime handle.
    #[must_use]
    pub fn has_inbox(&self) -> bool {
        self.lock_inner().inbox.is_some()
    }

    fn inbox_binding(&self) -> Option<(AgentInbox, String)> {
        let guard = self.lock_inner();
        guard
            .inbox
            .clone()
            .map(|inbox| (inbox, guard.owner_run_id.clone()))
    }

    /// Attaches a deterministic or system [`crate::tools::Clock`] for event timestamps.
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn crate::tools::Clock>) -> Self {
        self.clock = clock;
        self
    }

    pub(super) fn now_ms(&self) -> u64 {
        self.clock.now_ms()
    }

    pub(super) fn allocate_intent_id(&self) -> IntentId {
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        IntentId::from_seq(seq)
    }

    pub(super) fn allocate_subscription_id(&self) -> SubscriptionId {
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        SubscriptionId::from_seq(seq)
    }

    pub(super) fn lock_inner(&self) -> std::sync::MutexGuard<'_, MobileIntentRuntimeState> {
        self.inner.lock().unwrap_or_else(|poisoned| {
            tracing::warn!("MobileIntentRuntimeState mutex poisoned; recovering inner guard");
            poisoned.into_inner()
        })
    }

    /// Registers an installed package handler for `AndroidDeliveryMode::QueryHandlers`.
    pub fn register_installed_handler(&self, handler: ResolvedIntentHandlerDto) {
        let mut guard = self.lock_inner();
        guard.installed_handlers.push(handler);
    }

    /// Replaces the synced installed intent handlers discovered by the host OS `PackageManager`.
    pub fn set_installed_handlers(&self, handlers: Vec<ResolvedIntentHandlerDto>) {
        let mut guard = self.lock_inner();
        guard.installed_handlers = handlers;
    }

    /// Drains all outbound Android intent dispatches queued for the native host bridge.
    #[must_use]
    pub fn drain_pending_android_intents(&self) -> Vec<PendingAndroidIntentDispatch> {
        std::mem::take(&mut self.lock_inner().pending_android_intents)
    }

    /// Drains all outbound Android `BroadcastReceiver` subscriptions queued for native registration.
    #[must_use]
    pub fn drain_pending_broadcast_subscriptions(&self) -> Vec<PendingBroadcastSubscription> {
        std::mem::take(&mut self.lock_inner().pending_broadcast_subscriptions)
    }

    /// Drains all outbound AI intent replies queued for native `Activity.setResult` delivery.
    #[must_use]
    pub fn drain_pending_ai_intent_replies(&self) -> Vec<PendingAiIntentReply> {
        std::mem::take(&mut self.lock_inner().pending_ai_intent_replies)
    }

    /// Drains all outbound Apple Shortcut dispatches queued for native iOS/macOS execution.
    #[must_use]
    pub fn drain_pending_ios_shortcuts(&self) -> Vec<PendingIosShortcutDispatch> {
        std::mem::take(&mut self.lock_inner().pending_ios_shortcuts)
    }

    /// Drains all outbound iOS Live Activity updates queued for native `ActivityKit` execution.
    #[must_use]
    pub fn drain_pending_ios_live_activities(&self) -> Vec<IosLiveActivityArgs> {
        std::mem::take(&mut self.lock_inner().pending_ios_live_activities)
    }

    /// Registers a synchronous/fast responder for `StartActivityForResult` (e.g. native bridge or test fixture).
    ///
    /// Returning `None` simulates a slow/UI activity that stays in `PendingAsync` (`int_*`) until
    /// [`Self::complete_intent_result`] is called asynchronously.
    pub fn set_activity_responder<F>(&self, responder: F)
    where
        F: Fn(&AndroidIntentArgs) -> Option<IntentCompletionPayload> + Send + Sync + 'static,
    {
        let mut guard = self.lock_inner();
        guard.activity_responder = Some(Arc::new(responder));
    }

    /// Registers a responder for Apple Shortcuts (`ios_shortcut`).
    pub fn set_shortcut_responder<F>(&self, responder: F)
    where
        F: Fn(&IosShortcutArgs) -> Option<IntentCompletionPayload> + Send + Sync + 'static,
    {
        let mut guard = self.lock_inner();
        guard.shortcut_responder = Some(Arc::new(responder));
    }

    /// Completes a pending `IntentId` (`int_*`) asynchronously from the host OS bridge (`onActivityResult` or `x-callback-url`),
    /// waking any inline waiter OR delivering `AgentInboxMessage::IntentResultReceived` into [`AgentInbox`].
    pub fn complete_intent_result(&self, intent_id: IntentId, payload: IntentCompletionPayload) {
        let (waiter, inbox_binding) = {
            let mut guard = self.lock_inner();
            guard
                .completed_intent_results
                .insert(intent_id, payload.clone());
            let waiter = guard.pending_intent_waiters.remove(&intent_id);
            let binding = guard
                .inbox
                .clone()
                .map(|inbox| (inbox, guard.owner_run_id.clone()));
            drop(guard);
            (waiter, binding)
        };
        if let Some(tx) = waiter {
            match tx.send(payload.clone()) {
                Ok(()) => {}
                Err(dropped) => {
                    tracing::debug!(
                        ?intent_id,
                        ?dropped,
                        "inline intent wait window already elapsed; delivering via AgentInbox"
                    );
                }
            }
        }
        if let Some((inbox, owner_run_id)) = inbox_binding {
            let serialized = match serde_json::to_string(&payload.extras) {
                Ok(s) => s,
                Err(err) => {
                    tracing::warn!(?err, "failed to serialize intent result extras");
                    "{}".to_owned()
                }
            };
            let msg_id = inbox.deliver_intent_result(
                &owner_run_id,
                intent_id,
                payload.resolved_handler,
                serialized,
                payload.result_code != ANDROID_RESULT_OK && payload.result_code != 0,
                self.now_ms(),
            );
            tracing::trace!(?msg_id, "delivered intent result to inbox");
        }
    }

    /// Dynamically subscribes to Android/OS broadcasts (`BroadcastReceiver`), returning a durable `SubscriptionId` (`evt_0001`).
    #[must_use]
    pub fn subscribe_broadcast(
        &self,
        args: AndroidBroadcastSubscribeArgs,
    ) -> AndroidBroadcastSubscribeResult {
        let sub_id = self.allocate_subscription_id();
        let min_interval_ms = args
            .min_interval_ms
            .unwrap_or(DEFAULT_BROADCAST_DEBOUNCE_MS);
        let actions = args.actions;
        let inbox_binding = {
            let mut guard = self.lock_inner();
            guard.subscriptions.push(BroadcastSubscriptionEntry {
                subscription_id: sub_id,
                actions: actions.clone(),
                sender_package_filter: args.sender_package_filter,
                min_interval_ms,
                last_fired_by_action: BTreeMap::new(),
            });
            guard
                .pending_broadcast_subscriptions
                .push(PendingBroadcastSubscription {
                    subscription_id: sub_id,
                    actions: actions.clone(),
                    min_interval_ms,
                });
            guard
                .inbox
                .clone()
                .map(|inbox| (inbox, guard.owner_run_id.clone()))
        };
        if let Some((inbox, owner_run_id)) = inbox_binding {
            inbox.register_pending_handle(&owner_run_id, AsyncHandle::Subscription(sub_id));
        }
        AndroidBroadcastSubscribeResult {
            subscription_id: sub_id,
            actions,
            min_interval_ms,
        }
    }

    /// Emits a broadcast event (either from `AndroidDeliveryMode::SendBroadcast` or an external OS `BroadcastReceiver`),
    /// matching registered subscriptions, applying debouncing, buffering up to 64 events, and waking [`AgentInbox`].
    pub fn emit_broadcast(
        &self,
        action: &str,
        sender_package: Option<String>,
        data_uri: Option<String>,
        extras: BTreeMap<String, IntentExtraValue>,
        now_ms: u64,
    ) -> usize {
        // OS broadcasts (including implicit broadcasts where sender_package is None) are always untrusted.
        let tainted = true;
        let base_record = BroadcastEventRecord {
            subscription_id: SubscriptionId::from_seq(0),
            action: action.to_owned(),
            sender_package,
            data_uri,
            extras,
            received_at_ms: now_ms,
            tainted,
        };
        let mut matched_ids = Vec::new();
        let inbox_binding = {
            let mut guard = self.lock_inner();
            for sub in &mut guard.subscriptions {
                let action_matches = sub
                    .actions
                    .iter()
                    .any(|a| a == "*" || a.eq_ignore_ascii_case(action));
                if !action_matches {
                    continue;
                }
                if let Some(ref pkg_filter) = sub.sender_package_filter
                    && base_record.sender_package.as_deref() != Some(pkg_filter.as_str())
                {
                    continue;
                }
                if let Some(&last_ms) = sub.last_fired_by_action.get(action)
                    && now_ms.saturating_sub(last_ms) < sub.min_interval_ms
                {
                    continue;
                }
                sub.last_fired_by_action.insert(action.to_owned(), now_ms);
                matched_ids.push(sub.subscription_id);
            }

            for sub_id in &matched_ids {
                if guard.buffered_broadcasts.len() >= MAX_BUFFERED_BROADCAST_EVENTS
                    && let Some(dropped) = guard.buffered_broadcasts.pop_front()
                {
                    tracing::trace!(?dropped.action, "dropped oldest buffered broadcast");
                }
                let mut record = base_record.clone();
                record.subscription_id = *sub_id;
                guard.buffered_broadcasts.push_back(record);
            }
            guard
                .inbox
                .clone()
                .map(|inbox| (inbox, guard.owner_run_id.clone()))
        };

        if let Some((inbox, owner_run_id)) = inbox_binding {
            let payload_str = match serde_json::to_string(&base_record.extras) {
                Ok(s) => s,
                Err(err) => {
                    tracing::warn!(?err, "failed to serialize broadcast extras");
                    "{}".to_owned()
                }
            };
            for sub_id in &matched_ids {
                let msg_id = inbox.deliver_event_subscription_trigger(
                    &owner_run_id,
                    *sub_id,
                    action,
                    payload_str.clone(),
                    now_ms,
                );
                tracing::trace!(?msg_id, ?sub_id, "delivered event subscription trigger");
            }
        }
        matched_ids.len()
    }

    /// Submits an inbound `AiIntentEnvelope` (`OS -> ferrisLM`, e.g. Android `ACTION_PROCESS_TEXT` or iOS `AppIntent`).
    ///
    /// Automatically enforces `tainted = true` for all OS-originated intents, registers the `IntentId`
    /// in [`AgentInbox`], and delivers a wakeup [`AgentInboxMessage::IntentResultReceived`] to parked runs.
    #[must_use]
    pub fn submit_ai_intent(&self, mut envelope: AiIntentEnvelope) -> IntentId {
        envelope.tainted = true;
        let intent_id = envelope.intent_id;
        let resolved_handler = envelope
            .source_package
            .clone()
            .unwrap_or_else(|| DEFAULT_INBOUND_AI_INTENT_HANDLER.to_owned());
        let serialized_envelope = match serde_json::to_string(&envelope) {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(?err, ?intent_id, "failed to serialize inbound AI intent");
                "{}".to_owned()
            }
        };
        let inbox_binding = {
            let mut guard = self.lock_inner();
            guard.pending_ai_intents.insert(intent_id, envelope);
            guard
                .inbox
                .clone()
                .map(|inbox| (inbox, guard.owner_run_id.clone()))
        };
        if let Some((inbox, owner_run_id)) = inbox_binding {
            inbox.register_pending_handle(&owner_run_id, AsyncHandle::Intent(intent_id));
            let msg_id = inbox.deliver(
                owner_run_id,
                AgentInboxMessage::IntentResultReceived {
                    intent_id,
                    resolved_handler,
                    result_payload: serialized_envelope,
                    cancelled: false,
                },
                self.now_ms(),
            );
            tracing::trace!(?msg_id, ?intent_id, "delivered inbound AI intent wakeup");
        }
        intent_id
    }

    /// Returns the runtime clock's current epoch timestamp in milliseconds.
    #[must_use]
    pub fn current_now_ms(&self) -> u64 {
        self.now_ms()
    }
}

impl MobileIntentRuntimeHandle {
    /// Allocates a new [`IntentId`], constructs an [`AiIntentEnvelope`], submits it via [`Self::submit_ai_intent`],
    /// and returns the submitted envelope.
    #[must_use]
    pub fn receive_ai_intent(
        &self,
        kind: AiIntentKind,
        source_package: Option<String>,
        text_fields: (Option<String>, Option<String>),
        shared_uris: Vec<String>,
        extras: BTreeMap<String, IntentExtraValue>,
        expects_reply: bool,
    ) -> AiIntentEnvelope {
        self.receive_ai_intent_with_native_id(
            kind,
            (None, source_package),
            text_fields,
            shared_uris,
            extras,
            expects_reply,
        )
    }

    /// Variant of [`Self::receive_ai_intent`] preserving the original native OS plugin intent ID
    /// (`origin = (native_intent_id, source_package)`) for outbound `ai_intent_reply` correlation.
    #[must_use]
    pub fn receive_ai_intent_with_native_id(
        &self,
        kind: AiIntentKind,
        origin: (Option<String>, Option<String>),
        text_fields: (Option<String>, Option<String>),
        shared_uris: Vec<String>,
        extras: BTreeMap<String, IntentExtraValue>,
        expects_reply: bool,
    ) -> AiIntentEnvelope {
        let (native_intent_id, source_package) = origin;
        let (instruction, selected_text) = text_fields;
        let intent_id = self.allocate_intent_id();
        let tainted = true;
        let envelope = AiIntentEnvelope {
            intent_id,
            native_intent_id,
            kind,
            source_package,
            instruction,
            selected_text,
            shared_uris,
            extras,
            expects_reply,
            tainted,
        };
        let registered_id = self.submit_ai_intent(envelope.clone());
        tracing::trace!(?registered_id, "submitted inbound ai intent");
        envelope
    }

    /// Completes an inbound `AiIntentEnvelope` via `ai_intent_reply` (`ferrisLM -> OS`), returning the replacement text
    /// or structured extras to the calling Activity/Shortcut and resolving the handle in [`AgentInbox`].
    ///
    /// # Errors
    ///
    /// Returns [`ToolError::InvalidArgs`] if `args.intent_id` is unknown or was already answered.
    pub fn reply_ai_intent(
        &self,
        args: AiIntentReplyArgs,
    ) -> Result<AiIntentReplyResult, ToolError> {
        let (delivered_to, inbox_binding) = {
            let mut guard = self.lock_inner();
            let Some(envelope) = guard.pending_ai_intents.remove(&args.intent_id) else {
                return Err(ToolError::InvalidArgs {
                    name: ToolName::new(TOOL_NAME_AI_INTENT_REPLY),
                    reason: format!(
                        "unknown or already-replied AI intent_id '{}'",
                        args.intent_id
                    ),
                });
            };
            let target = envelope
                .source_package
                .unwrap_or_else(|| DEFAULT_SYSTEM_CALLER.to_owned());
            let res = AiIntentReplyResult {
                intent_id: args.intent_id,
                delivered_to: target.clone(),
                replacement_text: args.replacement_text.clone(),
                result_extras: args.result_extras.clone(),
            };
            guard.completed_ai_replies.insert(args.intent_id, res);
            guard.pending_ai_intent_replies.push(PendingAiIntentReply {
                intent_id: args.intent_id,
                native_intent_id: envelope.native_intent_id,
                replacement_text: args.replacement_text.clone(),
            });
            let binding = guard
                .inbox
                .clone()
                .map(|inbox| (inbox, guard.owner_run_id.clone()));
            drop(guard);
            (target, binding)
        };

        if let Some((inbox, owner_run_id)) = inbox_binding {
            let payload_json = match serde_json::to_string(&args.result_extras) {
                Ok(s) => s,
                Err(err) => {
                    tracing::warn!(?err, "failed to serialize AI intent reply extras");
                    "{}".to_owned()
                }
            };
            let msg_id = inbox.deliver_intent_result(
                &owner_run_id,
                args.intent_id,
                delivered_to.clone(),
                args.replacement_text.clone().unwrap_or(payload_json),
                false,
                self.now_ms(),
            );
            tracing::trace!(?msg_id, ?args.intent_id, "delivered AI intent reply result");
        }

        Ok(AiIntentReplyResult {
            intent_id: args.intent_id,
            delivered_to,
            replacement_text: args.replacement_text,
            result_extras: args.result_extras,
        })
    }

    /// Returns the completed [`AiIntentReplyResult`] for `intent_id`, if answered.
    #[must_use]
    pub fn completed_ai_reply(&self, intent_id: IntentId) -> Option<AiIntentReplyResult> {
        self.lock_inner()
            .completed_ai_replies
            .get(&intent_id)
            .cloned()
    }

    /// Updates an iOS Lock Screen / Dynamic Island Live Activity (`ActivityKit`).
    #[must_use]
    pub fn update_live_activity(&self, args: IosLiveActivityArgs) -> IosLiveActivityStateDto {
        let clamped_progress = args.progress.map(|p| p.clamp(0.0, 1.0));
        let active = args.operation != IosLiveActivityOperation::End;
        let dto = IosLiveActivityStateDto {
            activity_id: args.activity_id.clone(),
            operation: args.operation,
            title: args.title.clone(),
            subtitle: args.subtitle.clone(),
            progress: clamped_progress,
            badge_text: args.badge_text.clone(),
            active,
        };
        let mut guard = self.lock_inner();
        guard
            .live_activities
            .insert(args.activity_id.clone(), dto.clone());
        guard.pending_ios_live_activities.push(args);
        dto
    }

    /// Polls buffered broadcast events, active inbound AI intents, and Live Activities.
    #[must_use]
    pub fn poll_events(&self, args: &MobileEventsPollArgs) -> MobileEventsPollResult {
        let drain = !matches!(args.drain, Some(false));
        let mut broadcast_events = Vec::new();
        let mut pending_ai_intents = Vec::new();
        let mut live_activities = Vec::new();
        {
            let mut guard = self.lock_inner();

            if drain {
                let mut remaining = VecDeque::new();
                while let Some(evt) = guard.buffered_broadcasts.pop_front() {
                    if args
                        .subscription_id
                        .is_none_or(|sub_id| evt.subscription_id == sub_id)
                    {
                        broadcast_events.push(evt);
                    } else {
                        remaining.push_back(evt);
                    }
                }
                guard.buffered_broadcasts = remaining;
            } else {
                for evt in &guard.buffered_broadcasts {
                    if args
                        .subscription_id
                        .is_none_or(|sub_id| evt.subscription_id == sub_id)
                    {
                        broadcast_events.push(evt.clone());
                    }
                }
            }

            pending_ai_intents.extend(guard.pending_ai_intents.values().cloned());
            live_activities.extend(guard.live_activities.values().cloned());
        }
        let tainted = broadcast_events.iter().any(|e| e.tainted)
            || pending_ai_intents.iter().any(|i| i.tainted);

        MobileEventsPollResult {
            broadcast_events,
            pending_ai_intents,
            live_activities,
            tainted,
        }
    }

    /// Validates and executes an Android Intent dispatch with Dual-Phase Short-Wait + Reactive `AgentInbox` promotion.
    ///
    /// # Errors
    /// Returns [`ToolError`] when `args` violates [`validate_android_intent_args`].
    pub async fn try_dispatch_android_intent(
        &self,
        args: AndroidIntentArgs,
    ) -> Result<IntentDispatchOutcome, ToolError> {
        validate_android_intent_args(&args)?;
        Ok(self.dispatch_android_intent_validated(args).await)
    }

    /// Executes an Android Intent dispatch with Dual-Phase Short-Wait + Reactive `AgentInbox` promotion.
    ///
    /// Rejects disallowed actions, URI schemes, self-package targets, and internal components before
    /// queuing outbound dispatches to the native host bridge.
    pub async fn dispatch_android_intent(&self, args: AndroidIntentArgs) -> IntentDispatchOutcome {
        if let Err(err) = validate_android_intent_args(&args) {
            tracing::warn!(
                error = %err,
                action = %args.action,
                "blocked disallowed android_intent dispatch"
            );
            return match args.mode {
                AndroidDeliveryMode::QueryHandlers => IntentDispatchOutcome::HandlersDiscovered {
                    handlers: Vec::new(),
                },
                AndroidDeliveryMode::StartActivity
                | AndroidDeliveryMode::StartActivityForResult
                | AndroidDeliveryMode::SendBroadcast => IntentDispatchOutcome::Dispatched {
                    resolved_handler: format!("blocked:{err}"),
                    broadcast_receivers_notified: 0,
                },
            };
        }
        self.dispatch_android_intent_validated(args).await
    }

    async fn dispatch_android_intent_validated(
        &self,
        args: AndroidIntentArgs,
    ) -> IntentDispatchOutcome {
        match args.mode {
            AndroidDeliveryMode::QueryHandlers => {
                let handlers = self
                    .lock_inner()
                    .installed_handlers
                    .iter()
                    .filter(|h| {
                        args.package_name
                            .as_ref()
                            .is_none_or(|pkg| &h.package_name == pkg)
                            && (h.supported_actions.is_empty()
                                || h.supported_actions.iter().any(|a| a == &args.action))
                    })
                    .cloned()
                    .collect();
                IntentDispatchOutcome::HandlersDiscovered { handlers }
            }
            AndroidDeliveryMode::SendBroadcast => {
                let notified = self.emit_broadcast(
                    &args.action,
                    args.package_name.clone(),
                    args.data_uri.clone(),
                    args.extras.clone(),
                    self.now_ms(),
                );
                let resolved_handler = format!("broadcast:{}", args.action);
                self.lock_inner()
                    .pending_android_intents
                    .push(PendingAndroidIntentDispatch {
                        intent_id: None,
                        args,
                    });
                IntentDispatchOutcome::Dispatched {
                    resolved_handler,
                    broadcast_receivers_notified: notified,
                }
            }
            AndroidDeliveryMode::StartActivity => {
                let resolved_handler = args
                    .package_name
                    .clone()
                    .unwrap_or_else(|| args.action.clone());
                self.lock_inner()
                    .pending_android_intents
                    .push(PendingAndroidIntentDispatch {
                        intent_id: None,
                        args,
                    });
                IntentDispatchOutcome::Dispatched {
                    resolved_handler,
                    broadcast_receivers_notified: 0,
                }
            }
            AndroidDeliveryMode::StartActivityForResult => {
                self.dispatch_start_activity_for_result(args).await
            }
        }
    }

    async fn dispatch_start_activity_for_result(
        &self,
        args: AndroidIntentArgs,
    ) -> IntentDispatchOutcome {
        let intent_id = self.allocate_intent_id();
        let resolved_handler = args
            .package_name
            .clone()
            .unwrap_or_else(|| args.action.clone());
        if let Some((inbox, owner_run_id)) = self.inbox_binding() {
            inbox.register_pending_handle(&owner_run_id, AsyncHandle::Intent(intent_id));
        }

        let immediate = {
            let guard = self.lock_inner();
            guard
                .activity_responder
                .as_ref()
                .and_then(|resp| resp(&args))
        };
        if let Some(payload) = immediate {
            self.complete_intent_result(intent_id, payload.clone());
            return IntentDispatchOutcome::Completed {
                intent_id,
                resolved_handler: payload.resolved_handler,
                result_code: payload.result_code,
                data_uri: payload.data_uri,
                extras: payload.extras,
                tainted: payload.tainted,
            };
        }

        let (tx, rx) = tokio::sync::oneshot::channel();
        {
            let mut guard = self.lock_inner();
            if let Some(already) = guard.completed_intent_results.remove(&intent_id) {
                return IntentDispatchOutcome::Completed {
                    intent_id,
                    resolved_handler: already.resolved_handler,
                    result_code: already.result_code,
                    data_uri: already.data_uri,
                    extras: already.extras,
                    tainted: already.tainted,
                };
            }
            guard.pending_intent_waiters.insert(intent_id, tx);
            guard
                .pending_android_intents
                .push(PendingAndroidIntentDispatch {
                    intent_id: Some(intent_id),
                    args: args.clone(),
                });
        }

        let wait_ms = args
            .await_timeout_ms
            .unwrap_or(DEFAULT_INTENT_AWAIT_TIMEOUT_MS);
        if wait_ms > 0
            && let Ok(Ok(payload)) = tokio::time::timeout(Duration::from_millis(wait_ms), rx).await
        {
            return IntentDispatchOutcome::Completed {
                intent_id,
                resolved_handler: payload.resolved_handler,
                result_code: payload.result_code,
                data_uri: payload.data_uri,
                extras: payload.extras,
                tainted: payload.tainted,
            };
        }

        IntentDispatchOutcome::PendingAsync {
            intent_id,
            resolved_handler,
        }
    }

    /// Executes an Apple Shortcut (`ios_shortcut`) with `x-callback-url` async response capture (`int_*`).
    pub async fn dispatch_ios_shortcut(&self, args: IosShortcutArgs) -> IntentDispatchOutcome {
        let resolved_handler = format!("shortcuts://run-shortcut?name={}", args.name);
        if !args.wait_for_output {
            self.lock_inner()
                .pending_ios_shortcuts
                .push(PendingIosShortcutDispatch {
                    intent_id: None,
                    args,
                });
            return IntentDispatchOutcome::Dispatched {
                resolved_handler,
                broadcast_receivers_notified: 0,
            };
        }

        let intent_id = self.allocate_intent_id();
        if let Some((inbox, owner_run_id)) = self.inbox_binding() {
            inbox.register_pending_handle(&owner_run_id, AsyncHandle::Intent(intent_id));
        }

        let immediate = {
            let guard = self.lock_inner();
            guard
                .shortcut_responder
                .as_ref()
                .and_then(|resp| resp(&args))
        };
        if let Some(payload) = immediate {
            self.complete_intent_result(intent_id, payload.clone());
            return IntentDispatchOutcome::Completed {
                intent_id,
                resolved_handler: payload.resolved_handler,
                result_code: payload.result_code,
                data_uri: payload.data_uri,
                extras: payload.extras,
                tainted: payload.tainted,
            };
        }

        let (tx, rx) = tokio::sync::oneshot::channel();
        {
            let mut guard = self.lock_inner();
            if let Some(already) = guard.completed_intent_results.remove(&intent_id) {
                return IntentDispatchOutcome::Completed {
                    intent_id,
                    resolved_handler: already.resolved_handler,
                    result_code: already.result_code,
                    data_uri: already.data_uri,
                    extras: already.extras,
                    tainted: already.tainted,
                };
            }
            guard.pending_intent_waiters.insert(intent_id, tx);
            guard
                .pending_ios_shortcuts
                .push(PendingIosShortcutDispatch {
                    intent_id: Some(intent_id),
                    args: args.clone(),
                });
        }
        let wait_ms = args
            .await_timeout_ms
            .unwrap_or(DEFAULT_INTENT_AWAIT_TIMEOUT_MS);
        if wait_ms > 0
            && let Ok(Ok(payload)) = tokio::time::timeout(Duration::from_millis(wait_ms), rx).await
        {
            return IntentDispatchOutcome::Completed {
                intent_id,
                resolved_handler: payload.resolved_handler,
                result_code: payload.result_code,
                data_uri: payload.data_uri,
                extras: payload.extras,
                tainted: payload.tainted,
            };
        }

        IntentDispatchOutcome::PendingAsync {
            intent_id,
            resolved_handler,
        }
    }
}

pub(crate) fn replay_taint_if_flagged(output: &serde_json::Value) -> Option<Provenance> {
    if output.get("tainted").and_then(serde_json::Value::as_bool) == Some(true) {
        Some(Provenance::Network {
            url: "mobile://intent_payload".to_owned(),
        })
    } else {
        None
    }
}
