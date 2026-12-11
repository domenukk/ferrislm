# Native Mobile & Host System Tools (`HostDeviceBridge` Architecture)

Reference specification for ferrisLM's native device and operating system integration across iOS, Android, macOS, Linux, Windows, and Web—transforming the on-device LLM from an isolated text chat box into a context-aware, deeply integrated everyday personal assistant.

---

## 1. Architectural Vision: The Context-Aware Everyday Assistant

On smartphones (iOS and Android) and laptops, an AI assistant's utility depends on its ability to interact with the user's real-world context: their schedule, contacts, physical location, camera/documents, hardware battery/thermal state, and native communication apps.

Because ferrisLM executes 100% locally on-device, it has a unique **privacy superpower**: sensitive personal data (calendar appointments, address book contacts, GPS coordinates, photos, and health metrics) can be queried and reasoned over by the local model (`edge0-8b` / `edge0-35b`) **without a single byte ever leaving the user's phone**.

---

## 2. Taxonomy of High-Value Flutter & Native OS Capabilities

The table below defines the 7 core native system tool families exposed to `flm-agent` via the unified `HostDeviceBridge` seam:

| Tool Name (`#[llm_tool]`)                         | Native / Flutter Plugins                                                                                                                  | Capabilities & Parameters                                                                                                                                                                                                                                                                        | Everyday Assistant Use Cases                                                                                                                                                                                                            |
| :------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`calendar_query`** / **`calendar_create`**      | `device_calendar` (iOS `EventKit` / Android `CalendarContract`)                                                                           | - Query events by `[start_time, end_time]`, `calendar_name`, or search query.<br/>- Create/update events with `title`, `start`, `end`, `location`, `attendees`, `notes`, `reminder_minutes`.                                                                                                     | - _"What does my schedule look like tomorrow afternoon?"_<br/>- _"Find a 45-minute free slot on Thursday and schedule a coffee with Alex at Blue Bottle."_                                                                              |
| **`contacts_search`**                             | `flutter_contacts` (iOS `Contacts.framework` / Android `ContactsContract`)                                                                | - Search contacts by `name`, `organization`, or `phone_or_email`.<br/>- Returns structured `display_name`, `emails`, `phones`, `birthday`, `postal_addresses`, `company`.                                                                                                                        | - _"Look up Sarah's email address and draft a meeting invite for her."_<br/>- _"Whose birthday is coming up this month?"_                                                                                                               |
| **`device_location`**                             | `geolocator`, `geocoding`, `sensors_plus`, `pedometer` (iOS `CoreLocation` & `CoreMotion` / Android `FusedLocationProvider`)              | - Returns GPS `(latitude, longitude, altitude_m, accuracy_m)`, reverse-geocoded `street_address`, `city`, `postal_code`, `country`, `timezone`.<br/>- Returns motion state: `stationary`, `walking`, `running`, `cycling`, `driving`.                                                            | - _"Find a quiet library within 15 minutes walking distance from where I am right now."_<br/>- **Hands-Free Auto-TTS**: When motion state is `driving` or `walking`, automatically switches `TtsResponseMode` to speak responses aloud. |
| **`device_status`**                               | `battery_plus`, `connectivity_plus`, `network_info_plus` + Native `ThermalStatus` bridge                                                  | - Returns `battery_percent`, `charging_state` (`charging`, `discharging`, `wireless`, `full`), `low_power_mode: bool`.<br/>- Returns `thermal_state` (`nominal`, `fair`, `serious`, `critical`).<br/>- Returns `network_type` (`wifi`, `cellular_5g`, `offline`), `free_ram_mb`, `free_disk_gb`. | - _"Why is my phone warm right now?"_<br/>- **Battery & Thermal Auto-Routing**: Automatically routes turns to `edge0-8b` (Fast) instead of `edge0-35b` when battery $<15\%$ unplugged or thermal state $\ge \text{serious}$.            |
| **`media_ocr`**                                   | `camera`, `image_picker`, `google_mlkit_text_recognition` (Android NPU), Apple Vision `VNRecognizeTextRequest` (iOS ANE), `photo_manager` | - Runs hardware NPU/ANE OCR on a camera capture, screenshot, or gallery photo in $<50\text{ ms}$ with zero LLM vision token cost.<br/>- Queries recent photos/screenshots by date range or GPS bounding box.                                                                                     | - _"Scan this restaurant receipt and split the total by person."_<br/>- _"Find the whiteboard photo I took on Tuesday and turn the action items into a checklist."_                                                                     |
| **`external_intent`**                             | `url_launcher`, `share_plus`, Android `Intent` / iOS `URLScheme` (`UIActivityViewController`)                                             | - Launches turn-by-turn navigation (`maps://` / `geo:`).<br/>- Pre-fills SMS (`sms:`), Email (`mailto:`), or phone call (`tel:`).<br/>- Triggers native OS Share Sheet for `.zip`, PDF, or Markdown files.                                                                                       | - _"Open walking directions to the next meeting on my calendar in Maps."_<br/>- _"Pre-fill a text message to Mom saying I'll be 10 minutes late."_                                                                                      |
| **`health_summary`** _(Opt-in, default disabled)_ | `health` (iOS `HealthKit` / Android `Health Connect`)                                                                                     | - Queries aggregated daily `steps`, `sleep_duration_hours`, `resting_heart_rate_bpm`, and `workouts` over a date window.                                                                                                                                                                         | - _"How did my average sleep duration this week compare to last week?"_                                                                                                                                                                 |

---

## 3. Unified Rust-Core Architecture (`HostDeviceBridge`)

To preserve ferrisLM's golden rule—**zero business logic in `flm-ffi` or UI frontends; all tool schemas, prompt templates, and safety policies live in `crates/flm-agent`**—native device tools are architected around a single async trait seam in `crates/flm-agent/src/tools/device/mod.rs`:

```mermaid
flowchart TD
    AGENT["flm-agent ToolRegistry"] --> TOOLS["#[llm_tool] Device Tools<br/>calendar · contacts · location · status · ocr · intent"]
    TOOLS --> BRIDGE["pub trait HostDeviceBridge: Send + Sync"]

    subgraph Platform Implementations
        FLUTTER["FlutterHostDeviceBridge<br/>(FRB DartFnFuture reverse callbacks)"]
        CLI["DesktopCliDeviceBridge<br/>(macOS EventKit/osascript · Linux upower/xdg · WinRT)"]
        MOCK["MockDeviceBridge<br/>(Deterministic testkit fixtures)"]
    end

    BRIDGE --> FLUTTER
    BRIDGE --> CLI
    BRIDGE --> MOCK

    FLUTTER --> PLUGINS["iOS & Android Native Plugins<br/>EventKit · Contacts · CoreLocation · Vision ANE · MLKit"]
```

### 3.1 The `HostDeviceBridge` Rust Trait Seam

```rust
#[async_trait::async_trait]
pub trait HostDeviceBridge: Send + Sync {
    async fn query_calendar(&self, req: CalendarQueryRequest) -> Result<Vec<CalendarEventDto>, DeviceBridgeError>;
    async fn create_calendar_event(&self, req: CreateCalendarEventRequest) -> Result<CalendarEventDto, DeviceBridgeError>;
    async fn search_contacts(&self, req: ContactsSearchRequest) -> Result<Vec<ContactDto>, DeviceBridgeError>;
    async fn get_device_location(&self, include_reverse_geocode: bool) -> Result<DeviceLocationDto, DeviceBridgeError>;
    async fn get_device_status(&self) -> Result<DeviceStatusDto, DeviceBridgeError>;
    async fn extract_image_ocr(&self, image_source: ImageSourceSpec) -> Result<OcrExtractionResult, DeviceBridgeError>;
    async fn trigger_external_intent(&self, intent: ExternalIntentSpec) -> Result<IntentExecutionResult, DeviceBridgeError>;
    async fn query_health_summary(&self, req: HealthQueryRequest) -> Result<HealthSummaryDto, DeviceBridgeError>;
}
```

### 3.2 Thermal & Battery-Aware Autonomous Model Tiering (`DeviceStatusPolicy`)

Because `device_status` provides real-time hardware telemetry to the Rust core, `SessionCoordinator` in `crates/flm-chat` enforces an automatic **Hardware Preservation Policy**:

1. **Nominal State (`battery > 20%` or `charging`, `thermal == Nominal | Fair`)**:
   - Full model routing enabled (`edge0-35b` MoE Reasoning tier available for complex turns; background speculative prefetching active).
2. **Constrained State (`battery <= 20%` unplugged OR `thermal == Serious`)**:
   - Automatically pins `SubagentModelTier` to `Compact` and default turn routing to `edge0-8b`, disables speculative background MoE prefetching, and surfaces a subtle battery-saver badge (`⚡ Battery Saver · 8B`) in the chat header.
3. **Critical Thermal State (`thermal == Critical`)**:
   - Pauses background async tasks and warns the user before starting multi-step swarm runs.

---

## 4. Three-Tier Privacy, Permission & UI Approval Governance

Giving an LLM access to personal phone APIs requires strict, transparent user control:

### 4.1 Single-Source-of-Truth Configuration (`agent.toml`)

Every system tool is individually toggleable in `agent.toml` (`[tools].enabled_tools`) and the Flutter Settings UI (`AgentToolsConfigCard`), and hot-reloads immediately:

```toml
[tools.enabled_tools]
calendar_query = true
calendar_create = true
contacts_search = true
device_location = true
device_status = true
media_ocr = true
external_intent = true
health_summary = false # Strictly opt-in
```

### 4.2 Permission Tiers & Interactive Action Preview Cards

| Operation Class                 | Tools                                                                                 | Governance Policy                                                        | UX Behavior                                                                                                                                                                                                                                                                                  |
| :------------------------------ | :------------------------------------------------------------------------------------ | :----------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Read-Only Telemetry**         | `device_status`                                                                       | `AutoAllow`                                                              | Executes immediately in $<5\text{ ms}$; zero OS permission prompt required.                                                                                                                                                                                                                  |
| **Read-Only Personal Data**     | `calendar_query`, `contacts_search`, `device_location`, `media_ocr`, `health_summary` | **OS Runtime Permission** + configurable `AutoAllow` / `AskUserApproval` | On first invocation, triggers the native iOS/Android OS permission dialog (`NSCalendarsFullAccessUsageDescription`, `NSContactsUsageDescription`, `NSLocationWhenInUseUsageDescription`). Once granted, executes with a visible trajectory pill (`📅 Read 3 events`, `📍 Located: Zurich`).  |
| **Mutating / External Actions** | `calendar_create`, `external_intent` (`mailto:`, `sms:`, `tel:`, `maps://`)           | **Strict `AskUserApproval` (Interactive Preview Card)**                  | **Never executes silently.** Suspends the turn on `PermissionBroker` and renders a rich **`NativeActionPreviewCard`** inline in the chat stream showing the editable calendar invite or pre-filled SMS/email with **`[Confirm & Create]`** / **`[Open in App]`** and **`[Cancel]`** buttons. |

---

## 5. Two-Layer Tool Taxonomy: Cross-Platform Flutter Ecosystem vs. OS-Specific Power Tools

To maximize reuse of battle-tested Flutter plugins while exposing deep, OS-native automation capabilities without polluting the LLM prompt on unsupported hosts, tools are split into **two strongly-typed layers** gated by `HostCapabilities` (`TargetPlatformMask`):

### 5.1 Layer A — Cross-Platform Semantic Tools (Flutter Plugin Ecosystem)

These tools expose a single unified schema across **Android, iOS, macOS, Linux, and Windows** by delegating over `FlutterHostDeviceBridge` (`flutter_rust_bridge` async Dart callbacks) to mature Flutter packages:

| Unified Tool (`#[llm_tool]`)         | Backing Flutter Package(s)                                           | Supported Platforms             | Why Use Flutter Ecosystem Here?                                                                                                 |
| :----------------------------------- | :------------------------------------------------------------------- | :------------------------------ | :------------------------------------------------------------------------------------------------------------------------------ |
| `calendar_query` / `calendar_create` | `device_calendar_plus`                                               | Android, iOS, macOS, Windows    | Normalizes `EventKit` (iOS/macOS) and `CalendarContract` (Android) recurrence rules, timezones, and permission flows.           |
| `contacts_search`                    | `flutter_contacts`                                                   | Android, iOS, macOS             | Unified vCard/structured contact search across `CNContactStore` and `ContactsContract`.                                         |
| `device_location`                    | `geolocator` + `geocoding` + `flutter_activity_recognition`          | Android, iOS, macOS, Windows    | Handles background/foreground location permissions, GNSS fusion, and pedestrian/vehicle motion classification.                  |
| `device_status`                      | `battery_plus` + `connectivity_plus` + `thermal`                     | All 5 native platforms          | Cross-platform battery %, charging state, network interface, and OS thermal state (`Nominal`/`Fair`/`Serious`/`Critical`).      |
| `clipboard_read` / `clipboard_write` | `flutter/services` (`Clipboard`) + `super_clipboard`                 | All 5 native platforms          | Supports plain text, HTML, and URI/image items with automatic **untrusted taint marking** on read.                              |
| `notification_post`                  | `flutter_local_notifications`                                        | Android, iOS, macOS, Linux, Win | Supports interactive action buttons (`[Approve]`, `[Reply]`, `[Snooze]`) that route user taps back into `AgentInbox` (`int_*`). |
| `media_ocr`                          | `google_mlkit_text_recognition` (Android) / `Vision` ANE (iOS/macOS) | Android, iOS, macOS             | Hardware NPU/ANE OCR in $<50\text{ ms}$ with zero vision token cost.                                                            |
| `share_payload`                      | `share_plus` + `url_launcher`                                        | All 5 native platforms          | Native OS Share Sheet (`UIActivityViewController` / `Intent.createChooser`) and universal URL launching.                        |

### 5.2 Layer B — Target-Specific OS Power Tools (`TargetPlatformMask` Gating)

Many of the most powerful OS automation primitives are **fundamentally OS-specific** (Android `Intent` extras & `BroadcastReceiver`s, iOS `Shortcuts` & `AppIntents` / `ActivityKit` Dynamic Island, Linux `D-Bus`, macOS `AppleScript`/`JXA`, Windows `WinRT`/COM).

Rather than forcing a leaky lowest-common-denominator abstraction or wasting Zone 0 prompt tokens describing Android intents on an iPhone, `CapabilitySet` includes a **`TargetPlatformMask`** bitmask (`ANDROID | IOS | MACOS | LINUX | WINDOWS | WASM`). `ToolRegistry::specs()` automatically filters out tools whose `platform_mask` does not match the active `HostCapabilities`:

```mermaid
flowchart LR
    HOST["HostCapabilities<br/>(TargetPlatformMask)"] --> REG["ToolRegistry::specs()"]
    REG -->|Target == Android| AND["android_intent<br/>android_broadcast_subscribe<br/>android_notification_listener<br/>android_package_query"]
    REG -->|Target == iOS| IOS["ios_shortcut_run<br/>ios_app_intent<br/>ios_live_activity"]
    REG -->|Target == Desktop| DSK["desktop_dbus_or_osascript<br/>shell (Landlock/Seatbelt)"]
    REG -->|All Native Targets| COMMON["calendar · contacts · location<br/>device_status · clipboard · media_ocr"]
```

| Target Platform                                           | OS-Specific Tool (`#[llm_tool]`)  | Native Mechanism / Flutter Bridge                                                                      | Capabilities & Structured Return Payload                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| :-------------------------------------------------------- | :-------------------------------- | :----------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Android Only** (`TargetPlatformMask::ANDROID`)          | **`android_intent`**              | `android_intent_plus` + custom Kotlin `ActivityResultLauncher` & `PackageManager` channel              | - **`StartActivity`**: Fire-and-forget explicit/implicit `Intent`.<br/>- **`StartActivityForResult`**: Launches target `Activity`, returns `IntentId` (`int_0001`), and asynchronously delivers `(result_code, data_uri, extras)` into `AgentInbox` when the Activity finishes.<br/>- **`SendBroadcast`**: Emits explicit/implicit broadcast with typed `IntentExtraValue` map (`String`, `Int64`, `Float64`, `Bool`, `StringList`).<br/>- **`QueryHandlers`**: Calls `PackageManager.queryIntentActivities` / `queryBroadcastReceivers` so the agent discovers installed packages and actions without guessing. |
| **Android Only** (`TargetPlatformMask::ANDROID`)          | **`android_broadcast_subscribe`** | Kotlin dynamic `Context.registerReceiver(BroadcastReceiver, IntentFilter)` over Flutter `EventChannel` | Dynamically subscribes to system or third-party broadcast actions (e.g. `ACTION_BATTERY_LOW`, `CONNECTIVITY_CHANGE`, `com.termux.service_wake`, custom app broadcasts). Returns a durable `SubscriptionId` (`evt_0001`) that pushes `AgentInboxMessage::EventSubscriptionTriggered` events into `AgentInbox`.                                                                                                                                                                                                                                                                                                    |
| **Android Only** (`TargetPlatformMask::ANDROID`)          | **`android_notification_action`** | Android `NotificationListenerService` + `RemoteInput`                                                  | Reads active status-bar notifications (always tagged `tainted: true`) and optionally triggers inline `RemoteInput` quick-reply actions (e.g., replying to a Signal/WhatsApp/SMS notification after user approval).                                                                                                                                                                                                                                                                                                                                                                                               |
| **iOS / macOS Only** (`TargetPlatformMask::IOS \| MACOS`) | **`ios_shortcut`**                | `shortcuts://x-callback-url/run-shortcut` + `AppIntents` bridge                                        | Invokes a named Apple Shortcut with typed JSON/text/file input. Uses `x-success=ferrislm://intent-result/<int_0001>` (`x-callback-url`) to capture the Shortcut's output asynchronously into `AgentInbox` (`IntentResultReceived`).                                                                                                                                                                                                                                                                                                                                                                              |
| **iOS Only** (`TargetPlatformMask::IOS`)                  | **`ios_live_activity`**           | `live_activities` Flutter plugin (`ActivityKit`)                                                       | Starts, updates, or ends an iOS Lock Screen & Dynamic Island Live Activity displaying active subagent swarm progress, token/s throughput, or background task countdowns.                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| **Desktop Only** (`LINUX \| MACOS \| WINDOWS`)            | **`desktop_ipc`**                 | Linux `zbus` (D-Bus), macOS `osascript`/AppleEvents, Windows WinRT/URI                                 | Structured desktop inter-process automation alongside the sandboxed `shell` tool.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |

---

## 6. Asynchronous Response Capture (`IntentId` & `SubscriptionId` Lifecycle)

Mobile OS interactions are inherently **asynchronous and multi-modal**: launching an Android `Activity` (`StartActivityForResult`), waiting for an Apple Shortcut callback (`x-callback-url`), waiting for a user to tap a notification button, or listening to a `BroadcastReceiver` can take anywhere from `15 ms` (programmatic background broadcast/service) to several minutes (human UI interaction).

ferrisLM handles this uniformly through **Dual-Phase Short-Wait + Reactive `AgentInbox` Promotion** (`L72.B.4` & `L72.B.7`):

```mermaid
sequenceDiagram
    participant LLM as Agent / Monty Python
    participant Tool as android_intent / ios_shortcut
    participant Bridge as FlutterHostDeviceBridge (Kotlin/Swift)
    participant OS as Android Activity / iOS Shortcut
    participant Inbox as AgentInbox (int_0001 / evt_0001)

    LLM->>Tool: android_intent(mode="start_activity_for_result", action=..., await_timeout_ms=2500)
    Tool->>Inbox: Register pending AsyncHandle::Intent(int_0001)
    Tool->>Bridge: launch_intent_for_result(int_0001, spec)
    Bridge->>OS: ActivityResultLauncher.launch(intent)

    alt Fast Completion (<= 2500 ms, e.g. background plugin / fast Shortcut)
        OS-->>Bridge: onActivityResult(RESULT_OK, data_uri, extras)
        Bridge->>Inbox: deliver_intent_result(int_0001, payload)
        Inbox-->>Tool: Wakes inline wait future immediately
        Tool-->>LLM: Returns IntentDispatchResult::Completed { result_code: -1, extras: {...} }
    else Human UI / Slow Activity (> 2500 ms)
        Tool-->>LLM: Returns IntentDispatchResult::PendingAsync { intent_id: "int_0001" }
        Note over LLM,Inbox: Agent Loop parks at 0% CPU awaiting AsyncHandle::Intent(int_0001)
        OS-->>Bridge: User finishes interaction (e.g. 18s later) -> onActivityResult
        Bridge->>Inbox: deliver_intent_result(int_0001, payload)
        Inbox-->>LLM: Reactive Wakeup! Injects <inbox_event handle="int_0001"> with typed extras
    end
```

1. **Zero Polling, Zero Blocked Threads**:
   - Every outbound request that expects a response allocates a strongly-typed `IntentId` (`int_0001`) in `AsyncToolRuntime` _before_ crossing the FFI boundary.
   - If the response arrives within `await_timeout_ms` (default `2,500 ms`), the caller (either the LLM or a Monty Python script) gets `IntentDispatchStatus::Completed` synchronously with the parsed `result_code`, `data_uri`, and strongly-typed `extras: BTreeMap<String, IntentExtraValue>`.
   - If it takes longer, `IntentDispatchStatus::PendingAsync { intent_id: "int_0001" }` is returned; the agent loop automatically parks on `AgentInbox` and wakes up the instant `FlutterHostDeviceBridge` calls `deliver_intent_result("int_0001", ...)`.
2. **Bounded Ring Buffer for `BroadcastReceiver` & `EventChannel` Streams (`evt_0001`)**:
   - When `android_broadcast_subscribe` or `event_subscribe` registers a `SubscriptionId` (`evt_0001`), incoming broadcasts are pushed into a bounded per-subscription ring buffer (`capacity = 64` events, max `4 KiB` per event) and trigger `AgentInbox::deliver_event_subscription_trigger`.
   - High-frequency broadcasts (e.g. `ACTION_BATTERY_CHANGED` or sensor ticks) are coalesced/debounced on the native bridge (`min_interval_ms`, default `1,000 ms`) so an OS broadcast storm can never wake-loop the LLM or exhaust memory.

---

## 7. Bidirectional "AI Intents" (`AiIntentEnvelope` — OS $\rightarrow$ ferrisLM $\rightarrow$ OS)

Beyond calling out to the OS, ferrisLM registers itself with Android, iOS, and Desktop as a **system-wide AI Intent handler**:

- **Android**:
  - `android.intent.action.PROCESS_TEXT` (user selects text in any app and taps _"ferrisLM"_ in the floating text selection toolbar)
  - `android.intent.action.ASSIST` / `VoiceInteractionService` (system default digital assistant gesture)
  - `android.intent.action.SEND` / `SEND_MULTIPLE` (Share Sheet target for URLs, PDFs, screenshots, snippets)
  - `com.ferrislm.action.AI_INTENT` (explicit automation broadcast/activity for Tasker, MacroDroid, Termux, or companion apps)
- **iOS / macOS**:
  - `AppIntents` (`AskFerrisIntent`, `TransformTextIntent`, `SummarizeSharedContentIntent` usable inside Apple Shortcuts, Siri, and iPhone Action Button)
  - iOS Share Extension & macOS System `Services` menu

When an external app invokes ferrisLM, the native bridge constructs a strongly-typed **`AiIntentEnvelope`** and assigns it a reply handle (`IntentId`, e.g. `int_0042`):

```rust
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AiIntentEnvelope {
    pub intent_id: IntentId,
    pub kind: AiIntentKind, // ProcessSelectedText | ShareSheetPayload | AssistInvocation | AutomationTrigger
    pub source_package: Option<String>,
    pub instruction: Option<String>,
    pub selected_text: Option<String>,
    pub shared_uris: Vec<String>,
    pub extras: BTreeMap<String, IntentExtraValue>,
    /// True when Android ACTION_PROCESS_TEXT_READONLY is false or Shortcut awaits return value.
    pub expects_reply: bool,
    /// Always true for external app payloads so dynamic taint tracking blocks unapproved privileged actions.
    pub tainted: bool,
}
```

To complete the round-trip back to the calling app (for example, replacing the highlighted text in-place inside Gmail/Notes on Android via `EXTRA_PROCESS_TEXT` or returning a structured dictionary to an Apple Shortcut), ferrisLM exposes the **`ai_intent_reply`** tool (`AiIntentReplyTool`):

- Calling `ai_intent_reply(intent_id="int_0042", replacement_text="...", result_extras={...})` resolves the pending native `Completer` on the Flutter/Kotlin/Swift side, calling `activity.setResult(Activity.RESULT_OK, replyIntent)` + `activity.finish()` on Android or completing the `AppIntent` / `x-callback-url` on iOS!

---

## 8. Upgrading the Monty Python Scripting Environment (`os_bridge` / `mobile.*`)

Exposing these strongly-typed primitives inside the embedded **Monty Python VM** (`crates/flm-agent/src/tools/python/mod.rs`) alongside `fs.*`, `requests.*`, `mcp.*`, and `tools.*` makes Python a first-class mobile automation DSL:

```python
# 1. Cross-platform & OS-specific calls work natively inside a single Python turn:
status = mobile.device_status()
if status["platform"] == "android" and status["battery_percent"] > 30:
    # Discover if Termux or a maps handler is installed before dispatching:
    handlers = mobile.query_intent_handlers(action="android.intent.action.VIEW", data_uri="geo:0,0?q=Zurich")
    if handlers:
        # Launch for result (waits inline up to 2.5s, or returns {"status": "pending_async", "intent_id": "int_0001"}):
        res = mobile.android_intent(
            mode="start_activity_for_result",
            action="com.example.CRYPTO_SIGN",
            package="com.example.signer",
            extras={"payload_sha256": "9f86d081884c7d659a2feaa0c55ad015", "slot": 7},
            await_timeout_ms=2500,
        )
elif status["platform"] == "ios":
    res = mobile.ios_shortcut(name="Sign Payload", input={"slot": 7}, wait_for_output=True)

# 2. Reacting to an inbound AI Intent (e.g. Android ACTION_PROCESS_TEXT or Share Sheet) in Python:
incoming = mobile.active_ai_intent()
if incoming and incoming["kind"] == "process_selected_text":
    cleaned = incoming["selected_text"].strip()
    mobile.reply_ai_intent(intent_id=incoming["intent_id"], replacement_text=cleaned)
```

### Why Python + Reactive Event Hooks (`[automations]` in `agent.toml`) Is a Game-Changer on Mobile

1. **Zero-LLM-Token Fast Path for OS Events**:
   - Users (or the agent, with user approval) can bind a lightweight Monty Python script to a `BroadcastReceiver` filter or `AiIntentKind` (e.g. formatting selected text, logging charging/Wi-Fi transitions, filtering notifications).
   - When the broadcast or AI intent fires, the sandboxed Monty Python VM executes the script in **`< 5 ms` on CPU** without loading or waking the 8B/35B GPU model—and only escalates to waking the LLM (`tools.wake_agent(prompt=...)`) when the Python filter decides reasoning is required!
2. **Independent `[tools]` Scope Control (`MainAgent` vs. `Python`)**:
   - Just like `http_request` and MCP tools, every OS tool (`android_intent`, `android_broadcast_subscribe`, `ios_shortcut`, `ios_live_activity`, `ai_intent_reply`) is governed by `[tools]` in `agent.toml` and cannot be self-escalated by the agent (`ProtectedConfigSnapshot`).

---

## 9. iOS App Store Compliance & the `ios-restricted-features` Split (`Guideline 2.5.2`, Sandbox, Background Automation, & Zero-Friction UI Hiding)

### 9.1 Architectural Principle: iOS-Only Scoping & `feature = "ios-restricted-features"`

Apple's iOS App Store Review Guidelines (**Guideline 2.5.2**, iOS Sandbox Policy, and Background Execution Rules) impose strict constraints on embedded script interpreters (`monty` Python and `flm-box` shell), dynamic code downloading, and background task execution that do **not** apply on Android, Linux, macOS, Windows, or non-App-Store iOS distributions (enterprise, sideload/AltStore, or developer builds).

To keep the default iOS build (`TargetFamily::Ios` without `--features ios-restricted-features`) 100% App Store compliant while preserving full power on all other platforms and on non-App-Store iOS builds:

1. **Cargo Feature Flag (`ios-restricted-features`)**:
   - Declared in `crates/flm-agent/Cargo.toml`, `crates/flm-chat/Cargo.toml`, and `crates/flm-ffi/Cargo.toml`.
   - `is_ios_appstore_restricted(target_family)` (`crates/flm-agent/src/ios_appstore_policy.rs`) evaluates to `true` **if and only if**:
     $$\text{target\_family} = \text{TargetFamily::Ios} \;\land\; \neg\text{cfg!(feature = "ios-restricted-features")}$$
   - On Android, Linux, macOS, Windows, and WebAssembly (`wasm32`), `is_ios_appstore_restricted` is unconditionally `false`.
   - On iOS when compiled with `--features ios-restricted-features`, `is_ios_appstore_restricted` is `false`, unlocking all background automation, unrestricted Python bridges, and developer tooling.

### 9.2 The Five App Store Compliance Pillars on Default iOS Builds (`!cfg!(feature = "ios-restricted-features")`)

| Pillar                                                                            | App Store Rule                                                                                                                                                                                   | Enforcement in `crates/flm-agent/src/ios_appstore_policy.rs`                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| :-------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Strict iOS Sandbox & No Private APIs**                                       | Every iOS app runs in a tight container; Python cannot control third-party apps, touch system files, or call private frameworks.                                                                 | `IOS_FORBIDDEN_SYSTEM_PATH_PREFIXES` (`/System`, `/Library`, `/var/mobile/Library`, `/Applications`, `/usr`, `/bin`, `/etc`, `/dev`) and `IOS_FORBIDDEN_PRIVATE_API_PATTERNS` (`ctypes.cdll`, `objc.lookUpClass`, `dlopen`, `LSApplicationWorkspace`, `SpringBoardServices`) are blocked; `IOS_APPSTORE_STRIPPED_PYTHON_BRIDGE_TOOLS` (`shell`, `terminal_exec`, `terminal_send_input`, `schedule`, `android_intent`, `android_broadcast_subscribe`, `outside_workspace_access`) are omitted from `PythonToolBridgeState`. |
| **2. Guideline 2.5.2 (Bundled / Local IDE Only, No Downloading Executable Code)** | Embedded interpreters may run bundled scripts (`bundle://scripts/`) and user-authored local IDE code (`Python REPL (IPython)`), but must never download and execute external scripts at runtime. | When `network_tainted == true` (after `http_fetch` / `web_fetch` / `requests.get`), writing executable extensions (`IOS_EXECUTABLE_EXTENSIONS`: `.py`, `.pyc`, `.sh`, `.wasm`, `.dylib`, `.so`) or calling dynamic `exec()` / `eval()` / `compile()` is intercepted and ignored. Automated app-feature scripts must reside in `bundle://scripts/`.                                                                                                                                                                         |
| **3. No Persistent Background Python Automation**                                 | Persistent background Python scripts and recurring background cron daemons are prohibited unless delegated to Apple's limited `BGTaskScheduler` payload/audio APIs.                              | `ScriptScheduler::schedule` (`crates/flm-chat/src/scripts/scheduler/mod.rs`) intercepts persistent background Python cron schedules on default iOS builds, logs to `flm_ios_syslog`, and returns a disarmed task without arming background timers.                                                                                                                                                                                                                                                                         |
| **4. Legal iOS Automation Pathways**                                              | Automation on iOS must use official OS integration points (`AppIntents` / `Shortcuts`), Server-Side Execution over HTTPS, or Custom URL Schemes (`x-callback-url`).                              | `IOS_APPSTORE_ALLOWED_AUTOMATION_TOOLS` (`ios_shortcut`, `ios_live_activity`, `external_intent`, `http_request`, `http_fetch`, `web_fetch`) remain 100% active on iOS App Store builds so users automate workflows via Apple `Shortcuts` (`AppIntents`), remote servers (`flm-serve` / FastAPI / Lambda), and `x-callback-url://`.                                                                                                                                                                                         |
| **5. Zero-Friction UI Hiding & Syslog-Only Ignore**                               | Disabled features must not appear in the UI as broken/disabled buttons or trigger intrusive error popups.                                                                                        | `IosUiVisibilityProfile` hides `ptyHost` / `sandboxedShell` in `app/lib/src/features/terminal/terminal_pane.dart` and sets `show_background_automation_ui = false` & `show_system_runners_ui = false` in `ScriptRunnerCaps`. Runtime intercepts log to `SYSLOG_TARGET_IOS_POLICY` (`"flm_ios_syslog"`) and return `IosAppStoreOutcome::IgnoredWithSyslog` (silent no-op).                                                                                                                                                  |

### 9.3 iOS Kernel, XNU Seatbelt, Jetsam, Metal Background Suspension, & Container UUID Relocation

Beyond App Store Review Guideline 2.5.2 (`!cfg!(feature = "ios-restricted-features")`), the iOS XNU kernel and Darwin runtime enforce six hardware and OS invariants that apply to **all** iOS builds (`TargetFamily::Ios`, regardless of whether `ios-restricted-features` is enabled):

1. **No `fork()` / `vfork()` / `posix_spawn()` / `execve()` & No Negative-PGID `kill(-pgid)` (`can_spawn_os_subprocess` & `can_send_process_group_signal`)**:
   - XNU Seatbelt rejects process creation syscalls (`EPERM` / `EXC_GUARD`). Furthermore, because `target_os = "ios"` satisfies `#[cfg(unix)]`, calling `libc::kill(-pgid, SIGTERM)` in process-group reapers can signal the host app's own process group (`getpgrp()`).
   - `can_spawn_os_subprocess(TargetFamily::Ios)` and `can_send_process_group_signal(TargetFamily::Ios)` unconditionally return `false`; all shell (`flm-box`), Python (`monty`), and VCS (`jj-lib`) operations execute 100% in-process.
2. **Hardware `W^X` & Zero `MAP_JIT` (`CS_ENFORCEMENT`)**:
   - iOS enforces strict code-signing page protection (`PROT_WRITE ^ PROT_EXEC`); `mmap(..., PROT_EXEC)` and `dlopen` of unsigned `.dylib`s fail with `EACCES`. Both `monty` (pure-Rust bytecode interpreter) and `flm-box` (pure-Rust AST interpreter) execute with zero JIT pages.
3. **Jetsam `phys_footprint` Dirty-Memory Accounting vs. Clean File-Backed `mmap` (`ios_jetsam_clean_mmap_budget_bytes`)**:
   - iOS has no general swap file; `Jetsam` terminates apps when `phys_footprint` (dirty anonymous RAM + wired Metal buffers) crosses ~`55%` of physical RAM (`~65%` when `com.apple.developer.kernel.increased-memory-limit` and `com.apple.developer.kernel.extended-virtual-addressing` entitlements are present).
   - `.flm` expert slabs, `.safetensors`, and `.flmprefix` caches are mapped `PROT_READ, MAP_PRIVATE` and never mutated or `mlock`ed so XNU accounts them as **Clean File-Backed Pages** (`0 B` added to `phys_footprint`).
4. **Metal Background Submission Kill (`kIOGPUCommandBufferCallbackErrorBackgroundExecutionNotPermitted`) & `0xdead10cc` File-Lock Kill (`IosBackgroundSuspensionState`)**:
   - Submitting any Metal/Vulkan (`MoltenVK`/`wgpu`) command buffer after `UIApplicationDidEnterBackground` causes an immediate OS kill, and holding an open `flock`/`redb` write transaction in a shared container across suspension triggers exit code `0xdead10cc`.
   - `IosBackgroundSuspensionState::enter_background()` atomically gates new GPU command-buffer submissions, drains in-flight fences, and signals `redb` / `.flmprefix` writers to flush and release locks before suspension completes.
5. **App-Update Sandbox Container UUID Rotation (`rebase_ios_container_path`)**:
   - Every iOS app update relocates `/var/mobile/Containers/Data/Application/<OLD-UUID>/...` to `/var/mobile/Containers/Data/Application/<NEW-UUID>/...`.
   - `rebase_ios_container_path(persisted_path, current_container_root)` detects stale `/Containers/Data/Application/<OLD-UUID>/` prefixes and seamlessly re-anchors the relative suffix onto `current_container_root`.
6. **Screen-Lock File Protection (`NSFileProtectionCompleteUntilFirstUserAuthentication`)**:
   - iOS defaults newly created files to `NSFileProtectionComplete`, which revokes `pread()` (`EPERM`) when the screen locks. Model weight slabs (`.flm`) and `trajectories.redb` require `NSFileProtectionCompleteUntilFirstUserAuthentication`.

### 9.4 Build Profiles, Cargo Feature Matrix, & Architecture Flowchart

```mermaid
flowchart TD
    A["Build Target & Cargo Features"] --> B{"TargetFamily::Ios?"}
    B -- "No (Android / Linux / macOS / Windows / Wasm)" --> C["Unrestricted Full Platform Capabilities"]
    B -- "Yes (iOS)" --> D{"Apply §9.3 XNU / Kernel Guards"}
    D --> D1["can_spawn_os_subprocess = false (flm-box + monty + jj-lib in-process)"]
    D --> D2["IosBackgroundSuspensionState (Pause Metal GPU + Flush redb 0xdead10cc)"]
    D --> D3["rebase_ios_container_path (Survive App Store Container UUID Rotation)"]
    D --> D4["ios_jetsam_phys_footprint_limit_bytes (PROT_READ Clean File-Backed mmap)"]
    D --> E{"cfg!(feature = 'ios-restricted-features')?"}
    E -- "Yes (Enterprise / Sideload / Dev Build)" --> F["Full Python Bridges & Background Cron Enabled"]
    E -- "No (Default iOS App Store Build)" --> G["App Store Guideline 2.5.2 & Sandbox Mode"]
    G --> G1["IosUiVisibilityProfile: Hide ptyHost, sandboxedShell, SystemPython, Background Cron in UI"]
    G --> G2["Runtime Intercepts -> Log to 'flm_ios_syslog' & Return IgnoredWithSyslog (Silent No-Op)"]
    G --> G3["Legal iOS Automation: AppIntents (ios_shortcut), HTTPS Server-Side (http_request), x-callback-url (external_intent), & Local In-Sandbox Python IDE"]
```

| Distribution Channel                                      | Rust `cargo` Flags (`flm-ffi` / `flm-chat` / `flm-agent`)                                            | Flutter Build Flags (`app/`)                                             | Behavior                                                                                                                                                                                                                                                                                                                      |
| :-------------------------------------------------------- | :--------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Apple App Store / Public TestFlight (Default)**         | `--target aarch64-apple-ios --no-default-features --features mobile-tools`                           | `flutter build ipa --release`                                            | Enforces Guideline 2.5.2, strict container sandbox, hides non-App-Store UI controls, logs & silently ignores restricted calls via `flm_ios_syslog`, and preserves `AppIntents` (`ios_shortcut`), `Server-Side Execution` (`http_request`), `x-callback-url` (`external_intent`), and local `MontyRepl` / `bundle://scripts/`. |
| **Enterprise / Developer / Sideload (Non-App-Store iOS)** | `--target aarch64-apple-ios --no-default-features --features "mobile-tools,ios-restricted-features"` | `flutter build ipa --release --dart-define=IOS_RESTRICTED_FEATURES=true` | Unlocks full Python bridges, background cron scheduling, and remote script loading while retaining §9.3 XNU/Jetsam/Metal/UUID hardware safety guards.                                                                                                                                                                         |
| **Android / Desktop / Web**                               | Default workspace features (`desktop-tools` / `mobile-tools` / `wgpu`)                               | Standard `flutter build apk` / `macos` / `linux` / `web`                 | Completely unaffected (`is_ios_appstore_restricted == false`).                                                                                                                                                                                                                                                                |
