# ferrisLM Studio & Everyday Assistant UX — Mobile-First Adaptive Design

This document specifies the next-generation user experience, general-purpose workspace features, interactive WebView sandbox, message queueing architecture, agentic tools, and end-to-end verification suite for **ferrisLM** (`app/` and `crates/flm-{chat,agent,ffi}`). It extends [`docs/app.md`](app.md) and docs/design/application_surface.md §18–§20.

---

## 1. Core Design Philosophy: Everyday Assistant First, Power Studio On-Demand

### ferrisLM is a general-purpose AI assistant for everyday questions, writing, research, learning, and problem-solving — with code and interactive mini-app execution as one seamless capability among many

1. **Calm, Distraction-Free Default Canvas**:
   - When asking everyday questions, brainstorming, drafting emails, translating, summarizing articles, or studying, ferrisLM presents a clean, high-typography conversational canvas.
   - No developer IDE chrome, raw JSON logs, or unrequested technical panels clutter the default view.
2. **On-Demand Adaptive Studio Surface (`StudioWorkbench`)**:
   - When the assistant produces rich structured outputs — such as formatted long-form documents, interactive data tables/charts, visual diagrams, study flashcards, or interactive HTML/JS web apps — or when the user opens a Project Knowledge Collection, the **Studio Surface** activates seamlessly.
3. **100% Mobile-First & Cross-Device Ergonomics**:
   - Every feature — from queueing follow-up messages while streaming, to inspecting live interactive WebView apps, browsing project files, switching conversation branches (`< 1 / 2 >`), and fetching web pages (`wget` / reader mode) — is designed to work effortlessly with one thumb on a $390\times 844\text{ dp}$ mobile screen just as well as on a $1280\times 800\text{ dp}$ desktop monitor.

---

## 2. Responsive Mobile-First Layout Architecture (`ResponsiveScaffold`)

The rigid, desktop-only right-hand inspector (`DesktopInspector`) is replaced by an adaptive, state-driven **`StudioWorkbench`** that morphs across three layout breakpoints defined in `LayoutBreakpoints`:

```mermaid
graph TD
    subgraph Desktop [Desktop >= 1024 dp: Split Workbench]
        D_NAV["Left Nav Rail +<br/>Projects & Sessions Drawer"]
        D_CHAT["Center Chat Canvas +<br/>Composer & Queue Bar"]
        D_STUDIO["Right Studio Workbench<br/>(Artifacts · WebView · Files · Citations)"]
        D_NAV --- D_CHAT --- D_STUDIO
    end

    subgraph Mobile [Mobile < 600 dp: Single Column + Adaptive Bottom Sheet]
        M_CHAT["Full-Width Chat Canvas"]
        M_CHIP["Inline Artifact / Citation Card<br/>in Message Stream"]
        M_PILL["Floating Studio & Queue Pill Bar<br/>(Anchored Above Composer)"]
        M_SHEET["3-Snap AdaptiveStudioSheet<br/>Peek (45%) · Expanded (92%) · Full (100%)"]
        M_CHAT --> M_CHIP
        M_CHAT --> M_PILL
        M_PILL -.tap / drag.-> M_SHEET
    end
```

### 2.1 Breakpoint Behavior & Touch Ergonomics

| Breakpoint  | Range                            | Navigation & Session List                                           | Studio / Artifacts / Files Surface                                                                                                                                                                       | Touch & Input Invariants                                                                                 |
| ----------- | -------------------------------- | ------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| **Mobile**  | $< 600\text{ dp}$                | Slide-over modal drawer (`Drawer`) + top bar quick project switcher | **Zero side-by-side columns.** Inline interactive artifact cards in chat + persistent floating **Studio Pill** above composer. Tapping slides up **`AdaptiveStudioSheet`** (`DraggableScrollableSheet`). | Minimum **$48\times 48\text{ dp}$** tap targets on all buttons, branch arrows, queue controls, and tabs. |
| **Tablet**  | $600\text{ dp} - 1023\text{ dp}$ | Collapsible navigation rail (`NavigationRail`)                      | Slide-over split panel (`50/50` split toggle or overlay drawer).                                                                                                                                         | Touch and keyboard shortcuts supported concurrently.                                                     |
| **Desktop** | $\ge 1024\text{ dp}$             | Persistent collapsible sidebar with Projects & Search (`Cmd+K`)     | Resizable side-by-side right split pane (`320 dp` to `65%` width) with collapse hotkey (`Cmd+\`).                                                                                                        | Full keyboard navigation, hover tooltips, and drag-and-drop file zones.                                  |

### 2.2 Mobile 3-Snap-Point Studio Sheet (`AdaptiveStudioSheet`)

On mobile devices ($< 600\text{ dp}$), opening an Artifact, interactive WebView app, or Project File Browser never traps the user away from the conversation:

- **Snap Point 1 — Peek Mode (`45%` viewport height)**:
  - Displays the live interactive WebView app, document preview, or chart in the top half of the screen while keeping the **Chat Composer and Queue Bar active in the bottom half**.
  - Users can type follow-up instructions (e.g., _"Make the chart bars blue and add a reset button"_) and watch the artifact update live without closing the sheet.
- **Snap Point 2 — Expanded Mode (`92%` viewport height)**:
  - Provides a generous reading/interaction canvas with a mobile-friendly bottom segmented control:
    `[👁️ Preview]  [📝 Content / Source]  [🔍 Activity / Console (badge)]  [📁 Project Files]`
- **Snap Point 3 — Full-Screen Immersive Mode (`100%` viewport height)**:
  - Dedicated full-bleed mode for interactive mini-apps, study flashcard decks, or long-form document editing, with a floating translucent `✕ Exit Full Screen` pill.

---

## 3. Turn Lifecycle, Immediate Stop & Dual-Mode Message Queueing

### 3.1 Immediate Stop & Clean Cancellation Invariants

When a turn is streaming or executing multi-step agent tools, the user must always have instant, deterministic control:

1. **Immediate UI & Engine Stop (`stopTurn`)**:
   - Tapping the **`⏹ Stop`** button immediately cancels the active FFI stream subscription, signals the Rust `CancellationToken` in `flm-chat` / `flm-agent`, and aborts any in-flight HTTP/shell/sandbox tool execution.
   - **Partial Output Preservation**: Any text tokens, reasoning blocks, or partial artifacts streamed prior to cancellation are committed cleanly to the `flm-chat` conversation DAG with an explicit `TurnStatus::StoppedByUser` badge (`[Stopped]`).
   - **Zero UI Freeze**: Cancellation completes in $< 50\text{ ms}$ on the UI thread; the composer transitions immediately to idle/ready state.

### 3.2 Dual-Mode Message Queueing Architecture (`TurnQueueController`)

In traditional chat UIs, while the assistant is streaming an answer, the send button is replaced by a stop button — preventing the user from submitting a follow-up thought or multi-step checklist. **ferrisLM decouples turn execution from prompt composition via a Dual-Mode Turn Queue:**

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Streaming : User sends prompt
    Streaming --> Streaming : User types in composer
    note right of Streaming
      Composer shows BOTH:
      [⏹ Stop] and [📥 Queue Next]
    end note
    Streaming --> QueuedWaiting : User taps [📥 Queue Next] or Shift+Enter
    QueuedWaiting --> AutoDispatch : Current turn completes (Done)
    QueuedWaiting --> PausedQueue : Current turn errors or StoppedByUser
    AutoDispatch --> Streaming : Dequeues head item -> starts next turn
    PausedQueue --> Idle : User edits, reorders, or resumes queue
```

### Mode A: Next-Turn Prompt Queue (`QueueItemKind::NextTurn`)

- **Composer Behavior During Streaming**:
  - When `isStreaming == true` and the composer text field is **empty**, the right action button displays **`[⏹ Stop]`**.
  - As soon as the user **types any text or attaches a file** while streaming, the composer dynamically reveals **both controls side-by-side**:
    - **`[⏹ Stop]`** (secondary compact icon button)
    - **`[📥 Queue]`** (primary highlighted button, or triggered via `Enter` / `Shift+Enter`)
- **Collapsible Queue Pill Bar**:
  - Queued messages appear immediately in a sleek, mobile-friendly **Queue Pill Bar** anchored directly above the composer:
    `📥 2 messages queued · Next: "Also summarize this in Spanish"  [Pause Queue] [Expand ▲]`
  - Expanding the Queue Bar opens an interactive list where the user can:
    - **Edit** the text or attachments of any queued message in place.
    - **Reorder** items via drag handles (or up/down arrows on mobile).
    - **Send Now (Interrupt)**: Immediately stops the current turn and dispatches the selected queued message.
    - **Remove / Clear**: Delete individual items or clear the queue.

### Mode B: Multi-Step Autonomous Task Queue (`QueueItemKind::TaskStep`)

- For complex workflows (e.g., research $\rightarrow$ draft $\rightarrow$ build interactive calculator $\rightarrow$ self-test), users can add a sequence of prompts as a **Task Checklist** via the `[+ Add Step to Queue]` button in the composer or Queue Sheet.
- **Autonomous Loop Invariants**:
  - The `TurnQueueController` executes queued steps sequentially (`Step 1 of N` $\rightarrow$ `Step 2 of N`).
  - **Safety & Approval Pause Gate**: If any step triggers a tool call requiring user approval (`PermissionLevel::WriteLocal`, `Network`, or `Dangerous`), or if an unrecoverable tool error occurs, the queue automatically enters `QueueState::PausedForApproval` or `QueueState::PausedOnError` and notifies the user rather than blindly continuing.

### 3.3 Strong Type Definitions (`flm-chat` & Dart Mirror Types)

No stringly-typed status flags are permitted. Both Rust and Dart share exhaustive enums:

```rust
/// Status of a conversation turn in `flm-chat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TurnExecutionStatus {
    Streaming,
    Completed,
    StoppedByUser,
    Failed,
}

/// Classification of queued user prompts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QueueItemKind {
    /// Standard follow-up prompt executed immediately after current turn finishes.
    NextTurn,
    /// Step in a multi-step checklist queue.
    TaskStep { step_index: u32, total_steps: u32 },
}

/// State of the per-conversation message queue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedMessageItem {
    pub queue_id: String,
    pub kind: QueueItemKind,
    pub prompt_text: String,
    pub attachment_ids: Vec<String>,
    pub created_at_ms: i64,
}
```

---

## 4. General-Purpose Rich Artifacts System (`ArtifactKind`)

To serve everyday general-purpose questions as effectively as coding tasks, ferrisLM treats **Artifacts** as first-class, versioned, interactive documents stored alongside conversation turns in `flm-chat`.

### 4.1 Exhaustive Artifact Taxonomy

Every artifact emitted by the assistant (via structured `<flm-artifact>` envelopes or tool outputs) carries a strongly-typed `ArtifactKind`:

| `ArtifactKind` Variant  | Everyday & General-Purpose Use Cases                                                               | Interactive Preview Renderer                                                                                               | Export Formats                                      |
| ----------------------- | -------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| **`Document`**          | Essays, blog posts, study guides, business letters, meeting summaries, recipes, travel itineraries | Distraction-free typography reader with reading time, word count, section TOC, and inline `v1 ↔ v2` red/green diff toggle | `.md`, `.html`, `.pdf` (print view), Copy Rich Text |
| **`DataSheet`**         | Budgets, product comparisons, workout plans, schedules, CSV/JSON datasets                          | Interactive sortable/filterable data grid + automatic bar/line/pie chart visualizer toggle                                 | `.csv`, `.json`, Copy Markdown Table                |
| **`VisualDiagram`**     | Mindmaps, flowcharts, historical timelines, concept maps, system architectures                     | Native Mermaid.js + SVG vector renderer with pinch-to-zoom, pan, and node click inspection                                 | `.svg`, `.png`                                      |
| **`StudyDeck`**         | Flashcards and multiple-choice self-test quizzes generated from any topic, PDF, or webpage         | Interactive card-flip UI with "Got it / Review again" progress tracking and score summary                                  | `.json`, Printable Study Sheet                      |
| **`InteractiveWebApp`** | Calculators, physics/math simulations, interactive visualizers, UI prototypes, mini-games          | Sandboxed HTML/CSS/JS **WebView Runtime** with live DOM/console behavior observation (§5)                                  | Single-file `.html` bundle                          |
| **`CodeSnippet`**       | Scripts, configuration files, multi-file code modules                                              | Syntax-highlighted editor with copy, line numbers, and unified diff view across versions                                   | Raw file download                                   |

### 4.2 Version History & Diffing (`v1 .. vN`)

- When the user asks to refine an artifact (e.g., _"Make the tone more formal"_ or _"Add a dark mode toggle to the calculator"_), `flm-chat` records a new immutable `ArtifactVersion` linked to the parent artifact ID.
- A version selector pill (`[v1] [v2 • Latest] [Compare Diff]`) in the Studio header lets users scrub through every iteration on both desktop and mobile.

---

## 5. Interactive WebView JS Sandbox & Live Behavior Observer (`WebViewSandboxBridge`)

When an `ArtifactKind::InteractiveWebApp` (HTML/CSS/JS) is rendered, ferrisLM does not merely display passive output — it establishes a **bidirectional observation bridge** between the embedded WebView sandbox and `flm-agent`.

### 5.1 Security, iOS/Mobile App-Local Asset Serving & Viewport Isolation

1. **Cross-Platform & iOS `WKWebView` App-Local Asset Protocol (`flm-sandbox://`)**:
   - On mobile platforms — especially **iOS (`WKWebView`)** — loading HTML strings or local `file://` URLs from `ApplicationDocumentsDirectory` breaks multi-file ES modules (`<script type="module">`), relative CSS/image imports, and Fetch/XHR requests due to null-origin CORS restrictions.
   - To guarantee 100% parity across iOS, Android, macOS, Linux, and Windows without opening any insecure localhost TCP ports, `WebViewSandboxBridge` registers a native custom URL scheme handler:
     - **iOS / macOS**: `WKURLSchemeHandler` bound to scheme **`flm-sandbox://project-<id>/<path>`**.
     - **Android**: `WebViewAssetLoader` mapped to **`https://flm-sandbox.local/project-<id>/<path>`**.
   - The scheme handler itself is a ~15-line native shim: path resolution is a security decision and therefore lives in Rust (`flm-chat::vfs::serve_asset`, see [`docs/agent_core.md`](agent_core.md) §6.4).
   - Requests to `flm-sandbox://` are served directly in-process by `flm-agent`'s canonicalized app-local workspace VFS (`<app_data_dir>/workspaces/<project_id>/`) — or from volatile RAM buffers when running in **Anonymous Mode** (§9.2).
   - Responses include proper MIME `Content-Type` headers, `Access-Control-Allow-Origin: flm-sandbox://*`, and a strict Content Security Policy (`CSP`) blocking unauthorized external network exfiltration while allowing local canvas, WebGL, audio, and multi-file scripts.
2. **Mobile-Friendly Viewport Auto-Injection**:
   - LLMs frequently omit mobile viewport meta tags, causing web apps to render tiny and unreadable on phones.
   - Before mounting any HTML payload into the WebView, `WebViewSandboxBridge` automatically parses the `<head>` and injects:
     ```html
     <meta
       name="viewport"
       content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no"
     />
     ```
     along with touch-action normalization CSS (`touch-action: manipulation; box-sizing: border-box;`).

### 5.2 Bidirectional Behavior Observation Bridge (`window.__flm_observer`)

Before executing the artifact's scripts, the host injects a lightweight telemetry shim (`window.__flm_observer`) that hooks:

```mermaid
sequenceDiagram
    participant User as User (Touch / Click)
    participant WV as Embedded WebView Sandbox
    participant Shim as __flm_observer Shim
    participant Host as Flutter Studio Pane
    participant Agent as flm-agent (Self-Healing Loop)

    User->>WV: Taps button in JS App
    WV->>Shim: console.log / window.onerror / DOM mutation
    Shim->>Host: PostMessage(WebViewObservationEvent)
    Host->>Host: Updates Console Badge (e.g. "⚠️ 1 Runtime Error")
    User->>Host: Taps [✨ Fix Error with AI] (or Auto-Observe enabled)
    Host->>Agent: Appends WebViewObservationReport to next turn
    Agent->>WV: Streams patched v(N+1) HTML/JS Artifact
```

- **Captured Telemetry Events (`WebViewObservationEvent`)**:
  - `ConsoleLog { level: LogLevel, message: String, timestamp_ms: i64 }` (`console.log`, `info`, `warn`, `error`).
  - `RuntimeException { message: String, source_line: u32, stack_trace: String }` (`window.onerror`, `unhandledrejection`).
  - `DomSnapshot { title: String, visible_text_summary: String, computed_viewport: ViewportSize, overflow_detected: bool }`.
- **User & Agent Ergonomics**:
  - **Live Console Drawer**: Inside the Studio pane (and mobile sheet), the **`[🔍 Activity / Console]`** tab displays real-time `console.log` outputs and runtime exceptions with a badge counter (`⚠️ 1 Error`).
  - **One-Tap "Fix with AI"**: When a runtime JS exception or layout overflow occurs, a prominent **`[✨ Send Error & DOM State to AI to Fix]`** button appears. Tapping it queues a turn containing the exact stack trace, console history, and DOM snapshot so the assistant can immediately self-correct the app.
  - **Agentic Observation Tool (`webview_inspect`)**: During an agentic loop, `flm-agent` can invoke the `webview_inspect` tool to programmatically query the rendered DOM state, read console output, or trigger synthetic click/input events to verify that its generated app works before presenting the final answer.

---

## 6. Projects, Knowledge Collections & Sandboxed File Browser

To make ferrisLM indispensable for ongoing work — whether planning a wedding, researching a medical topic, studying for exams, or developing software — conversations can be organized into **Projects**.

### 6.1 General-Purpose Projects & Grounded Context (`ProjectWorkspace`)

A **Project** in `flm-chat` encapsulates:

1. **Custom Persona & Instructions**: System prompt tailored to the project (e.g., _"You are a patient Socratic tutor for AP Chemistry. Always ask a guiding question before giving the final formula."_).
2. **Knowledge Collection (Pinned Context Files)**:
   - Users can attach PDFs, Markdown notes, text documents, CSV spreadsheets, images, or saved web articles (`wget`) to the Project.
   - All chats inside the Project automatically have grounded access to these files via `flm-agent`'s context manager and local filesystem sandbox.
3. **Project Artifacts Shelf**: A unified gallery of every document, study deck, chart, and interactive app created across all chats in that Project.

### 6.2 Mobile & Desktop Sandboxed File Browser (`WorkspaceBrowser`)

The **Project Files** tab in the Studio surface provides a complete, sandboxed file manager bound to `flm-agent`'s canonicalized root directory (`crates/flm-agent/src/tools/fs/`):

- **Real File Ingestion (No Mocks)**:
  - Replaces placeholder mock pickers (`_mockPickAttachment`) with native platform file pickers (`file_picker`), camera/photo library upload on mobile, and desktop drag-and-drop dropzones (`desktop_drop`).
  - All files are content-addressed by SHA-256 in the project store with explicit size and MIME validation.
- **Responsive Navigation**:
  - **Desktop**: Collapsible directory tree view on the left + tabbed file viewer/editor on the right.
  - **Mobile**: Clean drill-down list view with a touch-friendly **Breadcrumb Bar** (`📁 Japan Trip / 📄 itinerary_v2.md`) and bottom action sheet (`New Note`, `Upload File`, `Fetch Webpage URL`, `Pin/Unpin to Context`).
- **Live Agent File Sync**:
  - When `flm-agent` creates or edits files using `fs_write` or `wget`, the File Browser updates reactively via FFI filesystem watch events, highlighting newly modified files with a `● Modified by AI` badge.

---

## 7. Agentic Web Fetcher & Reader Mode (`wget` / `web_fetch` Tool)

A general-purpose assistant must be able to read web pages, documentation, recipes, and news articles provided by the user or discovered during research.

### 7.1 SSRF-Safe `web_fetch` (`wget`) Architecture (`crates/flm-agent/src/tools/http/wget.rs`)

The `web_fetch` tool (`wget` capability) in `flm-agent` provides safe, high-signal web ingestion:

1. **Strict Security & SSRF Guards**:
   - **IP & DNS Validation**: Resolves hostnames before connection and blocks all loopback (`127.0.0.0/8`, `::1`), link-local (`169.254.0.0/16` cloud metadata endpoints), multicast, and private RFC1918 networks (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`) unless the user explicitly enables local-network LAN access in Settings.
   - **Resource Caps**: Enforces strict timeouts (`10s` connect, `20s` read), maximum response size (`10 MB`), maximum redirect hops (`5`), and safe MIME-type filtering.
2. **Readable HTML-to-Markdown Extraction (`ReaderModeExtractor`)**:
   - Raw HTML is noisy and wastes context window tokens. `web_fetch` includes a built-in readability parser that strips navigation bars, advertisements, tracking scripts, and inline SVG clutter, converting the article body into clean, structured **GitHub-Flavored Markdown** with preserved headings, tables, code blocks, and image alt-text.
   - Optional raw download mode (`save_to_workspace: true`) saves fetched datasets (`.csv`, `.json`, `.md`) directly into the active Project's sandbox directory so the user can browse them in the File Browser.
3. **Interactive Citation & Reader Cards in UI**:
   - When the assistant uses `web_fetch`, the chat stream renders a compact **Web Source Pill** (`[🌐 en.wikipedia.org — Quantum Computing · Read Clean Article]`).
   - Tapping the citation pill opens the extracted clean Markdown article inside the **Studio Reader Pane** (or mobile bottom sheet) so the user can verify facts side-by-side with the assistant's summary.

---

## 8. Everyday Power UX Suite (Branching, Search, Sampling Studio, Quick Entry)

| Feature                                                     | Architectural Specification                                                                                                                                                                                                                                                                                                | Mobile (`< 600 dp`) Ergonomics                                                                                                                            |
| ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Message Tree Branching (`< 1 / 2 >`)**                    | Every user message supports **Edit & Resubmit**, and every assistant message supports **Regenerate** (with optional prompt tweak like _"Make shorter"_ or _"Explain simpler"_). `flm-chat` stores conversations as a Directed Acyclic Graph (DAG). Messages with sibling branches render a `< 1 / 2 >` pill switcher.      | Touch-sized `$48\times 48\text{ dp}$` left/right chevron buttons on message footer; swipe left/right on branch indicator switches active branch smoothly. |
| **Full-Text Search (`Cmd+K` / Search Sheet)**               | Instant search across all conversation messages, artifact titles/contents, and saved Project web articles using `flm-chat`'s indexed search engine (`ChatApp::search_conversations`). Highlights matching snippets with jump-to-message navigation.                                                                        | Top app bar search icon opens a full-screen mobile search modal with filter chips (`All`, `Chats`, `Artifacts`, `Saved Articles`).                        |
| **Persona & Sampling Studio**                               | Per-session or per-project control over **Preset Personas** (_Helpful Everyday Assistant_, _Concise Summarizer_, _Socratic Teacher_, _Creative Storyteller_, _Code & Math Specialist_) + expandable **Advanced Sampling Sliders** (`Temperature`, `Top-P`, `Max Output Tokens`, `Seed` for deterministic reproducibility). | Accessible via a clean bottom sheet (`⚙️ Tune Assistant`) from the chat top bar without cluttering the main composer.                                     |
| **Desktop Quick-Entry (`Alt+Space`) & Mobile Share Target** | On desktop, a global hotkey summons a floating Spotlight-style quick prompt bar anywhere in the OS. On Android/iOS, ferrisLM registers as an OS **Share Sheet Target** so users can share any URL, selected text, or PDF from their mobile browser directly into a ferrisLM chat or Project.                               | Native mobile OS share intent integration (`Ask ferrisLM about this page`).                                                                               |

---

## 9. Security, Sandboxing, Anonymous Mode, YOLO Mode & Shared `agent.toml` Policy (`flm-agent` Core)

**`crates/flm-agent` is the unified policy, sandbox, and configuration engine for both the Flutter application (`ferrisLM`) and the command-line interface (`flm chat` / `flm agent`).** All security decisions, filesystem boundaries, shell allowlists, and execution modes are evaluated in Rust inside `flm-agent::policy` — never ad-hoc in Dart UI code.

> [!IMPORTANT]
> Three structural rules from [`docs/agent_core.md`](agent_core.md) bind this whole section, and the schema in §9.3 is their surface:
>
> 1. **The schema is owned by `flm-config`, not by the UI** (agent*core §3). It has a defined precedence chain (defaults → system → user → workspace → `FLM**` → CLI flags → per-conversation override), rejects unknown keys, and shows each value's provenance in Settings. Per-conversation overrides may only *narrow\* capability, so no UI toggle can widen the policy a config file set.
> 2. **The popup is a `PermissionBroker`, not a decision** (agent_core §4.3). Flutter renders the request and returns a scope; `Policy` decides; `flm-config` writes the persisted grant back to `agent.toml` atomically. The same trait is a terminal prompt on the CLI and an auto-deny on the server.
> 3. **Anonymous mode also bypasses the prefix cache** (agent_core §7.7) — it neither seeds from nor writes anchors into `SessionRegistry`. Zero disk persistence is not enough: a warm recurrent state keyed to anonymous content is not anonymous. The cost is a cold prefill per anonymous turn.
>
> **Secrets are never values.** Remote-backend credentials are stored by reference (`api_key_ref = "keychain:…"` / `env:…`) and resolved through the platform keystore, so `agent.toml` stays diffable and safe to share.

### 9.1 Three Execution Modes (`SessionExecutionMode`)

Every session operates under one of three strongly-typed execution modes, switchable in the UI header or via CLI flags:

| Mode                            | Persistence & History                                                                                                                                              | App-Local Sandbox Writes (`<app_data>/workspaces/`)                                                                                                                                                                                 | External Filesystem & Desktop Shell                                                                                                          | Visual UI Indicator                                                                            |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| **`Standard` (Default)**        | Full SQLite/JSONL conversation history, search indexing, and artifact versioning                                                                                   | **Auto-Approved (`Decision::Approve`)**. Creating artifacts, notes, and mini-apps inside the isolated app workspace is frictionless.                                                                                                | **Requires Approval Popup (`Decision::AskUser`)** unless matched by user's `agent.toml` allowlist.                                           | Standard Rust OS theme header                                                                  |
| **`Anonymous` (`--anonymous`)** | **Zero disk persistence.** Strict volatile RAM store (`InMemorySessionStore`). Excluded from history, search index, and trace exports. Wiped immediately on close. | **Blocked by default (`Decision::Deny`)**. All disk-mutating tools (`WriteLocal`, `fs_write`, `shell`) are disabled so zero footprint is left on disk. In-memory WebView rendering via RAM `flm-sandbox://` buffers remains active. | **Blocked (`Decision::Deny`)** by default.                                                                                                   | Stealth violet/obsidian header banner: `🕵️ Anonymous Mode — History & disk writes disabled`    |
| **`Yolo` (`--yolo`)**           | Full conversation history & audit log                                                                                                                              | **Auto-Approved (`Decision::Approve`)**                                                                                                                                                                                             | **Auto-Approved (`Decision::Approve`)** without popups — _except_ hard-coded `denylist` guardrails (`~/.ssh`, `~/.aws`, `/etc`, `rm -rf /`). | High-visibility pulsing amber/red border & badge: `⚡ YOLO Mode Active — Auto-approving tools` |

### 9.2 Granular Interactive Permission Popups & Persistent Allowlist Scopes

When `SessionExecutionMode::Standard` encounters a tool invocation targeting an **External File/Folder** (outside the app-local workspace sandbox) or a **Desktop Shell Command** (`Permission::Dangerous`), `flm-agent` yields `Decision::AskUser`.

The Flutter app renders a modal **Security Approval Card** presenting the exact canonical path or command string, working directory, and provenance, along with granular **Allowlist Persistence Options**:

```mermaid
graph LR
    CALL["Tool Invocation<br/>(External File or Desktop Shell)"] --> EVAL{"flm-agent<br/>Policy Engine"}
    EVAL -->|Inside App-Local Sandbox| AUTO["Decision::Approve<br/>(Frictionless)"]
    EVAL -->|Matches Hard Denylist| DENY["Decision::Deny<br/>(Blocked)"]
    EVAL -->|Matches agent.toml Allowlist| AUTO
    EVAL -->|YOLO Mode Active| AUTO
    EVAL -->|Anonymous Mode + Mutating| DENY
    EVAL -->|Unmatched External / Shell| POPUP["Interactive Approval Popup<br/>in Flutter UI / CLI"]
    POPUP -->|User Selects Scope| GRANT["Update Session Grant OR<br/>Persist to agent.toml"]
```

### Granular Decision Scopes (`ApprovalGrantScope` Enum)

1. **For External Filesystem Operations (`fs_read`, `fs_write`, `fs_list` outside app sandbox)**:
   - `AllowOnce`: Executes this single tool call only.
   - `AllowForSession`: Approves access to this path for the remainder of the active conversation.
   - `AllowFileAlways`: Canonicalizes the file path and appends it to `[filesystem.allowlist].files` in `agent.toml`.
   - `AllowFolderAlways`: Canonicalizes the parent directory and appends it to `[filesystem.allowlist].directories` in `agent.toml`.
   - `DenyOnce`: Rejects this tool call and returns a permission error to the model.
   - `NeverAllowPath`: Appends the path to `[filesystem.denylist].paths` in `agent.toml`.
2. **For Desktop Shell Commands (`shell` tool — compiled out on iOS/Android)**:
   - `RunCommandOnce`: Runs the exact command string once.
   - `AllowCommandForSession`: Approves this exact command string for the current chat session.
   - `AllowExactCommandAlways`: Appends the exact command string (e.g. `"cargo test --workspace"`) to `[shell.allowlist].exact_commands` in `agent.toml`.
   - `AllowCommandPrefixAlways`: Appends a prefix/glob pattern (e.g. `"git status*"`, `"cargo check *"`) to `[shell.allowlist].command_patterns` in `agent.toml`.
   - `NeverAllowCommand`: Appends the command pattern to `[shell.denylist].patterns` in `agent.toml`.

### 9.3 Unified TOML Configuration Schema (`agent.toml`)

Both the command-line tool (`flm --store-dir ~/.local/share/ferrislm`) and the Flutter app (`Settings -> Security, Sandbox & Allowlists`) read and write the exact same strongly-typed `FlmConfig` TOML file (`~/.local/share/ferrislm/agent.toml` on Linux, `~/Library/Application Support/ferrislm/agent.toml` on macOS, `%LOCALAPPDATA%\ferrislm\agent.toml` on Windows; defined in `crates/flm-config/src/schema/mod.rs`). Modifying permissions in the Flutter UI atomically formats and saves `agent.toml` while preserving comments:

> [!NOTE]
> **Illustrative, not normative.** The schema below shows the shape and the UX intent. The authoritative
> definition is the `FlmConfig` type in `flm-config` ([`docs/agent_core.md`](agent_core.md) §3, TODO
> L28.6). When the two disagree, the Rust type wins
> and this block is corrected in the same PR — a hand-maintained second copy of a serde schema drifts within
> weeks.

```toml
# ~/.local/share/ferrislm/agent.toml (Shared between flm CLI and ferrisLM App)
schema_version = 1

[execution]
# Default mode for new conversations: "standard" | "anonymous" | "yolo"
default_mode = "standard"
# Require explicit confirmation dialog before enabling YOLO mode in UI
confirm_yolo_activation = true

[sandbox]
# App-local workspace directory where artifact/project writes are auto-approved in standard mode
app_local_root = "~/.local/share/flm/workspaces"
allow_app_local_writes_in_standard = true
# In anonymous mode, strictly forbid all disk writes (use RAM-only VFS for WebView/artifacts)
strict_ram_only_in_anonymous = true

[filesystem.allowlist]
# Canonical file paths automatically approved for read/write without popup
files = [
  "~/Documents/notes/todo.md"
]
# Canonical directory prefixes automatically approved for read/write without popup
directories = [
  "~/Projects/flm-scratch"
]

[filesystem.denylist]
# Hard-blocked paths protected even when YOLO mode is active
paths = [
  "~/.ssh",
  "~/.gnupg",
  "~/.aws",
  "~/.config/gcloud",
  "/etc"
]

[shell]
# Desktop-only shell execution (ignored/disabled on iOS, Android, and Web targets)
enabled_on_desktop = true
# Commands and glob patterns executed without interactive approval popup
command_patterns = [
  "ls *",
  "pwd",
  "git status*",
  "git diff*",
  "git log*",
  "cargo check*",
  "cargo test*"
]
# Hard-blocked destructive shell patterns rejected even in YOLO mode
deny_patterns = [
  "rm -rf /*",
  "mkfs*",
  "dd if=*",
  ":(){ :|:& };:"
]
```

---

## 10. End-to-End (E2E) & Visual Screenshot Verification Architecture

Per docs/design/application_surface.md §20 and [`docs/app_verification.md`](app_verification.md), every feature specified above is gated by automated, deterministic E2E and integration tests across both Rust and Flutter. **Zero features may be marked complete without passing all 12 cells of the UI Verification Matrix** (Desktop $1280\times 800$, Tablet $820\times 1180$, Mobile $390\times 844$ $\times$ Light/Dark $\times$ $1.0\times$/$2.0\times$ text scaling).

### 10.1 Mandatory Verification Scenarios & Visual Screenshot Checkpoints (`app/integration_test/fixtures/`)

Every scenario fixture below executes through `CaptureLoopRunner` (`app/integration_test/runner/`), which captures full-frame raw/PNG screenshots at each named checkpoint across all **12 cells of the Responsive Verification Matrix** (`Desktop 1280x800`, `Tablet 820x1180`, `Mobile 390x844` $\times$ `Light`/`Dark` $\times$ `1.0x`/`2.0x` text scale) and performs pixel-level baseline comparison via `BaselineDiffer`:

| Scenario ID                                           | Feature Under Test                                                                        | Deterministic Verification Invariants                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | Mandatory Visual Screenshot Checkpoints (`app/integration_test/fixtures/`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`e2e_turn_stop_and_next_queue.json`**               | Turn Stop + Next-Turn Message Queue (`Mode A`)                                            | 1. Start streaming response on `MockBackend` (50ms/token).<br/>2. While streaming token #5, type follow-up prompt `"Follow-up question"` in composer.<br/>3. Verify both `[⏹ Stop]` and `[📥 Queue]` buttons are visible and enabled.<br/>4. Tap `[📥 Queue]`. Assert **Queue Pill Bar** appears above composer showing `1 queued`.<br/>5. Allow turn #1 to finish. Assert turn #2 (`"Follow-up question"`) dispatches automatically within `< 100ms` without user intervention.<br/>6. During turn #2 streaming, tap `[⏹ Stop]`. Assert turn #2 terminates immediately with `[Stopped]` badge and partial text intact.                                                                                                                                                                                                                                                                                                                                                                                                                                                      | • `composer_dual_stop_and_queue_buttons`: Captures simultaneous `[⏹ Stop]` + `[📥 Queue]` buttons while streaming.<br/>• `queue_pill_bar_active`: Captures collapsible Queue Pill Bar (`1 queued`) anchored above composer.<br/>• `turn_stopped_badge_preserved`: Captures partial assistant response with `[Stopped]` status badge.                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| **`e2e_multistep_task_queue_pause.json`**             | Multi-Step Task Queue (`Mode B`) + Approval Gate                                          | 1. Enqueue 3 sequential task steps (`Step 1`, `Step 2 (requires WriteLocal tool approval)`, `Step 3`).<br/>2. Verify `Step 1` runs and completes automatically.<br/>3. Verify `Step 2` pauses queue state (`PausedForApproval`) when tool approval card appears.<br/>4. User taps `[Approve Tool]`. Verify `Step 2` completes and `Step 3` dispatches to completion.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | • `task_queue_sheet_expanded`: Captures reorderable multi-step checklist sheet (`Step 1..3`).<br/>• `task_queue_paused_for_approval`: Captures paused queue banner + interactive tool approval card.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| **`e2e_artifacts_mobile_sheet_and_diff.json`**        | General-Purpose Artifacts + Mobile 3-Snap Sheet                                           | 1. On Mobile viewport ($390\times 844$), assistant emits `ArtifactKind::Document` (`v1` travel itinerary).<br/>2. Verify inline Artifact Card + Floating Studio Pill above composer.<br/>3. Tap pill to open `AdaptiveStudioSheet` in **Peek Mode (`45%`)**. Verify chat composer below remains interactive.<br/>4. Submit prompt `"Add a day trip to Kyoto"`. Assistant emits `v2`.<br/>5. Switch Studio Sheet to **Expanded Mode (`92%`)**, toggle `Compare Diff (v1 ↔ v2)`, and verify green insertion highlights for `"Kyoto"`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | • `mobile_studio_pill_and_inline_card`: Captures compact inline card + floating Studio pill above mobile composer.<br/>• `mobile_sheet_peek_45_live_composer`: Captures `45%` Peek Mode showing live document preview on top and active composer below.<br/>• `studio_document_diff_v1_v2`: Captures Expanded Mode with red/green inline version diff (`v1 ↔ v2`).<br/>• `studio_study_deck_flashcard_flip`: Captures interactive flashcard/quiz flip card state.                                                                                                                                                                                                                                                                                                                     |
| **`e2e_webview_sandbox_observer_loop.json`**          | Interactive WebView JS App + iOS Custom Scheme + Self-Heal                                | 1. Assistant emits `ArtifactKind::InteractiveWebApp` served via `flm-sandbox://` virtual asset handler with a deliberate JS runtime bug (`Uncaught TypeError: Cannot read properties of null`).<br/>2. Verify `WebViewSandboxBridge` injects mobile viewport meta tag and `__flm_observer` shim.<br/>3. Verify WebView captures runtime error and updates Studio Console tab badge (`⚠️ 1 Error`).<br/>4. Tap `[✨ Fix Error with AI]`. Assert structured `WebViewObservationEvent` (stack trace + DOM snapshot) is sent to `MockBackend`.<br/>5. Assistant streams fixed `v2` app; verify console error count drops to `0` and interactive DOM element responds to synthetic tap.                                                                                                                                                                                                                                                                                                                                                                                             | • `webview_runtime_error_badge_and_fix_cta`: Captures Studio Console tab showing `⚠️ 1 Error` badge, red stack trace card, and `[✨ Fix Error with AI]` button.<br/>• `webview_self_healed_app_v2_clean`: Captures repaired `v2` interactive HTML/JS app rendered cleanly inside WebView sandbox across mobile and desktop viewports.                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| **`e2e_workspace_files_and_wget_reader.json`**        | Project File Browser + `wget` Web Fetcher & Reader Mode                                   | 1. Agent invokes `web_fetch` (`wget`) on a local test HTTP server fixture (`http://test.local/article.html` via mock resolver; verify SSRF guard blocks `127.0.0.1` / `169.254.169.254` in production mode).<br/>2. Verify HTML is stripped of nav/script tags and converted to clean Markdown.<br/>3. Verify citation pill (`[🌐 test.local — Clean Article]`) appears in chat and opens in Studio Reader view.<br/>4. Open **Project Files** tab on Mobile ($390\times 844$ breadcrumb list) and Desktop ($1280\times 800$ split tree); verify saved article file is listed, previewable, and pinnable to context.                                                                                                                                                                                                                                                                                                                                                                                                                                                           | • `chat_wget_citation_pill_and_reader`: Captures chat citation pill + clean Markdown Reader view in Studio.<br/>• `workspace_files_mobile_breadcrumbs`: Captures mobile drill-down breadcrumb list + bottom action sheet.<br/>• `workspace_files_desktop_tree_modified_badge`: Captures desktop split file tree with `● Modified by AI` indicator.                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| **`e2e_branch_switching_and_search.json`**            | Message Tree Branching (`< 1 / 2 >`) + Full-Text Search                                   | 1. Edit user prompt #1 and resubmit to create Branch B.<br/>2. Verify `< 1 / 2 >` branch switcher toggles cleanly between Branch A and Branch B messages and artifacts.<br/>3. Open Search (`Cmd+K` / mobile search header), search for unique keyword in Branch A, and verify clicking search result switches active branch to Branch A and scrolls to target message.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | • `message_branch_switcher_pill`: Captures `$48\times 48\text{ dp}$` touch `< 1 / 2 >` branch selector on message footer.<br/>• `search_modal_results_highlighted`: Captures full-text search modal (`Cmd+K` / mobile sheet) with highlighted snippet matches.<br/>• `persona_sampling_studio_sheet`: Captures `⚙️ Tune Assistant` sampling/persona bottom sheet.                                                                                                                                                                                                                                                                                                                                                                                                                      |
| **`e2e_security_anonymous_yolo_and_allowlists.json`** | Anonymous Mode, Permission Popups (`AllowFileAlways` / `Shell`), `agent.toml` & YOLO Mode | 1. Toggle **Anonymous Mode** (`SessionExecutionMode::Anonymous`): verify stealth header banner appears, disk write tool (`fs_write`) is automatically denied, RAM-only WebView artifact renders cleanly, and closing chat leaves 0 rows in SQLite history.<br/>2. Switch to **Standard Mode**: trigger external file write (`~/Desktop/report.md`). Verify **Interactive Permission Popup** appears with granular scopes (`Allow Once`, `Allow This File Always`, `Allow This Folder Always`, `Never Allow`).<br/>3. Select `Allow This Folder Always`. Verify `agent.toml` is updated with `~/Desktop` in `[filesystem.allowlist].directories` and subsequent writes auto-approve.<br/>4. Trigger desktop `shell` command (`cargo check`). Verify **Shell Approval Popup** with `Always Allow Command Prefix ("cargo check *")`.<br/>5. Enable **YOLO Mode** (`--yolo` / header toggle): verify pulsing `⚡ YOLO Mode Active` border, verify un-allowlisted external writes auto-approve without popup, and verify hard denylist (`~/.ssh/id_rsa`) is still strictly blocked. | • `anonymous_mode_stealth_header_and_denied_write`: Captures violet/obsidian `🕵️ Anonymous Mode` header banner and blocked disk-write card.<br/>• `permission_popup_external_file_scopes`: Captures interactive External File Permission Popup showing `Allow Once`, `Allow File Always`, `Allow Folder Always`, and `Never Allow` buttons.<br/>• `permission_popup_desktop_shell_allowlist`: Captures Desktop Shell Approval Popup showing command string and prefix allowlist option.<br/>• `settings_security_toml_allowlist_editor`: Captures visual Security & `agent.toml` Allowlist editor screen in Settings.<br/>• `yolo_mode_active_amber_border_and_denylist_guard`: Captures high-visibility `⚡ YOLO Mode Active` border and hard-denylist rejection banner for `~/.ssh`. |

### 10.2 Automated Screenshot Baselines, Pixel Diffing & Contact Sheets (`python3 scripts/check_ui_coverage.py`)

All new widgets and Studio surfaces must pass both automated layout/accessibility invariants and visual screenshot regression gates:

- **Full-Frame Screenshot Baselines (`BaselineDiffer`)**: Every checkpoint above (22 total checkpoints across 7 E2E scenario fixtures) generates 12 baseline frames (`<scenario>_<checkpoint>_<desktop|tablet|mobile>_<light|dark>_<1.0|2.0>.raw` = **264 total visual baselines**). Any visual divergence beyond tolerance triggers `PixelDiffEngine` to emit a **3-panel PNG triptych** (`baseline | actual | diff`) under `build/verification_reports/diffs/`.
- **Markdown Visual Contact Sheet (`ReviewReportGenerator`)**: Running the test suite emits `build/verification_reports/ui_verification_report.md`, embedding side-by-side contact sheets of all captured screenshots across mobile, tablet, and desktop for human and automated audit.
- **Zero Layout Overflows**: Tested at $2.0\times$ accessibility text scale across Mobile, Tablet, and Desktop viewports.
- **Minimum $48\times 48\text{ dp}$ Touch Targets**: Enforced programmatically on all interactive elements in `app/integration_test/checks/tap_target_checker.dart`.
- **WCAG AA Contrast**: Verified across both Light and Dark themes.

---

## 11. Conversation Time Travel: Forking, Rewinding & Comparing (`TimelineController`)

`flm-chat` already stores conversations as **trees** (docs/design/application_surface.md §18.2): every message carries
`parent: Option<MessageId>`, `edit_and_branch` forks, and `switch_branch` moves between siblings. §8 exposes
the minimum viable surface (`< 1 / 2 >`). This section specifies the rest: rewinding to an arbitrary step and
continuing in a different direction, which is a different feature from switching between two existing
siblings.

### 11.1 The rule that makes rewind honest

> [!CAUTION]
> **A conversation is pure; a workspace is not.** Rewinding the transcript does not un-write files, un-send
> a `web_fetch`, or un-run a shell command. An agent resumed at turn 4 while the workspace reflects turn 11
> believes things about the filesystem that are false, and will produce fluent, confident, wrong work — the
> same failure class as prefix-cache divergence (docs/design/serve.md §16.4.7). Rewind must therefore either restore the
> workspace or state plainly that it has not.

Every turn boundary writes a **`WorkspaceCheckpoint`**: a content-addressed snapshot of the sandboxed
workspace (hard-linked blobs in `<app_data>/checkpoints/<conversation>/<turn>`, so an unchanged 40 MB project
costs kilobytes). Rewinding offers three explicit choices, never a silent default:

| Choice                         | Transcript                         | Workspace                                                                      | When it is right                                   |
| ------------------------------ | ---------------------------------- | ------------------------------------------------------------------------------ | -------------------------------------------------- |
| **Continue from here**         | forks a new branch at that message | left exactly as it is                                                          | exploring a different question about the same code |
| **Restore files and continue** | forks a new branch                 | reverted to that turn's checkpoint, with a diff preview of what will be undone | the agent went down a bad path and edited files    |
| **Restore files only**         | unchanged                          | reverted                                                                       | keep the discussion, throw away the edits          |

Irreversible side effects (`shell`, `web_fetch` POSTs, anything outside the sandbox) are **not** restorable.
The rewind sheet lists them explicitly — "3 shell commands and 1 network write cannot be undone" — rather
than implying a clean rollback. In **Anonymous Mode** no checkpoints touch disk; rewind is limited to the
in-memory turn ring and says so.

### 11.2 Timeline UX (mobile-first)

- **Any message, long-press → `Continue from here`.** This is the primary entry point; no separate mode.
- **`TimelineSheet`** — the `AdaptiveStudioSheet` in `Peek` shows a vertical turn timeline: turn number,
  first line of the prompt, token cost, a branch chip (`⌥ 2 branches`), and badges for what the turn touched
  (`3 files`, `1 shell`, `2 fetches`). Tapping scrolls the transcript; long-pressing opens the rewind sheet.
- **Branch graph**: on mobile a collapsible indented list (a real graph is unreadable under 600 dp); on
  tablet/desktop a rail-mounted node graph. Branches are nameable (`"with caching"`), and unnamed branches
  are labelled by their diverging prompt.
- **Compare branches**: side-by-side on desktop, swipeable A/B cards on mobile, diffing the final assistant
  message and the resulting `FileChangeSet`. There is **no merge**: the user copies from one branch into the
  other, because merging two conversations means merging two recurrent states, which §16.4.7 forbids.
- **Deep link** to a message (`ferrislm://conversation/<id>/message/<id>`) so a branch point can be shared
  between desktop and mobile.

### 11.3 Core types (Rust, in `flm-chat` — not in Dart)

```rust
pub struct WorkspaceCheckpoint { pub turn: TurnId, pub root: BlobRef, pub created_at: Timestamp,
                                 pub bytes_logical: u64, pub bytes_physical: u64 }
pub enum RewindMode { ContinueOnly, RestoreAndContinue, RestoreOnly }
pub struct RewindPlan { pub mode: RewindMode, pub files_restored: Vec<FileChange>,
                        pub irreversible: Vec<SideEffectRecord> }   // shown before anything happens
```

`ChatApp::plan_rewind(msg, mode) -> RewindPlan` and `ChatApp::apply_rewind(plan)` are two calls on purpose:
the preview is generated by the same code that performs the action, so they can never disagree.

---

## 12. Change Review: Recent Edits, Diffs & Comments That Feed Back (`ChangeReviewController`)

Agents write files. Today the only trace is an approval popup and a sentence in the transcript. This section
makes edits a **first-class reviewable object** — the single highest-value trust feature in an agentic app,
and the natural place to put human judgement back in the loop.

### 12.1 Propose → review → apply

In `Standard` mode a write tool does not mutate the file directly: it produces a **proposed** `FileChange`,
and the approval prompt shows _the diff_, not just the path. Approving applies it; rejecting returns a typed
refusal to the agent (which is far more useful to the model than a generic denial). In `Yolo` mode changes
apply immediately but are still recorded identically, so the review surface is populated either way. This
strictly dominates approve-by-filename: "write `main.rs`" is not a decision a user can make competently.

### 12.2 The change surfaces

| Surface                 | Contents                                                                                                                                                                               | Mobile ergonomics                                                    |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| **Turn footer**         | `3 files changed +84 −12` chip under any assistant message that wrote                                                                                                                  | tap → opens the diff sheet at that turn                              |
| **`RecentChangesView`** | project-wide list of files touched across the conversation, newest first, each with change kind, author run (`researcher · sub-agent 2`), timestamp and the approval that permitted it | the second tab of the Studio sheet, reachable in one thumb move      |
| **`DiffView`**          | unified diff with word-level intra-line highlights; hunk headers are sticky; long lines soft-wrap with indent guides (side-by-side is unusable below 600 dp and is desktop-only)       | pinch to change font scale; swipe between changed files              |
| **Revert controls**     | revert a hunk, a file, or an entire turn (which is §11's `RestoreOnly` scoped to one turn)                                                                                             | destructive actions always confirm and always show what will be lost |

Every `FileChange` names its **author run**, so in a swarm the user can see that the sub-agent — not the main
agent — touched `Cargo.toml`. This is also the audit trail for the security model: change record ↔ approval
record ↔ run id, linked in both directions.

### 12.3 Comments are typed feedback, not pasted text

The user selects lines in a diff and comments. Comments accumulate as a **draft review** (badge: `3 pending`)
and are submitted as one structured message:

```rust
pub struct ReviewComment { pub file: WorkspacePath, pub anchor: LineAnchor,   // line range + content hash
                           pub body: String, pub state: CommentState }        // Open | Resolved | Obsolete
pub struct ReviewFeedback { pub turn: TurnId, pub comments: Vec<ReviewComment>, pub verdict: ReviewVerdict }
pub enum ReviewVerdict { RequestChanges, Approve, CommentOnly }
```

`ReviewFeedback` is a new `ContentPart` (docs/design/application_surface.md §17.1), **not** a blob of prose. That matters for three
reasons: the model receives file/line anchors it can act on precisely; the UI can track each comment to
resolution and grey out anchors whose content hash no longer matches (`Obsolete`); and a review can be
replayed in a transcript test. Submitting a review starts a turn whose prompt is rendered from the typed
structure by the one template site (`docs/agent_core.md` §5.4).

> [!WARNING]
> **Comment bodies are untrusted input to the model, and diffs are attacker-influenced.** A file fetched by
> `web_fetch` can contain text engineered to look like a user instruction. Review content is rendered into
> the prompt inside an explicitly delimited, clearly labelled block, and inherits the taint propagation
> already implemented in `Policy::decide_with_taint`.

### 12.4 Diffs in the terminal

The CLI renders the same `FileChangeSet` (`flm changes`, `flm diff <turn>`, `flm revert <turn>`) using the
same Rust types — the review model is core, not UI. Comments are possible from the CLI too
(`flm review <turn>` opens `$EDITOR` with the diff and `# comment:` lines), which keeps the two front-ends at
feature parity by construction rather than by discipline.

---

## 13. OS & Platform Integration (Clipboard, Media, Share, Audio)

The app should feel like it belongs on the device. Everything below is capability-gated by
`HostCapabilities`, disabled coherently in Anonymous Mode, and — where a model capability is required —
governed by the capability-gap rules in [`docs/agent_core.md`](agent_core.md) §5.3 rather than degrading
silently.

### 13.1 Clipboard and drag & drop

- **Copy**: message (markdown), code block (plain), artifact (rich + plain flavours), diff hunk, whole
  conversation (markdown export). Long-press on any bubble; `Cmd/Ctrl+C` with a selection on desktop.
- **Paste into the composer**: text, images, and file paths. Pasted images become attachment chips; pasted
  long text (> 2,000 chars) prompts _"attach as file or inline?"_ so a 40 KB paste does not silently consume
  the context window.
- **Drag & drop** on desktop: files in, artifacts and images out.
- **Privacy rule**: the clipboard is read **only** in response to an explicit user gesture. There is no
  `read_clipboard` tool, because a model that can read the clipboard whenever it likes is a keylogger.

### 13.2 Share into the app (Android / iOS)

Registered as a share target: `ACTION_SEND` / `ACTION_SEND_MULTIPLE` / `ACTION_PROCESS_TEXT` on Android, a
**Share Extension** on iOS, plus universal links. A shared payload opens the **`ShareIntakeSheet`**, not a
blank chat: it shows the payload, lets the user pick a conversation or project, and offers typed quick
actions (`Summarize`, `Translate`, `Extract tasks`, `Explain`, `Save to project`). Selecting one composes the
turn; the sheet never sends anything on its own. Shared URLs route through the SSRF-safe `web_fetch` reader
(§7) rather than a raw load.

### 13.3 Share out of the app

Platform share sheet for: a message, an artifact (markdown, PDF, or PNG of the rendered surface), a code
file, or a whole conversation export (docs/design/application_surface.md §18 `ExportFormat`). Desktop adds "Reveal in file manager" and
drag-out. Anonymous conversations can still be shared explicitly — the user's own action is not a leak —
but the share sheet says the content is not stored locally.

### 13.4 Images

Attach from camera, gallery, files, paste, or drag. The composer validates MIME and dimensions and shows
preview chips (§19.11, L27.19). **Until a vision-capable model is bound, an image attachment fails loudly**
with the capability-gap card ("this model cannot see images — switch model, or describe the image?"); it is
never silently dropped, and never silently OCR'd instead.

### 13.5 Audio

- **Dictation** (`isRecordingVoice`): platform speech-to-text first, on-device Whisper/Conformer later
  (L18.30). The transcript lands in the composer as editable text — never auto-sent.
- **Read aloud**: platform TTS over the assistant message, with sentence-level highlighting, speed control
  and a stop button. Streaming responses speak sentence-by-sentence as they complete.
- **Audio attachments** are transcribed through the dictation path and enter the turn as text plus a
  reference to the original file, so the provenance is visible.
- Background playback, lock-screen controls and a full voice-conversation mode are **out of scope for v1**
  and are named here so nobody assumes otherwise.

### 13.6 System surfaces

- **Notifications** when a background run or sub-agent swarm finishes while the app is backgrounded (mobile),
  a system notification on desktop, and a terminal bell plus a one-line summary in the CLI.
- **Quick entry**: desktop global hotkey (`Alt+Space`, L27.27), Android quick-settings tile, iOS Shortcuts /
  App Intents (`Ask ferrisLM`), so the app is reachable without switching context.
- **Handoff**: `ferrislm://` universal links open the same conversation and branch on another device once
  history sync exists; until then the link is local-only and says so.

---

## 14. Diving Into Running Agents & Sub-Agents (`RunTreeController`)

A swarm the user cannot inspect is a swarm the user cannot trust. The core exposes `ChatApp::runs()` and
`RunHandle::{attach, steer, pause, cancel, grant}` ([`docs/agent_core.md`](agent_core.md) §6.6); this section
is what the app draws on top of them, and the CLI draws the same data with the same verbs.

### 14.1 Three levels of zoom

| Level        | Surface                           | Contents                                                                                                                                         |
| ------------ | --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Ambient**  | activity pill in the app bar      | `3 agents · 24.8 tok/s · 1 awaiting approval` — tap to open the run tree                                                                         |
| **Overview** | `RunTreeSheet` (Studio sheet tab) | one card per run: role, state chip, current tool, elapsed, `tokens 4.2k / 8k` budget bar, `2 files` change badge, and a sparkline of output rate |
| **Focus**    | `RunDetailView`                   | the child's live stream, its tool timeline, its file changes, and the controls below                                                             |

Entering focus **attaches with replay** (`AttachMode::Replay { tail }`): the last events render instantly,
then the stream continues. A focus view that opens on an empty screen because the child is mid-thought is
indistinguishable from a hang — this is the single most common complaint about agent-inspection UIs.

### 14.2 Controls that make inspection actionable

- **Steer** — a composer at the foot of `RunDetailView` (`Steer researcher…`). The note is delivered at the
  child's next tool boundary and appears in its transcript as a `UserNote`; the UI says _"will apply after
  the current tool call"_ rather than pretending it interrupts mid-token.
- **Budget** — `+2k tokens` / `+1 min` chips on a `Suspended(BudgetExhausted)` child, so the answer to "it
  ran out" is one tap, not a restart.
- **Pause / Resume / Cancel this child** — cancelling a child never cancels the parent; the parent is told
  and decides what to do. **Cancel all** is a separate, confirmed action.
- **Take over** — opens the child's workspace scope in the file browser with the child paused, for when the
  human is simply faster.
- **Approvals carry provenance**: _"`researcher · sub-agent 2` wants to read `~/notes`"_, with a
  `View run` action that jumps straight to focus. Approving from the notification never hides which agent
  asked.

### 14.3 Mobile ergonomics

- A swarm renders in the transcript as **one collapsible card**, never as interleaved streams — parallel
  token streams on a phone are unreadable. The card shows per-child rows; tapping a row pushes focus.
- Focus is a full-screen route with a back affordance to the parent, and a persistent bottom bar carrying
  state, budget and the steer field. Swiping between sibling children keeps the same scroll affordance.
- The activity pill remains visible while the user is elsewhere in the app, and **background completion
  raises a notification** (§13.6) with the run name and its result summary.
- `48 × 48 dp` minimum targets and $2.0\times$ text scale apply to every control here, as everywhere.

### 14.4 Parity with the terminal, by construction

`flm runs` prints the same tree; `flm attach <run>` is the focus view (status line, `Tab` cycles children,
`Ctrl+R` raw transcript, `Ctrl+D` detaches **without** stopping the run); `flm steer <run> -m "…"`,
`flm cancel <run>`, `flm grant <run> --tokens 2000` are the same five verbs. Both front-ends render
`RunView`; neither computes state. A feature that appears in one and not the other is a bug in
`agent_core` §6.6, not a missing widget.

### 14.5 Verification

`e2e_subagent_swarm_attach_and_steer.json`: spawn two children on `MockBackend`, verify the pill counts, open
focus on child 2, assert replayed tail plus live continuation, steer it and assert the `UserNote` lands at
the next tool boundary, exhaust its budget and assert `Suspended` plus a working `+2k` grant, cancel child 2
and assert child 1 and the parent survive. Screenshot checkpoints: ambient pill, run tree, focus view,
budget-exhausted state, provenance-carrying approval dialog — all 12 cells (§10.2).

---

## 15. Command Palette & Skills (`CommandPaletteController`)

The contract lives in [`docs/agent_core.md`](agent_core.md) §4.5; this is how a phone gets at it. Typing
`/compact` is a desktop habit, not a mobile one.

- **Entry points**: a `/` quick-access button in the composer (mobile, `Key('composer_quick_slash_button')`), `Cmd/Ctrl+K` (desktop), and typing `/` as the
  first character anywhere. All three open the **`CommandPalette` / `SlashCommandsSheet`** (`Key('slash_sheet_commands_list')`), a modal snap-sheet listing commands
  grouped as _Conversation_ (new, clear, compact, export), _Changes_ (diff, review, undo), _Agents_ (agents,
  attach, goal, plan), _Model & cost_, and _Skills_, with live search filtering (`Key('slash_sheet_search_field')`) and category filter chips (`Key('slash_category_<category>')`). Tapping an item inserts `/<command> ` into the composer text controller.
- **Message Bubble Badge**: When messages begin with a slash command, `MessageBubble` renders a prominent `Key('message_slash_command_badge')` with the command icon, monospace name, and category pill, while rendering trailing arguments via markdown.
- **Commands are typed, so the palette is generated** from `Command` and each entry renders its own argument
  form — `/model` shows a model picker with capability badges, `/goal` shows a budget and a stop-condition
  field, `/schedule` shows a time picker. No free-text argument parsing on mobile.
- **Destructive commands preview first.** `/undo` and `/compact` show exactly what will be lost (files
  restored, messages summarised away) before they run, reusing the §11 `RewindPlan` preview.
- **Skills** appear as installable cards with name, description, required tools and origin. Installing a
  skill that bundles scripts requires an explicit consent step that names the scripts; the consent is
  recorded in `agent.toml` alongside the other allowlists (§9).
- **Anonymous Mode** hides `/memory`, `/init` and skill installation, because none of them can honour a
  no-persistence session; it says so rather than failing silently when invoked.
- **Verification**: `e2e_command_palette_and_skills.json` & `slash_commands_sheet_test.dart` — open the palette on mobile via `Key('composer_quick_slash_button')`, filter commands, tap `/goal`, verify text insertion, run `/compact` and
  assert the preview plus a re-anchored session, run `/undo` and assert the file revert, install a mock
  skill and assert the consent gate blocks its script until approved. Screenshot checkpoints on the palette,
  the `/goal` argument form, the destructive preview and the skill consent dialog.

---

## 16. Unified Usability UX Across Flutter & CLI (`PromptHistoryState`, `CompactionCard`, `TrajectoryStepGroupCard`)

All usability state machines are implemented in Rust (`flm-agent` and `flm-chat`; see [`docs/agent/usability_and_compaction.md`](agent/usability_and_compaction.md)) and surfaced identically in Flutter (`app/`) and CLI (`flm chat` / `flm agent`):

1. **Draft-Preserving Arrow-Up / Arrow-Down Composer History**:
   - Pressing `Arrow Up` (`↑`) on the first line of `ChatComposer` (or in `ReplEditor`) navigates backward through submitted prompts while saving the unsubmitted draft into `PromptHistoryState::saved_draft`.
   - Pressing `Arrow Down` (`↓`) on the last line traverses forward and restores the exact unsubmitted draft when returning to the live input slot.
2. **Finding the Last Human Prompt When Scrolling Up**:
   - Every human prompt bubble displays a high-contrast header badge (`👤 Prompt #N`).
   - When scrolled up (`scrollAnchor.isScrolledUp`), `MessageListView` displays a floating **`↑ Last Prompt`** quick-jump button alongside `↓ Jump to latest`. Tapping it scrolls directly to the most recent human turn (`Role::User`).
   - In CLI, `/prompts` lists all human prompts with turn indices and tool counts.
3. **Collapsible Long Trajectory Step Groups (`TrajectoryStepGroupCard`)**:
   - When an assistant turn executes $> 3$ tool calls, `MessageBubble` groups intermediate tool executions into a collapsible `TrajectoryStepGroupCard` (`⚙ Executed N tool steps · X.Xs`), surfacing any failed or bookmarked steps automatically and capping default output height in `ToolResultView`.
4. **Inline Compaction Event Cards (`CompactionCard`) & Bookmarks**:
   - When `ChatEvent::ContextCompacted` fires (via automatic token budget rollover or `/compact`), `MessageListView` renders an inline `CompactionCard` showing token reduction (`before -> after`), preserved bookmark count (`🔖 N Bookmarks Preserved`), preserved key prompts, and an expandable summary inspector.
5. **Text Marking Selection Overview & Trajectory Quoting (`TrajectorySelectionToolbar` & `TrajectoryQuoteLink`)**:
   - Marking/selecting text inside any trajectory message bubble surfaces `TrajectorySelectionToolbar` (`app/lib/src/features/chat/presentation/widgets/trajectory_selection_toolbar.dart`) with a live word/character counter badge (`Selection · X words · Y chars`) and actions: **Quote Trajectory**, **Copy**, **Search Web** (`https://www.google.com/search?q=...`), and **Select All**.
   - Selecting **Quote Trajectory** encodes the marked passage into a canonical Markdown link `[“<snippet>”](trajectory://<message_id>?text=<url_encoded_text>&turn=<turn_number>&role=<role_name>)` via `TrajectoryQuoteLink.fromSelection` and appends it to the active prompt composer (`ComposerNotifier.insertTrajectoryQuote`).
   - Both `StreamingMarkdownRenderer` and `ChatComposer` render `trajectory://` Markdown links as stylized interactive badges (`TrajectoryLinkChip`) showing turn provenance (`Turn #N · Role`) and snippet preview, while keeping the underlying text in standard Markdown link syntax so copy-and-paste between messages, prompts, and external editors round-trips losslessly.
6. **Responsive Two-Column Compact Left Button Panels**:
   - In two-column tablet/compact layouts (`600..1024 dp` or when the right inspector is collapsed), left navigation and category panels shrink to `200.0 dp` (`LayoutConstants.railTabletWidth` and `LayoutConstants.settingsCategoryPaneCompactWidth`).
   - `ConversationRail` eliminates redundant `"Chats"` / `BrandIcon` title rows when adjacent to the primary `NavigationRail`, merging `+ New Chat` and the collapse chevron into a single `36.0 dp` compact row (`conversation_rail_compact_header_row`).
   - `SettingsCategoryPane` switches to dense single-line tiles (`isCompact: true`) in two-column mode so settings content retains maximum horizontal workspace.

---

## 17. Universal Dual-Engine Terminal Emulator & Live Agent Console (`StudioTab.terminal`, `TerminalSessionHub`)

The full normative specification lives in [`docs/design/terminal_emulator_and_agent_console.md`](design/terminal_emulator_and_agent_console.md) and is tracked in [`TODO.md`](../TODO.md) **Track L92** (`L92.A` – `L92.E`).

1. **4-Engine Execution Matrix (`TerminalEngineKind`)**:
   - **`FlmBox`**: In-process pure-Rust POSIX shell & coreutils (`crates/flm-box`) operating over `BoxVfs` (`OsBoxVfs`, `InMemoryBoxVfs`, `IosSecurityScopedVfs`, `BrowserLocalDirVfs`). Works on **all 6 platforms** (including iOS, WebAssembly, and Anonymous mode) with zero `fork`/`exec`.
   - **`MontyRepl`**: Stateful in-process Python bytecode REPL (`crates/flm-agent/src/tools/python/mod.rs`) retaining variables across lines and sharing live state with `PythonTool`.
   - **`SandboxedShell`**: Workspace-contained OS shell (`Landlock` / `Seatbelt` + 25ms physical RSS watchdog) for default Desktop and opt-in Android (`[shell].enabled_on_mobile = true`).
   - **`PtyHost`** (`"system_pty"`): Persistent stateful OS pseudoterminal (`openpty` / `ConPTY` running `$SHELL`) on Desktop when `[shell].full_shell = true`.
2. **Live Agent Execution Mirroring (`TerminalCommandBlock`)**:
   - Every user command, agent `ShellTool` (`shell`) execution, agent `PythonTool` (`python`) execution, and subagent command is framed as a structured `TerminalCommandBlock` in `crates/flm-chat/src/app/terminal/mod.rs` (`UserTerminalSession`).
   - Incremental `stdout`/`stderr` chunks and `monty` `print()` flushes stream live (`< 16 ms`) into `StudioTab.terminal` and inline `TerminalExecutionCard`s so the user watches agent executions as they run and can stop (`[⏹ Stop]`) or steer mid-flight.
3. **Bidirectional Debugging & Sharing (`terminal_read`, `terminal_exec`, `terminal_send_input`, & `Zone 2` Digest)**:
   - When the user runs commands in `UserTerminalPane` (`app/lib/src/features/terminal/terminal_pane.dart`), `ContextPlanner` automatically injects a compact `<recent_terminal_activity>` digest (`<= 128 tokens`) into `Zone 2` of the next turn.
   - Failed command blocks surface one-tap **`[⚡ Fix with AI]`** and **`[📎 Attach Block]`** pills, while the agent can inspect scrollback/diagnostics via `terminal_read`, run visible commands via `terminal_exec`, and send stdin/signals via `terminal_send_input` (gated by per-tab `share_with_agent: bool`).

---

## 18. Universal Pure-Rust Auto-Linking & Interactive Resource Pills (`StudioTab.source`, `ResourcePill`, `flm-markdown`)

The full normative specification lives in [`docs/design/auto_linking_and_resource_references.md`](design/auto_linking_and_resource_references.md) and is tracked in [`TODO.md`](../TODO.md) **Track L94** (`L94.A` – `L94.D`).

1. **Pure-Rust SSOT Linkification (`crates/flm-markdown`)**:
   - Linkification occurs in Rust immediately after CommonMark AST construction. Flutter, the CLI (`flm chat`, `flm agent`), and WebAssembly (`flm-web`) share the identical parsing engine and typed AST (`ResourceLinkKind`, `MdInline::ResourceLink`), eliminating client-side regex divergence.
   - Distinct resource variants include `File { path, line, col }`, `Web { url }`, `ToolCall { tool_name, call_id }`, `TerminalBlock { session_id, block_id, line_range }`, `PythonExecution { exec_id }`, `Artifact { artifact_id }`, and `Symbol { symbol }`.
2. **Interactive Flutter Presentation & Bidirectional Navigation**:
   - The chat view renders structured `ResourcePill` / `FileLinkChip` widgets featuring language/kind icons, path labels, and line badges (`:18`).
   - Tapping a `File` link switches to `StudioTab.source`, opens the file in the source editor, scrolls to the specified line, and briefly pulses the target line.
   - Tapping a `TerminalBlock` or `PythonExecution` link switches to `StudioTab.terminal`, focusing the exact `TerminalCommandBlock` card.
   - Tapping a `ToolCall` link smoothly scrolls the chat list view to the target tool card or trajectory step.
3. **Cross-Platform CLI OSC 8 Hyperlinks**:
   - In terminal surfaces, `crates/flm-markdown/src/ansi/` emits native **OSC 8 terminal hyperlinks** (`\x1b]8;;file://<abs-path>#L18\x1b\\label\x1b]8;;\x1b\\`), enabling Cmd+Click navigation in modern terminals (iTerm2, Alacritty, Kitty, WezTerm, VS Code) directly to the referenced code line or web URL, with high-contrast ANSI underline fallback.

---

## 19. Rust-Owned Conversation Overview, Live Activity State, Interactive Questions, Unread Tracking & Cross-Surface Notifications (`ConversationOverviewIndex`, `DecisionAndAttentionHub`)

The full normative specification lives in [`docs/design/conversation_overview_and_notifications.md`](design/conversation_overview_and_notifications.md) and is tracked in [`TODO.md`](../TODO.md) **Track L95** (`L95.A` – `L95.F`).

1. **Canonical Rust Ordering & Auto-Bubble-to-Top (`ConversationSummary::cmp_overview_order`, planned Track `L95.A.1`)**:
   - All conversation list ordering (`AwaitingDecision` $\rightarrow$ `Pinned` (`is_pinned: bool`) $\rightarrow$ `last_activity_at_ms: u64` descending) lives in `crates/flm-chat/src/types/mod.rs` and `crates/flm-chat/src/app/live_visibility.rs`.
   - Any activity in a conversation (user prompt, streaming start, tool execution, subagent progress, background cron wakeup, question/approval request, or turn completion) atomically bumps `last_activity_at_ms` in Rust and broadcasts `ChatEvent::ConversationSummaryUpdated` so the conversation immediately bubbles to the top of `ConversationRail` and CLI `/chats`.
2. **Live Running Indicators & Unread State (`ConversationLiveState` & `UnreadBadgeKind`, planned Track `L95.A`–`L95.C`)**:
   - Each `ConversationSummary` carries `ConversationLiveState` (`Idle`, `Prefilling`, `Generating`, `RunningTools`, `RunningSubagents`, `AwaitingDecision`, `ParkedOnAsync`, `Failed`) and `UnreadBadgeKind` (`None`, `UnreadCompletion`, `UnreadError`, `ActionRequired`) with `unread_turn_count: u32` and `last_read_at_ms: u64`.
   - `ConversationListItem` renders live spinners, active tool/subagent subtitles (`"🔧 Running shell · 12s"`, `"🛰 3/4 subagents"`), bold titles with primary unread dots (`● 2`) for unseen background completions, and prominent **`[❓ Question]`** / **`[🛡 Approval]`** badges when blocked on user input.
   - Focusing or switching to a conversation invokes `ChatApp::mark_conversation_read(conv_id)` over FFI/CLI, clearing its unread badge.
3. **End-to-End Interactive Questions (`ask_question`) & Cross-Surface Notifications (`AppAttentionBanner` + OS System Notifications, planned Track `L95.B` & `L95.D`)**:
   - A single shared `UserQuestionBroker` in `ChatApp` (`crates/flm-chat/src/app/mod.rs`) handles `AskQuestionTool` (`ask_question`), suspending or parking the turn (`StepControl::Park` / `TurnControl::Answer`) and resuming automatically when `ChatApp::respond_to_question(conv_id, UserQuestionAnswer)` is called from `OpenQuestionCard` in Flutter or `/answer` in CLI.
   - When a non-focused conversation hits a decision gate or completes a background turn (`>= 10s`), `DecisionAndAttentionHub` (planned, Track `L95.D.1`) dispatches both an in-app `AppAttentionBanner` (with one-click `[Jump & Answer →]` / `[Allow Once]`) and a privacy-aware OS system notification (`HostNotificationSink` across Desktop, Android/iOS, Web, and CLI OSC 9/777).
4. **Durable Persistence Across Restarts & Copy-Paste `Flutter <-> CLI` Continuation (`ConversationHandoffCapsule`, planned Track `L95.F`)**:
   - `RedbTrajectoryStore` (`crates/flm-chat/src/storage/redb_store/mod.rs`, `crates/flm-chat/src/turn/durable_control.rs`) durably persists `ConversationSummary` (`is_pinned`, `last_activity_at_ms`, `unread_turn_count`, `unread_badge`) and `PendingDecisionRecord`s (`PendingQuestionRecord`, `PendingApprovalRecord`, `PendingEscalationRecord`, `PendingPlanApprovalRecord`) with `Durability::Immediate` so all open questions, approvals, unread indicators, and in-flight checkpoints survive process restarts with zero state loss.
   - Any conversation can be copied as a self-contained `flm-handoff://v1/<base64url>` capsule (`ChatApp::export_conversation_handoff` / `ChatApp::import_conversation_handoff` in `crates/flm-chat/src/storage/state_bundle/mod.rs`, planned Track `L95.F.2`) via `Copy Handoff Capsule` in Flutter or `/copy` in CLI, and pasted directly into another Flutter instance or CLI (`flm --continue "flm-handoff://v1/..."` or `/paste`) — and copied back again (`Flutter -> CLI -> Flutter`) using CRDT DAG union (`ImportConflictPolicy::MergeKeepNewer`) to seamlessly merge new turns, answered questions, and terminal sessions.
