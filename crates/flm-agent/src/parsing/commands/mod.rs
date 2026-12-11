#![forbid(unsafe_code)]
//! Unified strongly-typed slash command parser (`L78.A.1`, `docs/agent/skills_and_commands.md` §3,
//! `docs/design/agent_command_capabilities.md` §1–§3).

use std::fmt;

use serde::{Deserialize, Serialize};

/// Execution surface against which command availability is checked (`skills_and_commands.md` §3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlashCommandSurface {
    /// Interactive chat session (`flm chat` or Flutter app).
    InteractiveSession,
    /// Non-interactive batch/single-turn execution (`flm run`).
    NonInteractiveRun,
    /// Ephemeral anonymous session (`--anonymous` / `L75.H.7`) where disk/config persistence is disabled.
    AnonymousSession,
}

/// Thinking mode flag parsed by `/think` (`L78.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlashThinkingMode {
    /// Explicit `<think>` reasoning enabled.
    On,
    /// Explicit `<think>` reasoning disabled.
    Off,
    /// Automatic thinking budget allocation.
    Auto,
    /// Compact folded thinking display.
    Compact,
}

impl SlashThinkingMode {
    /// Canonical wire name for this thinking mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Compact => "compact",
        }
    }
}

/// Canonical metadata descriptor for a reasoning thinking mode (`/think`, `L78.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinkingModeDescriptor {
    /// Canonical wire identifier (e.g. `"auto"`, `"on"`, `"compact"`, `"off"`).
    pub id: &'static str,
    /// Human-readable title displayed in UI menus.
    pub title: &'static str,
    /// Compact label displayed on composer pills and status bars.
    pub short_label: &'static str,
    /// Canonical slash command syntax (e.g. `"/think auto"`).
    pub slash_command: &'static str,
    /// Detailed tooltip description.
    pub description: &'static str,
    /// Whether this mode generates reasoning tokens.
    pub is_thinking_enabled: bool,
}

/// Canonical table of thinking modes matching the Rust backend SSOT.
pub const ALL_THINKING_MODE_DESCRIPTORS: &[ThinkingModeDescriptor] = &[
    ThinkingModeDescriptor {
        id: "auto",
        title: "Auto Thinking",
        short_label: "Auto",
        slash_command: "/think auto",
        description: "Adaptive thinking budget based on task complexity",
        is_thinking_enabled: true,
    },
    ThinkingModeDescriptor {
        id: "on",
        title: "Deep Reasoning",
        short_label: "Deep",
        slash_command: "/think on",
        description: "Explicit chain-of-thought reasoning enabled",
        is_thinking_enabled: true,
    },
    ThinkingModeDescriptor {
        id: "compact",
        title: "Compact Reasoning",
        short_label: "Compact",
        slash_command: "/think compact",
        description: "Reasoning enabled with compact folded presentation",
        is_thinking_enabled: true,
    },
    ThinkingModeDescriptor {
        id: "off",
        title: "Fast (No Think)",
        short_label: "Fast",
        slash_command: "/think off",
        description: "Direct generation without chain-of-thought tokens",
        is_thinking_enabled: false,
    },
];

/// Canonical subcommands for `/think`.
pub const ALL_THINKING_SUBCOMMANDS: &[&str] = &["auto", "on", "compact", "off"];

/// Canonical `/memory` subcommand wire token for inspecting memory status and entries.
pub const MEMORY_SUBCMD_LIST: &str = "list";
/// Canonical `/memory` subcommand wire token for enabling workspace memory injection.
pub const MEMORY_SUBCMD_ON: &str = "on";
/// Canonical `/memory` subcommand wire token for disabling workspace memory injection (`0` tokens).
pub const MEMORY_SUBCMD_OFF: &str = "off";
/// Canonical `/memory` subcommand wire token for adding a workspace memory entry.
pub const MEMORY_SUBCMD_ADD: &str = "add";
/// Canonical `/memory` subcommand wire token for removing a workspace memory entry by key.
pub const MEMORY_SUBCMD_REMOVE: &str = "remove";
/// Canonical `/memory` subcommand wire token for searching workspace memories via Hybrid BM25 + RRF.
pub const MEMORY_SUBCMD_SEARCH: &str = "search";
/// Canonical `/memory` subcommand wire token for deduplicating and condensing fragmented memory topics.
pub const MEMORY_SUBCMD_CONDENSE: &str = "condense";
/// Canonical `/memory` subcommand wire token for clearing all workspace memory entries.
pub const MEMORY_SUBCMD_CLEAR: &str = "clear";
/// Default memory topic key used when `/memory add` is invoked with a bare note string.
pub const DEFAULT_MEMORY_NOTE_KEY: &str = "notes/workspace-note";
/// Default memory note body used when `/memory add` is invoked without text.
pub const DEFAULT_MEMORY_NOTE_BODY: &str = "workspace note";
/// Topic namespace prefix for topic-scoped memory slugs (`topics/`).
pub const MEMORY_TOPIC_NAMESPACE_PREFIX: &str = "topics/";
/// Bookmark source and category tag used for `/memory` entries.
pub const MEMORY_BOOKMARK_SOURCE: &str = "memory";

/// Canonical subcommands for `/memory` (`L83.H.1`, `L138.A.1`).
pub const ALL_MEMORY_SUBCOMMANDS: &[&str] = &[
    MEMORY_SUBCMD_LIST,
    MEMORY_SUBCMD_ON,
    MEMORY_SUBCMD_OFF,
    MEMORY_SUBCMD_ADD,
    MEMORY_SUBCMD_REMOVE,
    MEMORY_SUBCMD_SEARCH,
    MEMORY_SUBCMD_CONDENSE,
    MEMORY_SUBCMD_CLEAR,
];

/// Strongly-typed subcommand for `/memory` (`L83.H.1`, `L138.A.1`).
///
/// Uses a single canonical wire token per variant with zero synonym strings.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum MemorySubcommand {
    /// `/memory list` (or bare `/memory`): Inspect enabled state, topic count, and catalog token budget.
    #[default]
    List,
    /// `/memory on`: Enable workspace memory prompt injection (`memory.enabled = true`).
    On,
    /// `/memory off`: Disable workspace memory prompt injection (`memory.enabled = false`, `0` tokens).
    Off,
    /// `/memory add <key> <note>`: Persist a memory topic into `.flm/memory/<key>.md`.
    Add,
    /// `/memory remove <key>`: Delete a memory topic by key.
    Remove,
    /// `/memory search <query>`: Search workspace memories via Hybrid Okapi BM25 + RRF.
    Search,
    /// `/memory condense [--model <id>]`: Deduplicate and condense fragmented `.flm/memory/` topics.
    Condense,
    /// `/memory clear`: Clear all workspace memory entries.
    Clear,
}

impl MemorySubcommand {
    /// Canonical wire token for this `/memory` subcommand.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::List => MEMORY_SUBCMD_LIST,
            Self::On => MEMORY_SUBCMD_ON,
            Self::Off => MEMORY_SUBCMD_OFF,
            Self::Add => MEMORY_SUBCMD_ADD,
            Self::Remove => MEMORY_SUBCMD_REMOVE,
            Self::Search => MEMORY_SUBCMD_SEARCH,
            Self::Condense => MEMORY_SUBCMD_CONDENSE,
            Self::Clear => MEMORY_SUBCMD_CLEAR,
        }
    }

    /// Parses a canonical `/memory` subcommand token (`list`, `on`, `off`, `add`, `remove`, `search`, `condense`, `clear`).
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        match token.trim() {
            MEMORY_SUBCMD_LIST => Some(Self::List),
            MEMORY_SUBCMD_ON => Some(Self::On),
            MEMORY_SUBCMD_OFF => Some(Self::Off),
            MEMORY_SUBCMD_ADD => Some(Self::Add),
            MEMORY_SUBCMD_REMOVE => Some(Self::Remove),
            MEMORY_SUBCMD_SEARCH => Some(Self::Search),
            MEMORY_SUBCMD_CONDENSE => Some(Self::Condense),
            MEMORY_SUBCMD_CLEAR => Some(Self::Clear),
            _ => None,
        }
    }
}

impl fmt::Display for MemorySubcommand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical metadata descriptor for a `/memory` subcommand (`L138.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySubcommandDescriptor {
    /// Strongly-typed subcommand variant.
    pub subcommand: MemorySubcommand,
    /// Canonical subcommand wire token.
    pub id: &'static str,
    /// Canonical slash command syntax.
    pub usage: &'static str,
    /// Concise human-readable description.
    pub description: &'static str,
}

/// Canonical specification table of `/memory` subcommands matching [`MemorySubcommand`].
pub const ALL_MEMORY_SUBCOMMAND_DESCRIPTORS: &[MemorySubcommandDescriptor] = &[
    MemorySubcommandDescriptor {
        subcommand: MemorySubcommand::List,
        id: MEMORY_SUBCMD_LIST,
        usage: "/memory list",
        description: "Inspect workspace memory status, topic count, and catalog token budget",
    },
    MemorySubcommandDescriptor {
        subcommand: MemorySubcommand::On,
        id: MEMORY_SUBCMD_ON,
        usage: "/memory on",
        description: "Enable workspace memory prompt injection",
    },
    MemorySubcommandDescriptor {
        subcommand: MemorySubcommand::Off,
        id: MEMORY_SUBCMD_OFF,
        usage: "/memory off",
        description: "Disable workspace memory prompt injection (0 tokens injected)",
    },
    MemorySubcommandDescriptor {
        subcommand: MemorySubcommand::Add,
        id: MEMORY_SUBCMD_ADD,
        usage: "/memory add <key> <note>",
        description: "Persist a Markdown memory topic under .flm/memory/<key>.md",
    },
    MemorySubcommandDescriptor {
        subcommand: MemorySubcommand::Remove,
        id: MEMORY_SUBCMD_REMOVE,
        usage: "/memory remove <key>",
        description: "Remove a memory topic by key from MemoryStore and .flm/memory/",
    },
    MemorySubcommandDescriptor {
        subcommand: MemorySubcommand::Search,
        id: MEMORY_SUBCMD_SEARCH,
        usage: "/memory search <query>",
        description: "Search workspace memory topics using Hybrid Okapi BM25 + RRF",
    },
    MemorySubcommandDescriptor {
        subcommand: MemorySubcommand::Condense,
        id: MEMORY_SUBCMD_CONDENSE,
        usage: "/memory condense [--model <id>]",
        description: "Deduplicate and condense fragmented workspace memory topics",
    },
    MemorySubcommandDescriptor {
        subcommand: MemorySubcommand::Clear,
        id: MEMORY_SUBCMD_CLEAR,
        usage: "/memory clear",
        description: "Clear all workspace memory entries",
    },
];

/// Subcommands for `/advisor` (`L78.B.1`, `agent_command_capabilities.md` §3.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdvisorCommand {
    /// `/advisor <model_id>` or `/advisor set <model_id>`: Sets the higher-tier advisor model.
    SetModel {
        /// Target model identifier.
        model: String,
    },
    /// `/advisor off`: Disables the advisor model and unregisters `consult_advisor`.
    Off,
    /// `/advisor ask <question>`: Explicitly asks the advisor model to critique the current state.
    Ask {
        /// Question for the advisor model.
        question: String,
    },
    /// `/advisor status` (or bare `/advisor`): Shows configured advisor model, consultation count, and spend.
    Status,
}

/// 4-way `/rewind` mode selector (`L83.H.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RewindMode {
    /// Restore `ConversationTree` cursor only; keep working tree file edits intact.
    ConversationOnly,
    /// Restore workspace files (`FlmVcs`) only; keep conversation history and inject `<system_note>`.
    CodeOnly,
    /// Restore both workspace files and `ConversationTree` cursor + `RadixKvCache` prefix.
    Both,
    /// Compact turns from target node onwards (`SummarizeFromHere`) while preserving bookmarks.
    SummarizeFromHere,
}

impl RewindMode {
    /// Canonical wire token for this rewind mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConversationOnly => "conversation",
            Self::CodeOnly => "code",
            Self::Both => "both",
            Self::SummarizeFromHere => "summarize",
        }
    }

    /// Parses a CLI mode selector token (`conversation`, `code`, `both`, `summarize`).
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        match token.trim().to_ascii_lowercase().as_str() {
            "conversation" | "conv" | "conversation-only" | "conversation_only" => {
                Some(Self::ConversationOnly)
            }
            "code" | "files" | "code-only" | "code_only" => Some(Self::CodeOnly),
            "both" | "all" | "code-and-conversation" | "code_and_conversation" => Some(Self::Both),
            "summarize" | "summary" | "summarize-from-here" | "summarize_from_here" => {
                Some(Self::SummarizeFromHere)
            }
            _ => None,
        }
    }
}

/// Canonical metadata descriptor for a slash command (`L78.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlashCommandDescriptor {
    /// Command name starting with `/` (e.g. `"/compact"`).
    pub name: &'static str,
    /// Human-readable description.
    pub description: &'static str,
    /// Example or usage string (e.g. `"/compact [mode]"`).
    pub usage: &'static str,
    /// Iconic representation or category keyword (e.g. `"compress"`, `"git"`, `"agent"`).
    pub icon: &'static str,
    /// High-level command category (e.g. `"History & Context"`, `"Agent & Swarm"`).
    pub category: &'static str,
    /// Whether the command performs destructive changes (e.g. `/undo`, `/clear`, `/compact`).
    pub is_destructive: bool,
}

/// Origin of a slash command descriptor in the unified catalog (`L78.A.1`, `L79.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlashCommandSource {
    /// Compiled built-in command (`define_slash_commands!`).
    Builtin,
    /// User or workspace skill loaded via `SkillLoader` (`/<skill_name>`).
    Skill,
    /// Connected MCP server command or prompt (`McpClientManager`).
    McpServer,
    /// Provider-registered dynamic slash command.
    Provider,
}

/// Owned slash command descriptor combining static built-ins and runtime-discovered skills/MCP commands (`L78.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeSlashCommandDescriptor {
    /// Command name starting with `/` (e.g. `"/compact"` or `"/deploy"`).
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Example or usage string (e.g. `"/compact [mode]"`).
    pub usage: String,
    /// Iconic representation or category keyword (e.g. `"compress"`, `"auto_fix_high"`).
    pub icon: String,
    /// High-level command category (e.g. `"History & Context"`, `"Skills"`).
    pub category: String,
    /// Whether the command performs destructive changes.
    pub is_destructive: bool,
    /// Origin of this command descriptor.
    pub source: SlashCommandSource,
}

impl From<&SlashCommandDescriptor> for RuntimeSlashCommandDescriptor {
    fn from(desc: &SlashCommandDescriptor) -> Self {
        Self {
            name: desc.name.to_owned(),
            description: desc.description.to_owned(),
            usage: desc.usage.to_owned(),
            icon: desc.icon.to_owned(),
            category: desc.category.to_owned(),
            is_destructive: desc.is_destructive,
            source: SlashCommandSource::Builtin,
        }
    }
}

macro_rules! define_slash_commands {
    (
        $(
            $(#[$doc:meta])*
            $variant:ident $( [ alias_of = $alias_of:ident ] )? {
                name: $name:literal,
                description: $desc:literal,
                usage: $usage:literal,
                icon: $icon:literal,
                category: $cat:literal,
                is_destructive: $is_destructive:literal,
                sample: $sample:literal,
                $(fields: { $($field:ident : $field_ty:ty),* $(,)? },)?
            }
        ),* $(,)?
    ) => {
        define_slash_commands! {
            @accum
            input: [ $(
                $(#[$doc])*
                $variant $( [ alias_of = $alias_of ] )? {
                    name: $name, description: $desc, usage: $usage, icon: $icon,
                    category: $cat, is_destructive: $is_destructive, sample: $sample,
                    $(fields: { $($field : $field_ty),* },)?
                }
            ),* ],
            variants: [], descriptors: [], names: [], name_arms: [], sample_arms: [], unit_arms: [],
        }
    };
    (
        @accum
        input: [
            $(#[$doc:meta])*
            $variant:ident {
                name: $name:literal, description: $desc:literal, usage: $usage:literal, icon: $icon:literal,
                category: $cat:literal, is_destructive: $is_destructive:literal, sample: $sample:literal,
                fields: { $($field:ident : $field_ty:ty),* $(,)? },
            }
            $(, $($rest:tt)* )?
        ],
        variants: [ $($variants:tt)* ], descriptors: [ $($descriptors:tt)* ], names: [ $($names:tt)* ],
        name_arms: [ $($name_arms:tt)* ], sample_arms: [ $($sample_arms:tt)* ], unit_arms: [ $($unit_arms:tt)* ],
    ) => {
        define_slash_commands! {
            @accum
            input: [ $($($rest)*)? ],
            variants: [ $($variants)* $(#[$doc])* $variant { $( #[doc = "Parsed command parameter."] $field : $field_ty ),* }, ],
            descriptors: [ $($descriptors)* SlashCommandDescriptor { name: $name, description: $desc, usage: $usage, icon: $icon, category: $cat, is_destructive: $is_destructive }, ],
            names: [ $($names)* $name, ],
            name_arms: [ $($name_arms)* Self::$variant { .. } => $name, ],
            sample_arms: [ $($sample_arms)* $name => $sample, ],
            unit_arms: [ $($unit_arms)* ],
        }
    };
    (
        @accum
        input: [
            $(#[$doc:meta])*
            $variant:ident {
                name: $name:literal, description: $desc:literal, usage: $usage:literal, icon: $icon:literal,
                category: $cat:literal, is_destructive: $is_destructive:literal, sample: $sample:literal,
            }
            $(, $($rest:tt)* )?
        ],
        variants: [ $($variants:tt)* ], descriptors: [ $($descriptors:tt)* ], names: [ $($names:tt)* ],
        name_arms: [ $($name_arms:tt)* ], sample_arms: [ $($sample_arms:tt)* ], unit_arms: [ $($unit_arms:tt)* ],
    ) => {
        define_slash_commands! {
            @accum
            input: [ $($($rest)*)? ],
            variants: [ $($variants)* $(#[$doc])* $variant, ],
            descriptors: [ $($descriptors)* SlashCommandDescriptor { name: $name, description: $desc, usage: $usage, icon: $icon, category: $cat, is_destructive: $is_destructive }, ],
            names: [ $($names)* $name, ],
            name_arms: [ $($name_arms)* Self::$variant => $name, ],
            sample_arms: [ $($sample_arms)* $name => $sample, ],
            unit_arms: [ $($unit_arms)* $name => Some(Self::$variant), ],
        }
    };
    (
        @accum
        input: [
            $(#[$doc:meta])*
            $variant:ident [ alias_of = $alias_of:ident ] {
                name: $name:literal, description: $desc:literal, usage: $usage:literal, icon: $icon:literal,
                category: $cat:literal, is_destructive: $is_destructive:literal, sample: $sample:literal,
                $(fields: { $($field:ident : $field_ty:ty),* },)?
            }
            $(, $($rest:tt)* )?
        ],
        variants: [ $($variants:tt)* ], descriptors: [ $($descriptors:tt)* ], names: [ $($names:tt)* ],
        name_arms: [ $($name_arms:tt)* ], sample_arms: [ $($sample_arms:tt)* ], unit_arms: [ $($unit_arms:tt)* ],
    ) => {
        define_slash_commands! {
            @accum
            input: [ $($($rest)*)? ],
            variants: [ $($variants)* ],
            descriptors: [ $($descriptors)* SlashCommandDescriptor { name: $name, description: $desc, usage: $usage, icon: $icon, category: $cat, is_destructive: $is_destructive }, ],
            names: [ $($names)* $name, ],
            name_arms: [ $($name_arms)* ],
            sample_arms: [ $($sample_arms)* $name => $sample, ],
            unit_arms: [ $($unit_arms)* $name => Some(Self::$alias_of), ],
        }
    };
    (
        @accum
        input: [],
        variants: [ $($variants:tt)* ], descriptors: [ $($descriptors:tt)* ], names: [ $($names:tt)* ],
        name_arms: [ $($name_arms:tt)* ], sample_arms: [ $($sample_arms:tt)* ], unit_arms: [ $($unit_arms:tt)* ],
    ) => {
 /// Reconciled strongly-typed slash command AST (`L78.A.1` – `L83.H.1`).
        #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
        pub enum SlashCommand { $($variants)* }
 /// Canonical descriptors for all supported slash commands (`L78.A.1`).
        pub const ALL_SLASH_COMMAND_DESCRIPTORS: &[SlashCommandDescriptor] = &[ $($descriptors)* ];
 /// Canonical sorted slice of all supported slash command names (`L78.A.1`).
        pub const ALL_SLASH_COMMAND_NAMES: &[&str] = &[ $($names)* ];
        impl SlashCommand {
 /// Returns the canonical slash command name for this variant.
            #[must_use]
            pub const fn name(&self) -> &'static str { match self { $($name_arms)* } }
 /// Returns a canonical valid invocation string for `cmd_name` used in parity tests (`L78.A.1`).
            #[must_use]
            pub fn sample_invocation(cmd_name: &str) -> &'static str { match cmd_name { $($sample_arms)* _ => "/help", } }
 /// Attempts to parse `cmd` as a zero-argument unit command or alias.
            #[must_use]
            pub fn parse_unit(cmd: &str) -> Option<Self> {
                match cmd {
                    $($unit_arms)*
                    "/checkpoint" => Some(Self::Undo),
                    "/status" => Some(Self::Stats),
                    _ => None,
                }
            }
        }
    };
}

define_slash_commands! {
 /// `/advisor [model|off|ask|status]`: Configures or queries the higher-tier advisor model (`L78.B.1`).
    Advisor { name: "/advisor", description: "Configure or consult higher-tier advisor model", usage: "/advisor [status|set|ask|off]", icon: "psychology", category: "Agent & Swarm", is_destructive: false, sample: "/advisor status", fields: { cmd: AdvisorCommand }, },
 /// `/agent [on|off]`: Enables or disables agent tool-execution mode.
    Agent { name: "/agent", description: "Enable or disable agent tool execution mode", usage: "/agent [on|off]", icon: "smart_toy", category: "Agent & Swarm", is_destructive: false, sample: "/agent on", fields: { enabled: bool }, },
 /// `/agents`: Lists active background runs.
    Agents { name: "/agents", description: "List active background runs and worker status", usage: "/agents", icon: "hub", category: "Agent & Swarm", is_destructive: false, sample: "/agents", },
 /// `/approve`: Retries the most recently denied tool call once with an explicit user override (`L83.H.1`).
    Approve { name: "/approve", description: "Approve and retry the most recently denied tool call once", usage: "/approve", icon: "check_circle", category: "Security & Permissions", is_destructive: false, sample: "/approve", },
 /// `/attach <id>`: Attaches to an active background run.
    Attach { name: "/attach", description: "Attach to an active background run", usage: "/attach <id>", icon: "link", category: "Agent & Swarm", is_destructive: false, sample: "/attach run_1", fields: { id: String }, },
 /// `/batch <instruction>`: Decomposes and executes a parallel worktree batch instruction (`L83.H.1`).
    Batch { name: "/batch", description: "Decompose and execute a parallel worktree batch instruction", usage: "/batch <instruction>", icon: "account_tree", category: "Agent & Swarm", is_destructive: false, sample: "/batch refactor module imports", fields: { instruction: String }, },
 /// `/bookmark [list|add|rm|clear] ...`: Manages compaction-surviving bookmarks.
    Bookmark { name: "/bookmark", description: "Manage compaction-surviving bookmarks", usage: "/bookmark [list|add|rm|clear]", icon: "bookmark", category: "History & Context", is_destructive: false, sample: "/bookmark list", fields: { subcommand: String, raw_rest: String }, },
 /// `/branch [name]`: Creates an in-place named branch cursor inside `ConversationTree` (`L78.A.3`).
    Branch { name: "/branch", description: "Create or switch to a named conversation branch", usage: "/branch [name]", icon: "fork_right", category: "History & Context", is_destructive: false, sample: "/branch feature-kv", fields: { branch_name: Option<String> }, },
 /// `/btw <question>`: Zero-footprint ephemeral side query (`L78.A.2`).
    Btw { name: "/btw", description: "Quick side question without affecting chat history", usage: "/btw <question>", icon: "help_outline", category: "History & Context", is_destructive: false, sample: "/btw what is the current context?", fields: { question: String }, },
 /// `/cancel <run_id>`: Cancels an active background run (`L83.H.1`).
    Cancel { name: "/cancel", description: "Cancel an active background run", usage: "/cancel <run_id>", icon: "cancel", category: "Agent & Swarm", is_destructive: true, sample: "/cancel run_1", fields: { run_id: String }, },
 /// `/clear`: Resets conversation message nodes while preserving the root.
    Clear { name: "/clear", description: "Reset conversation messages while preserving root", usage: "/clear", icon: "delete_sweep", category: "History & Context", is_destructive: true, sample: "/clear", },
 /// `/compact [auto|reasoning|tools|summarize] ...`: Compacts conversation history.
    Compact { name: "/compact", description: "Compact conversation history to conserve context budget", usage: "/compact [auto|reasoning|tools|summarize]", icon: "compress", category: "History & Context", is_destructive: true, sample: "/compact", fields: { mode: String, extra_args: Vec<String> }, },
 /// `/context [subcommand]`: Runs deep-dive context budget inspection.
    Context { name: "/context", description: "Inspect context window usage", usage: "/context [subcommand]", icon: "pie_chart", category: "Nerd Stats", is_destructive: false, sample: "/context", fields: { subcommand: Option<String> }, },
 /// `/copy [index]`: Copies the latest or N-th assistant response (`L83.H.1`).
    Copy { name: "/copy", description: "Copy the latest or N-th assistant response to clipboard buffer", usage: "/copy [index]", icon: "content_copy", category: "History & Context", is_destructive: false, sample: "/copy", fields: { response_index: Option<usize> }, },
 /// `/cost`: Displays itemized worker and advisor token cost breakdown.
    Cost { name: "/cost", description: "Display itemized worker and advisor token cost breakdown", usage: "/cost", icon: "attach_money", category: "Nerd Stats", is_destructive: false, sample: "/cost", },
 /// `/create-skill <name> [description]`: Scaffolds a reusable `SKILL.md` pack in `.flm/skills/`.
    CreateSkill { name: "/create-skill", description: "Scaffold a new SKILL.md pack in .flm/skills/", usage: "/create-skill <name> [description]", icon: "auto_fix_high", category: "Skills", is_destructive: false, sample: "/create-skill rust-audit", fields: { skill_name: String, summary: Option<String> }, },
 /// `/diff [path]`: Displays workspace git diff.
    Diff { name: "/diff", description: "Display workspace git diff", usage: "/diff [path]", icon: "difference", category: "Development", is_destructive: false, sample: "/diff", fields: { path: Option<String> }, },
 /// `/doctor [--deep]`: Runs diagnostic checks on backend, storage, and workspace.
    Doctor { name: "/doctor", description: "Run diagnostics on backend, GPU, storage, and workspace", usage: "/doctor [--deep]", icon: "medical_services", category: "Diagnostics", is_destructive: false, sample: "/doctor", fields: { deep: bool }, },
 /// `/effort [low|medium|high|max]`: Sets unified reasoning effort level.
    Effort { name: "/effort", description: "Set unified reasoning effort level (low, medium, high, max)", usage: "/effort [low|medium|high|max]", icon: "speed", category: "Model & Runtime", is_destructive: false, sample: "/effort high", fields: { level: Option<flm_config::ReasoningEffortLevel> }, },
 /// `/exit` or `/quit`: Exits the interactive session.
    Exit { name: "/exit", description: "Exit the interactive session", usage: "/exit", icon: "exit_to_app", category: "Session", is_destructive: false, sample: "/exit", },
 /// `/export [format] [filename]`: Exports the conversation trajectory (`L83.H.1`).
    Export { name: "/export", description: "Export conversation trajectory as Markdown or JSON", usage: "/export [markdown|json] [filename]", icon: "download", category: "History & Context", is_destructive: false, sample: "/export markdown", fields: { format: String, filename: Option<String> }, },
 /// `/fewer-permission-prompts`: Mines safe read-only approvals into `agent.toml` allowlist (`L83.H.1`).
    FewerPermissionPrompts { name: "/fewer-permission-prompts", description: "Save approved read-only commands to allowlist", usage: "/fewer-permission-prompts", icon: "auto_awesome", category: "Security & Permissions", is_destructive: false, sample: "/fewer-permission-prompts", },
 /// `/files [filter]`: Lists workspace files accessed in the active session.
    Files { name: "/files", description: "List workspace files accessed in the active session", usage: "/files [filter]", icon: "folder_open", category: "Session", is_destructive: false, sample: "/files", fields: { filter: Option<String> }, },
 /// `/fork [prompt]`: Clones the conversation into an independent background session (`L78.A.3`).
    Fork { name: "/fork", description: "Clone conversation into an independent background session", usage: "/fork [prompt]", icon: "call_split", category: "History & Context", is_destructive: false, sample: "/fork", fields: { initial_prompt: Option<String> }, },
 /// `/goal <description>`: Sets or manages an autonomous session goal.
    Goal { name: "/goal", description: "Configure autonomous goal and budget conditions", usage: "/goal <description>", icon: "flag", category: "Agent & Swarm", is_destructive: false, sample: "/goal keep tests passing", fields: { description: String }, },
 /// `/grant <run_id> [extra_tokens]`: Grants additional budget to a background run (`L83.H.1`).
    Grant { name: "/grant", description: "Grant additional token and turn budget to an active background run", usage: "/grant <run_id> [extra_tokens]", icon: "generating_tokens", category: "Agent & Swarm", is_destructive: false, sample: "/grant run_1 4096", fields: { run_id: String, extra_tokens: u32 }, },
 /// `/help`: Displays command documentation.
    Help { name: "/help", description: "Display help documentation and slash command list", usage: "/help", icon: "help", category: "Session", is_destructive: false, sample: "/help", },
 /// `/init`: Scans workspace and initializes project memory instructions (`L83.H.1`).
    Init { name: "/init", description: "Scan workspace and initialize project memory instructions", usage: "/init", icon: "folder_special", category: "Development", is_destructive: false, sample: "/init", },
 /// `/insights [--html]`: Analyzes local trajectories for tool friction, error rates, and token hotspots.
    Insights { name: "/insights", description: "Analyze session trajectories for workflow patterns and friction hotspots", usage: "/insights [--html]", icon: "insights", category: "Nerd Stats", is_destructive: false, sample: "/insights", fields: { html: bool }, },
 /// `/learn`: Alias for `/retro`.
    Learn [ alias_of = Retro ] { name: "/learn", description: "Harvest durable session lessons into rules or memory (alias for /retro)", usage: "/learn", icon: "psychology_alt", category: "History & Context", is_destructive: false, sample: "/learn", },
 /// `/ledger [filter]`: Displays workspace file provenance and access ledger.
    Ledger { name: "/ledger", description: "Display workspace file provenance and access ledger", usage: "/ledger [filter]", icon: "receipt_long", category: "Session", is_destructive: false, sample: "/ledger", fields: { filter: Option<String> }, },
 /// `/loop <interval> <prompt>` or `/loop list|stop`: Runs a lightweight recurring prompt while idle.
    Loop { name: "/loop", description: "Run a lightweight recurring prompt at a fixed interval (e.g. /loop 5m run tests)", usage: "/loop <interval> <prompt> | list | stop", icon: "repeat", category: "Automation", is_destructive: false, sample: "/loop 5m check tests", fields: { raw_args: String }, },
 /// `/mcp [subcommand]`: Lists or reloads configured MCP server bridges and tools.
    Mcp { name: "/mcp", description: "List configured MCP server bridges and tools", usage: "/mcp [reload|tools]", icon: "extension", category: "Agent & Swarm", is_destructive: false, sample: "/mcp", fields: { subcommand: Option<String> }, },
 /// `/memory [list|on|off|add|remove|search|condense|clear] [args]`: Manages persistent workspace memory (`L83.H.1`, `L138.A.1`).
    Memory { name: "/memory", description: "Inspect, toggle, search, or condense persistent workspace memory topics", usage: "/memory [list|on|off|add|remove|search|condense|clear] [args]", icon: "psychology_alt", category: "History & Context", is_destructive: false, sample: "/memory list", fields: { subcommand: MemorySubcommand, content: Option<String> }, },
 /// `/model <name>`: Switches the active conversation/preset model.
    Model { name: "/model", description: "Switch active inference model or inspect active checkpoint", usage: "/model [name]", icon: "memory", category: "Model & Runtime", is_destructive: false, sample: "/model edge-model", fields: { name: Option<String> }, },
 /// `/new`: Starts a fresh conversation.
    New { name: "/new", description: "Start a fresh conversation session", usage: "/new", icon: "add", category: "Session", is_destructive: false, sample: "/new", },
 /// `/permissions [read-only|standard|auto]`: Switches session permission profile (`L83.H.1`).
    Permissions { name: "/permissions", description: "Inspect or switch active session permission profile", usage: "/permissions [read-only|standard|auto]", icon: "admin_panel_settings", category: "Security & Permissions", is_destructive: false, sample: "/permissions standard", fields: { profile: Option<String> }, },
 /// `/plan [on|off|approve]`: Toggles read-only plan mode or approves the current plan.
    Plan { name: "/plan", description: "Toggle read-only plan mode or approve proposed plan", usage: "/plan [on|off|approve]", icon: "assignment", category: "Agent & Swarm", is_destructive: false, sample: "/plan on", fields: { mode: bool, approve: bool }, },
 /// `/plugin [list|install|remove|enable|disable|validate] ...`: Manages installed plugin bundles.
    Plugin { name: "/plugin", description: "List, install, validate, or remove plugin bundles", usage: "/plugin [list|install|remove|validate] [target]", icon: "extension", category: "Skills", is_destructive: false, sample: "/plugin list", fields: { subcommand: Option<String> }, },
 /// `/preset [name]`: Applies a system prompt or configuration preset.
    Preset { name: "/preset", description: "Apply a system prompt or configuration preset", usage: "/preset [name]", icon: "tune", category: "Model & Runtime", is_destructive: false, sample: "/preset assistant", fields: { name: Option<String> }, },
 /// `/prompts`: Lists human prompt anchors with Prompt #N badges.
    Prompts { name: "/prompts", description: "List human prompt anchors with Prompt #N badges", usage: "/prompts", icon: "chat", category: "History & Context", is_destructive: false, sample: "/prompts", },
 /// `/ps`: Lists active background tasks with 3-line log tails (`L83.H.1`).
    Ps { name: "/ps", description: "List active background tasks and 3-line log tails", usage: "/ps", icon: "terminal", category: "Diagnostics", is_destructive: false, sample: "/ps", },
 /// `/quit`: Alias for `/exit`.
    Quit [ alias_of = Exit ] { name: "/quit", description: "Quit the interactive session (alias for /exit)", usage: "/quit", icon: "exit_to_app", category: "Session", is_destructive: false, sample: "/quit", },
 /// `/recap`: Generates a concise catch-up summary of the current session.
    Recap { name: "/recap", description: "Show a concise return-to-session summary of recent objectives and touched files", usage: "/recap", icon: "summarize", category: "History & Context", is_destructive: false, sample: "/recap", },
 /// `/recover [path]`: Scans and recovers corrupted trajectories, ledgers, configs, and `.flmstate` bundles.
    Recover { name: "/recover", description: "Scan and recover corrupted trajectories, ledgers, configs, and .flmstate files", usage: "/recover [path]", icon: "healing", category: "Diagnostics", is_destructive: false, sample: "/recover", fields: { path: Option<String> }, },
 /// `/redo`: Re-applies the most recently undone turn.
    Redo { name: "/redo", description: "Re-apply the most recently undone turn", usage: "/redo", icon: "redo", category: "Session", is_destructive: true, sample: "/redo", },
 /// `/reload-skills`: Dynamically rescans skill directories without restarting (`L83.H.1`).
    ReloadSkills { name: "/reload-skills", description: "Rescan workspace and user skill directories without restarting", usage: "/reload-skills", icon: "sync", category: "Skills", is_destructive: false, sample: "/reload-skills", },
 /// `/remote <url>`: Configures the remote inference URL.
    Remote { name: "/remote", description: "Configure remote inference server URL", usage: "/remote <url>", icon: "cloud", category: "Model & Runtime", is_destructive: false, sample: "/remote http://127.0.0.1:8080", fields: { url: String }, },
 /// `/remote-control [start|stop|status]`: Pairs this local session with mobile/browser remote control.
    RemoteControl { name: "/remote-control", description: "Start, inspect, or stop mobile/browser Remote Control pairing", usage: "/remote-control [start|stop|status]", icon: "phonelink", category: "Session", is_destructive: false, sample: "/remote-control status", fields: { action: Option<String> }, },
 /// `/retro`: Harvests durable session lessons into `CLAUDE.md` or `.flm/memory/`.
    Retro { name: "/retro", description: "Distill durable session lessons into persistent rules and memory", usage: "/retro", icon: "psychology_alt", category: "History & Context", is_destructive: false, sample: "/retro", },
 /// `/review [scope] [--fix]`: Runs code review over the current diff.
    Review { name: "/review", description: "Run automated AI code review on workspace diff", usage: "/review [scope] [--fix]", icon: "rate_review", category: "Development", is_destructive: false, sample: "/review", fields: { scope: Option<String>, auto_fix: bool }, },
 /// `/rewind [N] [conversation|code|both|summarize]`: 4-way workspace & trajectory rewind (`L83.H.1`).
    Rewind { name: "/rewind", description: "Rewind N turns across conversation, code, both, or summarize range", usage: "/rewind [N] [conversation|code|both|summarize]", icon: "history", category: "History & Context", is_destructive: true, sample: "/rewind 1 conversation", fields: { turns: usize, mode: RewindMode }, },
 /// `/schedule <cron>`: Schedules a recurring background task.
    Schedule { name: "/schedule", description: "Schedule a recurring background cron task", usage: "/schedule <cron> <prompt>", icon: "schedule", category: "Automation", is_destructive: false, sample: "/schedule */5 * * * *", fields: { cron: String }, },
 /// `/security-review [base_ref]`: Audits branch diff for security invariants.
    SecurityReview { name: "/security-review", description: "Audit branch diff for security invariants", usage: "/security-review [base_ref]", icon: "security", category: "Development", is_destructive: false, sample: "/security-review", fields: { base_ref: Option<String> }, },
 /// `/side [prompt]`: Opens a forked child `ConversationId` linked via `parent_conversation_id` (`L78.A.3`).
    Side { name: "/side", description: "Open a linked child side thread", usage: "/side [prompt]", icon: "vertical_split", category: "History & Context", is_destructive: false, sample: "/side", fields: { initial_prompt: Option<String> }, },
 /// `/simplify [target]`: Runs 4-subagent parallel simplification review.
    Simplify { name: "/simplify", description: "Run multi-subagent code simplification review", usage: "/simplify [target]", icon: "auto_fix_high", category: "Development", is_destructive: false, sample: "/simplify", fields: { target: Option<String> }, },
 /// `/skill-doctor`: Audits loaded skills for token footprint and usage efficiency (`L83.H.1`).
    SkillDoctor { name: "/skill-doctor", description: "Audit loaded skills for token footprint, duplicates, and consent", usage: "/skill-doctor", icon: "troubleshoot", category: "Skills", is_destructive: false, sample: "/skill-doctor", },
 /// `/skills`: Lists discovered workspace and user skills (`L83.H.1`).
    Skills { name: "/skills", description: "List discovered workspace and user skills with token footprints", usage: "/skills", icon: "auto_fix_high", category: "Skills", is_destructive: false, sample: "/skills", },
 /// `/stats`: Displays conversation statistics.
    Stats { name: "/stats", description: "Display conversation tokens, duration, and performance stats", usage: "/stats", icon: "insights", category: "Nerd Stats", is_destructive: false, sample: "/stats", },
 /// `/steer <id> [directive]`: Sends a mid-run steering directive.
    Steer { name: "/steer", description: "Send a mid-turn steering directive to a running agent", usage: "/steer <id> <directive>", icon: "navigation", category: "Agent & Swarm", is_destructive: false, sample: "/steer run_1 focus on latency", fields: { id: String, directive: String }, },
 /// `/stop [task_id]`: Stops a specific background task or all active tasks (`L83.H.1`).
    Stop { name: "/stop", description: "Stop a specific background task or all active tasks", usage: "/stop [task_id]", icon: "stop_circle", category: "Agent & Swarm", is_destructive: true, sample: "/stop", fields: { target: Option<String> }, },
 /// `/think [on|off|auto|compact]`: Sets the thinking mode.
    Think { name: "/think", description: "Configure reasoning thinking mode", usage: "/think [on|off|auto|compact]", icon: "psychology", category: "Model & Runtime", is_destructive: false, sample: "/think on", fields: { mode: SlashThinkingMode }, },
 /// `/tools`: Lists registered agent tools.
    Tools { name: "/tools", description: "List registered agent tools and approval statuses", usage: "/tools", icon: "construction", category: "Agent & Swarm", is_destructive: false, sample: "/tools", },
 /// `/undo`: Rewinds the conversation cursor by one turn.
    Undo { name: "/undo", description: "Rewind the conversation cursor by one turn", usage: "/undo", icon: "undo", category: "History & Context", is_destructive: true, sample: "/undo", },
 /// `/verify [recipe] [--save-skill]`: Runs live build-launch-probe verification.
    Verify { name: "/verify", description: "Run live recipe verification", usage: "/verify [recipe] [--save-skill]", icon: "verified", category: "Development", is_destructive: false, sample: "/verify", fields: { recipe: Option<String>, save_skill: bool }, },
 /// `/worktree [list|create|prune]`: Inspects or manages isolated VCS worktrees.
    Worktree { name: "/worktree", description: "Inspect or manage isolated VCS worktrees", usage: "/worktree [list|create|prune]", icon: "account_tree", category: "Development", is_destructive: false, sample: "/worktree", fields: { subcommand: Option<String> }, },
}

/// Structured parse or availability error returned by [`SlashCommand::parse`] (`L78.A.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommandError {
    /// Unrecognized command token with closest command name suggestions.
    Unknown {
        /// Raw command token (e.g. `"/frobnicate"`).
        input: String,
        /// Suggested valid command names ranked by edit/prefix similarity.
        suggestions: Vec<&'static str>,
    },
    /// Required positional argument was omitted.
    MissingArgument {
        /// Canonical command name (e.g. `"/attach"`).
        command: &'static str,
        /// Missing argument name (e.g. `"id"`).
        argument: &'static str,
    },
    /// Argument could not be parsed into its domain type.
    InvalidArgument {
        /// Canonical command name (e.g. `"/plan"`).
        command: &'static str,
        /// Argument name (e.g. `"mode"`).
        argument: &'static str,
        /// Human-readable explanation.
        reason: String,
    },
    /// Command is recognized but unavailable in the current surface (`skills_and_commands.md` §3.1).
    NotAvailableHere {
        /// Canonical command name.
        command: &'static str,
        /// Surface restriction reason.
        reason: &'static str,
    },
}

impl fmt::Display for SlashCommandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown { input, suggestions } => {
                if suggestions.is_empty() {
                    write!(f, "Unknown slash command `{input}`.")
                } else {
                    write!(
                        f,
                        "Unknown slash command `{input}`. Did you mean: {}?",
                        suggestions.join(", ")
                    )
                }
            }
            Self::MissingArgument { command, argument } => {
                write!(f, "Missing required argument `{argument}` for `{command}`.")
            }
            Self::InvalidArgument {
                command,
                argument,
                reason,
            } => {
                write!(f, "Invalid argument `{argument}` for `{command}`: {reason}")
            }
            Self::NotAvailableHere { command, reason } => {
                write!(f, "Command `{command}` is not available here: {reason}")
            }
        }
    }
}

impl std::error::Error for SlashCommandError {}

fn suggest_command_names(raw_cmd: &str) -> Vec<&'static str> {
    let normalized = raw_cmd.trim().to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static str)> = ALL_SLASH_COMMAND_NAMES
        .iter()
        .map(|&candidate| {
            let mut dist =
                crate::hardening::edit_file::levenshtein_distance(&normalized, candidate);
            if candidate.starts_with(&normalized) || normalized.starts_with(candidate) {
                dist = dist.saturating_sub(2);
            }
            (dist, candidate)
        })
        .collect();
    scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    scored.into_iter().take(3).map(|(_, name)| name).collect()
}

impl SlashCommand {
    /// Returns the canonical command name slice for tab completion and parity verification (`L78.A.1`).
    #[must_use]
    pub const fn all_names() -> &'static [&'static str] {
        ALL_SLASH_COMMAND_NAMES
    }

    /// Returns the canonical slash command descriptors (`L78.A.1`).
    #[must_use]
    pub const fn all_descriptors() -> &'static [SlashCommandDescriptor] {
        ALL_SLASH_COMMAND_DESCRIPTORS
    }

    /// Returns the canonical descriptor for a command name if known (`L78.A.1`).
    #[must_use]
    pub fn descriptor(cmd_name: &str) -> Option<&'static SlashCommandDescriptor> {
        ALL_SLASH_COMMAND_DESCRIPTORS
            .iter()
            .find(|d| d.name == cmd_name)
    }

    /// Returns the canonical descriptor for `self` (`L78.A.1`).
    #[must_use]
    pub fn to_descriptor(&self) -> Option<&'static SlashCommandDescriptor> {
        Self::descriptor(self.name())
    }

    /// Checks whether this command is available in `surface` (`skills_and_commands.md` §3.1).
    ///
    /// # Errors
    /// Returns [`SlashCommandError::NotAvailableHere`] when `self` cannot be executed on `surface`.
    pub const fn check_availability(
        &self,
        surface: SlashCommandSurface,
    ) -> Result<(), SlashCommandError> {
        match (surface, self) {
            (
                SlashCommandSurface::NonInteractiveRun,
                Self::Attach { .. } | Self::Steer { .. } | Self::Side { .. },
            ) => Err(SlashCommandError::NotAvailableHere {
                command: self.name(),
                reason: "interactive run attachment and side threads require an interactive session",
            }),
            (
                SlashCommandSurface::AnonymousSession,
                Self::Remote { .. }
                | Self::Schedule { .. }
                | Self::CreateSkill { .. }
                | Self::Plugin { .. }
                | Self::Insights { html: true },
            ) => Err(SlashCommandError::NotAvailableHere {
                command: self.name(),
                reason: "cannot persist endpoints, schedules, plugins, skills, or HTML reports in Anonymous mode",
            }),
            _ => Ok(()),
        }
    }

    /// Parses `input` and validates availability against `surface` (`L78.A.1`).
    ///
    /// # Errors
    /// Returns [`SlashCommandError`] if `input` fails to parse or is unavailable on `surface`.
    pub fn parse_for_surface(
        input: &str,
        surface: SlashCommandSurface,
    ) -> Result<Self, SlashCommandError> {
        let cmd = Self::parse(input)?;
        cmd.check_availability(surface)?;
        Ok(cmd)
    }

    /// Parses a raw slash command input string into a strongly-typed [`SlashCommand`] (`L78.A.1`, `L83.H.1`).
    ///
    /// # Errors
    /// Returns [`SlashCommandError::Unknown`] with suggestions for unrecognized commands,
    /// [`SlashCommandError::MissingArgument`] when a required parameter is absent, or
    /// [`SlashCommandError::InvalidArgument`] when an argument value is malformed.
    pub fn parse(input: &str) -> Result<Self, SlashCommandError> {
        let trimmed = input.trim();
        let mut parts = trimmed.split_whitespace();
        let raw_cmd = parts.next().ok_or_else(|| SlashCommandError::Unknown {
            input: String::new(),
            suggestions: vec!["/help", "/compact", "/status"],
        })?;
        let cmd_lower = raw_cmd.to_ascii_lowercase();
        let cmd = cmd_lower.as_str();

        if let Some(unit_cmd) = Self::parse_unit(cmd) {
            if let Some(extra) = parts.next() {
                return Err(SlashCommandError::InvalidArgument {
                    command: unit_cmd.name(),
                    argument: "args",
                    reason: format!("`{}` takes no arguments, got `{extra}`", unit_cmd.name()),
                });
            }
            return Ok(unit_cmd);
        }

        match cmd {
            "/advisor" => parse_advisor(&mut parts),
            "/agent" => parse_agent(&mut parts),
            "/attach" => parse_attach(&mut parts),
            "/batch" => parse_batch(&mut parts),
            "/bookmark" => Ok(parse_bookmark(trimmed, &mut parts)),
            "/branch" => Ok(parse_branch(&mut parts)),
            "/btw" => parse_btw(&mut parts),
            "/cancel" => parse_cancel(&mut parts),
            "/compact" => Ok(parse_compact(&mut parts)),
            "/context" => Ok(parse_context(&mut parts)),
            "/copy" => parse_copy(&mut parts),
            "/create-skill" => parse_create_skill(&mut parts),
            "/diff" => Ok(parse_diff(&mut parts)),
            "/doctor" => Ok(parse_doctor(&mut parts)),
            "/effort" => parse_effort(&mut parts),
            "/export" => parse_export(&mut parts),
            "/files" => Ok(parse_files(&mut parts)),
            "/fork" => Ok(parse_fork(&mut parts)),
            "/goal" => parse_goal(&mut parts),
            "/grant" => parse_grant(&mut parts),
            "/insights" => Ok(parse_insights(&mut parts)),
            "/ledger" => Ok(parse_ledger(&mut parts)),
            "/loop" => parse_loop(&mut parts),
            "/mcp" => Ok(parse_mcp(&mut parts)),
            "/memory" => parse_memory(&mut parts),
            "/model" | "/models" => Ok(parse_model(&mut parts)),
            "/permissions" => parse_permissions(&mut parts),
            "/plan" => parse_plan(&mut parts),
            "/plugin" => Ok(parse_plugin(&mut parts)),
            "/preset" => Ok(parse_preset(&mut parts)),
            "/recover" => Ok(parse_recover(&mut parts)),
            "/remote" => parse_remote(&mut parts),
            "/remote-control" => Ok(parse_remote_control(&mut parts)),
            "/review" => Ok(parse_review(&mut parts)),
            "/rewind" => parse_rewind(&mut parts),
            "/schedule" => parse_schedule(&mut parts),
            "/security-review" => Ok(parse_security_review(&mut parts)),
            "/side" => Ok(parse_side(&mut parts)),
            "/simplify" => Ok(parse_simplify(&mut parts)),
            "/steer" => parse_steer(&mut parts),
            "/stop" => Ok(parse_stop(&mut parts)),
            "/think" => parse_think(&mut parts),
            "/verify" => Ok(parse_verify(&mut parts)),
            "/worktree" => Ok(parse_worktree(&mut parts)),
            _ => Err(SlashCommandError::Unknown {
                input: raw_cmd.to_owned(),
                suggestions: suggest_command_names(raw_cmd),
            }),
        }
    }
}

fn parse_recover(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    let path = parts.collect::<Vec<_>>().join(" ");
    SlashCommand::Recover {
        path: (!path.trim().is_empty()).then_some(path),
    }
}

fn parse_btw(parts: &mut std::str::SplitWhitespace<'_>) -> Result<SlashCommand, SlashCommandError> {
    let question = parts.collect::<Vec<_>>().join(" ");
    if question.trim().is_empty() {
        return Err(SlashCommandError::MissingArgument {
            command: "/btw",
            argument: "question",
        });
    }
    Ok(SlashCommand::Btw { question })
}

fn parse_side(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    let prompt = parts.collect::<Vec<_>>().join(" ");
    SlashCommand::Side {
        initial_prompt: (!prompt.trim().is_empty()).then_some(prompt),
    }
}

fn parse_branch(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    let name = parts.collect::<Vec<_>>().join(" ");
    SlashCommand::Branch {
        branch_name: (!name.trim().is_empty()).then_some(name),
    }
}

fn parse_fork(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    let prompt = parts.collect::<Vec<_>>().join(" ");
    SlashCommand::Fork {
        initial_prompt: (!prompt.trim().is_empty()).then_some(prompt),
    }
}

fn parse_compact(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    let mode = parts.next().unwrap_or("auto").to_owned();
    let extra_args = parts.map(str::to_owned).collect();
    SlashCommand::Compact { mode, extra_args }
}

fn parse_diff(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    SlashCommand::Diff {
        path: parts.next().map(String::from),
    }
}

fn parse_review(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    let rest: Vec<&str> = parts.collect();
    let auto_fix = rest.contains(&"--fix");
    let scope = rest
        .into_iter()
        .find(|s| !s.starts_with("--"))
        .map(str::to_owned);
    SlashCommand::Review { scope, auto_fix }
}

fn parse_security_review(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    SlashCommand::SecurityReview {
        base_ref: parts.next().map(str::to_owned),
    }
}

fn parse_simplify(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    SlashCommand::Simplify {
        target: parts.next().map(str::to_owned),
    }
}

fn parse_verify(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    let rest: Vec<&str> = parts.collect();
    let save_skill = rest.contains(&"--save-skill");
    let recipe = rest
        .into_iter()
        .find(|s| !s.starts_with("--"))
        .map(str::to_owned);
    SlashCommand::Verify { recipe, save_skill }
}

fn parse_attach(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let id = parts
        .next()
        .ok_or(SlashCommandError::MissingArgument {
            command: "/attach",
            argument: "id",
        })?
        .to_owned();
    Ok(SlashCommand::Attach { id })
}

fn parse_steer(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let id = parts
        .next()
        .ok_or(SlashCommandError::MissingArgument {
            command: "/steer",
            argument: "id",
        })?
        .to_owned();
    let directive = parts.collect::<Vec<_>>().join(" ");
    Ok(SlashCommand::Steer { id, directive })
}

fn parse_model(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    SlashCommand::Model {
        name: parts.next().map(ToOwned::to_owned),
    }
}

fn parse_preset(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    SlashCommand::Preset {
        name: parts.next().map(ToOwned::to_owned),
    }
}

fn parse_batch(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let instruction = parts.collect::<Vec<_>>().join(" ");
    if instruction.trim().is_empty() {
        return Err(SlashCommandError::MissingArgument {
            command: "/batch",
            argument: "instruction",
        });
    }
    Ok(SlashCommand::Batch { instruction })
}

fn parse_cancel(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let run_id = parts
        .next()
        .ok_or(SlashCommandError::MissingArgument {
            command: "/cancel",
            argument: "run_id",
        })?
        .to_owned();
    Ok(SlashCommand::Cancel { run_id })
}

fn parse_copy(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let Some(raw) = parts.next() else {
        return Ok(SlashCommand::Copy {
            response_index: None,
        });
    };
    let idx = raw
        .parse::<usize>()
        .map_err(|err| SlashCommandError::InvalidArgument {
            command: "/copy",
            argument: "index",
            reason: format!("expected non-negative integer response index, got `{raw}` ({err})"),
        })?;
    Ok(SlashCommand::Copy {
        response_index: Some(idx),
    })
}

mod commands_tail;
use commands_tail::{
    parse_advisor, parse_export, parse_grant, parse_memory, parse_permissions, parse_rewind,
    parse_stop,
};
mod commands_parsers;

use commands_parsers::{
    parse_agent, parse_bookmark, parse_context, parse_create_skill, parse_doctor, parse_effort,
    parse_files, parse_goal, parse_insights, parse_ledger, parse_loop, parse_mcp, parse_plan,
    parse_plugin, parse_remote, parse_remote_control, parse_schedule, parse_think, parse_worktree,
};
