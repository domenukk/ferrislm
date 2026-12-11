#![forbid(unsafe_code)]
//! First-class personal-assistant CLI subcommands (`flm memory`, `flm node`, `flm heartbeat`,
//! `flm channels`) (`L138.H.1`, `docs/design/personal_assistant_and_channels.md` §9.1).

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    path::{Path, PathBuf},
};

use clap::{Args, Subcommand};
use flm_agent::tools::{
    MemorySearchHit, MemoryStore, MemoryTopicFrontmatter, MemoryValue, normalize_memory_embedding,
    tokenize_bm25_terms,
};
use flm_chat::universal_mesh::{
    PairedMeshNodeSummary, generate_mesh_pairing_uri, list_paired_mesh_nodes, pair_mesh_node_uri,
    remove_paired_mesh_node,
};
use flm_common::{Error, Result};
use flm_config::{
    CONFIG_FILE_NAME, ConfigLoader, DiscoveredMemoryTopic, MEMORY_MD_FILENAME,
    MEMORY_TOPICS_DIRNAME, SOUL_MD_FILENAME, USER_MD_FILENAME, default_global_flm_config_dirs,
    discover_workspace_files, mcp::McpConfig, parse_memory_topic_markdown,
};
use serde::{Deserialize, Serialize};

mod assistant_channels_cmd;
pub use assistant_channels_cmd::*;

/// Default search limit for `flm memory search`.
pub const DEFAULT_MEMORY_SEARCH_CLI_LIMIT: usize = 10;
/// Default persona file selector for `flm memory persona`.
pub const DEFAULT_PERSONA_FILE_SELECTOR: &str = "soul";
/// Default Streamable HTTP MCP endpoint for `flm node uri`.
pub const DEFAULT_MESH_NODE_ENDPOINT: &str = "http://127.0.0.1:8080/mcp";
/// Default simulated UTC hour for `flm heartbeat tick`.
pub const DEFAULT_HEARTBEAT_TICK_HOUR_UTC: u8 = 12;
/// Default simulated UTC minute for `flm heartbeat tick`.
pub const DEFAULT_HEARTBEAT_TICK_MINUTE_UTC: u8 = 0;

pub(super) const FLM_DIR_NAME: &str = ".flm";
const MCP_JSON_FILENAME: &str = "mcp.json";
const HASH_EMBEDDING_DIMS: usize = 32;
const HASH_EMBEDDING_DIMS_U64: u64 = 32;

fn fmt_err(err: std::fmt::Error) -> Error {
    Error::Config(err.to_string())
}

fn emit_report<T: Serialize>(report: T, text: &str, json_output: bool) -> T {
    if json_output {
        crate::out_json!(&report);
    } else {
        crate::out_println!("{text}");
    }
    report
}

/// Resolves an optional `--workdir` override or falls back to `std::env::current_dir()`.
#[must_use]
pub fn resolve_workdir_or_current(workdir: Option<&Path>) -> PathBuf {
    if let Some(dir) = workdir {
        return dir.to_path_buf();
    }
    std::env::current_dir().unwrap_or_else(|err| {
        tracing::warn!(error = %err, "Failed resolving current_dir; defaulting to '.'");
        PathBuf::from(".")
    })
}

/// CLI arguments for `flm memory` (`L138.H.1`).
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryCliArgs {
    /// Optional workspace root directory override.
    #[arg(long, global = true)]
    pub workdir: Option<PathBuf>,
    /// Operate on the global `~/.config/flm/` memory vault instead of `.flm/`.
    #[arg(long, global = true)]
    pub global: bool,
    /// Subcommand to execute (`list`, `get`, `put`, `delete`, `search`, `persona`).
    #[command(subcommand)]
    pub command: Option<MemorySubcommand>,
}

/// Subcommands for `flm memory` (`L138.H.1`).
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum MemorySubcommand {
    /// Lists all `.flm/memory/*.md` topics and persona markdown presence.
    #[command(visible_alias = "ls")]
    List,
    /// Reads a single `.flm/memory/<key>.md` topic.
    Get {
        /// Topic key slug.
        key: String,
    },
    /// Creates or updates a `.flm/memory/<key>.md` topic with optional YAML frontmatter.
    Put {
        /// Topic key slug.
        key: String,
        /// Markdown body content.
        value: String,
        /// Optional frontmatter description.
        #[arg(long)]
        description: Option<String>,
        /// Optional frontmatter tags (`--tag <tag>` or `--tags <t1,t2>`).
        #[arg(long = "tag", visible_alias = "tags", value_delimiter = ',')]
        tags: Vec<String>,
    },
    /// Deletes a `.flm/memory/<key>.md` topic.
    #[command(visible_alias = "rm", visible_alias = "remove")]
    Delete {
        /// Topic key slug.
        key: String,
    },
    /// Runs hybrid BM25 + semantic RRF search across `.flm/memory/*.md`.
    Search {
        /// Search query string.
        query: String,
        /// Maximum number of search hits to return.
        #[arg(long, default_value_t = DEFAULT_MEMORY_SEARCH_CLI_LIMIT)]
        limit: usize,
    },
    /// Reads or updates a Zone 0 persona file (`SOUL.md`, `USER.md`, or `MEMORY.md`).
    Persona {
        /// Persona file selector (`soul`, `user`, or `memory`).
        #[arg(long, default_value = DEFAULT_PERSONA_FILE_SELECTOR)]
        file: String,
        /// Optional new markdown content to sanitize and write (`--set <text>` or `--value <text>`).
        #[arg(long, visible_alias = "value")]
        set: Option<String>,
    },
}

/// Structured report returned by [`execute_memory_command`] (`L138.H.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryCommandReport {
    /// Executed subcommand name (`"list"`, `"get"`, `"put"`, `"delete"`, `"search"`, `"persona"`).
    pub action: String,
    /// Human-readable formatted output.
    pub formatted_output: String,
    /// Resolved `.flm/memory/` directory path.
    pub vault_dir: PathBuf,
    /// Discovered topic metadata entries.
    pub topics: Vec<DiscoveredMemoryTopic>,
    /// Exported topic key -> markdown body map.
    pub entries: BTreeMap<String, String>,
    /// Target topic or persona key, if applicable.
    pub key: Option<String>,
    /// Target topic or persona markdown content, if applicable.
    pub value: Option<String>,
    /// Parsed YAML frontmatter for `get` / `put`, if applicable.
    pub frontmatter: Option<MemoryTopicFrontmatter>,
    /// Filesystem path of the target `.flm/memory/<key>.md` file, if applicable.
    pub topic_path: Option<PathBuf>,
    /// Whether `delete` removed a topic.
    pub deleted: bool,
    /// Hybrid BM25 + RRF search hits for `search`.
    pub search_hits: Vec<MemorySearchHit>,
    /// Whether `SOUL.md` is present in the workspace.
    pub soul_md_present: bool,
    /// Whether `USER.md` is present in the workspace.
    pub user_md_present: bool,
    /// Whether `MEMORY.md` is present in the workspace.
    pub memory_md_present: bool,
    /// Discovered `agent.toml` path, if present.
    pub agent_toml_path: Option<PathBuf>,
    /// Discovered `mcp.json` path, if present.
    pub mcp_json_path: Option<PathBuf>,
    /// Target persona file path for `persona`, if applicable.
    pub persona_file: Option<PathBuf>,
    /// Sanitized persona file content for `persona`, if applicable.
    pub persona_content: Option<String>,
}

impl MemoryCommandReport {
    fn base(act: &str, out: String, store: &MemoryStore, dirs: (&Path, &Path, &Path)) -> Self {
        let (vdir, workdir, base_dir) = dirs;
        let (topics, entries) = collect_vault_topics_and_entries(store, vdir);
        let ws = discover_workspace_files(workdir);
        let has_file = |f: &str| base_dir.join(f).is_file() || workdir.join(f).is_file();
        Self {
            action: act.to_owned(),
            formatted_output: out,
            vault_dir: vdir.to_path_buf(),
            topics,
            entries,
            key: None,
            value: None,
            frontmatter: None,
            topic_path: None,
            deleted: false,
            search_hits: Vec::new(),
            soul_md_present: has_file(SOUL_MD_FILENAME),
            user_md_present: has_file(USER_MD_FILENAME),
            memory_md_present: has_file(MEMORY_MD_FILENAME),
            agent_toml_path: ws.agent_toml,
            mcp_json_path: ws.mcp_json,
            persona_file: None,
            persona_content: None,
        }
    }
}

fn resolve_memory_base_dir(workdir: &Path, global: bool) -> PathBuf {
    if global {
        default_global_flm_config_dirs()
            .into_iter()
            .find(|p| p.ends_with("flm"))
            .unwrap_or_else(|| workdir.join(FLM_DIR_NAME))
    } else {
        workdir.join(FLM_DIR_NAME)
    }
}

fn normalize_topic_slug(raw_key: &str) -> Result<String> {
    let normalized = raw_key.trim().replace('\\', "/");
    let trimmed = normalized
        .trim_matches('/')
        .trim_end_matches(".md")
        .trim_matches('/');
    if trimmed.is_empty()
        || trimmed
            .split('/')
            .any(|seg| seg.is_empty() || seg == "." || seg == ".." || seg.starts_with('.'))
    {
        return Err(Error::Config(format!(
            "invalid memory topic key `{raw_key}`: must be a non-empty relative slug"
        )));
    }
    Ok(trimmed.to_owned())
}

fn deterministic_hash_embedding(text: &str) -> Option<Vec<f32>> {
    let tokens = tokenize_bm25_terms(text);
    if tokens.is_empty() {
        return None;
    }
    let mut vec = vec![0.0_f32; HASH_EMBEDDING_DIMS];
    for tok in &tokens {
        let h = xxhash_rust::xxh3::xxh3_64(tok.as_bytes());
        let h_idx = (h % HASH_EMBEDDING_DIMS_U64) as usize;
        if let Some(slot) = vec.get_mut(h_idx) {
            *slot += 1.0;
        }
        let chars: Vec<char> = tok.chars().collect();
        for win in chars.windows(3) {
            let trigram: String = win.iter().copied().collect();
            let th = xxhash_rust::xxh3::xxh3_64(trigram.as_bytes());
            let th_idx = (th % HASH_EMBEDDING_DIMS_U64) as usize;
            if let Some(slot) = vec.get_mut(th_idx) {
                *slot += 0.5;
            }
        }
    }
    Some(normalize_memory_embedding(&vec))
}

fn open_vault_memory_store(vault_dir: &Path) -> MemoryStore {
    let store = MemoryStore::with_vault_dir(vault_dir);
    store.set_embedding_provider(deterministic_hash_embedding);
    store
}

fn collect_vault_topics_and_entries(
    store: &MemoryStore,
    vault_dir: &Path,
) -> (Vec<DiscoveredMemoryTopic>, BTreeMap<String, String>) {
    let exported = store.export_entries();
    let mut topics = Vec::with_capacity(exported.len());
    let mut entries = BTreeMap::new();
    for (slug, val) in exported {
        let body = match val {
            MemoryValue::Text(s) => s,
            other => serde_json::Value::from(other).to_string(),
        };
        let fm = store.topic_frontmatter(&slug).unwrap_or_else(|| {
            let (p, _) = parse_memory_topic_markdown(&body, &slug);
            MemoryTopicFrontmatter {
                description: p.description,
                tags: p.tags,
                updated_at: p.updated_at,
            }
        });
        let rel = format!("{FLM_DIR_NAME}/{MEMORY_TOPICS_DIRNAME}/{slug}.md");
        topics.push(DiscoveredMemoryTopic {
            slug: slug.clone(),
            relative_path: rel,
            description: fm.description,
            tags: fm.tags,
            updated_at: fm.updated_at,
            path: vault_dir.join(format!("{slug}.md")),
        });
        entries.insert(slug, body);
    }
    (topics, entries)
}

fn resolve_persona_filename(selector: &str) -> Result<&'static str> {
    match selector.trim().to_ascii_lowercase().as_str() {
        "soul" | "soul.md" => Ok(SOUL_MD_FILENAME),
        "user" | "user.md" => Ok(USER_MD_FILENAME),
        "memory" | "memory.md" => Ok(MEMORY_MD_FILENAME),
        other => Err(Error::Config(format!(
            "unsupported persona file `{other}`: expected `soul`, `user`, or `memory`"
        ))),
    }
}

fn execute_memory_list(vdir: &Path, dirs: (&Path, &Path, &Path)) -> Result<MemoryCommandReport> {
    let store = open_vault_memory_store(vdir);
    let mut rep = MemoryCommandReport::base("list", String::new(), &store, dirs);
    let mut out = String::new();
    writeln!(
        out,
        "Memory vault: {} ({} topic(s))",
        vdir.display(),
        rep.topics.len()
    )
    .map_err(fmt_err)?;
    let (s_ok, u_ok, m_ok) = (
        rep.soul_md_present,
        rep.user_md_present,
        rep.memory_md_present,
    );
    writeln!(
        out,
        "Persona files: SOUL.md={s_ok} USER.md={u_ok} MEMORY.md={m_ok}"
    )
    .map_err(fmt_err)?;
    for t in &rep.topics {
        let tags = if t.tags.is_empty() {
            "-".to_owned()
        } else {
            t.tags.join(",")
        };
        writeln!(out, "- {} [{}]: {}", t.slug, tags, t.description).map_err(fmt_err)?;
    }
    out.trim_end().clone_into(&mut rep.formatted_output);
    Ok(rep)
}

fn execute_memory_persona(
    file: &str,
    set: Option<String>,
    base_dir: &Path,
    vdir: &Path,
    dirs: (&Path, &Path, &Path),
) -> Result<MemoryCommandReport> {
    let filename = resolve_persona_filename(file)?;
    std::fs::create_dir_all(base_dir).map_err(Error::Io)?;
    let target_path = base_dir.join(filename);
    let (content, formatted) = if let Some(raw_set) = set {
        let sanitized = flm_agent::prompt_zones::sanitize_markdown_memory_block(&raw_set);
        std::fs::write(&target_path, sanitized.as_bytes()).map_err(Error::Io)?;
        (sanitized.clone(), sanitized)
    } else if target_path.is_file() {
        let raw = std::fs::read_to_string(&target_path).map_err(Error::Io)?;
        (raw.clone(), raw)
    } else {
        (
            String::new(),
            format!(
                "Persona file `{filename}` is not set (`{}` does not exist).",
                target_path.display()
            ),
        )
    };
    let store = open_vault_memory_store(vdir);
    let mut rep = MemoryCommandReport::base("persona", formatted, &store, dirs);
    rep.key = Some(filename.to_owned());
    rep.value = Some(content.clone());
    rep.persona_file = Some(target_path);
    rep.persona_content = Some(content);
    Ok(rep)
}

fn execute_memory_search(
    query: &str,
    limit: usize,
    vdir: &Path,
    dirs: (&Path, &Path, &Path),
) -> Result<MemoryCommandReport> {
    let store = open_vault_memory_store(vdir);
    let hits = store.search(query, limit);
    let mut out = String::new();
    writeln!(out, "Search hits for `{query}` ({}):", hits.len()).map_err(fmt_err)?;
    for (idx, h) in hits.iter().enumerate() {
        let rank = idx + 1;
        let (k, rrf, bm25, desc) = (&h.key, h.rrf_score, h.bm25_score, &h.description);
        writeln!(out, "{rank}. {k} (rrf={rrf:.4}, bm25={bm25:.4}) — {desc}").map_err(fmt_err)?;
    }
    let mut rep = MemoryCommandReport::base("search", out.trim_end().to_owned(), &store, dirs);
    rep.search_hits = hits;
    Ok(rep)
}

/// Executes a `flm memory` subcommand against `workdir` (`L138.H.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if topic keys or persona selectors are invalid, a requested
/// topic does not exist, or filesystem I/O fails.
pub fn execute_memory_command(args: &MemoryCliArgs, workdir: &Path) -> Result<MemoryCommandReport> {
    let base_dir = resolve_memory_base_dir(workdir, args.global);
    let vdir = base_dir.join(MEMORY_TOPICS_DIRNAME);
    let dirs = (vdir.as_path(), workdir, base_dir.as_path());
    match args.command.clone().unwrap_or(MemorySubcommand::List) {
        MemorySubcommand::List => execute_memory_list(&vdir, dirs),
        MemorySubcommand::Get { key } => {
            let slug = normalize_topic_slug(&key)?;
            let store = open_vault_memory_store(&vdir);
            let Some(val) = store.get(&slug) else {
                return Err(Error::Config(format!(
                    "memory topic `{slug}` not found in `{}`",
                    vdir.display()
                )));
            };
            let body = val.as_str().map_or_else(
                || serde_json::Value::from(val.clone()).to_string(),
                str::to_owned,
            );
            let mut rep = MemoryCommandReport::base("get", body.clone(), &store, dirs);
            rep.key = Some(slug.clone());
            rep.value = Some(body);
            rep.frontmatter = store.topic_frontmatter(&slug);
            rep.topic_path = Some(vdir.join(format!("{slug}.md")));
            Ok(rep)
        }
        MemorySubcommand::Put {
            key,
            value,
            description,
            tags,
        } => {
            let slug = normalize_topic_slug(&key)?;
            let topic_path = vdir.join(format!("{slug}.md"));
            if let Some(parent) = topic_path.parent() {
                std::fs::create_dir_all(parent).map_err(Error::Io)?;
            }
            let store = open_vault_memory_store(&vdir);
            let tags_slice = (!tags.is_empty()).then_some(tags.as_slice());
            let val_text = MemoryValue::Text(value.clone());
            let prev_entry = store.put_with_metadata(
                slug.clone(),
                val_text,
                description.as_deref(),
                tags_slice,
                None,
            );
            tracing::trace!(had_previous = prev_entry.is_some(), "stored memory entry");
            let msg = format!(
                "Stored memory topic `{slug}` at `{}`.",
                topic_path.display()
            );
            let mut rep = MemoryCommandReport::base("put", msg, &store, dirs);
            rep.key = Some(slug.clone());
            rep.value = Some(value);
            rep.frontmatter = store.topic_frontmatter(&slug);
            rep.topic_path = Some(topic_path);
            Ok(rep)
        }
        MemorySubcommand::Delete { key } => {
            let slug = normalize_topic_slug(&key)?;
            let store = open_vault_memory_store(&vdir);
            let topic_path = vdir.join(format!("{slug}.md"));
            let in_store = store.remove(&slug).is_some();
            let on_disk = if topic_path.is_file() {
                std::fs::remove_file(&topic_path).map_err(Error::Io)?;
                true
            } else {
                false
            };
            if !in_store && !on_disk {
                return Err(Error::Config(format!(
                    "memory topic `{slug}` not found in `{}`",
                    vdir.display()
                )));
            }
            let msg = format!("Deleted memory topic `{slug}`.");
            let mut rep = MemoryCommandReport::base("delete", msg, &store, dirs);
            rep.key = Some(slug);
            rep.topic_path = Some(topic_path);
            rep.deleted = true;
            Ok(rep)
        }
        MemorySubcommand::Search { query, limit } => {
            execute_memory_search(&query, limit, &vdir, dirs)
        }
        MemorySubcommand::Persona { file, set } => {
            execute_memory_persona(&file, set, &base_dir, &vdir, dirs)
        }
    }
}

/// Runs `flm memory` and prints human or JSON output (`L138.H.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if [`execute_memory_command`] fails.
pub fn run_memory_cmd(args: &MemoryCliArgs, json_output: bool) -> Result<MemoryCommandReport> {
    let rep = execute_memory_command(args, &resolve_workdir_or_current(args.workdir.as_deref()))?;
    let text = rep.formatted_output.clone();
    Ok(emit_report(rep, &text, json_output))
}

/// CLI arguments for `flm node` (`L138.H.1`).
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct NodeCliArgs {
    /// Optional workspace root directory override.
    #[arg(long, global = true)]
    pub workdir: Option<PathBuf>,
    /// Subcommand to execute (`list`, `pair`, `remove`, `uri`).
    #[command(subcommand)]
    pub command: Option<NodeSubcommand>,
}

/// Subcommands for `flm node` (`L138.H.1`).
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum NodeSubcommand {
    /// Lists all paired `flm-node://pair` Streamable HTTP MCP mesh peers.
    #[command(visible_alias = "ls")]
    List,
    /// Pairs a new mesh node from an `flm-node://pair?...` (or `flm://node?...`) URI.
    Pair {
        /// `flm-node://pair?...` (or `flm://node?...`) pairing URI.
        uri: String,
    },
    /// Unpairs and removes a mesh node by slug or server ID.
    #[command(visible_alias = "rm", visible_alias = "unpair")]
    Remove {
        /// Node slug or `mcp.json` server ID.
        slug_or_id: String,
    },
    /// Generates an `flm-node://pair?...` pairing URI for an endpoint and bearer token.
    Uri {
        /// Streamable HTTP MCP endpoint URL.
        #[arg(long, default_value = DEFAULT_MESH_NODE_ENDPOINT)]
        endpoint: String,
        /// Bearer authentication token.
        #[arg(long)]
        token: String,
        /// Human-readable node name.
        #[arg(long)]
        name: String,
        /// Optional TLS/key fingerprint.
        #[arg(long)]
        fingerprint: Option<String>,
    },
}

/// Structured report returned by [`execute_node_command`] (`L138.H.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeCommandReport {
    /// Executed subcommand name (`"list"`, `"pair"`, `"remove"`, `"uri"`).
    pub action: String,
    /// Human-readable formatted output.
    pub formatted_output: String,
    /// Path to `mcp.json`.
    pub mcp_json_path: PathBuf,
    /// Currently paired mesh nodes.
    pub nodes: Vec<PairedMeshNodeSummary>,
    /// Newly paired node summary for `pair`.
    pub paired_node: Option<PairedMeshNodeSummary>,
    /// Removed server ID for `remove`.
    pub removed_node_id: Option<String>,
    /// Generated `flm://node?...` URI for `uri`.
    pub generated_uri: Option<String>,
}

impl NodeCommandReport {
    fn base(act: &str, out: String, mcp_json_path: PathBuf, cfg: &McpConfig) -> Self {
        Self {
            action: act.to_owned(),
            formatted_output: out,
            mcp_json_path,
            nodes: list_paired_mesh_nodes(cfg),
            paired_node: None,
            removed_node_id: None,
            generated_uri: None,
        }
    }
}

fn load_workspace_mcp_config(workdir: &Path) -> Result<(PathBuf, McpConfig)> {
    let mcp_path = workdir.join(MCP_JSON_FILENAME);
    for candidate in [
        mcp_path.clone(),
        workdir.join(FLM_DIR_NAME).join(MCP_JSON_FILENAME),
    ] {
        if candidate.is_file() {
            let raw = std::fs::read_to_string(&candidate).map_err(Error::Io)?;
            let mut cfg = McpConfig::default();
            if !raw.trim().is_empty() {
                let imported = cfg
                    .import_mcp_json(&raw)
                    .map_err(|e| Error::Config(e.to_string()))?;
                tracing::trace!(?imported, "imported existing mcp.json entries");
            }
            return Ok((candidate, cfg));
        }
    }
    let has_toml = workdir.join(FLM_DIR_NAME).join(CONFIG_FILE_NAME).is_file()
        || workdir.join(CONFIG_FILE_NAME).is_file();
    if has_toml && let Ok(loaded) = ConfigLoader::new().with_workdir(workdir).load() {
        return Ok((mcp_path, loaded.config.mcp));
    }
    Ok((mcp_path, McpConfig::default()))
}

fn save_workspace_mcp_config(mcp_path: &Path, mcp_cfg: &McpConfig) -> Result<()> {
    if let Some(parent) = mcp_path.parent() {
        std::fs::create_dir_all(parent).map_err(Error::Io)?;
    }
    let exported = mcp_cfg
        .export_mcp_json()
        .map_err(|e| Error::Config(e.to_string()))?;
    std::fs::write(mcp_path, exported.as_bytes()).map_err(Error::Io)
}

/// Executes a `flm node` subcommand against `workdir` (`L138.H.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `mcp.json` loading or saving fails, a pairing URI is invalid,
/// or a removed node is not found.
pub fn execute_node_command(args: &NodeCliArgs, workdir: &Path) -> Result<NodeCommandReport> {
    let (mcp_path, mut mcp_cfg) = load_workspace_mcp_config(workdir)?;
    match args.command.clone().unwrap_or(NodeSubcommand::List) {
        NodeSubcommand::List => {
            let mut rep = NodeCommandReport::base("list", String::new(), mcp_path, &mcp_cfg);
            let mut out = String::new();
            writeln!(out, "Paired mesh nodes ({}):", rep.nodes.len()).map_err(fmt_err)?;
            for n in &rep.nodes {
                let (slug, sid, ep, tc) = (
                    &n.node_slug,
                    &n.server_id,
                    &n.endpoint,
                    n.exposed_tools.len(),
                );
                writeln!(out, "- {slug} ({sid}) -> {ep} [{tc} tool(s)]").map_err(fmt_err)?;
            }
            out.trim_end().clone_into(&mut rep.formatted_output);
            Ok(rep)
        }
        NodeSubcommand::Pair { uri } => {
            let paired = pair_mesh_node_uri(&mut mcp_cfg, &uri).map_err(Error::Config)?;
            save_workspace_mcp_config(&mcp_path, &mcp_cfg)?;
            if let Err(err) =
                crate::cmd::cluster::execute_pair_command(&crate::cmd::cluster::PairCliArgs {
                    uri: uri.clone(),
                    roles: None,
                    workdir: Some(workdir.to_path_buf()),
                })
            {
                tracing::debug!(error = %err, "Failed syncing flm node pair to workspace agent.toml");
            }
            let (slug, sid, ep, pdisp) = (
                &paired.node_slug,
                &paired.server_id,
                &paired.endpoint,
                mcp_path.display(),
            );
            let msg =
                format!("Paired mesh node `{slug}` (`{sid}`) at `{ep}` and saved to `{pdisp}`.");
            let mut rep = NodeCommandReport::base("pair", msg, mcp_path, &mcp_cfg);
            rep.paired_node = Some(paired);
            Ok(rep)
        }
        NodeSubcommand::Remove { slug_or_id } => {
            let pdisp = mcp_path.display();
            if !remove_paired_mesh_node(&mut mcp_cfg, &slug_or_id) {
                return Err(Error::Config(format!(
                    "paired mesh node `{slug_or_id}` not found in `{pdisp}`"
                )));
            }
            save_workspace_mcp_config(&mcp_path, &mcp_cfg)?;
            if let Err(err) =
                crate::cmd::cluster::execute_cluster_command(&crate::cmd::cluster::ClusterCliArgs {
                    command: Some(crate::cmd::cluster::ClusterSubcommand::Remove {
                        name: slug_or_id.trim_start_matches("node_").to_owned(),
                    }),
                    workdir: Some(workdir.to_path_buf()),
                })
            {
                tracing::debug!(error = %err, "Peer was not present in agent.toml during flm node remove");
            }
            let msg = format!(
                "Removed paired mesh node `{slug_or_id}` from `{}`.",
                mcp_path.display()
            );
            let mut rep = NodeCommandReport::base("remove", msg, mcp_path, &mcp_cfg);
            rep.removed_node_id = Some(slug_or_id);
            Ok(rep)
        }
        NodeSubcommand::Uri {
            endpoint,
            token,
            name,
            fingerprint,
        } => {
            let uri = generate_mesh_pairing_uri(&name, &endpoint, &token, fingerprint.as_deref())
                .map_err(Error::Config)?;
            let mut rep = NodeCommandReport::base("uri", uri.clone(), mcp_path, &mcp_cfg);
            rep.generated_uri = Some(uri);
            Ok(rep)
        }
    }
}

/// Runs `flm node` and prints human or JSON output (`L138.H.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if [`execute_node_command`] fails.
pub fn run_node_cmd(args: &NodeCliArgs, json_output: bool) -> Result<NodeCommandReport> {
    let rep = execute_node_command(args, &resolve_workdir_or_current(args.workdir.as_deref()))?;
    let text = rep.formatted_output.clone();
    Ok(emit_report(rep, &text, json_output))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_topic_slug_rejects_backslash_traversal_and_dot_segments() {
        assert_eq!(
            normalize_topic_slug("coding_style").expect("valid slug"),
            "coding_style"
        );
        assert_eq!(
            normalize_topic_slug("notes/rust.md").expect("valid nested slug"),
            "notes/rust"
        );
        let from_backslash = normalize_topic_slug("\\tmp\\target")
            .expect("leading backslash trimmed after normalize");
        assert_eq!(from_backslash, "tmp/target");
        assert!(
            !from_backslash.starts_with('/'),
            "normalized slug must never start with '/'"
        );

        for invalid in [
            "",
            "/",
            "\\",
            ".md",
            ".hidden",
            "sub/.hidden",
            "sub\\.hidden",
            "../escape",
            "..\\escape",
            "sub/../escape",
            "sub\\..\\escape",
            "sub/./file",
            "sub//empty",
        ] {
            let res = normalize_topic_slug(invalid);
            assert!(
                res.is_err(),
                "expected invalid topic slug `{invalid}` to be rejected, got {res:?}"
            );
        }
    }

    #[test]
    fn test_load_workspace_mcp_config_returns_dot_flm_candidate_path() -> Result<()> {
        let tmp = tempfile::tempdir().map_err(Error::Io)?;
        let dot_flm = tmp.path().join(FLM_DIR_NAME);
        std::fs::create_dir_all(&dot_flm).map_err(Error::Io)?;
        let candidate = dot_flm.join(MCP_JSON_FILENAME);
        std::fs::write(&candidate, r#"{"mcpServers":{}}"#).map_err(Error::Io)?;

        let (loaded_path, _cfg) = load_workspace_mcp_config(tmp.path())?;
        assert_eq!(loaded_path, candidate);
        Ok(())
    }
}
