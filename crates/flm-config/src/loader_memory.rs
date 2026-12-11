#![forbid(unsafe_code)]
//! Personal-assistant Markdown persona (`SOUL.md`, `USER.md`), pinned core memory (`MEMORY.md`),
//! and YAML-frontmatter topic vault (`memory/<slug>.md`) discovery (`L138.A.1`).

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{security::expand_tilde, store::XDG_CONFIG_HOME_VAR};

/// Canonical filename for the agent persona & tone instructions (`SOUL.md`).
pub const SOUL_MD_FILENAME: &str = "SOUL.md";
/// Canonical filename for the user profile & preferences (`USER.md`).
pub const USER_MD_FILENAME: &str = "USER.md";
/// Canonical filename for pinned core memory (`MEMORY.md`).
pub const MEMORY_MD_FILENAME: &str = "MEMORY.md";
/// Canonical subdirectory name for topic memory Markdown files (`memory`).
pub const MEMORY_TOPICS_DIRNAME: &str = "memory";

/// Metadata for a single discovered topic Markdown file in `.flm/memory/*.md` or `~/.config/flm/memory/*.md` (`L138.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredMemoryTopic {
    /// Topic slug relative to the `memory/` directory without `.md` extension (e.g. `"rust-style"` or `"topics/rust-style"`).
    pub slug: String,
    /// Config- or workspace-relative path (e.g. `".flm/memory/rust-style.md"`).
    pub relative_path: String,
    /// Concise topic description parsed from YAML frontmatter `description:` or first `# Heading` fallback.
    pub description: String,
    /// Topic tags parsed from YAML frontmatter `tags:`.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional ISO-8601 timestamp or date string parsed from YAML frontmatter `updated_at:`.
    #[serde(default)]
    pub updated_at: Option<String>,
    /// Resolved filesystem path to the Markdown file.
    pub path: PathBuf,
}

/// Parsed YAML frontmatter metadata for a memory topic Markdown file (`L138.A.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedMemoryFrontmatter {
    /// One-line description from frontmatter `description:` or heading fallback.
    pub description: String,
    /// Optional tags list from frontmatter `tags:`.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional last-updated timestamp from frontmatter `updated_at:`.
    #[serde(default)]
    pub updated_at: Option<String>,
}

/// Splits optional YAML frontmatter (`--- ... ---`) from a Markdown document body.
#[must_use]
pub fn split_frontmatter(text: &str) -> (BTreeMap<String, String>, &str) {
    let mut meta = BTreeMap::new();
    let trimmed = text.trim_start_matches('\u{feff}').trim_start();
    if let Some(after_open) = trimmed.strip_prefix("---")
        && let Some(end_idx) = after_open.find("\n---")
    {
        let header = &after_open[..end_idx];
        let rest = &after_open[end_idx + 4..];
        let body = rest
            .strip_prefix("\r\n")
            .or_else(|| rest.strip_prefix('\n'))
            .unwrap_or(rest);
        let mut current_list_key: Option<String> = None;
        let mut current_list_items: Vec<String> = Vec::new();
        for line in header.lines() {
            let trimmed_line = line.trim();
            if trimmed_line.is_empty() || trimmed_line.starts_with('#') {
                continue;
            }
            if let Some(item) = trimmed_line.strip_prefix("- ")
                && let Some(ref key) = current_list_key
            {
                let clean_item = item.trim().trim_matches('"').trim_matches('\'').to_owned();
                if !clean_item.is_empty() {
                    current_list_items.push(clean_item);
                }
                meta.insert(key.clone(), current_list_items.join(", "));
                continue;
            }
            current_list_key = None;
            current_list_items.clear();
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_owned();
                let val = v.trim().trim_matches('"').trim_matches('\'').to_owned();
                if !key.is_empty() {
                    if val.is_empty() {
                        current_list_key = Some(key);
                    } else {
                        meta.insert(key, val);
                    }
                }
            }
        }
        return (meta, body);
    }
    (meta, text)
}

/// Parses a bracketed or comma-separated list (`[a, b]` or `a, b`) into a `Vec<String>`.
#[must_use]
pub fn parse_csv_list(raw: &str) -> Vec<String> {
    raw.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|s| s.trim().trim_matches('"').trim_matches('\'').to_owned())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Parses a memory topic Markdown document into its [`ParsedMemoryFrontmatter`] and trimmed body (`L138.A.1`).
///
/// Falls back to the first `# Heading` (or first non-empty line, or `fallback_slug`) when `description:` is omitted.
#[must_use]
pub fn parse_memory_topic_markdown(
    markdown: &str,
    fallback_slug: &str,
) -> (ParsedMemoryFrontmatter, String) {
    let (meta, body) = split_frontmatter(markdown);
    let trimmed_body = body.trim().to_owned();
    let description = meta
        .get("description")
        .map(|d| d.trim().to_owned())
        .filter(|d| !d.is_empty())
        .or_else(|| extract_first_heading_or_line(&trimmed_body))
        .unwrap_or_else(|| fallback_slug.to_owned());
    let tags = meta
        .get("tags")
        .map_or_else(Vec::new, |raw_tags| parse_csv_list(raw_tags));
    let updated_at = meta
        .get("updated_at")
        .or_else(|| meta.get("updatedAt"))
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    (
        ParsedMemoryFrontmatter {
            description,
            tags,
            updated_at,
        },
        trimmed_body,
    )
}

fn extract_first_heading_or_line(body: &str) -> Option<String> {
    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(heading) = trimmed.strip_prefix('#') {
            let clean = heading.trim_start_matches('#').trim();
            if !clean.is_empty() {
                return Some(clean.to_owned());
            }
        }
    }
    for line in body.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.chars().take(120).collect());
        }
    }
    None
}

/// Returns the default global configuration directories (`~/.config/flm` and `~/.config/ferrislm`,
/// honoring `XDG_CONFIG_HOME` when set).
#[must_use]
pub fn default_global_flm_config_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(xdg_os) = std::env::var_os(XDG_CONFIG_HOME_VAR) {
        let xdg = xdg_os.to_string_lossy();
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            let base = PathBuf::from(trimmed);
            dirs.push(base.join("ferrislm"));
            dirs.push(base.join("flm"));
        }
    }
    let home_ferrislm = expand_tilde(Path::new("~/.config/ferrislm"));
    if !dirs.contains(&home_ferrislm) {
        dirs.push(home_ferrislm);
    }
    let home_flm = expand_tilde(Path::new("~/.config/flm"));
    if !dirs.contains(&home_flm) {
        dirs.push(home_flm);
    }
    dirs
}

fn append_markdown_layer(slot: &mut Option<String>, text: String) {
    match slot {
        Some(existing) => {
            if !existing.contains(&text) {
                existing.push_str("\n\n");
                existing.push_str(&text);
            }
        }
        None => *slot = Some(text),
    }
}

pub(crate) fn collect_ext_files(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut found: Vec<PathBuf> = entries
        .filter_map(|e| match e {
            Ok(entry) => {
                let path = entry.path();
                if path.is_file()
                    && path
                        .extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.eq_ignore_ascii_case(ext))
                {
                    Some(path)
                } else {
                    None
                }
            }
            Err(err) => {
                tracing::debug!("read_dir entry failed in {}: {err}", dir.display());
                None
            }
        })
        .collect();
    found.sort();
    for p in found {
        if !out.contains(&p) {
            out.push(p);
        }
    }
}

pub(crate) fn discover_persona_and_memory_in_dir(
    config_dir: &Path,
    relative_prefix: &str,
    soul_md: &mut Option<String>,
    user_md: &mut Option<String>,
    memory_md: &mut Option<String>,
    memory_topics: &mut Vec<DiscoveredMemoryTopic>,
) {
    if !config_dir.is_dir() {
        return;
    }
    if let Some(text) = read_non_empty_markdown(&config_dir.join(SOUL_MD_FILENAME)) {
        append_markdown_layer(soul_md, text);
    }
    if let Some(text) = read_non_empty_markdown(&config_dir.join(USER_MD_FILENAME)) {
        append_markdown_layer(user_md, text);
    }
    if let Some(text) = read_non_empty_markdown(&config_dir.join(MEMORY_MD_FILENAME)) {
        append_markdown_layer(memory_md, text);
    }
    let memory_dir = config_dir.join(MEMORY_TOPICS_DIRNAME);
    if !relative_prefix.is_empty() && memory_dir.is_dir() {
        let topic_prefix = format!("{relative_prefix}/{MEMORY_TOPICS_DIRNAME}");
        collect_memory_topics_recursive(&memory_dir, &memory_dir, &topic_prefix, 0, memory_topics);
        memory_topics.sort_by(|a, b| a.slug.cmp(&b.slug));
    }
}

const MAX_MEMORY_TOPIC_SCAN_DEPTH: usize = 3;
const MAX_DISCOVERED_MEMORY_TOPICS: usize = 256;

fn read_non_empty_markdown(path: &Path) -> Option<String> {
    if !path.is_file() {
        return None;
    }
    match fs::read_to_string(path) {
        Ok(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_owned())
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, path = %path.display(), "Skipping unreadable markdown file");
            None
        }
    }
}

fn collect_memory_topics_recursive(
    root_memory_dir: &Path,
    current_dir: &Path,
    relative_prefix: &str,
    depth: usize,
    out: &mut Vec<DiscoveredMemoryTopic>,
) {
    if depth > MAX_MEMORY_TOPIC_SCAN_DEPTH || out.len() >= MAX_DISCOVERED_MEMORY_TOPICS {
        return;
    }
    let Ok(entries) = fs::read_dir(current_dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|e| match e {
            Ok(entry) => {
                if entry.file_type().is_ok_and(|ft| ft.is_symlink()) {
                    return None;
                }
                Some(entry.path())
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    dir = %current_dir.display(),
                    "read_dir entry failed while scanning memory topics"
                );
                None
            }
        })
        .collect();
    paths.sort();

    for path in paths {
        if out.len() >= MAX_DISCOVERED_MEMORY_TOPICS {
            break;
        }
        if path.is_dir() {
            collect_memory_topics_recursive(
                root_memory_dir,
                &path,
                relative_prefix,
                depth + 1,
                out,
            );
        } else if path.is_file()
            && path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("md"))
        {
            let Ok(rel_inside_mem) = path.strip_prefix(root_memory_dir) else {
                continue;
            };
            let rel_norm = rel_inside_mem.to_string_lossy().replace('\\', "/");
            let slug = rel_norm
                .strip_suffix(".md")
                .or_else(|| rel_norm.strip_suffix(".MD"))
                .unwrap_or(&rel_norm)
                .to_owned();
            if slug.is_empty() {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&path) else {
                continue;
            };
            let (frontmatter, _) = parse_memory_topic_markdown(&raw, &slug);
            let relative_path = format!("{relative_prefix}/{rel_norm}");
            let topic = DiscoveredMemoryTopic {
                slug: slug.clone(),
                relative_path,
                description: frontmatter.description,
                tags: frontmatter.tags,
                updated_at: frontmatter.updated_at,
                path,
            };
            if let Some(existing) = out.iter_mut().find(|t| t.slug == slug) {
                *existing = topic;
            } else {
                out.push(topic);
            }
        }
    }
}
