//! Checkpoint chat template source discovery, validation, and tool specifications (`L149.D.2`).

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        LazyLock, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::chat_template::{ChatTemplate, MdTmplChatTemplate, dialects::model_types, markers};
pub use crate::chat_template_tool_spec::*;

/// Filesystem read counter for template sources (`Track L153.A.5`).
pub static TEMPLATE_SOURCE_FS_READS: AtomicU64 = AtomicU64::new(0);

/// Prompt template render counter (`Track L153.A.5`).
pub static PROMPT_RENDER_COUNT: AtomicU64 = AtomicU64::new(0);

static TEMPLATE_FS_CACHE: LazyLock<Mutex<HashMap<PathBuf, String>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Reads a template source file with in-memory caching and telemetry counting (`L153.A.5`).
///
/// # Errors
///
/// Returns an [`std::io::Error`] if the file cannot be read from disk.
pub fn read_template_file_cached(path: &Path) -> std::io::Result<String> {
    {
        let cache = TEMPLATE_FS_CACHE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(content) = cache.get(path) {
            return Ok(content.clone());
        }
    }
    TEMPLATE_SOURCE_FS_READS.fetch_add(1, Ordering::SeqCst);
    let content = std::fs::read_to_string(path)?;
    TEMPLATE_FS_CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(path.to_path_buf(), content.clone());
    Ok(content)
}

/// Returns the total filesystem reads for template sources (`L153.A.5`).
#[must_use]
pub fn template_source_fs_reads_total() -> u64 {
    TEMPLATE_SOURCE_FS_READS.load(Ordering::SeqCst)
}

/// Resets the filesystem reads counter for template sources to zero (`L153.A.5`).
pub fn reset_template_source_fs_reads_total() {
    TEMPLATE_SOURCE_FS_READS.store(0, Ordering::SeqCst);
}

/// Returns the total prompt template renders (`L153.A.5`).
#[must_use]
pub fn prompt_render_count_total() -> u64 {
    PROMPT_RENDER_COUNT.load(Ordering::SeqCst)
}

/// Resets the prompt template render counter to zero (`L153.A.5`).
pub fn reset_prompt_render_count_total() {
    PROMPT_RENDER_COUNT.store(0, Ordering::SeqCst);
}

/// Clears the in-memory template filesystem cache (`L153.A.5`).
pub fn clear_template_fs_cache() {
    let mut cache = TEMPLATE_FS_CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.clear();
    drop(cache);
    crate::gguf_vocab::clear_gguf_chat_template_cache();
}

/// Records a prompt template render occurrence (`L153.A.5`).
pub fn record_prompt_render() {
    PROMPT_RENDER_COUNT.fetch_add(1, Ordering::SeqCst);
}

/// Preloads template sources from a model directory into the cache at mount time (`L153.A.5`).
pub fn preload_template_sources_at_mount(dir: &Path) {
    for filename in &[
        CHAT_TEMPLATE_TMPL_MD_FILENAME,
        CHAT_TEMPLATE_JINJA_FILENAME,
        CHAT_TEMPLATE_GOTMPL_FILENAME,
        TEMPLATE_GOTMPL_FILENAME,
        TOKENIZER_CONFIG_JSON_FILENAME,
        CONFIG_JSON_FILENAME,
    ] {
        let p = dir.join(filename);
        if p.is_file() {
            match std::fs::read_to_string(&p) {
                Ok(content) => {
                    let mut cache = TEMPLATE_FS_CACHE
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    cache.insert(p, content);
                }
                Err(err) => {
                    tracing::debug!(path = %p.display(), error = %err, "Failed preloading template file at mount");
                }
            }
        }
    }
}

const CHAT_TEMPLATE_JINJA_FILENAME: &str = "chat_template.jinja";
const CHAT_TEMPLATE_TMPL_MD_FILENAME: &str = "chat_template.tmpl.md";
const CHAT_TEMPLATE_GOTMPL_FILENAME: &str = "chat_template.gotmpl";
const TEMPLATE_GOTMPL_FILENAME: &str = "template.gotmpl";
const TOKENIZER_CONFIG_JSON_FILENAME: &str = "tokenizer_config.json";
const CONFIG_JSON_FILENAME: &str = "config.json";
const CHAT_TEMPLATE_JSON_KEY: &str = "chat_template";
const TEMPLATE_JSON_KEY: &str = "template";
const MODEL_TYPE_JSON_KEY: &str = "model_type";
const TEXT_CONFIG_JSON_KEY: &str = "text_config";
const ARCHITECTURES_JSON_KEY: &str = "architectures";
const ARCH_HINT_FLM: &str = "FlmForCausalLM";
const ARCH_HINT_BAILING_MOE: &str = "BailingMoe";
const ARCH_HINT_LLAMA: &str = "LlamaForCausalLM";
const ARCH_HINT_QWEN3_5_MOE: &str = "Qwen3_5Moe";
const ARCH_HINT_GEMMA4: &str = "Gemma4";
const ARCH_HINT_GEMMA3: &str = "Gemma3";
const ARCH_HINT_GEMMA2: &str = "Gemma2";
const ARCH_HINT_GEMMA_FOR: &str = "GemmaFor";
const ARCH_HINT_GLM4: &str = "Glm4";
const ARCH_HINT_GLM5: &str = "Glm5";
const ARCH_HINT_CHATGLM: &str = "ChatGLM";
const ARCH_HINT_PHI4: &str = "Phi4";
const ARCH_HINT_PHI3: &str = "Phi3";
const ARCH_HINT_PHIMOE: &str = "PhiMoE";
const ARCH_HINT_KIMI: &str = "Kimi";
const ARCH_HINT_MOONSHOT: &str = "Moonshot";
const ARCH_HINT_GIGACHAT4: &str = "GigaChat4";
const ARCH_HINT_INKLING2: &str = "Inkling2";
const ARCH_HINT_GPT_OSS: &str = "GptOss";
const JINJA_THINK_OPEN: &str = "<think>";
const JINJA_MINISTRAL_THINK_OPEN: &str = "[THINK]";
const JINJA_THINK_PIPE_OPEN: &str = "<|think|>";
const JINJA_CHANNEL_PIPE_OPEN: &str = "<|channel|>";
const JINJA_GEMMA4_THOUGHT_TAG: &str = "<|thought>";
const JINJA_GEMMA4_CHANNEL_THOUGHT: &str = "<|channel>thought";
const JINJA_ENABLE_THINKING_KEY: &str = "enable_thinking";
const JINJA_REASONING_CONTENT_KEY: &str = "reasoning_content";
const OLLAMA_THINKING_KEY: &str = "Thinking";
const JINJA_ENABLE_THINKING_IS_TRUE: &str = "enable_thinking is true";
const JINJA_ENABLE_THINKING_EQ_TRUE: &str = "enable_thinking == true";
const JINJA_THINKING_OPTION_ON_SINGLE: &str = "thinking_option == 'on'";
const JINJA_THINKING_OPTION_ON_DOUBLE: &str = "thinking_option == \"on\"";
const JINJA_ELIF_THINKING_OPTION_OFF_SINGLE: &str = "elif thinking_option == 'off'";
const JINJA_ELIF_THINKING_OPTION_OFF_DOUBLE: &str = "elif thinking_option == \"off\"";
const JINJA_ENABLE_THINKING_DEFINED_OPT_IN: &str = "enable_thinking is defined and enable_thinking";
const JINJA_OPT_OUT_SUFFIXES: &[&str] = &["is false", "== false", "is not false", "!= false"];
const JINJA_KW_FOR: &str = "for";
const JINJA_KW_ENDFOR: &str = "endfor";
const JINJA_KW_SLASH_FOR: &str = "/for";
const JINJA_KW_IF: &str = "if";
const JINJA_KW_ELIF: &str = "elif";
const JINJA_KW_ELSE: &str = "else";
const JINJA_KW_ENDIF: &str = "endif";
const JINJA_KW_SLASH_IF: &str = "/if";
const JINJA_KW_MACRO: &str = "macro";
const JINJA_KW_ENDMACRO: &str = "endmacro";
const JINJA_KW_SLASH_MACRO: &str = "/macro";
const JINJA_KW_SET: &str = "set";
const JINJA_KW_ENDSET: &str = "endset";
const JINJA_KW_FILTER: &str = "filter";
const JINJA_KW_ENDFILTER: &str = "endfilter";
const JINJA_KW_WITH: &str = "with";
const JINJA_KW_ENDWITH: &str = "endwith";
const JINJA_KW_RAW: &str = "raw";
const JINJA_KW_ENDRAW: &str = "endraw";
const JINJA_KW_BLOCK: &str = "block";
const JINJA_KW_ENDBLOCK: &str = "endblock";
const JINJA_KW_CALL: &str = "call";
const JINJA_KW_ENDCALL: &str = "endcall";
const JINJA_KW_GENERATION: &str = "generation";
const JINJA_KW_ENDGENERATION: &str = "endgeneration";
const JINJA_KW_DO: &str = "do";
const JINJA_KW_BREAK: &str = "break";
const JINJA_KW_CONTINUE: &str = "continue";

fn has_opt_in_enable_thinking_defined(jinja: &str) -> bool {
    let mut rest = jinja;
    while let Some(idx) = rest.find(JINJA_ENABLE_THINKING_DEFINED_OPT_IN) {
        let next = idx.saturating_add(JINJA_ENABLE_THINKING_DEFINED_OPT_IN.len());
        let Some(after_raw) = rest.get(next..) else {
            break;
        };
        let after = after_raw.trim_start();
        if !JINJA_OPT_OUT_SUFFIXES.iter().any(|s| after.starts_with(s)) {
            return true;
        }
        rest = after;
    }
    false
}

/// Validates that a Jinja chat template string is non-empty and has balanced `{# ... #}`,
/// `{% ... %}`, and `{{ ... }}` tags and control-flow blocks (`L149.D.2`).
///
/// # Errors
///
/// Returns a human-readable reason string if syntax validation fails.
pub fn validate_jinja_template_syntax(src: &str) -> Result<(), String> {
    if src.trim().is_empty() {
        return Err("chat_template is empty".to_owned());
    }
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut blocks: Vec<&'static str> = Vec::new();

    while i < n {
        let tail = bytes.get(i..).unwrap_or(&[]);
        if tail.starts_with(b"{#") {
            let after_open = src.get(i + 2..).unwrap_or("");
            let Some(rel_end) = after_open.find("#}") else {
                return Err("unclosed '{#' comment in chat_template".to_owned());
            };
            i += 2 + rel_end + 2;
        } else if tail.starts_with(b"{%") || tail.starts_with(b"{{") {
            let is_stmt = tail.starts_with(b"{%");
            let open_delim = if is_stmt { "{%" } else { "{{" };
            let close_bytes: &[u8] = if is_stmt { b"%}" } else { b"}}" };
            let close_delim = if is_stmt { "%}" } else { "}}" };
            let close_idx = find_jinja_tag_close(bytes, i + 2, open_delim, close_bytes)?;
            let inner = src
                .get(i + 2..close_idx)
                .unwrap_or("")
                .trim()
                .trim_start_matches('-')
                .trim_end_matches('-')
                .trim();
            if inner.is_empty() {
                return Err(format!(
                    "empty '{open_delim} {close_delim}' tag in chat_template"
                ));
            }
            if is_stmt {
                validate_jinja_stmt_keyword(inner, &mut blocks)?;
            }
            i = close_idx + 2;
        } else if tail.starts_with(b"%}") || tail.starts_with(b"#}") {
            return Err("unmatched closing Jinja delimiter in chat_template".to_owned());
        } else {
            i += 1;
        }
    }

    if let Some(unclosed) = blocks.last() {
        return Err(format!("unclosed '{unclosed}' block in chat_template"));
    }
    Ok(())
}

fn find_jinja_tag_close(
    bytes: &[u8],
    start_idx: usize,
    open_delim: &str,
    close_bytes: &[u8],
) -> Result<usize, String> {
    let mut j = start_idx;
    let mut in_quote: Option<u8> = None;
    let mut escaped = false;

    while let Some(&b) = bytes.get(j) {
        let rem = bytes.get(j..).unwrap_or(&[]);
        if let Some(q) = in_quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                in_quote = None;
            }
            j += 1;
        } else if b == b'\'' || b == b'"' {
            in_quote = Some(b);
            j += 1;
        } else if rem.starts_with(close_bytes) {
            return Ok(j);
        } else if rem.starts_with(b"{%") || rem.starts_with(b"{{") {
            return Err(format!(
                "unclosed or nested '{open_delim}' tag in chat_template"
            ));
        } else {
            j += 1;
        }
    }
    Err(format!("unclosed '{open_delim}' tag in chat_template"))
}

fn validate_jinja_stmt_keyword(inner: &str, blocks: &mut Vec<&'static str>) -> Result<(), String> {
    let kw = inner
        .split(|c: char| c.is_ascii_whitespace() || c == '(')
        .next()
        .unwrap_or("");
    match kw {
        JINJA_KW_FOR => blocks.push(JINJA_KW_FOR),
        JINJA_KW_ENDFOR | JINJA_KW_SLASH_FOR => {
            if blocks.pop() != Some(JINJA_KW_FOR) {
                return Err(format!("unmatched '{kw}' in chat_template"));
            }
        }
        JINJA_KW_IF => blocks.push(JINJA_KW_IF),
        JINJA_KW_ELIF => {
            if blocks.last().copied() != Some(JINJA_KW_IF) {
                return Err("'elif' outside 'if' block in chat_template".to_owned());
            }
        }
        JINJA_KW_ELSE => {
            if !matches!(blocks.last().copied(), Some(JINJA_KW_IF | JINJA_KW_FOR)) {
                return Err("'else' outside 'if' or 'for' block in chat_template".to_owned());
            }
        }
        JINJA_KW_ENDIF | JINJA_KW_SLASH_IF => {
            if blocks.pop() != Some(JINJA_KW_IF) {
                return Err(format!("unmatched '{kw}' in chat_template"));
            }
        }
        JINJA_KW_MACRO => blocks.push(JINJA_KW_MACRO),
        JINJA_KW_ENDMACRO | JINJA_KW_SLASH_MACRO => {
            if blocks.pop() != Some(JINJA_KW_MACRO) {
                return Err(format!("unmatched '{kw}' in chat_template"));
            }
        }
        JINJA_KW_SET
        | JINJA_KW_ENDSET
        | JINJA_KW_FILTER
        | JINJA_KW_ENDFILTER
        | JINJA_KW_WITH
        | JINJA_KW_ENDWITH
        | JINJA_KW_RAW
        | JINJA_KW_ENDRAW
        | JINJA_KW_BLOCK
        | JINJA_KW_ENDBLOCK
        | JINJA_KW_CALL
        | JINJA_KW_ENDCALL
        | JINJA_KW_GENERATION
        | JINJA_KW_ENDGENERATION
        | JINJA_KW_DO
        | JINJA_KW_BREAK
        | JINJA_KW_CONTINUE => {}
        _ => {
            return Err(format!(
                "unrecognized Jinja statement keyword '{kw}' in chat_template"
            ));
        }
    }
    Ok(())
}

/// Checkpoint evidence passed to [`crate::ChatTemplateStyle::resolve`] (`L114.C.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CheckpointTemplateSource {
    /// Optional checkpoint directory containing `chat_template.jinja` and/or `config.json`.
    pub model_dir: Option<PathBuf>,
    /// Optional in-memory `chat_template.jinja` content.
    pub chat_template_jinja: Option<String>,
    /// Optional checkpoint `model_type` string.
    pub model_type: Option<String>,
    /// Optional explicit path to a chat template file (`--chat-template-file`).
    pub chat_template_file: Option<PathBuf>,
    /// Optional in-memory `chat_template.tmpl.md` content.
    pub chat_template_tmpl_md: Option<String>,
    /// Optional in-memory Ollama Go-template content (`L143.A.3`).
    pub chat_template_ollama: Option<String>,
}

impl CheckpointTemplateSource {
    /// Construct a [`CheckpointTemplateSource`] from a checkpoint directory path (`L114.C.1`).
    #[must_use]
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Self {
        Self {
            model_dir: Some(model_dir.as_ref().to_path_buf()),
            ..Self::default()
        }
    }

    /// Construct a [`CheckpointTemplateSource`] from a `model_type` string (`L114.C.1`).
    #[must_use]
    pub fn from_model_type(model_type: impl Into<String>) -> Self {
        Self {
            model_type: Some(model_type.into()),
            ..Self::default()
        }
    }

    /// Attach an explicit `model_type` string to this source (`L114.C.1`).
    #[must_use]
    pub fn with_model_type(mut self, model_type: impl Into<String>) -> Self {
        self.model_type = Some(model_type.into());
        self
    }

    /// Attach an explicit `chat_template.jinja` string to this source (`L114.C.1`).
    #[must_use]
    pub fn with_chat_template_jinja(mut self, jinja: impl Into<String>) -> Self {
        self.chat_template_jinja = Some(jinja.into());
        self
    }

    /// Attach an explicit `--chat-template-file` path (`L143.A.1`).
    #[must_use]
    pub fn with_chat_template_file(mut self, path: impl AsRef<Path>) -> Self {
        self.chat_template_file = Some(path.as_ref().to_path_buf());
        self
    }

    /// Attach in-memory `chat_template.tmpl.md` content (`L143.A.1`).
    #[must_use]
    pub fn with_chat_template_tmpl_md(mut self, tmpl_md: impl Into<String>) -> Self {
        self.chat_template_tmpl_md = Some(tmpl_md.into());
        self
    }

    /// Attach in-memory Ollama Go-template content (`L143.A.3`).
    #[must_use]
    pub fn with_chat_template_ollama(mut self, ollama: impl Into<String>) -> Self {
        self.chat_template_ollama = Some(ollama.into());
        self
    }

    /// Returns `true` if `model_dir` contains an on-disk `chat_template.tmpl.md`,
    /// `chat_template.gotmpl`, or `template.gotmpl` file.
    #[must_use]
    pub fn has_on_disk_custom_template(&self) -> bool {
        let Some(ref dir) = self.model_dir else {
            return false;
        };
        dir.join(CHAT_TEMPLATE_TMPL_MD_FILENAME).is_file()
            || dir.join(CHAT_TEMPLATE_GOTMPL_FILENAME).is_file()
            || dir.join(TEMPLATE_GOTMPL_FILENAME).is_file()
    }

    fn try_resolved_explicit_md_tmpl(
        &self,
    ) -> Result<Option<MdTmplChatTemplate>, UnknownChatTemplate> {
        if let Some(ref path) = self.chat_template_file {
            let content = read_template_file_cached(path).map_err(|err| {
                UnknownChatTemplate::malformed(format!(
                    "failed reading chat_template_file {}: {err}",
                    path.display()
                ))
            })?;
            let tpl = MdTmplChatTemplate::compile(&content).map_err(|err| {
                UnknownChatTemplate::malformed(format!(
                    "failed compiling chat_template_file {}: {err}",
                    path.display()
                ))
            })?;
            return Ok(Some(tpl));
        }
        if let Some(ref content) = self.chat_template_tmpl_md {
            let tpl = MdTmplChatTemplate::compile(content).map_err(|err| {
                UnknownChatTemplate::malformed(format!(
                    "failed compiling chat_template.tmpl.md: {err}"
                ))
            })?;
            return Ok(Some(tpl));
        }
        if let Some(ref dir) = self.model_dir {
            let tmpl_path = dir.join(CHAT_TEMPLATE_TMPL_MD_FILENAME);
            if tmpl_path.is_file() {
                let content = read_template_file_cached(&tmpl_path).map_err(|err| {
                    UnknownChatTemplate::malformed(format!(
                        "failed reading {}: {err}",
                        tmpl_path.display()
                    ))
                })?;
                let tpl = MdTmplChatTemplate::compile(&content).map_err(|err| {
                    UnknownChatTemplate::malformed(format!(
                        "failed compiling {}: {err}",
                        tmpl_path.display()
                    ))
                })?;
                return Ok(Some(tpl));
            }
        }
        Ok(None)
    }

    fn try_resolved_ollama_md_tmpl(
        &self,
    ) -> Result<Option<MdTmplChatTemplate>, UnknownChatTemplate> {
        if let Some(ref ollama) = self.chat_template_ollama {
            let tpl = ChatTemplate::from_ollama(ollama).map_err(|err| {
                UnknownChatTemplate::malformed(format!(
                    "failed compiling chat_template_ollama: {err}"
                ))
            })?;
            return Ok(tpl.md_tmpl);
        }
        if let Some(ref dir) = self.model_dir {
            for candidate in [CHAT_TEMPLATE_GOTMPL_FILENAME, TEMPLATE_GOTMPL_FILENAME] {
                let candidate_path = dir.join(candidate);
                if candidate_path.is_file() {
                    let content = read_template_file_cached(&candidate_path).map_err(|err| {
                        UnknownChatTemplate::malformed(format!(
                            "failed reading {}: {err}",
                            candidate_path.display()
                        ))
                    })?;
                    let tpl = ChatTemplate::from_ollama(&content).map_err(|err| {
                        UnknownChatTemplate::malformed(format!(
                            "failed compiling {}: {err}",
                            candidate_path.display()
                        ))
                    })?;
                    return Ok(tpl.md_tmpl);
                }
            }
        }
        Ok(None)
    }

    pub(crate) fn try_resolved_md_tmpl_with_jinja_result(
        &self,
        jinja_res: &Result<Option<String>, UnknownChatTemplate>,
    ) -> Result<Option<MdTmplChatTemplate>, UnknownChatTemplate> {
        if let Some(tpl) = self.try_resolved_explicit_md_tmpl()? {
            return Ok(Some(tpl));
        }
        match jinja_res {
            Ok(Some(jinja)) => match MdTmplChatTemplate::from_jinja(jinja) {
                Ok(tpl) => return Ok(Some(tpl)),
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "Jinja template uses constructs handled by native dialect renderer"
                    );
                }
            },
            Ok(None) => {}
            Err(err) => return Err(err.clone()),
        }
        self.try_resolved_ollama_md_tmpl()
    }

    /// Fallibly resolves an [`MdTmplChatTemplate`] following ecosystem §2.3 precedence (`L143.A.1`, `L149.D.2`).
    ///
    /// # Errors
    /// Returns [`UnknownChatTemplate`] if an explicit or on-disk template file is unreadable or malformed.
    pub fn try_resolved_md_tmpl(&self) -> Result<Option<MdTmplChatTemplate>, UnknownChatTemplate> {
        if let Some(tpl) = self.try_resolved_explicit_md_tmpl()? {
            return Ok(Some(tpl));
        }
        if let Some(jinja) = self.try_resolved_jinja()? {
            match MdTmplChatTemplate::from_jinja(&jinja) {
                Ok(tpl) => return Ok(Some(tpl)),
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "Jinja template uses constructs handled by native dialect renderer"
                    );
                }
            }
        }
        self.try_resolved_ollama_md_tmpl()
    }

    /// Resolves an [`MdTmplChatTemplate`] following ecosystem §2.3 precedence (`L143.A.1`).
    #[must_use]
    pub fn resolved_md_tmpl(&self) -> Option<MdTmplChatTemplate> {
        match self.try_resolved_md_tmpl() {
            Ok(opt) => opt,
            Err(err) => {
                tracing::warn!(error = %err, "Failed resolving md-tmpl chat template");
                None
            }
        }
    }

    /// Fallibly resolves and syntax-checks a Jinja chat template from in-memory configuration,
    /// `chat_template.jinja`, `tokenizer_config.json`, or a primary `.gguf` header (`L149.D.2`).
    ///
    /// Checks `chat_template.jinja` before parsing `tokenizer_config.json` so checkpoints with a
    /// standalone Jinja file avoid unnecessary JSON parsing.
    ///
    /// # Errors
    /// Returns [`UnknownChatTemplate`] if `chat_template.jinja`, `tokenizer_config.json`, or a
    /// GGUF `tokenizer.chat_template` is malformed JSON or contains syntactically invalid Jinja.
    pub fn try_resolved_jinja(&self) -> Result<Option<String>, UnknownChatTemplate> {
        if let Some(ref jinja) = self.chat_template_jinja {
            validate_jinja_template_syntax(jinja).map_err(|reason| {
                UnknownChatTemplate::malformed(format!("malformed chat_template.jinja: {reason}"))
            })?;
            return Ok(Some(jinja.clone()));
        }
        let Some(ref dir) = self.model_dir else {
            return Ok(None);
        };
        let jinja_path = dir.join(CHAT_TEMPLATE_JINJA_FILENAME);
        if jinja_path.is_file() {
            let content = read_template_file_cached(&jinja_path).map_err(|err| {
                UnknownChatTemplate::malformed(format!(
                    "failed reading {}: {err}",
                    jinja_path.display()
                ))
            })?;
            validate_jinja_template_syntax(&content).map_err(|reason| {
                UnknownChatTemplate::malformed(format!(
                    "malformed {}: {reason}",
                    jinja_path.display()
                ))
            })?;
            return Ok(Some(content));
        }
        if let Some(tok_tpl) = Self::read_tokenizer_config_chat_template(dir)? {
            return Ok(Some(tok_tpl));
        }
        if let Some(gguf_path) = crate::gguf_vocab::find_primary_gguf_path(dir) {
            match crate::gguf_vocab::read_gguf_chat_template_and_arch(&gguf_path) {
                Ok(meta) => {
                    if let Some(gguf_tpl) = meta.chat_template {
                        validate_jinja_template_syntax(&gguf_tpl).map_err(|reason| {
                            UnknownChatTemplate::malformed(format!(
                                "malformed tokenizer.chat_template in {}: {reason}",
                                gguf_path.display()
                            ))
                        })?;
                        return Ok(Some(gguf_tpl));
                    }
                }
                Err(err) => {
                    tracing::debug!(
                        path = %gguf_path.display(),
                        error = %err,
                        "Failed reading GGUF header metadata for chat_template"
                    );
                }
            }
        }
        Ok(None)
    }

    fn read_tokenizer_config_chat_template(
        dir: &Path,
    ) -> Result<Option<String>, UnknownChatTemplate> {
        let path = dir.join(TOKENIZER_CONFIG_JSON_FILENAME);
        if !path.is_file() {
            return Ok(None);
        }
        let raw = read_template_file_cached(&path).map_err(|err| {
            UnknownChatTemplate::malformed(format!("failed reading {}: {err}", path.display()))
        })?;
        let json: serde_json::Value = serde_json::from_str(&raw).map_err(|err| {
            UnknownChatTemplate::malformed(format!("malformed {}: {err}", path.display()))
        })?;
        let Some(ct_val) = json.get(CHAT_TEMPLATE_JSON_KEY) else {
            return Ok(None);
        };
        if ct_val.is_null() {
            return Ok(None);
        }
        let extracted = if let Some(s) = ct_val.as_str() {
            Some(s.to_owned())
        } else if let Some(arr) = ct_val.as_array() {
            arr.iter().find_map(|item| {
                item.get(TEMPLATE_JSON_KEY)
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
            })
        } else {
            None
        };
        let Some(template_str) = extracted else {
            return Err(UnknownChatTemplate::malformed(format!(
                "malformed chat_template field in {}",
                path.display()
            )));
        };
        validate_jinja_template_syntax(&template_str).map_err(|reason| {
            UnknownChatTemplate::malformed(format!(
                "malformed chat_template in {}: {reason}",
                path.display()
            ))
        })?;
        Ok(Some(template_str))
    }

    /// Fallibly resolves the checkpoint's `model_type` from `self.model_type`, `config.json`, or
    /// a primary `.gguf` header.
    ///
    /// # Errors
    /// Returns [`UnknownChatTemplate`] if `config.json` exists on disk and is malformed JSON.
    pub fn try_resolved_model_type(&self) -> Result<String, UnknownChatTemplate> {
        if let Some(ref mt) = self.model_type {
            return Ok(mt.clone());
        }
        let Some(ref dir) = self.model_dir else {
            return Ok(String::new());
        };
        let cfg_path = dir.join(CONFIG_JSON_FILENAME);
        if !cfg_path.is_file() {
            if let Some(gguf_path) = crate::gguf_vocab::find_primary_gguf_path(dir) {
                match crate::gguf_vocab::read_gguf_chat_template_and_arch(&gguf_path) {
                    Ok(meta) => {
                        if let Some(arch) = meta.architecture {
                            return Ok(arch);
                        }
                    }
                    Err(err) => {
                        tracing::debug!(
                            path = %gguf_path.display(),
                            error = %err,
                            "Failed reading GGUF architecture for model_type resolution"
                        );
                    }
                }
            }
            return Ok(String::new());
        }
        let raw = read_template_file_cached(&cfg_path).map_err(|err| {
            UnknownChatTemplate::malformed(format!("failed reading {}: {err}", cfg_path.display()))
        })?;
        let val = serde_json::from_str::<serde_json::Value>(&raw).map_err(|err| {
            UnknownChatTemplate::malformed(format!("malformed {}: {err}", cfg_path.display()))
        })?;
        if let Some(mt) = val
            .get(MODEL_TYPE_JSON_KEY)
            .and_then(serde_json::Value::as_str)
            .or_else(|| {
                val.get(TEXT_CONFIG_JSON_KEY)
                    .and_then(|tc| tc.get(MODEL_TYPE_JSON_KEY))
                    .and_then(serde_json::Value::as_str)
            })
            .filter(|s| !s.trim().is_empty())
        {
            return Ok(mt.to_owned());
        }
        if let Some(arch) = val
            .get(ARCHITECTURES_JSON_KEY)
            .and_then(serde_json::Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(serde_json::Value::as_str)
        {
            if arch.contains(ARCH_HINT_FLM) || arch.contains(ARCH_HINT_BAILING_MOE) {
                return Ok(model_types::BAILING_MOE_V3.to_owned());
            }
            if arch.contains(ARCH_HINT_LLAMA) {
                return Ok(model_types::LLAMA.to_owned());
            }
            if arch.contains(ARCH_HINT_QWEN3_5_MOE) {
                return Ok(model_types::QWEN3_5_MOE.to_owned());
            }
            if arch.contains(ARCH_HINT_GEMMA4) {
                return Ok(model_types::GEMMA4.to_owned());
            }
            if arch.contains(ARCH_HINT_GEMMA3) {
                return Ok(model_types::GEMMA3.to_owned());
            }
            if arch.contains(ARCH_HINT_GEMMA2) || arch.contains(ARCH_HINT_GEMMA_FOR) {
                return Ok(model_types::GEMMA2.to_owned());
            }
            if arch.contains(ARCH_HINT_GLM4)
                || arch.contains(ARCH_HINT_GLM5)
                || arch.contains(ARCH_HINT_CHATGLM)
            {
                return Ok(model_types::GLM4.to_owned());
            }
            if arch.contains(ARCH_HINT_PHI4) {
                return Ok(model_types::PHI4.to_owned());
            }
            if arch.contains(ARCH_HINT_PHI3) || arch.contains(ARCH_HINT_PHIMOE) {
                return Ok(model_types::PHI3.to_owned());
            }
            if arch.contains(ARCH_HINT_KIMI) || arch.contains(ARCH_HINT_MOONSHOT) {
                return Ok(model_types::KIMI.to_owned());
            }
            if arch.contains(ARCH_HINT_GIGACHAT4) {
                return Ok(model_types::GIGACHAT4.to_owned());
            }
            if arch.contains(ARCH_HINT_INKLING2) {
                return Ok(model_types::INKLING2_LOOP.to_owned());
            }
            if arch.contains(ARCH_HINT_GPT_OSS) {
                return Ok(model_types::GPT_OSS_UNDERSCORE.to_owned());
            }
            return Ok(arch.to_owned());
        }
        Ok(String::new())
    }

    /// Pure variant of [`Self::supports_thinking`] accepting pre-resolved Jinja and optional
    /// `model_type` so callers do not re-read or re-parse checkpoint files.
    #[must_use]
    pub fn supports_thinking_with_jinja(
        &self,
        style: crate::ChatTemplateStyle,
        jinja: Option<&str>,
        model_type: Option<&str>,
    ) -> bool {
        if style == crate::ChatTemplateStyle::Gemma2 {
            return false;
        }
        if let Some(jinja) = jinja {
            return jinja.contains(JINJA_THINK_OPEN)
                || jinja.contains(JINJA_MINISTRAL_THINK_OPEN)
                || jinja.contains(JINJA_THINK_PIPE_OPEN)
                || jinja.contains(JINJA_GEMMA4_THOUGHT_TAG)
                || jinja.contains(JINJA_GEMMA4_CHANNEL_THOUGHT)
                || jinja.contains(JINJA_CHANNEL_PIPE_OPEN)
                || jinja
                    .contains(crate::chat_template_dialects::inkling2::INKLING2_CONTENT_THINKING)
                || jinja.contains(JINJA_ENABLE_THINKING_KEY)
                || jinja.contains(JINJA_REASONING_CONTENT_KEY);
        }
        if style == crate::ChatTemplateStyle::Qwen3Coder {
            return false;
        }
        if let Some(ref ollama) = self.chat_template_ollama {
            return ollama.contains(JINJA_THINK_OPEN)
                || ollama.contains(JINJA_MINISTRAL_THINK_OPEN)
                || ollama.contains(JINJA_THINK_PIPE_OPEN)
                || ollama.contains(JINJA_GEMMA4_THOUGHT_TAG)
                || ollama.contains(JINJA_GEMMA4_CHANNEL_THOUGHT)
                || ollama.contains(OLLAMA_THINKING_KEY);
        }
        if let Some(mt) = model_type {
            let normalized = mt.trim().to_ascii_lowercase();
            if !normalized.is_empty() {
                return crate::chat_template::dialects::model_type_supports_thinking(&normalized);
            }
        }
        true
    }

    /// Determines whether the checkpoint's chat template supports `<think>` / reasoning tags (`L165.A.2`).
    #[must_use]
    pub fn supports_thinking(&self, style: crate::ChatTemplateStyle) -> bool {
        if style == crate::ChatTemplateStyle::Gemma2 {
            return false;
        }
        let jinja = match self.try_resolved_jinja() {
            Ok(opt) => opt,
            Err(err) => {
                tracing::debug!(?err, "supports_thinking: no resolved jinja template");
                None
            }
        };
        let model_type = if jinja.is_none()
            && style != crate::ChatTemplateStyle::Qwen3Coder
            && self.chat_template_ollama.is_none()
        {
            match self.try_resolved_model_type() {
                Ok(mt) => Some(mt),
                Err(err) => {
                    tracing::debug!(?err, "supports_thinking: no resolved model_type");
                    None
                }
            }
        } else {
            None
        };
        self.supports_thinking_with_jinja(style, jinja.as_deref(), model_type.as_deref())
    }

    /// Pure variant of [`Self::default_thinking_enabled`] accepting pre-resolved thinking support
    /// and Jinja template source so callers do not re-read or re-parse checkpoint files.
    #[must_use]
    pub fn default_thinking_enabled_with_jinja(
        style: crate::ChatTemplateStyle,
        supports_thinking: bool,
        jinja: Option<&str>,
    ) -> bool {
        if !supports_thinking || style == crate::ChatTemplateStyle::Gemma4 {
            return false;
        }
        if let Some(jinja) = jinja
            && (jinja.contains(JINJA_ENABLE_THINKING_IS_TRUE)
                || jinja.contains(JINJA_ENABLE_THINKING_EQ_TRUE)
                || has_opt_in_enable_thinking_defined(jinja)
                || ((jinja.contains(JINJA_THINKING_OPTION_ON_SINGLE)
                    || jinja.contains(JINJA_THINKING_OPTION_ON_DOUBLE))
                    && (jinja.contains(JINJA_ELIF_THINKING_OPTION_OFF_SINGLE)
                        || jinja.contains(JINJA_ELIF_THINKING_OPTION_OFF_DOUBLE))))
        {
            return false;
        }
        true
    }

    /// Returns `true` when the checkpoint's chat template enables `<think>` by default
    /// unless explicitly disabled (`enable_thinking=false`), and `false` when thinking is
    /// unsupported or opt-in (`enable_thinking is true`, such as `Qwen3.5-0.8B`, `MiniCPM5`, or `Gemma4`).
    #[must_use]
    pub fn default_thinking_enabled(&self, style: crate::ChatTemplateStyle) -> bool {
        if style == crate::ChatTemplateStyle::Gemma4 || style == crate::ChatTemplateStyle::Gemma2 {
            return false;
        }
        let jinja = match self.try_resolved_jinja() {
            Ok(opt) => opt,
            Err(err) => {
                tracing::debug!(?err, "default_thinking_enabled: no resolved jinja template");
                None
            }
        };
        let model_type = if jinja.is_none()
            && style != crate::ChatTemplateStyle::Qwen3Coder
            && self.chat_template_ollama.is_none()
        {
            match self.try_resolved_model_type() {
                Ok(mt) => Some(mt),
                Err(err) => {
                    tracing::debug!(?err, "default_thinking_enabled: no resolved model_type");
                    None
                }
            }
        } else {
            None
        };
        let supports =
            self.supports_thinking_with_jinja(style, jinja.as_deref(), model_type.as_deref());
        Self::default_thinking_enabled_with_jinja(style, supports, jinja.as_deref())
    }

    /// Pure variant of [`Self::resolve_tool_call_format`] accepting pre-resolved Jinja and
    /// optional `model_type` so callers do not re-read or re-parse checkpoint files.
    #[must_use]
    pub fn resolve_tool_call_format_with_jinja(
        style: crate::ChatTemplateStyle,
        jinja: Option<&str>,
        model_type: Option<&str>,
    ) -> crate::chat_template::dialects::ToolCallFormat {
        if let Some(jinja) = jinja
            && let Some(fmt) = crate::chat_template::dialects::ToolCallFormat::classify_jinja(jinja)
        {
            return fmt;
        }
        if let Some(mt) = model_type {
            let normalized = mt.trim().to_ascii_lowercase();
            if let Some(fmt) =
                crate::chat_template::dialects::model_type_tool_call_format(&normalized)
            {
                return fmt;
            }
        }
        style.default_tool_call_format()
    }

    /// Resolves the checkpoint's [`crate::chat_template::dialects::ToolCallFormat`] from Jinja markers,
    /// `model_type`, or the default for `style`.
    #[must_use]
    pub fn resolve_tool_call_format(
        &self,
        style: crate::ChatTemplateStyle,
    ) -> crate::chat_template::dialects::ToolCallFormat {
        let jinja = match self.try_resolved_jinja() {
            Ok(opt) => opt,
            Err(err) => {
                tracing::debug!(?err, "resolve_tool_call_format: no resolved jinja");
                None
            }
        };
        if let Some(ref j) = jinja
            && let Some(fmt) = crate::chat_template::dialects::ToolCallFormat::classify_jinja(j)
        {
            return fmt;
        }
        let model_type = match self.try_resolved_model_type() {
            Ok(mt) => Some(mt),
            Err(err) => {
                tracing::debug!(?err, "resolve_tool_call_format: no resolved model_type");
                None
            }
        };
        Self::resolve_tool_call_format_with_jinja(style, jinja.as_deref(), model_type.as_deref())
    }

    /// Pure variant of [`Self::uses_llama3_headers`] accepting pre-resolved Jinja template source.
    #[must_use]
    pub fn uses_llama3_headers_with_jinja(&self, jinja: Option<&str>) -> bool {
        if let Some(jinja) = jinja {
            return jinja.contains(markers::LLAMA3_START_HEADER)
                && jinja.contains(markers::LLAMA3_END_HEADER);
        }
        if let Some(ref ollama) = self.chat_template_ollama {
            return ollama.contains(markers::LLAMA3_START_HEADER)
                && ollama.contains(markers::LLAMA3_END_HEADER);
        }
        false
    }

    /// Returns `true` if the checkpoint's Jinja or Ollama template uses Llama 3
    /// `<|start_header_id|>...<|end_header_id|>` framing.
    #[must_use]
    pub fn uses_llama3_headers(&self) -> bool {
        let jinja = match self.try_resolved_jinja() {
            Ok(opt) => opt,
            Err(err) => {
                tracing::debug!(?err, "uses_llama3_headers: no resolved jinja");
                None
            }
        };
        self.uses_llama3_headers_with_jinja(jinja.as_deref())
    }
}

/// Typed error returned by [`crate::ChatTemplateStyle::resolve`] and [`ChatTemplate::for_model_dir`]
/// when a checkpoint's template cannot be resolved or is malformed (`L114.C.1`, `L149.D.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownChatTemplate {
    /// The offending or missing `model_type` string or malformed template diagnostic.
    pub model_type: String,
    /// Optional missing special token marker when tokenizer validation fails.
    pub missing_turn_close_marker: Option<&'static str>,
}

impl UnknownChatTemplate {
    /// Creates an [`UnknownChatTemplate`] for an unrecognized `model_type`.
    #[must_use]
    pub fn new(model_type: impl Into<String>) -> Self {
        Self {
            model_type: model_type.into(),
            missing_turn_close_marker: None,
        }
    }

    /// Creates an [`UnknownChatTemplate`] describing a malformed chat template source.
    #[must_use]
    pub fn malformed(reason: impl Into<String>) -> Self {
        Self {
            model_type: reason.into(),
            missing_turn_close_marker: None,
        }
    }
}

impl std::fmt::Display for UnknownChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(marker) = self.missing_turn_close_marker {
            f.write_str("ChatTemplateStyle ")?;
            f.write_str(&self.model_type)?;
            f.write_str(" turn-close marker ")?;
            f.write_str(marker)?;
            f.write_str(" is missing from tokenizer vocabulary")
        } else {
            f.write_str("Unknown chat template for model_type '")?;
            f.write_str(&self.model_type)?;
            f.write_str("'")
        }
    }
}

impl std::error::Error for UnknownChatTemplate {}

impl From<UnknownChatTemplate> for flm_common::Error {
    fn from(err: UnknownChatTemplate) -> Self {
        Self::Config(err.to_string())
    }
}

#[cfg(test)]
mod tests {
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn try_resolved_jinja_reads_chat_template_jinja_before_tokenizer_config_json() {
        use super::{
            CHAT_TEMPLATE_JINJA_FILENAME, CheckpointTemplateSource, TOKENIZER_CONFIG_JSON_FILENAME,
            markers,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join(CHAT_TEMPLATE_JINJA_FILENAME),
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}",
        )
        .expect("write chat_template.jinja");
        // Write invalid JSON into tokenizer_config.json: if try_resolved_jinja checks
        // chat_template.jinja first, it must succeed without reading or parsing tokenizer_config.json.
        std::fs::write(dir.path().join(TOKENIZER_CONFIG_JSON_FILENAME), "{invalid")
            .expect("write malformed tokenizer_config.json");

        let src = CheckpointTemplateSource::from_model_dir(dir.path());
        let jinja = src
            .try_resolved_jinja()
            .expect("chat_template.jinja must win before tokenizer_config.json")
            .expect("jinja present");
        assert!(jinja.contains(markers::CHATML_IM_END));
    }
}
