//! Installed PEFT adapter catalog discovery and per-conversation activation store (`L74.D.4`).

use super::{
    BTreeMap, CONVERSATION_ADAPTERS_FILENAME, DEFAULT_ADAPTER_NAME, DEFAULT_CATALOG_RANK,
    Deserialize, Digest, EXT_SAFETENSORS, LoadedAdapterBundle, PEFT_ADAPTER_WEIGHTS_FILENAME, Path,
    PathBuf, SafeTensors, Serialize, Sha256, resolve_in_dir,
};

/// Summary of an installed adapter discovered by `flm adapter list` (`L74.D.4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterCatalogEntry {
    /// Human-readable adapter name (directory or file stem).
    pub name: String,
    /// Path to the adapter directory or `.safetensors` file.
    pub path: PathBuf,
    /// Adapter rank `r`.
    pub rank: usize,
    /// Effective scale `s = alpha / r`.
    pub scale: f32,
    /// SHA-256 digest of the adapter weights (enters `RadixKvCache` key per `L74.I.1` / §4.11).
    pub sha256_digest: [u8; 32],
}

/// Persistent store mapping `conversation_id -> AdapterCatalogEntry` (`flm adapter list|activate|deactivate`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ConversationAdapterStore {
    /// Active adapter per conversation ID.
    pub active_by_conversation: BTreeMap<String, AdapterCatalogEntry>,
}

fn build_catalog_entry(
    path: &Path,
    b: &LoadedAdapterBundle,
) -> Result<AdapterCatalogEntry, String> {
    let bytes = std::fs::read(resolve_in_dir(path, PEFT_ADAPTER_WEIGHTS_FILENAME))
        .map_err(|e| e.to_string())?;
    let rank = b.config.as_ref().map_or(DEFAULT_CATALOG_RANK, |c| c.r);
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(DEFAULT_ADAPTER_NAME)
        .to_owned();
    Ok(AdapterCatalogEntry {
        name,
        path: path.to_path_buf(),
        rank,
        scale: b.scale_source.scale(),
        sha256_digest: Sha256::digest(&bytes).into(),
    })
}

impl ConversationAdapterStore {
    /// Load from `<store_dir>/conversation_adapters.json` (returns empty store if not yet created).
    ///
    /// # Errors
    /// Returns an error if the file exists and cannot be parsed.
    pub fn load_from_dir(store_dir: &Path) -> Result<Self, String> {
        let path = store_dir.join(CONVERSATION_ADAPTERS_FILENAME);
        if !path.is_file() {
            return Ok(Self::default());
        }
        serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())
    }

    /// Persist to `<store_dir>/conversation_adapters.json`.
    ///
    /// # Errors
    /// Returns an error if writing fails.
    pub fn save_to_dir(&self, store_dir: &Path) -> Result<(), String> {
        std::fs::create_dir_all(store_dir).map_err(|e| e.to_string())?;
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(store_dir.join(CONVERSATION_ADAPTERS_FILENAME), json)
            .map_err(|e| e.to_string())
    }

    /// Inspect and validate an adapter at `adapter_path` and activate it for `conversation_id`.
    ///
    /// # Errors
    /// Returns an error if `adapter_path` is not a valid PEFT or legacy adapter.
    pub fn activate(&mut self, cid: &str, p: &Path) -> Result<AdapterCatalogEntry, String> {
        let entry = build_catalog_entry(p, &LoadedAdapterBundle::load(p)?)?;
        self.active_by_conversation
            .insert(cid.to_owned(), entry.clone());
        Ok(entry)
    }

    /// Deactivate any active adapter for `conversation_id`.
    pub fn deactivate(&mut self, conversation_id: &str) -> Option<AdapterCatalogEntry> {
        self.active_by_conversation.remove(conversation_id)
    }
}

/// Discover all valid PEFT or legacy adapters in `adapters_dir` (`flm adapter list`).
///
/// # Errors
/// Returns an error if `adapters_dir` cannot be read.
pub fn list_adapters_in_dir(adapters_dir: &Path) -> Result<Vec<AdapterCatalogEntry>, String> {
    if !adapters_dir.exists() {
        return Ok(Vec::new());
    }
    let mut entries = Vec::new();
    for dir_entry_res in std::fs::read_dir(adapters_dir).map_err(|e| e.to_string())? {
        let dir_entry = match dir_entry_res {
            Ok(entry) => entry,
            Err(err) if err.raw_os_error() == Some(0) => break,
            Err(err) => {
                tracing::warn!(dir = %adapters_dir.display(), %err, "unreadable adapter entry");
                continue;
            }
        };
        let p = dir_entry.path();
        let is_st = p.is_file()
            && p.extension().and_then(|e| e.to_str()) == Some(EXT_SAFETENSORS)
            && matches!(SafeTensors::open(&p), Ok(_st));
        if (p.is_dir() && p.join(PEFT_ADAPTER_WEIGHTS_FILENAME).is_file()) || is_st {
            match LoadedAdapterBundle::load(&p).and_then(|b| build_catalog_entry(&p, &b)) {
                Ok(entry) => entries.push(entry),
                Err(err) => tracing::debug!(path = %p.display(), %err, "skipping non-adapter"),
            }
        }
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(entries)
}
