use super::Result;

/// Model entry returned by `GET /api/ps` (`L106.H.2`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PsModelEntry {
    /// Model name/tag (e.g. `"edge0-35b:latest"`).
    pub name: String,
    /// Total model footprint in bytes.
    #[serde(default)]
    pub size: u64,
    /// GPU VRAM footprint in bytes.
    #[serde(default)]
    pub size_vram: u64,
    /// Optional explicit CPU percentage (`0..=100`).
    #[serde(default)]
    pub cpu_percent: Option<u8>,
    /// Optional explicit GPU percentage (`0..=100`).
    #[serde(default)]
    pub gpu_percent: Option<u8>,
    /// Resident MoE expert cache slots.
    #[serde(default)]
    pub expert_cache_slots: Option<usize>,
    /// Total MoE expert cache slot capacity.
    #[serde(default)]
    pub expert_cache_capacity: Option<usize>,
    /// MoE expert cache hit percentage (`0.0..=100.0`).
    #[serde(default)]
    pub expert_cache_hit_pct: Option<f32>,
    /// Active KV context length in tokens.
    #[serde(default)]
    pub context_length: Option<usize>,
    /// Remaining keep-alive countdown in seconds.
    #[serde(default)]
    pub until_secs: Option<u64>,
}

/// Response payload from `GET /api/ps` (`L106.H.2`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, Default)]
pub struct PsResponse {
    /// Active / warm loaded models.
    #[serde(default)]
    pub models: Vec<PsModelEntry>,
}

/// Formats a [`PsResponse`] as the `flm ps` table displaying `NAME`, `PROCESSOR` (`% CPU / % GPU`),
/// `EXPERT CACHE` (`slots / hit %`), `CONTEXT`, and `UNTIL` keep-alive countdown (`L106.H.2`).
#[must_use]
pub fn format_ps_table(resp: &PsResponse) -> String {
    let mut out = format!(
        "{:<24} {:<20} {:<24} {:<10} {}\n",
        "NAME", "PROCESSOR", "EXPERT CACHE", "CONTEXT", "UNTIL"
    );
    for m in &resp.models {
        let (cpu_pct, gpu_pct) = match (m.cpu_percent, m.gpu_percent) {
            (Some(c), Some(g)) => (u64::from(c), u64::from(g)),
            _ if m.size > 0 => {
                let g = m.size_vram.saturating_mul(100).div_euclid(m.size).min(100);
                (100u64.saturating_sub(g), g)
            }
            _ => (0, 100),
        };
        let processor = format!("{cpu_pct}% CPU / {gpu_pct}% GPU");
        let expert_cache = match (
            m.expert_cache_slots,
            m.expert_cache_capacity,
            m.expert_cache_hit_pct,
        ) {
            (Some(slots), Some(cap), Some(hit)) => format!("{slots}/{cap} slots / {hit:.1}% hit"),
            (Some(slots), None, Some(hit)) => format!("{slots} slots / {hit:.1}% hit"),
            _ => "--".to_owned(),
        };
        let context = m
            .context_length
            .map_or_else(|| "--".to_owned(), |c| c.to_string());
        let until = match m.until_secs {
            Some(secs) if secs >= 60 => format!("{}m {}s", secs.div_euclid(60), secs % 60),
            Some(secs) => format!("{secs}s"),
            None => "forever".to_owned(),
        };
        if let Err(err) = std::fmt::Write::write_fmt(
            &mut out,
            format_args!(
                "{:<24} {:<20} {:<24} {:<10} {}\n",
                m.name, processor, expert_cache, context, until
            ),
        ) {
            tracing::trace!(error = %err, "ps table String fmt write");
        }
    }
    out
}

fn build_ps_http_client() -> reqwest::Client {
    flm_get::ReqwestHubTransport::from_config(&flm_get::HubClientConfig::default())
        .client()
        .clone()
}

/// Queries `GET /api/ps` on `base_url` and returns the parsed [`PsResponse`] (`L106.H.2`).
///
/// # Errors
/// Returns [`flm_common::Error`] if the HTTP request or JSON deserialization fails.
pub async fn query_ps_endpoint_async(base_url: &str) -> Result<PsResponse> {
    query_ps_endpoint_with_auth_async(base_url, None).await
}

fn resolve_ps_bearer_token(api_key: Option<&str>) -> Option<String> {
    if let Some(token) = api_key.map(str::trim).filter(|t| !t.is_empty()) {
        return Some(token.to_owned());
    }
    match std::env::var("FLM_API_KEY") {
        Ok(env_val) => {
            let trimmed = env_val.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        Err(err) => {
            tracing::trace!(error = %err, "FLM_API_KEY not set for ps/stop request");
            None
        }
    }
}

/// Queries `GET /api/ps` on `base_url` with an optional Bearer `api_key`.
///
/// # Errors
/// Returns [`flm_common::Error`] if the HTTP request or JSON deserialization fails.
pub async fn query_ps_endpoint_with_auth_async(
    base_url: &str,
    api_key: Option<&str>,
) -> Result<PsResponse> {
    let url = format!("{}/api/ps", base_url.trim_end_matches('/'));
    let mut req = build_ps_http_client().get(&url);
    if let Some(token) = resolve_ps_bearer_token(api_key) {
        req = req.bearer_auth(token);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| flm_common::Error::Config(format!("GET {url} failed: {e}")))?;
    if !resp.status().is_success() {
        return Err(flm_common::Error::Config(format!(
            "GET {url} returned HTTP {}",
            resp.status()
        )));
    }
    resp.json::<PsResponse>()
        .await
        .map_err(|e| flm_common::Error::Config(format!("invalid /api/ps JSON: {e}")))
}

#[derive(Debug, serde::Serialize)]
struct StopModelChatRequest<'a> {
    model: &'a str,
    messages: [&'static str; 0],
    keep_alive: u8,
    stream: bool,
}

/// Sends `POST /api/chat` with `keep_alive: 0` to immediately unload `model` (`L106.H.2`).
///
/// # Errors
/// Returns [`flm_common::Error`] if the HTTP request fails.
pub async fn stop_model_endpoint_async(base_url: &str, model: &str) -> Result<()> {
    stop_model_endpoint_with_auth_async(base_url, model, None).await
}

/// Sends `POST /api/chat` with `keep_alive: 0` and an optional Bearer `api_key`.
///
/// # Errors
/// Returns [`flm_common::Error`] if the HTTP request fails.
pub async fn stop_model_endpoint_with_auth_async(
    base_url: &str,
    model: &str,
    api_key: Option<&str>,
) -> Result<()> {
    let url = format!("{}/api/chat", base_url.trim_end_matches('/'));
    let body = StopModelChatRequest {
        model,
        messages: [],
        keep_alive: 0,
        stream: false,
    };
    let mut req = build_ps_http_client().post(&url).json(&body);
    if let Some(token) = resolve_ps_bearer_token(api_key) {
        req = req.bearer_auth(token);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| flm_common::Error::Config(format!("POST {url} failed: {e}")))?;
    if !resp.status().is_success() {
        return Err(flm_common::Error::Config(format!(
            "POST {url} returned HTTP {}",
            resp.status()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::build_chat_system_prompt;

    #[test]
    fn test_chat_prompt_order_project_context_after_available_tools() {
        let registry = flm_agent::ToolRegistry::with_default_policy();
        let pctx = "<project_context>\ncommit 12345\n</project_context>";
        let rendered =
            build_chat_system_prompt("You are a helpful assistant.", Some(pctx), &registry);
        let pctx_pos = rendered
            .find("<project_context>")
            .expect("<project_context> must be present in prompt");
        let tools_pos = rendered
            .find("Available tools:")
            .expect("Available tools: must be present in prompt");
        assert!(
            pctx_pos > tools_pos,
            "rendered.find(\"<project_context>\") ({pctx_pos}) must be > rendered.find(\"Available tools:\") ({tools_pos})"
        );
    }
}
