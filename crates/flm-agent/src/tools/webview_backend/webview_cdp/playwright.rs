#![forbid(unsafe_code)]
//! `PlaywrightBrowserBackend` discovery, navigation policy, and CDP execution.

use super::{
    CdpBrowserClient, Command, DEFAULT_WEBVIEW_TAB_ID, Duration, ENV_VAR_PATH,
    EmbeddedDomSandboxBackend, Path, PathBuf, PersistentBrowserProfile, Read, WebSandboxConfig,
    WebSandboxJsHookRegistry, WebViewSession, WebViewTabState,
};

/// Headless Playwright / Chromium / CDP browser backend (`docs/design/web_sandbox_and_browser.md` §4
/// & `docs/design/personal_assistant_and_channels.md` §5.1–§5.2).
#[derive(Debug, Clone)]
pub struct PlaywrightBrowserBackend {
    pub(crate) browser_binary: Option<PathBuf>,
    pub(crate) cdp_endpoint: Option<String>,
    pub(crate) user_data_dir: Option<PathBuf>,
    pub(crate) cdp_client: Option<CdpBrowserClient>,
    pub(crate) embedded: EmbeddedDomSandboxBackend,
}

impl Default for PlaywrightBrowserBackend {
    fn default() -> Self {
        Self::discover()
    }
}

impl PlaywrightBrowserBackend {
    fn discover_binary() -> Option<PathBuf> {
        let candidates = [
            "chromium",
            "chromium-browser",
            "google-chrome",
            "google-chrome-stable",
            "playwright",
        ];
        if let Some(path_var) = std::env::var_os(ENV_VAR_PATH) {
            for dir in std::env::split_paths(&path_var) {
                for bin in candidates {
                    let candidate = dir.join(bin);
                    if candidate.is_file() {
                        return Some(candidate);
                    }
                }
            }
        }
        None
    }

    /// Probes `PATH` for a headless Chromium or Playwright browser binary.
    #[must_use]
    pub fn discover() -> Self {
        Self {
            browser_binary: Self::discover_binary(),
            cdp_endpoint: None,
            user_data_dir: None,
            cdp_client: None,
            embedded: EmbeddedDomSandboxBackend::new(),
        }
    }

    /// Constructs a [`PlaywrightBrowserBackend`] from user [`WebSandboxConfig`], honoring
    /// `playwright_executable_path`, `cdp_endpoint`, and `user_data_dir` (`Track L136.A.1` & `Track L138.D.1`).
    #[must_use]
    pub fn from_config(config: &WebSandboxConfig) -> Self {
        let explicit_binary = config
            .playwright_executable_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let cdp_endpoint = config
            .cdp_endpoint
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let cdp_client = cdp_endpoint.as_deref().map(CdpBrowserClient::new);
        Self {
            browser_binary: explicit_binary.or_else(Self::discover_binary),
            cdp_endpoint,
            user_data_dir: config.user_data_dir.clone(),
            cdp_client,
            embedded: EmbeddedDomSandboxBackend::from_config(config),
        }
    }

    /// Attaches an explicit [`WebSandboxJsHookRegistry`] to this Playwright backend.
    #[must_use]
    pub fn with_js_hooks(mut self, js_hooks: WebSandboxJsHookRegistry) -> Self {
        self.embedded = self.embedded.with_js_hooks(js_hooks);
        self
    }

    /// Returns `true` if a native Chromium/Playwright binary or CDP endpoint is available.
    #[must_use]
    pub const fn has_native_browser(&self) -> bool {
        self.browser_binary.is_some() || self.cdp_endpoint.is_some()
    }

    /// Returns the configured Chrome `DevTools` Protocol (CDP) endpoint, if any (`L136.A.1`).
    #[must_use]
    pub fn cdp_endpoint(&self) -> Option<&str> {
        self.cdp_endpoint.as_deref()
    }

    /// Returns the configured persistent user profile directory (`--user-data-dir`), if any (`Track L138.D.1`).
    #[must_use]
    pub fn user_data_dir(&self) -> Option<&Path> {
        self.user_data_dir.as_deref()
    }

    /// Returns the active [`CdpBrowserClient`] when a `cdp_endpoint` is configured (`Track L138.D.1`).
    #[must_use]
    pub const fn cdp_client(&self) -> Option<&CdpBrowserClient> {
        self.cdp_client.as_ref()
    }

    /// Returns the configured or discovered browser executable path, if any (`L126.A.1`).
    #[must_use]
    pub fn executable_path(&self) -> Option<&Path> {
        self.browser_binary.as_deref()
    }

    pub(crate) fn hydrate_from_profile(&self, session: &mut WebViewSession) {
        if let Some(dir) = self.user_data_dir.as_deref()
            && let Some(profile) = PersistentBrowserProfile::load_from_dir(dir)
        {
            profile.hydrate_session(session);
        }
    }

    pub(crate) fn persist_to_profile(&self, session: &mut WebViewSession) {
        session.sync_active_tab(None);
        if let Some(dir) = self.user_data_dir.as_deref()
            && let Err(err) = PersistentBrowserProfile::from_session(session).save_to_dir(dir)
        {
            tracing::debug!(error = %err, "failed saving persistent browser profile");
        }
    }

    pub(crate) fn sync_cdp_targets(&self, session: &mut WebViewSession) {
        let Some(cdp) = self.cdp_client.as_ref() else {
            return;
        };
        match cdp.get_targets() {
            Ok(targets) if !targets.is_empty() => {
                for target in targets {
                    let tid = if target.target_id.is_empty() {
                        DEFAULT_WEBVIEW_TAB_ID.to_owned()
                    } else {
                        target.target_id
                    };
                    if let Some(existing) = session.tabs.iter_mut().find(|t| t.tab_id == tid) {
                        if !target.url.is_empty() {
                            existing.url = target.url;
                        }
                        if !target.title.is_empty() {
                            existing.title = target.title;
                        }
                    } else {
                        session.tabs.push(WebViewTabState {
                            tab_id: tid,
                            url: target.url,
                            title: target.title,
                            active: false,
                            html_source: None,
                            dom_snapshot: None,
                        });
                    }
                }
            }
            Ok(_) => {}
            Err(err) => {
                tracing::debug!(error = %err, "CDP get_targets failed during sync_cdp_targets");
            }
        }
    }

    /// Attempts to dump the rendered DOM of `url` using `--headless=new --dump-dom` when a
    /// Chromium binary is available, enforcing a strict 3-second host process timeout.
    #[must_use]
    pub fn dump_headless_dom(executable_path: Option<&Path>, url: &str) -> Option<String> {
        Self::dump_headless_dom_with_profile(executable_path, None, url)
    }

    /// Attempts to dump the rendered DOM of `url` with an optional `--user-data-dir` profile path.
    pub fn dump_headless_dom_with_profile(
        executable_path: Option<&Path>,
        user_data_dir: Option<&Path>,
        url: &str,
    ) -> Option<String> {
        const MAX_CHROMIUM_DOM_BYTES: u64 = 8 * 1024 * 1024;
        let trimmed_url = url.trim();
        if let Err(reason) = validate_cdp_navigation_url(trimmed_url) {
            tracing::warn!(url = %trimmed_url, %reason, "Rejected URL in dump_headless_dom");
            return None;
        }
        let bin = executable_path?;
        if !bin.is_file() || bin.file_name()?.to_str()? == "playwright" {
            return None;
        }
        let mut cmd = Command::new(bin);
        cmd.args([
            "--headless=new",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--disable-extensions",
            "--disable-component-extensions-with-background-pages",
            "--disable-background-networking",
            "--no-first-run",
            "--no-default-browser-check",
            "--timeout=2500",
        ]);
        if matches!(
            crate::tools::webview_server_security::classify_strict_loopback_http_url(trimmed_url),
            Ok(crate::tools::webview_server_security::LoopbackUrlClassification::Loopback(_))
        ) {
            cmd.arg("--no-proxy-server");
        }
        if let Some(profile_dir) = user_data_dir {
            cmd.arg(format!("--user-data-dir={}", profile_dir.display()));
        }
        cmd.args(["--dump-dom", "--", trimmed_url]);
        let mut child = match cmd
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
        {
            Ok(c) => c,
            Err(err) => {
                tracing::debug!(error = %err, binary = %bin.display(), "failed to spawn headless Chromium dump-dom");
                return None;
            }
        };
        let stdout = child.stdout.take()?;
        let stdout_reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            match stdout.take(MAX_CHROMIUM_DOM_BYTES).read_to_end(&mut buf) {
                Ok(_n) => Some(buf),
                Err(err) => {
                    tracing::debug!(error = %err, "failed reading Chromium dump-dom stdout");
                    None
                }
            }
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    let Ok(Some(buf)) = stdout_reader.join() else {
                        tracing::debug!("Chromium dump-dom stdout reader failed");
                        return None;
                    };
                    if !status.success() {
                        return None;
                    }
                    let dom = String::from_utf8_lossy(&buf).into_owned();
                    return (!dom.trim().is_empty()).then_some(dom);
                }
                Ok(None) => {
                    if std::time::Instant::now() >= deadline {
                        if let Err(err) = child.kill() {
                            tracing::debug!(error = %err, "failed killing timed-out Chromium dump-dom");
                        }
                        if let Err(err) = child.wait() {
                            tracing::debug!(error = %err, "failed waiting on killed Chromium dump-dom");
                        }
                        if let Err(_join_err) = stdout_reader.join() {
                            tracing::debug!("Chromium stdout reader panicked after kill");
                        }
                        return None;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(err) => {
                    tracing::debug!(error = %err, "try_wait failed on Chromium dump-dom");
                    return None;
                }
            }
        }
    }
}

fn extract_cdp_host_only(host_port: &str) -> &str {
    if let Some(after_open) = host_port.strip_prefix('[') {
        after_open.split_once(']').map_or(after_open, |(h, _)| h)
    } else {
        host_port.rsplit_once(':').map_or(host_port, |(h, _)| h)
    }
}

pub(super) fn parse_cdp_authority_host_and_port(host_port: &str) -> Result<(String, u16), String> {
    if host_port.starts_with('[') || host_port.contains(']') {
        let Some(after_open) = host_port.strip_prefix('[') else {
            return Err(format!("invalid IPv6 bracket authority '{host_port}'"));
        };
        let Some((v6_host, tail)) = after_open.split_once(']') else {
            return Err(format!("unterminated IPv6 bracket authority '{host_port}'"));
        };
        if v6_host.is_empty() {
            return Err(format!("invalid IPv6 literal '{v6_host}'"));
        }
        if let Err(v6_err) = v6_host.parse::<std::net::Ipv6Addr>() {
            return Err(format!("invalid IPv6 literal '{v6_host}': {v6_err}"));
        }
        let port = if tail.is_empty() {
            80_u16
        } else if let Some(port_s) = tail.strip_prefix(':') {
            let p = port_s
                .parse::<u16>()
                .map_err(|e| format!("invalid CDP port '{port_s}': {e}"))?;
            if p == 0 {
                return Err("CDP port must be non-zero".to_owned());
            }
            p
        } else {
            return Err(format!(
                "trailing characters after IPv6 authority '{host_port}'"
            ));
        };
        Ok((v6_host.to_owned(), port))
    } else if let Some((h, port_s)) = host_port.rsplit_once(':') {
        if h.is_empty() || h.contains(':') {
            return Err(format!("invalid CDP host '{h}'"));
        }
        let p = port_s
            .parse::<u16>()
            .map_err(|e| format!("invalid CDP port '{port_s}': {e}"))?;
        if p == 0 {
            return Err("CDP port must be non-zero".to_owned());
        }
        Ok((h.to_owned(), p))
    } else {
        if host_port.is_empty() {
            return Err("empty CDP host".to_owned());
        }
        Ok((host_port.to_owned(), 80_u16))
    }
}

pub(super) fn validate_and_resolve_cdp_endpoint(
    url: &str,
) -> Result<(std::net::SocketAddr, String, u16, String, String), String> {
    use std::net::ToSocketAddrs as _;

    let (host_port, path) = CdpBrowserClient::parse_host_port_and_path(url)
        .ok_or_else(|| format!("invalid or unsupported CDP endpoint URL: {url}"))?;
    let (host, port) = parse_cdp_authority_host_and_port(&host_port)?;
    let lower = host.trim_end_matches('.').to_ascii_lowercase();
    let is_literal_loopback = lower == "127.0.0.1" || lower == "::1" || lower == "localhost";
    if !is_literal_loopback && flm_config::is_ssrf_blocked_hostname(&host) {
        return Err(format!(
            "SSRF protection blocked CDP endpoint restricted hostname '{host}'"
        ));
    }
    if let Some(ip) = flm_config::ssrf::parse_ip_or_numeric_host(&host)
        && flm_config::ssrf::is_ssrf_blocked_ip_with_options(&ip, is_literal_loopback)
    {
        return Err(format!(
            "SSRF protection blocked CDP endpoint restricted IP '{ip}'"
        ));
    }
    let addrs: Vec<std::net::SocketAddr> = (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|e| format!("DNS lookup failed for CDP endpoint {host}:{port}: {e}"))?
        .collect();
    let Some(&first_addr) = addrs.first() else {
        return Err(format!(
            "DNS lookup returned no addresses for CDP endpoint {host}:{port}"
        ));
    };
    for addr in &addrs {
        if flm_config::ssrf::is_ssrf_blocked_ip_with_options(&addr.ip(), is_literal_loopback) {
            return Err(format!(
                "SSRF protection blocked CDP endpoint '{url}' resolved IP '{}'",
                addr.ip()
            ));
        }
    }
    let host_hdr = crate::tools::http::format_http_host_header(&host, port, port == 80);
    Ok((first_addr, host, port, host_hdr, path))
}

pub(super) fn validate_cdp_navigation_url(url: &str) -> Result<(), String> {
    let trimmed = url.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('-')
        || trimmed.contains('\\')
        || trimmed.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(
            "URL is empty or contains forbidden flag/control/whitespace characters".to_owned(),
        );
    }
    let Some(after_scheme) = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
    else {
        return Err("CDP/Chromium navigation only permits http:// or https:// URLs".to_owned());
    };
    let authority = after_scheme
        .split(['/', '?', '#', '\\'])
        .next()
        .unwrap_or(after_scheme);
    if authority.is_empty() || authority.contains('@') {
        return Err("URL has empty or credential-bearing authority".to_owned());
    }
    let host = extract_cdp_host_only(authority);
    if host.is_empty() {
        return Err("URL has empty host".to_owned());
    }
    let lower = host.trim_end_matches('.').to_ascii_lowercase();
    let is_literal_loopback = lower == "127.0.0.1" || lower == "::1" || lower == "localhost";
    if !is_literal_loopback && flm_config::is_ssrf_blocked_hostname(host) {
        return Err(format!(
            "SSRF protection blocked navigation to restricted hostname '{host}'"
        ));
    }
    if let Some(ip) = flm_config::ssrf::parse_ip_or_numeric_host(host)
        && flm_config::ssrf::is_ssrf_blocked_ip_with_options(&ip, is_literal_loopback)
    {
        return Err(format!(
            "SSRF protection blocked navigation to restricted IP '{ip}'"
        ));
    }
    Ok(())
}
