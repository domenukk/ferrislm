#![forbid(unsafe_code)]
//! RFC 8414/7591 OAuth 2.0 PKCE discovery, token exchange, and atomic credential store.

#[cfg(all(unix, not(target_arch = "wasm32")))]
use super::OAUTH_CREDENTIAL_FILE_MODE;
use super::{
    BTreeMap, Duration, DynamicClientRegistrationRequest, DynamicClientRegistrationResponse,
    McpError, OAuthServerMetadata, OAuthTokenCredential, OAuthTokenResponse,
    PKCE_CHALLENGE_METHOD_S256, Path, PathBuf, PkceChallengePair, SystemTime, UNIX_EPOCH,
    WELL_KNOWN_OAUTH_SERVER_PATH, fill_os_csprng, oauth_io_err, oauth_proto_err, percent_encode,
    simple_http_request,
};
#[cfg(not(target_arch = "wasm32"))]
use super::{
    LoopbackOAuthCallbackServer, is_literal_loopback_oauth_host, parse_http_url,
    validate_oauth_endpoint_policy_ext,
};

/// Discover RFC 8414 OAuth 2.0 Authorization Server Metadata for `issuer_url`.
///
/// # Errors
/// Returns [`McpError`] if the discovery endpoint fails or does not support `S256` PKCE.
pub async fn discover_rfc8414_metadata(issuer_url: &str) -> Result<OAuthServerMetadata, McpError> {
    let base = issuer_url.trim_end_matches('/');
    #[cfg(not(target_arch = "wasm32"))]
    let (issuer_loopback_host, issuer_allow_loopback) = {
        let (is_tls, issuer_host, _port, _path) = parse_http_url(base)?;
        let lb = is_literal_loopback_oauth_host(&issuer_host);
        let allow_plaintext_lb = !is_tls && lb;
        validate_oauth_endpoint_policy_ext(base, lb, allow_plaintext_lb)?;
        (lb, allow_plaintext_lb)
    };
    let discovery_url = format!("{base}{WELL_KNOWN_OAUTH_SERVER_PATH}");
    let (status, body) = simple_http_request("GET", &discovery_url, None, None).await?;
    if status != 200 {
        return Err(oauth_proto_err(format!(
            "RFC 8414 discovery failed at {discovery_url} with HTTP {status}: {body}"
        )));
    }
    let metadata: OAuthServerMetadata = serde_json::from_str(&body)
        .map_err(|e| oauth_proto_err(format!("Invalid RFC 8414 metadata JSON: {e}")))?;
    if metadata.issuer.trim().trim_end_matches('/') != base {
        return Err(oauth_proto_err(format!(
            "RFC 8414 §3.3 issuer mismatch: expected '{base}', got '{}'",
            metadata.issuer
        )));
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        validate_oauth_endpoint_policy_ext(
            &metadata.authorization_endpoint,
            issuer_loopback_host,
            issuer_allow_loopback,
        )?;
        validate_oauth_endpoint_policy_ext(
            &metadata.token_endpoint,
            issuer_loopback_host,
            issuer_allow_loopback,
        )?;
        if let Some(ref reg_ep) = metadata.registration_endpoint {
            validate_oauth_endpoint_policy_ext(
                reg_ep,
                issuer_loopback_host,
                issuer_allow_loopback,
            )?;
        }
    }
    if !metadata.code_challenge_methods_supported.is_empty()
        && !metadata
            .code_challenge_methods_supported
            .iter()
            .any(|m| m.eq_ignore_ascii_case(PKCE_CHALLENGE_METHOD_S256))
    {
        return Err(oauth_proto_err(
            "Authorization server does not support PKCE S256 challenge method".to_owned(),
        ));
    }
    Ok(metadata)
}

/// Register a dynamic OAuth 2.0 client via RFC 7591 (`POST /register`).
///
/// # Errors
/// Returns [`McpError`] if registration fails or returns invalid JSON.
pub async fn register_rfc7591_dynamic_client(
    registration_endpoint: &str,
    client_name: &str,
    redirect_uri: &str,
) -> Result<DynamicClientRegistrationResponse, McpError> {
    let req = DynamicClientRegistrationRequest {
        client_name: client_name.to_owned(),
        redirect_uris: vec![redirect_uri.to_owned()],
        grant_types: vec!["authorization_code".to_owned(), "refresh_token".to_owned()],
        response_types: vec!["code".to_owned()],
        token_endpoint_auth_method: "none".to_owned(),
    };
    let req_json = serde_json::to_string(&req)
        .map_err(|e| oauth_proto_err(format!("Failed serializing RFC 7591 request: {e}")))?;
    let (status, body) = simple_http_request(
        "POST",
        registration_endpoint,
        Some("application/json"),
        Some(&req_json),
    )
    .await?;
    if status != 200 && status != 201 {
        return Err(oauth_proto_err(format!(
            "RFC 7591 dynamic client registration failed with HTTP {status}: {body}"
        )));
    }
    serde_json::from_str(&body)
        .map_err(|e| oauth_proto_err(format!("Invalid RFC 7591 registration JSON: {e}")))
}

/// Build the full OAuth 2.0 authorization URL with `code_challenge` and `code_challenge_method=S256`.
#[must_use]
pub fn build_authorization_url(
    metadata: &OAuthServerMetadata,
    client_id: &str,
    redirect_uri: &str,
    state: &str,
    pkce: &PkceChallengePair,
    scopes: &[String],
) -> String {
    let scope_str = if scopes.is_empty() {
        "mcp:tools mcp:resources mcp:prompts".to_owned()
    } else {
        scopes.join(" ")
    };
    let query_sep = if metadata.authorization_endpoint.contains('?') {
        '&'
    } else {
        '?'
    };
    format!(
        "{}{query_sep}response_type=code&client_id={}&redirect_uri={}&state={}&code_challenge={}&code_challenge_method={}&scope={}",
        metadata.authorization_endpoint,
        percent_encode(client_id),
        percent_encode(redirect_uri),
        percent_encode(state),
        percent_encode(&pkce.code_challenge),
        percent_encode(&pkce.challenge_method),
        percent_encode(&scope_str),
    )
}

/// Exchange an authorization code + `code_verifier` at `token_endpoint` for an [`OAuthTokenResponse`].
///
/// # Errors
/// Returns [`McpError`] if the token exchange fails.
pub async fn exchange_authorization_code(
    token_endpoint: &str,
    client_id: &str,
    redirect_uri: &str,
    code: &str,
    code_verifier: &str,
) -> Result<OAuthTokenResponse, McpError> {
    let form_body = format!(
        "grant_type=authorization_code&client_id={}&redirect_uri={}&code={}&code_verifier={}",
        percent_encode(client_id),
        percent_encode(redirect_uri),
        percent_encode(code),
        percent_encode(code_verifier),
    );
    let (status, body) = simple_http_request(
        "POST",
        token_endpoint,
        Some("application/x-www-form-urlencoded"),
        Some(&form_body),
    )
    .await?;
    if status != 200 {
        return Err(oauth_proto_err(format!(
            "OAuth token exchange failed with HTTP {status}: {body}"
        )));
    }
    serde_json::from_str(&body)
        .map_err(|e| oauth_proto_err(format!("Invalid OAuth token response JSON: {e}")))
}

/// Refresh an expired access token using `grant_type=refresh_token`.
///
/// # Errors
/// Returns [`McpError`] if token refresh fails.
pub async fn refresh_access_token(
    token_endpoint: &str,
    client_id: &str,
    refresh_token: &str,
) -> Result<OAuthTokenResponse, McpError> {
    let form_body = format!(
        "grant_type=refresh_token&client_id={}&refresh_token={}",
        percent_encode(client_id),
        percent_encode(refresh_token),
    );
    let (status, body) = simple_http_request(
        "POST",
        token_endpoint,
        Some("application/x-www-form-urlencoded"),
        Some(&form_body),
    )
    .await?;
    if status != 200 {
        return Err(oauth_proto_err(format!(
            "OAuth token refresh failed with HTTP {status}: {body}"
        )));
    }
    serde_json::from_str(&body)
        .map_err(|e| oauth_proto_err(format!("Invalid OAuth refresh response JSON: {e}")))
}

/// Credential store persisting MCP OAuth 2.0 tokens with strict `0600` Unix permissions.
#[derive(Debug, Clone)]
pub struct OAuthCredentialStore {
    path: PathBuf,
}

impl OAuthCredentialStore {
    /// Create a credential store backed by `path`.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Return the path of the credential store file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Save a credential for `credential.server` and enforce `0600` file permissions.
    ///
    /// # Errors
    /// Returns [`McpError`] if file creation, serialization, or permission enforcement fails.
    pub fn save_credential(&self, credential: &OAuthTokenCredential) -> Result<(), McpError> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| oauth_io_err(e.to_string()))?;
        }
        let mut all = if self.path.exists() {
            match self.load_all() {
                Ok(loaded) => loaded,
                Err(err) => {
                    tracing::warn!(error = %err, "failed to load existing oauth credentials, starting fresh");
                    BTreeMap::new()
                }
            }
        } else {
            BTreeMap::new()
        };
        all.insert(credential.server.clone(), credential.clone());
        let serialized = serde_json::to_string_pretty(&all)
            .map_err(|e| oauth_proto_err(format!("Failed serializing credential store: {e}")))?;
        write_credential_file_atomic_0600(&self.path, serialized.as_bytes())?;
        self.enforce_mode_0600()?;
        Ok(())
    }

    /// Load a stored credential for `server`, verifying `0600` permissions first.
    ///
    /// # Errors
    /// Returns [`McpError`] if permissions are not `0600` or if the file cannot be parsed.
    pub fn load_credential(&self, server: &str) -> Result<Option<OAuthTokenCredential>, McpError> {
        if !self.path.exists() {
            return Ok(None);
        }
        self.verify_permissions_0600()?;
        let all = self.load_all()?;
        Ok(all.get(server).cloned())
    }

    /// Load all stored credentials from disk.
    ///
    /// # Errors
    /// Returns [`McpError`] if the store cannot be read or parsed.
    pub fn load_all(&self) -> Result<BTreeMap<String, OAuthTokenCredential>, McpError> {
        let raw = std::fs::read_to_string(&self.path).map_err(|e| oauth_io_err(e.to_string()))?;
        serde_json::from_str(&raw)
            .map_err(|e| oauth_proto_err(format!("Corrupt OAuth credential store: {e}")))
    }

    fn enforce_mode_0600(&self) -> Result<(), McpError> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = std::fs::Permissions::from_mode(OAUTH_CREDENTIAL_FILE_MODE);
            std::fs::set_permissions(&self.path, perms).map_err(|e| oauth_io_err(e.to_string()))
        }
        #[cfg(not(unix))]
        {
            let meta = std::fs::metadata(&self.path).map_err(|e| oauth_io_err(e.to_string()))?;
            if !meta.is_file() {
                return Err(oauth_proto_err(format!(
                    "Credential path {} is not a regular file",
                    self.path.display()
                )));
            }
            Ok(())
        }
    }

    /// Verify that the credential file has exact `0600` Unix permissions (`mode & 0o777 == 0o600`).
    ///
    /// # Errors
    /// Returns [`McpError`] if permissions are wider than `0600`.
    pub fn verify_permissions_0600(&self) -> Result<u32, McpError> {
        let meta = std::fs::metadata(&self.path).map_err(|e| oauth_io_err(e.to_string()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = meta.permissions().mode() & 0o777;
            if mode != OAUTH_CREDENTIAL_FILE_MODE {
                return Err(oauth_proto_err(format!(
                    "Insecure credential file mode {mode:04o} on {}; expected {:04o}",
                    self.path.display(),
                    OAUTH_CREDENTIAL_FILE_MODE
                )));
            }
            Ok(mode)
        }
        #[cfg(not(unix))]
        {
            if !meta.is_file() {
                return Err(oauth_proto_err(format!(
                    "Credential path {} is not a regular file",
                    self.path.display()
                )));
            }
            Ok(crate::mcp::OAUTH_CREDENTIAL_FILE_MODE)
        }
    }
}

/// Complete end-to-end OAuth 2.0 PKCE loopback authentication flow:
/// 1. RFC 8414 metadata discovery (`/.well-known/oauth-authorization-server`)
/// 2. Ephemeral `127.0.0.1:0/oauth/callback` listener bind
/// 3. RFC 7591 dynamic client registration (`POST /register`)
/// 4. PKCE `S256` challenge & authorization URL generation
/// 5. Loopback authorization callback reception & `state` verification
/// 6. Code -> token exchange (`POST /token`)
/// 7. Persistence to `store` with `0600` file permissions.
///
/// # Errors
/// Returns [`McpError`] if any phase of the PKCE handshake fails.
pub async fn run_oauth_pkce_loopback_flow<F>(
    server_name: &str,
    issuer_url: &str,
    scopes: &[String],
    store: &OAuthCredentialStore,
    on_authorize_url_ready: F,
) -> Result<OAuthTokenCredential, McpError>
where
    F: FnOnce(String),
{
    let metadata = discover_rfc8414_metadata(issuer_url).await?;
    let listener = LoopbackOAuthCallbackServer::bind().await?;
    let redirect_uri = listener.redirect_uri();

    let client_id = if let Some(reg_endpoint) = &metadata.registration_endpoint {
        let reg =
            register_rfc7591_dynamic_client(reg_endpoint, "flm-mcp-client", &redirect_uri).await?;
        reg.client_id
    } else {
        format!("flm-static-{server_name}")
    };

    let pkce = PkceChallengePair::generate();
    let state_pair = PkceChallengePair::generate();
    let csrf_state = state_pair.code_challenge[..24].to_owned();

    let auth_url = build_authorization_url(
        &metadata,
        &client_id,
        &redirect_uri,
        &csrf_state,
        &pkce,
        scopes,
    );
    on_authorize_url_ready(auth_url);

    let receipt = listener
        .wait_for_callback(&csrf_state, Duration::from_secs(30))
        .await?;
    let token_resp = exchange_authorization_code(
        &metadata.token_endpoint,
        &client_id,
        &redirect_uri,
        &receipt.code,
        &pkce.code_verifier,
    )
    .await?;

    let obtained_at_epoch_secs = match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_secs(),
        Err(err) => {
            tracing::warn!(error = %err, "system clock is before unix epoch");
            0
        }
    };

    let credential = OAuthTokenCredential {
        server: server_name.to_owned(),
        issuer: metadata.issuer,
        client_id,
        token_endpoint: metadata.token_endpoint,
        access_token: token_resp.access_token,
        refresh_token: token_resp.refresh_token,
        token_type: token_resp.token_type,
        expires_in: token_resp.expires_in,
        obtained_at_epoch_secs,
        scope: token_resp.scope,
    };

    store.save_credential(&credential)?;
    Ok(credential)
}

fn write_credential_file_atomic_0600(path: &Path, bytes: &[u8]) -> Result<(), McpError> {
    use std::io::Write as _;
    let mut nonce = [0_u8; 8];
    fill_os_csprng(&mut nonce);
    let mut hex_nonce = String::with_capacity(16);
    for b in nonce {
        if let Some(hi) = char::from_digit(u32::from(b >> 4), 16) {
            hex_nonce.push(hi);
        }
        if let Some(lo) = char::from_digit(u32::from(b & 0x0f), 16) {
            hex_nonce.push(lo);
        }
    }
    let tmp_path = path.with_extension(format!("tmp.{hex_nonce}"));
    #[cfg(unix)]
    let mut file = {
        use std::os::unix::fs::OpenOptionsExt as _;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(OAUTH_CREDENTIAL_FILE_MODE)
            .open(&tmp_path)
            .map_err(|e| oauth_io_err(e.to_string()))?
    };
    #[cfg(not(unix))]
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .map_err(|e| oauth_io_err(e.to_string()))?;
    if let Err(err) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        if let Err(rm_err) = std::fs::remove_file(&tmp_path) {
            tracing::debug!(error = %rm_err, "failed removing temporary oauth credential file");
        }
        return Err(oauth_io_err(err.to_string()));
    }
    drop(file);
    std::fs::rename(&tmp_path, path).map_err(|e| {
        if let Err(rm_err) = std::fs::remove_file(&tmp_path) {
            tracing::debug!(error = %rm_err, "failed removing temporary oauth credential file after rename error");
        }
        oauth_io_err(e.to_string())
    })
}
