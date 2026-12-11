// verification-level: V5
//! Gate R tests for zero-config web search HTML extraction, Bing fallback, challenge
//! detection, and strict fail-loud error propagation on custom and public backends.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use flm_agent::{
    HttpSearchProvider, NetworkConfig, SearchResult, Tool, ToolError, WebSearchTool,
    tools::search::{
        DEFAULT_BING_HTML_SEARCH_ENDPOINT, DEFAULT_DDG_HTML_SEARCH_ENDPOINT,
        HTTP_STATUS_DDG_BOT_CHALLENGE, PublicSearchEndpoints, decode_ddg_redirect_url,
        decode_html_entities, detect_search_challenge, http::DEFAULT_PUBLIC_SEARCH_ENDPOINT,
        parse_bing_html_results, parse_ddg_html_results,
    },
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

const EMPTY_WIKI: &str = r#"{"query":{"search":[]}}"#;
const DDG_ANOMALY: &str = r#"<div class="anomaly-modal">challenge</div>"#;

struct Reply {
    status: &'static str,
    ct: &'static str,
    body: &'static str,
}

const fn html(status: &'static str, body: &'static str) -> Reply {
    Reply {
        status,
        ct: "text/html",
        body,
    }
}

const fn js(status: &'static str, body: &'static str) -> Reply {
    Reply {
        status,
        ct: "application/json",
        body,
    }
}

#[derive(Clone, Copy)]
enum ExpectedErr {
    Unavailable,
    ExecutionFailed,
}

fn hit(title: &str, url: &str, snippet: &str) -> SearchResult {
    SearchResult::new(title.to_owned(), url.to_owned(), snippet.to_owned())
}

struct MockServer {
    addr: SocketAddr,
    hits: Arc<AtomicUsize>,
    handle: tokio::task::JoinHandle<()>,
}

impl MockServer {
    fn count(&self) -> usize {
        self.hits.load(Ordering::SeqCst)
    }
}

async fn spawn_mock(replies: Vec<Reply>) -> MockServer {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&hits);
    let handle = tokio::spawn(async move {
        for r in replies {
            let (mut sock, _peer) = listener.accept().await.expect("accept");
            counter.fetch_add(1, Ordering::SeqCst);
            let mut buf = [0u8; 4096];
            assert!(sock.read(&mut buf).await.expect("read") > 0);
            let resp = format!(
                "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                r.status,
                r.ct,
                r.body.len(),
                r.body
            );
            sock.write_all(resp.as_bytes()).await.expect("write");
        }
    });
    MockServer { addr, hits, handle }
}

fn mk_prov(d: &MockServer, bing: String, w: &MockServer, i: &MockServer) -> HttpSearchProvider {
    HttpSearchProvider::new(DEFAULT_PUBLIC_SEARCH_ENDPOINT, None).with_public_endpoints(
        PublicSearchEndpoints {
            ddg_html: format!("http://{}/html/", d.addr),
            bing_html: bing,
            wikipedia: format!("http://{}/w/api.php", w.addr),
            ddg_instant: format!("http://{}/", i.addr),
        },
    )
}

fn mk_tool(
    ddg_srv: &MockServer,
    bing_srv: &MockServer,
    wiki_srv: &MockServer,
    instant_srv: &MockServer,
) -> WebSearchTool {
    let provider = mk_prov(
        ddg_srv,
        format!("http://{}/search", bing_srv.addr),
        wiki_srv,
        instant_srv,
    )
    .with_allow_loopback(true);
    WebSearchTool::new(Arc::new(provider))
}

async fn run_ok(tool: &WebSearchTool, q: &str) -> Value {
    tool.execute(&json!({"query": q, "limit": 5}))
        .await
        .expect("search ok")
}

async fn run_err(tool: &WebSearchTool, q: &str) -> ToolError {
    tool.execute(&json!({"query": q, "limit": 5}))
        .await
        .expect_err("expected err")
}

async fn join_all(handles: impl IntoIterator<Item = tokio::task::JoinHandle<()>>) {
    for h in handles {
        h.await.expect("join mock");
    }
}

#[test]
fn test_ddg_html_parsing_uddg_unwrapping_entities_and_snippets() {
    assert_eq!(
        DEFAULT_DDG_HTML_SEARCH_ENDPOINT,
        "https://html.duckduckgo.com/html/"
    );
    assert_eq!(
        DEFAULT_BING_HTML_SEARCH_ENDPOINT,
        "https://www.bing.com/search"
    );
    let decoded = decode_html_entities("A &amp; &quot;B&quot; &#39;C&#x27; &lt;D&gt;&nbsp;E");
    assert_eq!(decoded, "A & \"B\" 'C' <D> E");
    assert_eq!(decode_html_entities("&amp;lt;once"), "&lt;once");
    let u = "//duckduckgo.com/l/?kh=-1&amp;uddg=https%3A%2F%2Fdocs.rs%2Ftokio%2F%3Fv%3D1&amp;rut=a";
    assert_eq!(
        decode_ddg_redirect_url(u),
        Some("https://docs.rs/tokio/?v=1".to_owned())
    );
    assert!(decode_ddg_redirect_url("https://duckduckgo.com/y.js?ad_provider=x").is_none());
    assert!(
        decode_ddg_redirect_url("https://duckduckgo.com/l/?uddg=javascript%3Aalert(1)").is_none()
    );

    let doc = r#"
    <div class="result"><a class="result__a" href="https://duckduckgo.com/y.js?ad_provider=x">Ad</a></div>
    <div class="result">
      <h2><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Frust-lang.org%2F&amp;rut=1"><b>Rust</b> &amp; Systems</a></h2>
      <a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Frust-lang.org%2F">Fast &quot;safe&quot; &#39;systems&#x27; &lt;lang&gt;&nbsp;here.</a>
    </div>
    <div class="result"><a href='/l/?uddg=https%3A%2F%2Fcrates.io%2Fcrates%2Ftokio' class='result__a'>Tokio Crate</a></div>
    <div class="result">
      <a class="result__a" href="https://example.org/third">Third Hit</a>
      <div class="result__snippet">Third snippet stays on third hit.</div>
    </div>"#;

    let expected = vec![
        hit(
            "Rust & Systems",
            "https://rust-lang.org/",
            "Fast \"safe\" 'systems' <lang> here.",
        ),
        hit("Tokio Crate", "https://crates.io/crates/tokio", ""),
        hit(
            "Third Hit",
            "https://example.org/third",
            "Third snippet stays on third hit.",
        ),
    ];
    assert_eq!(parse_ddg_html_results(doc, 5), expected);
    assert_eq!(parse_ddg_html_results(doc, 1).len(), 1);
}

#[test]
fn test_bing_html_parsing_b_algo_and_click_tracker_unwrapping() {
    let tracked = format!(
        "https://www.bing.com/ck/a?!&&p=1&amp;u=a1{}&amp;ntb=1",
        URL_SAFE_NO_PAD.encode("https://tokio.rs/tokio/tutorial")
    );
    let doc = format!(
        r#"<ol id="b_results">
        <li class="b_algo">
          <h2><a href="https://www.rust-lang.org/"><strong>Rust</strong> Language</a></h2>
          <div class="b_caption"><p>Empowering &amp; reliable &#39;software&#x27;.</p></div>
          <ul><li>Sitelink ignored</li></ul>
        </li>
        <li class="b_algo b_algoBig">
          <h2><a href="{tracked}">Tokio Tutorial</a></h2>
          <p>Async runtime guide &lt;v1&gt;.</p>
        </li></ol>"#
    );
    let expected = vec![
        hit(
            "Rust Language",
            "https://www.rust-lang.org/",
            "Empowering & reliable 'software'.",
        ),
        hit(
            "Tokio Tutorial",
            "https://tokio.rs/tokio/tutorial",
            "Async runtime guide <v1>.",
        ),
    ];
    assert_eq!(parse_bing_html_results(&doc, 5), expected);
}

#[tokio::test]
async fn test_challenge_detection_fails_loudly_without_retrying() {
    assert!(detect_search_challenge(HTTP_STATUS_DDG_BOT_CHALLENGE, "<html>wait</html>").is_some());
    for marker in [
        DDG_ANOMALY,
        r#"<div id="cc-captcha"></div>"#,
        r#"<div class="g-recaptcha"></div>"#,
        r#"<div class="cf-turnstile"></div>"#,
        "<p>Please verify you are a human</p>",
    ] {
        assert!(
            detect_search_challenge(200, marker).is_some(),
            "missed {marker}"
        );
    }
    assert!(
        detect_search_challenge(200, r#"<a class="result__a" href="https://a.test">A</a>"#)
            .is_none()
    );

    let ddg = spawn_mock(vec![html("202 Accepted", DDG_ANOMALY)]).await;
    let bing = spawn_mock(vec![html(
        "200 OK",
        r#"<div class="cf-turnstile">Please verify you are a human</div>"#,
    )])
    .await;
    let wiki = spawn_mock(vec![js("200 OK", EMPTY_WIKI)]).await;
    let ia = spawn_mock(vec![js("200 OK", "{}")]).await;

    let tool = mk_tool(&ddg, &bing, &wiki, &ia);
    let err = run_err(&tool, "latest release").await;
    assert!(matches!(err, ToolError::Unavailable { .. }), "got {err:?}");
    let detail = format!("{err}");
    assert!(
        detail.contains("ddg_html")
            && detail.contains("bing_html")
            && detail.contains("bot challenge")
    );
    assert_eq!(ddg.count(), 1, "must not retry DDG challenge");
    assert_eq!(bing.count(), 1, "must not retry Bing challenge");
    join_all([ddg.handle, bing.handle, wiki.handle, ia.handle]).await;
}

#[tokio::test]
async fn test_public_priority_dedup_bing_fallback_and_all_failed_aggregation() {
    let ddg_ok = spawn_mock(vec![html("200 OK", r#"<a class="result__a" href="https://rust-lang.org/">Rust Web</a><a class="result__snippet">Live</a>"#)]).await;
    let bing_idle = spawn_mock(vec![]).await;
    let wiki_ok = spawn_mock(vec![js(
        "200 OK",
        r#"{"query":{"search":[{"title":"Rust","snippet":"Wiki"}]}}"#,
    )])
    .await;
    let ia_ok = spawn_mock(vec![js("200 OK", r#"{"Heading":"Rust","AbstractText":"Dup","AbstractURL":"https://rust-lang.org","Results":[],"RelatedTopics":[{"FirstURL":"https://crates.io/","Text":"Crates - Reg"}]}"#)]).await;

    let out1 = run_ok(&mk_tool(&ddg_ok, &bing_idle, &wiki_ok, &ia_ok), "rust").await;
    let urls: Vec<&str> = out1["results"]
        .as_array()
        .expect("results")
        .iter()
        .filter_map(|r| r.get("url").and_then(Value::as_str))
        .collect();
    assert_eq!(
        urls,
        vec![
            "https://rust-lang.org/",
            "https://en.wikipedia.org/wiki/Rust",
            "https://crates.io/"
        ]
    );
    assert_eq!(bing_idle.count(), 0);
    bing_idle.handle.abort();
    join_all([ddg_ok.handle, wiki_ok.handle, ia_ok.handle]).await;

    let ddg_fb = spawn_mock(vec![
        html("202 Accepted", DDG_ANOMALY),
        html("503 Service Unavailable", "down"),
    ])
    .await;
    let bing_fb = spawn_mock(vec![
        html("200 OK", r#"<li class="b_algo"><h2><a href="https://ziglang.org/">Zig</a></h2><p>Fallback.</p></li>"#),
        html("502 Bad Gateway", "bad gw"),
    ])
    .await;
    let wiki_s = spawn_mock(vec![
        js("200 OK", EMPTY_WIKI),
        js("500 Internal Server Error", r#"{"error":"w"}"#),
    ])
    .await;
    let ia_s = spawn_mock(vec![
        js("200 OK", "{}"),
        js("429 Too Many Requests", r#"{"error":"r"}"#),
    ])
    .await;
    let tool2 = mk_tool(&ddg_fb, &bing_fb, &wiki_s, &ia_s);

    let fb = run_ok(&tool2, "zig").await;
    assert_eq!(
        fb["results"][0]["url"].as_str(),
        Some("https://ziglang.org/")
    );

    let err = run_err(&tool2, "zig").await;
    assert!(matches!(err, ToolError::Unavailable { .. }));
    let msg = format!("{err}");
    for label in ["ddg_html", "wikipedia", "ddg_instant", "bing_html"] {
        assert!(msg.contains(label), "missing '{label}' in {msg}");
    }
    join_all([ddg_fb.handle, bing_fb.handle, wiki_s.handle, ia_s.handle]).await;
}

#[tokio::test]
async fn test_bing_fallback_blocked_by_network_config_surfaces_explicit_error() {
    let ddg = spawn_mock(vec![html("202 Accepted", DDG_ANOMALY)]).await;
    let wiki = spawn_mock(vec![js("200 OK", EMPTY_WIKI)]).await;
    let ia = spawn_mock(vec![js("200 OK", "{}")]).await;
    let net = NetworkConfig {
        allowed_domains: vec!["127.0.0.1".to_owned()],
        blocked_domains: vec!["bing.com".to_owned()],
        ..NetworkConfig::default()
    };
    let prov = mk_prov(
        &ddg,
        DEFAULT_BING_HTML_SEARCH_ENDPOINT.to_owned(),
        &wiki,
        &ia,
    )
    .with_network_config(&net);
    let err = run_err(&WebSearchTool::new(Arc::new(prov)), "blocked bing").await;
    let detail = format!("{err}");
    assert!(
        detail.contains("bing_html") && detail.contains("not in the allowed host list"),
        "got {detail}"
    );
    join_all([ddg.handle, wiki.handle, ia.handle]).await;
}

#[tokio::test]
async fn test_custom_endpoint_errors_invalid_json_and_unrecognized_envelopes_fail_loudly() {
    let srv = spawn_mock(vec![
        js("403 Forbidden", r#"{"error":"denied"}"#),
        html("503 Service Unavailable", "overloaded"),
        js("200 OK", "{not valid json"),
        html("200 OK", r#"<div class="cf-turnstile"></div>"#),
        js("200 OK", r#"{"status":"error","detail":"quota exceeded"}"#),
        js("200 OK", r#"[{"unexpected_field":123}]"#),
        js("200 OK", r#"{"results":[]}"#),
    ])
    .await;
    let prov = HttpSearchProvider::new(format!("http://{}/search", srv.addr), None)
        .with_allow_loopback(true);
    let tool = WebSearchTool::new(Arc::new(prov));
    let expected = [
        ExpectedErr::Unavailable,
        ExpectedErr::Unavailable,
        ExpectedErr::ExecutionFailed,
        ExpectedErr::Unavailable,
        ExpectedErr::ExecutionFailed,
        ExpectedErr::ExecutionFailed,
    ];
    for (idx, kind) in expected.iter().enumerate() {
        let err = run_err(&tool, &format!("q{idx}")).await;
        match kind {
            ExpectedErr::Unavailable => assert!(
                matches!(err, ToolError::Unavailable { .. }),
                "q{idx}: {err:?}"
            ),
            ExpectedErr::ExecutionFailed => assert!(
                matches!(err, ToolError::ExecutionFailed { .. }),
                "q{idx}: {err:?}"
            ),
        }
    }
    let ok = run_ok(&tool, "q_empty").await;
    assert_eq!(ok.get("count").and_then(Value::as_u64), Some(0));
    srv.handle.await.expect("join custom mock");
}

#[tokio::test]
async fn test_clean_html_unclosed_tag_fragment_non_ddg_uddg_and_200_challenge_term_query() {
    use flm_agent::tools::search::ddg_html::clean_html_text;
    assert_eq!(clean_html_text("foo <bar"), "foo <bar");
    assert_eq!(clean_html_text("a<b>c</b> def <trunc"), "ac def <trunc");
    assert_eq!(
        decode_ddg_redirect_url("https://example.com/page?uddg=https%3A%2F%2Fother.test"),
        Some("https://example.com/page?uddg=https%3A%2F%2Fother.test".to_owned())
    );
    assert_eq!(
        decode_ddg_redirect_url("https://duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.rs%2F#frag"),
        Some("https://docs.rs/".to_owned())
    );
    let b64 = URL_SAFE_NO_PAD.encode("https://tokio.rs/");
    let bing_doc = format!(
        r#"<ol><li class="b_algo"><h2><a href="https://www.bing.com/ck/a?u=a1{b64}#frag">Tokio</a></h2><p>Docs</p></li></ol>"#
    );
    assert_eq!(
        parse_bing_html_results(&bing_doc, 5),
        vec![hit("Tokio", "https://tokio.rs/", "Docs")]
    );

    // Legitimate HTTP 200 search echoing challenge markers alongside valid results must succeed.
    let ddg = spawn_mock(vec![html(
        "200 OK",
        r#"<input value="cf-turnstile g-recaptcha"/><a class="result__a" href="https://developers.cloudflare.com/turnstile/">cf-turnstile guide</a><a class="result__snippet">Compare cf-turnstile with g-recaptcha.</a>"#,
    )])
    .await;
    let bing = spawn_mock(vec![]).await;
    let wiki = spawn_mock(vec![js("200 OK", EMPTY_WIKI)]).await;
    let ia = spawn_mock(vec![js("200 OK", "{}")]).await;
    let tool = mk_tool(&ddg, &bing, &wiki, &ia);
    let res = run_ok(&tool, "cf-turnstile").await;
    assert_eq!(res.get("count").and_then(Value::as_u64), Some(1));
    join_all([ddg.handle, bing.handle, wiki.handle, ia.handle]).await;
}
