// verification-level: V5
//! Integration tests for the persisted trajectory and session routes.
//!
//! Covers `GET /v1/flm/conversations/{id}/messages`, `GET .../messages/{msg}`, and
//! `GET|PUT /v1/flm/session` against a real `flm-chat` store attached to the server, the
//! typed `NotAttached` failure of the standalone path, and bearer-auth enforcement.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{error::Error, path::PathBuf, sync::Arc, time::Duration};

use flm_agent::MockScriptBackend;
use flm_chat::{
    ChatApp, ChatConfig, ConversationId, InFlightTurnRef, PresetId, SessionState,
    TrajectoryMessage, TrajectoryPage, TurnId,
};
use flm_serve::{
    ServeConfig, Server,
    names::{
        HEADER_AUTHORIZATION, HEADER_BEARER_PREFIX, HEADER_CONTENT_TYPE, MIME_APPLICATION_JSON,
        PATH_V1_FLM_SESSION,
    },
    state::TrajectoryStoreAttachment,
};
use flm_testkit::MockBackend;
use reqwest::StatusCode;

const TEST_MODEL_NAME: &str = "trajectory-routes-test-model";
const TEST_API_KEY: &str = "trajectory-routes-secret-key-0123456789";
const TEST_TURN_COUNT: usize = 4;
const TEST_PAGE_LIMIT: usize = 3;
const TEST_USER_PROMPT_PREFIX: &str = "prompt";
const TEST_ASSISTANT_REPLY_PREFIX: &str = "reply";
const TEST_SCROLL_ANCHOR: &str = "msg-anchor-42";
const TEST_COMPOSER_DRAFT: &str = "unsent draft text";
const TEST_TURN_ID: &str = "turn_in_flight_1";
const TEST_STARTED_AT_SECS: u64 = 1_700_000_000;
const HTTP_TIMEOUT: Duration = Duration::from_secs(15);
const CONNECT_ATTEMPTS: usize = 50;
const CONNECT_BACKOFF: Duration = Duration::from_millis(10);
/// Percent-encoded NUL byte: the only byte `ConversationId` rejects as malformed.
const MALFORMED_CONVERSATION_ID_SEGMENT: &str = "%00";
const UNKNOWN_MESSAGE_ID: &str = "msg_does_not_exist";

struct TempStoreDir {
    path: PathBuf,
}

impl TempStoreDir {
    fn new() -> Result<Self, std::io::Error> {
        let path =
            std::env::temp_dir().join(format!("flm-serve-trajectory-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for TempStoreDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(path = %self.path.display(), "failed to remove temp store dir: {e}");
        }
    }
}

struct SeededStore {
    _dir: TempStoreDir,
    app: Arc<ChatApp>,
    conversation: ConversationId,
    /// Message identifiers of the active branch in chronological order.
    message_ids: Vec<String>,
}

async fn seed_store() -> Result<SeededStore, Box<dyn Error>> {
    let dir = TempStoreDir::new()?;
    let backend = Arc::new(MockScriptBackend::new(Vec::new()));
    let app = ChatApp::open(ChatConfig::new(&dir.path), backend).await?;
    let conversation = app.create(PresetId::assistant()).await?;
    let mut tree = app.get_conversation(&conversation).await?;
    let mut message_ids = Vec::with_capacity(TEST_TURN_COUNT * 2);
    for turn in 0..TEST_TURN_COUNT {
        let user =
            tree.append_user_message(format!("{TEST_USER_PROMPT_PREFIX}-{turn}"), Vec::new())?;
        message_ids.push(user.as_str().to_owned());
        let assistant =
            tree.append_assistant_message(format!("{TEST_ASSISTANT_REPLY_PREFIX}-{turn}"))?;
        message_ids.push(assistant.as_str().to_owned());
    }
    app.save_conversation(&conversation, tree).await?;
    Ok(SeededStore {
        _dir: dir,
        app: Arc::new(app),
        conversation,
        message_ids,
    })
}

struct RunningServer {
    server: Arc<Server>,
    base_url: String,
    task: Option<tokio::task::JoinHandle<()>>,
    client: reqwest::Client,
}

impl RunningServer {
    async fn start(
        config: ServeConfig,
        attachment: TrajectoryStoreAttachment,
    ) -> Result<Self, Box<dyn Error>> {
        let backend = Arc::new(MockBackend::new(TEST_MODEL_NAME));
        let server = Arc::new(Server::bind_with_trajectory_store(
            "127.0.0.1:0",
            backend,
            config,
            attachment,
        )?);
        let port = server.local_addr()?.port();
        let runner = Arc::clone(&server);
        let task = tokio::spawn(async move {
            if let Err(e) = runner.run().await {
                tracing::debug!("server task exited: {e}");
            }
        });
        let mut connected = false;
        for _ in 0..CONNECT_ATTEMPTS {
            let attempt = tokio::net::TcpStream::connect(("127.0.0.1", port)).await;
            if attempt.is_ok() {
                connected = true;
                break;
            }
            tokio::time::sleep(CONNECT_BACKOFF).await;
        }
        if !connected {
            return Err("timed out waiting for server to accept connections".into());
        }
        let client = reqwest::Client::builder().timeout(HTTP_TIMEOUT).build()?;
        Ok(Self {
            server,
            base_url: format!("http://127.0.0.1:{port}"),
            task: Some(task),
            client,
        })
    }

    async fn get(
        &self,
        path: &str,
        bearer: Option<&str>,
    ) -> Result<(StatusCode, String), Box<dyn Error>> {
        let mut req = self.client.get(format!("{}{path}", self.base_url));
        if let Some(token) = bearer {
            req = req.header(
                HEADER_AUTHORIZATION,
                format!("{HEADER_BEARER_PREFIX}{token}"),
            );
        }
        let resp = req.send().await?;
        let status = resp.status();
        let text = resp.text().await?;
        Ok((status, text))
    }

    async fn put_json(
        &self,
        path: &str,
        body: String,
    ) -> Result<(StatusCode, String), Box<dyn Error>> {
        let resp = self
            .client
            .put(format!("{}{path}", self.base_url))
            .header(HEADER_CONTENT_TYPE, MIME_APPLICATION_JSON)
            .body(body)
            .send()
            .await?;
        let status = resp.status();
        let text = resp.text().await?;
        Ok((status, text))
    }

    async fn shutdown(mut self) {
        self.server.shutdown();
        if let Some(task) = self.task.take()
            && let Err(e) = task.await
        {
            tracing::warn!("server task join failed: {e}");
        }
    }
}

fn messages_path(conversation: &ConversationId) -> String {
    format!("/v1/flm/conversations/{}/messages", conversation.as_str())
}

fn message_path(conversation: &ConversationId, message: &str) -> String {
    format!(
        "/v1/flm/conversations/{}/messages/{message}",
        conversation.as_str()
    )
}

#[tokio::test]
async fn trajectory_page_route_matches_store_projection() -> Result<(), Box<dyn Error>> {
    let seeded = seed_store().await?;
    let server = RunningServer::start(
        ServeConfig::default(),
        TrajectoryStoreAttachment::Attached(Arc::clone(&seeded.app)),
    )
    .await?;

    let (status, body) = server
        .get(&messages_path(&seeded.conversation), None)
        .await?;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let page: TrajectoryPage = serde_json::from_str(&body)?;
    assert_eq!(page.total_messages, TEST_TURN_COUNT * 2);
    assert_eq!(page.messages.len(), TEST_TURN_COUNT * 2);
    assert!(!page.has_older);
    assert_eq!(page.human_prompt_anchors.len(), TEST_TURN_COUNT);
    let served_ids: Vec<String> = page
        .messages
        .iter()
        .map(|m| m.id.as_str().to_owned())
        .collect();
    assert_eq!(served_ids, seeded.message_ids);

    let expected_tree = seeded.app.get_conversation(&seeded.conversation).await?;
    let expected = flm_chat::build_trajectory_page(&expected_tree, None, TEST_TURN_COUNT * 2)?;
    assert_eq!(
        page, expected,
        "HTTP projection must equal the in-process projection"
    );

    let (status, body) = server
        .get(
            &format!(
                "{}?before_index={}&limit={TEST_PAGE_LIMIT}",
                messages_path(&seeded.conversation),
                TEST_TURN_COUNT * 2 - 1
            ),
            None,
        )
        .await?;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let older: TrajectoryPage = serde_json::from_str(&body)?;
    assert_eq!(older.end_index, TEST_TURN_COUNT * 2 - 1);
    assert_eq!(older.start_index, TEST_TURN_COUNT * 2 - 1 - TEST_PAGE_LIMIT);
    assert_eq!(older.messages.len(), TEST_PAGE_LIMIT);
    assert!(older.has_older);

    let (status, body) = server
        .get(
            &format!("{}?limit=0", messages_path(&seeded.conversation)),
            None,
        )
        .await?;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");

    let (status, body) = server
        .get(
            &messages_path(&ConversationId::new("conv_missing_for_test")),
            None,
        )
        .await?;
    assert_eq!(status, StatusCode::NOT_FOUND, "body: {body}");

    let (status, body) = server
        .get(
            &format!("/v1/flm/conversations/{MALFORMED_CONVERSATION_ID_SEGMENT}/messages"),
            None,
        )
        .await?;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");

    server.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn full_payload_route_returns_message_or_404() -> Result<(), Box<dyn Error>> {
    let seeded = seed_store().await?;
    let server = RunningServer::start(
        ServeConfig::default(),
        TrajectoryStoreAttachment::Attached(Arc::clone(&seeded.app)),
    )
    .await?;

    let last_id = seeded
        .message_ids
        .last()
        .ok_or("seeded store has no messages")?;
    let (status, body) = server
        .get(&message_path(&seeded.conversation, last_id), None)
        .await?;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let message: TrajectoryMessage = serde_json::from_str(&body)?;
    assert_eq!(message.id.as_str(), last_id);
    assert_eq!(message.role, flm_agent::Role::Assistant);
    assert_eq!(message.sibling_branches.len(), 1);
    assert_eq!(message.active_sibling_index, 0);

    let (status, body) = server
        .get(
            &message_path(&seeded.conversation, UNKNOWN_MESSAGE_ID),
            None,
        )
        .await?;
    assert_eq!(status, StatusCode::NOT_FOUND, "body: {body}");

    server.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn session_route_round_trips_through_store() -> Result<(), Box<dyn Error>> {
    let seeded = seed_store().await?;
    let server = RunningServer::start(
        ServeConfig::default(),
        TrajectoryStoreAttachment::Attached(Arc::clone(&seeded.app)),
    )
    .await?;

    let (status, body) = server.get(PATH_V1_FLM_SESSION, None).await?;
    assert_eq!(status, StatusCode::NO_CONTENT, "body: {body}");

    let expected = SessionState {
        active_conversation_id: Some(seeded.conversation.clone()),
        scroll_anchor: Some(TEST_SCROLL_ANCHOR.to_owned()),
        composer_draft: TEST_COMPOSER_DRAFT.to_owned(),
        backlog: vec!["queued one".to_owned(), "queued two".to_owned()],
        model_override: Some(TEST_MODEL_NAME.to_owned()),
        session_mode_override: Some(flm_chat::SessionExecutionMode::Yolo),
        workbench_layout: None,
        in_flight: Some(InFlightTurnRef::new(
            seeded.conversation.clone(),
            TurnId::new(TEST_TURN_ID),
            TEST_STARTED_AT_SECS,
        )),
        advisor_model: None,
        workspace_context: None,
        ..SessionState::default()
    };
    let (status, body) = server
        .put_json(PATH_V1_FLM_SESSION, serde_json::to_string(&expected)?)
        .await?;
    assert_eq!(status, StatusCode::NO_CONTENT, "body: {body}");

    let (status, body) = server.get(PATH_V1_FLM_SESSION, None).await?;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let round_tripped_state: SessionState = serde_json::from_str(&body)?;
    assert_eq!(round_tripped_state, expected);

    let stored = seeded.app.get_session_state().await?;
    assert_eq!(stored, Some(expected));

    server.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn not_attached_store_fails_with_typed_error() -> Result<(), Box<dyn Error>> {
    let server = RunningServer::start(
        ServeConfig::default(),
        TrajectoryStoreAttachment::NotAttached,
    )
    .await?;

    let conversation = ConversationId::new("conv_any");
    for path in [
        messages_path(&conversation),
        message_path(&conversation, UNKNOWN_MESSAGE_ID),
        PATH_V1_FLM_SESSION.to_owned(),
    ] {
        let (status, body) = server.get(&path, None).await?;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{path}: {body}");
        assert!(
            body.contains(flm_serve::api::trajectory::MSG_TRAJECTORY_STORE_NOT_ATTACHED),
            "{path}: {body}"
        );
    }
    let (status, body) = server
        .put_json(
            PATH_V1_FLM_SESSION,
            serde_json::to_string(&SessionState::default())?,
        )
        .await?;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "body: {body}");

    server.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn trajectory_routes_sit_behind_bearer_auth() -> Result<(), Box<dyn Error>> {
    let seeded = seed_store().await?;
    let config = ServeConfig {
        api_key: Some(TEST_API_KEY.to_owned()),
        ..ServeConfig::default()
    };
    let server = RunningServer::start(
        config,
        TrajectoryStoreAttachment::Attached(Arc::clone(&seeded.app)),
    )
    .await?;

    let path = messages_path(&seeded.conversation);
    let (status, body) = server.get(&path, None).await?;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "body: {body}");

    let (status, body) = server.get(&path, Some(TEST_API_KEY)).await?;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let page: TrajectoryPage = serde_json::from_str(&body)?;
    assert_eq!(page.total_messages, TEST_TURN_COUNT * 2);

    let (status, body) = server.get(PATH_V1_FLM_SESSION, None).await?;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "body: {body}");

    server.shutdown().await;
    Ok(())
}
