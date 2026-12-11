#![forbid(unsafe_code)]
//! CLI conversation fork command (`L158.B.1`).

use std::path::Path;

use flm_chat::{ChatApp, ChatConfig, ConversationId, HeadlessNoopBackend, MessageId};

use super::Result;

/// Subcommand for `flm chat` operations (`L158.B.1`).
#[derive(Debug, Clone, clap::Subcommand)]
pub enum ChatSubcommand {
    /// Fork a conversation DAG branch (`flm chat fork <CONV_ID> [MESSAGE_ID]`).
    Fork(ChatForkArgs),
}

/// Arguments for `flm chat fork <conv_id> [message_id] [--title <title>]`.
#[derive(Debug, Clone, clap::Args)]
pub struct ChatForkArgs {
    /// Identifier of the parent conversation to fork.
    pub conv_id: String,
    /// Optional message ID to fork from (defaults to active cursor).
    pub message_id: Option<String>,
    /// Optional message ID to fork from (alias for positional `MESSAGE_ID`).
    #[arg(long = "from-message")]
    pub from_message: Option<String>,
    /// Optional title for the new forked conversation.
    #[arg(long = "title")]
    pub title: Option<String>,
}

/// Executes the conversation fork command.
///
/// # Errors
/// Returns [`flm_common::Error`] if conversation lookup or forking fails.
pub async fn run_chat_fork(args: ChatForkArgs, store_dir: &Path, workdir: &Path) -> Result<()> {
    let mut config = ChatConfig::new(store_dir);
    config.workdir = workdir.to_path_buf();
    let app = ChatApp::open(config, std::sync::Arc::new(HeadlessNoopBackend::new()))
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let parent_id = ConversationId::try_from(args.conv_id.as_str())
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let from_msg_id = args
        .message_id
        .or(args.from_message)
        .as_deref()
        .map(MessageId::try_from)
        .transpose()
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let forked = app
        .fork_conversation(&parent_id, from_msg_id, args.title)
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let shared = match forked.shared_kv_prefix_tokens.as_ref() {
        Some(&val) => val,
        None => 0,
    };
    crate::out_println!(
        "Forked conversation created successfully:\n  ID: {}\n  Title: {}\n  Parent: {}\n  Shared Prefix Tokens: {shared}",
        forked.conversation_id,
        forked.title,
        args.conv_id
    );
    Ok(())
}
