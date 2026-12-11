#![forbid(unsafe_code)]
//! Conversation export and transcript serialization API.

use flm_chat::{ChatError, ConversationId, ExportFormat};

use crate::state::{get_app, run_boundary_async};

/// Exports a conversation tree into JSON bytes or rendered Markdown.
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is invalid or export fails.
pub async fn export(conv: String, fmt: ExportFormat) -> Result<Vec<u8>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        app.export(conv_id, fmt).await
    })
    .await
}
