// verification-level: V5
//! Integration tests for at-rest storage encryption, authenticated ciphers, and keystore integration.
#![cfg(test)]

use std::{error::Error, path::PathBuf, sync::Arc};

use flm_chat::{
    ChatError, ConversationId, ConversationStore, ConversationTree, ENCRYPTED_LINE_PREFIX,
    ENVELOPE_MAGIC, EncryptionCipher, FileConversationStore, FinishReason, KeyProvider, MessageId,
    PresetId, StaticKeyProvider, StorageKey, TurnStats, Usage,
    events::{ChatEvent, ChatEventRecord},
    types::TurnId,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(
                path = %self.path.display(),
                "failed to remove temp dir in test teardown: {e}"
            );
        }
    }
}

fn create_sample_tree(
    conv_id: &ConversationId,
) -> Result<(ConversationTree, MessageId, MessageId), ChatError> {
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    let u1 = tree.append_user_message("Secret sensitive data 123".to_owned(), Vec::new())?;
    let a1 = tree.append_assistant_placeholder(None)?;
    tree.apply_event_to_active_message(&ChatEvent::Delta {
        text: "Encrypted response payload.".to_owned(),
    })?;
    Ok((tree, u1, a1))
}

fn create_sample_events(conv_id: &ConversationId) -> Vec<ChatEventRecord> {
    let turn_id = TurnId::new("turn_enc_001");
    let msg_id = MessageId::new("msg_enc_001");
    vec![
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn_id.clone()),
            ChatEvent::TurnStarted {
                turn: turn_id.clone(),
                message: msg_id,
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn_id.clone()),
            ChatEvent::Delta {
                text: "Confidential chunk 1 ".to_owned(),
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn_id.clone()),
            ChatEvent::Delta {
                text: "Confidential chunk 2.".to_owned(),
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn_id),
            ChatEvent::Done {
                reason: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 5,
                    completion_tokens: 5,
                    total_tokens: 10,
                },
                stats: TurnStats::default(),
            },
        ),
    ]
}

#[tokio::test]
async fn test_encrypted_store_roundtrip() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-enc-roundtrip")?;
    let key = StorageKey::generate()?;
    let cipher = Arc::new(EncryptionCipher::new(key));
    let store = FileConversationStore::new_encrypted(temp_dir.path(), cipher);

    let conv_id = ConversationId::new("conv_enc_roundtrip_1");
    let (tree, u1, a1) = create_sample_tree(&conv_id)?;
    let summary = tree.summary();

    store.save_snapshot(&conv_id, &tree).await?;
    store.save_index(std::slice::from_ref(&summary)).await?;

    let events = create_sample_events(&conv_id);
    store.append_events(&conv_id, &events).await?;

    let index_bytes = std::fs::read(temp_dir.path().join("index.json"))?;
    assert!(index_bytes.starts_with(ENVELOPE_MAGIC));

    let snap_bytes = std::fs::read(
        temp_dir
            .path()
            .join("conversations")
            .join(conv_id.as_str())
            .join("snapshot.json"),
    )?;
    assert!(snap_bytes.starts_with(ENVELOPE_MAGIC));

    let events_str = std::fs::read_to_string(
        temp_dir
            .path()
            .join("conversations")
            .join(conv_id.as_str())
            .join("events.jsonl"),
    )?;
    for line in events_str.lines() {
        assert!(line.starts_with(ENCRYPTED_LINE_PREFIX));
    }

    let loaded_index = store.load_index().await?;
    assert_eq!(loaded_index.len(), 1);
    assert_eq!(loaded_index.first(), Some(&summary));

    let loaded_tree = store.load_conversation(&conv_id).await?;
    assert_eq!(loaded_tree.conversation_id, conv_id);
    assert_eq!(loaded_tree.root, Some(u1));
    assert_eq!(loaded_tree.cursor, Some(MessageId::new("msg_enc_001")));
    assert!(loaded_tree.nodes.contains_key(&a1));

    let loaded_events = store.load_events(&conv_id).await?;
    assert_eq!(loaded_events.len(), 4);
    assert_eq!(
        loaded_events.get(1).map(|e| &e.event),
        events.get(1).map(|e| &e.event)
    );

    Ok(())
}

#[tokio::test]
async fn test_encrypted_store_wrong_key_fails() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-enc-wrong-key")?;
    let key_a = StorageKey::generate()?;
    let key_b = StorageKey::generate()?;

    let store_a = FileConversationStore::new_encrypted(
        temp_dir.path(),
        Arc::new(EncryptionCipher::new(key_a)),
    );
    let store_b = FileConversationStore::new_encrypted(
        temp_dir.path(),
        Arc::new(EncryptionCipher::new(key_b)),
    );

    let conv_id = ConversationId::new("conv_enc_wrong_key_1");
    let (tree, u1, a1) = create_sample_tree(&conv_id)?;
    assert!(tree.nodes.contains_key(&u1));
    assert!(tree.nodes.contains_key(&a1));
    let summary = tree.summary();

    store_a.save_snapshot(&conv_id, &tree).await?;
    store_a.save_index(std::slice::from_ref(&summary)).await?;
    let events = create_sample_events(&conv_id);
    store_a.append_events(&conv_id, &events).await?;

    let index_res = store_b.load_index().await;
    assert!(matches!(index_res, Err(ChatError::DecryptionFailed { .. })));

    let conv_res = store_b.load_conversation(&conv_id).await;
    assert!(matches!(conv_res, Err(ChatError::DecryptionFailed { .. })));

    let events_res = store_b.load_events(&conv_id).await;
    assert!(matches!(
        events_res,
        Err(ChatError::DecryptionFailed { .. })
    ));

    Ok(())
}

#[tokio::test]
async fn test_encrypted_store_tampered_ciphertext_fails() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-enc-tamper")?;
    let key = StorageKey::generate()?;
    let store =
        FileConversationStore::new_encrypted(temp_dir.path(), Arc::new(EncryptionCipher::new(key)));

    let conv_id = ConversationId::new("conv_enc_tamper_1");
    let (tree, u1, a1) = create_sample_tree(&conv_id)?;
    assert!(tree.nodes.contains_key(&u1));
    assert!(tree.nodes.contains_key(&a1));
    let summary = tree.summary();

    store.save_snapshot(&conv_id, &tree).await?;
    store.save_index(std::slice::from_ref(&summary)).await?;
    let events = create_sample_events(&conv_id);
    store.append_events(&conv_id, &events).await?;

    let index_path = temp_dir.path().join("index.json");
    let mut index_bytes = std::fs::read(&index_path)?;
    let last_idx = index_bytes.len().saturating_sub(1);
    if let Some(byte) = index_bytes.get_mut(last_idx) {
        *byte ^= 0xFF;
    }
    std::fs::write(&index_path, index_bytes)?;
    assert!(matches!(
        store.load_index().await,
        Err(ChatError::DecryptionFailed { .. })
    ));

    let snap_path = temp_dir
        .path()
        .join("conversations")
        .join(conv_id.as_str())
        .join("snapshot.json");
    let mut snap_bytes = std::fs::read(&snap_path)?;
    let mid_idx = snap_bytes.len().div_euclid(2);
    if let Some(byte) = snap_bytes.get_mut(mid_idx) {
        *byte ^= 0xAA;
    }
    std::fs::write(&snap_path, snap_bytes)?;
    assert!(matches!(
        store.load_conversation(&conv_id).await,
        Err(ChatError::DecryptionFailed { .. })
    ));

    let events_path = temp_dir
        .path()
        .join("conversations")
        .join(conv_id.as_str())
        .join("events.jsonl");
    let mut events_str = std::fs::read_to_string(&events_path)?;
    events_str.push_str("E0ENC:invalidbase64content\n");
    std::fs::write(&events_path, events_str)?;
    assert!(matches!(
        store.load_events(&conv_id).await,
        Err(ChatError::DecryptionFailed { .. })
    ));

    Ok(())
}

#[test]
fn test_storage_key_generation_and_redaction() -> Result<(), Box<dyn Error>> {
    let key = StorageKey::generate()?;
    assert_eq!(key.as_bytes().len(), 32);

    let key_debug = format!("{key:?}");
    assert_eq!(key_debug, "StorageKey([REDACTED])");

    let key_display = format!("{key}");
    assert_eq!(key_display, "StorageKey([REDACTED])");

    let provider = StaticKeyProvider::new(key.clone());
    let provider_debug = format!("{provider:?}");
    assert_eq!(provider_debug, "StaticKeyProvider([REDACTED])");

    let retrieved = provider.get_key()?;
    assert_eq!(retrieved.as_bytes(), key.as_bytes());

    let invalid_slice = [0u8; 16];
    assert!(matches!(
        StorageKey::from_slice(&invalid_slice),
        Err(ChatError::InvalidKey { .. })
    ));

    Ok(())
}

#[test]
fn test_cipher_line_encryption_and_tamper() -> Result<(), ChatError> {
    let key = StorageKey::generate()?;
    let cipher = EncryptionCipher::new(key);

    let secret = "Sensitive user prompt text with special chars: 🦀 🚀 & < >";
    let encrypted_line = cipher.encrypt_line(secret)?;
    assert!(encrypted_line.starts_with(ENCRYPTED_LINE_PREFIX));

    let decrypted = cipher.decrypt_line(&encrypted_line)?;
    assert_eq!(decrypted, secret);

    let tampered_line = format!("{encrypted_line}corrupt");
    let tamper_res = cipher.decrypt_line(&tampered_line);
    assert!(matches!(
        tamper_res,
        Err(ChatError::DecryptionFailed { .. })
    ));

    let missing_prefix = "not_encrypted_line";
    assert!(matches!(
        cipher.decrypt_line(missing_prefix),
        Err(ChatError::DecryptionFailed { .. })
    ));

    Ok(())
}
