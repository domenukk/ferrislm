// verification-level: V5
//! Gate R integration tests for Track 3 browser WebGPU/OPFS multi-model prefix safety,
//! `:QUANT` handle teardown, global verified manifest merge preservation, and `Gemma4` stream parsing.

use flm_agent::{ParserDialect, TokenEvent};
use flm_web::WebStreamTokenParser;

#[test]
fn test_web_stream_token_parser_gemma4_public_api() {
    let mut parser =
        WebStreamTokenParser::with_dialect_and_initial_thinking(ParserDialect::Gemma4, false);
    assert_eq!(parser.dialect(), ParserDialect::Gemma4);

    let mut events = Vec::new();
    for chunk in [
        "<|thought>\n",
        "Compute answer cleanly.\n",
        "<thought|>\n",
        "Ready to check clock. ",
        "<|tool_call>call:get_time{tz: \"UTC\"}<tool_call|>",
    ] {
        events.extend(parser.push_token(chunk, Some(1)));
    }
    events.extend(parser.finish());

    let reasoning: String = events
        .iter()
        .filter_map(|ev| match ev {
            TokenEvent::Reasoning(text) => Some(text.as_str()),
            _ => None,
        })
        .collect();
    let content: String = events
        .iter()
        .filter_map(|ev| match ev {
            TokenEvent::Content(text) => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning, "Compute answer cleanly.");
    assert!(
        content.contains("Ready to check clock."),
        "content={content}"
    );
    assert!(!content.contains("<|thought>"), "content={content}");
    assert!(!content.contains("<|tool_call>"), "content={content}");
    assert_eq!(parser.tool_calls().len(), 1);
    assert_eq!(parser.tool_calls()[0].name.as_deref(), Some("get_time"));
    assert!(parser.tool_calls()[0].is_complete);
}

#[cfg(not(target_arch = "wasm32"))]
mod native_opfs_tests {
    use std::sync::Arc;

    use flm_web::{
        HfHubBrowserClient, HfRepoSpec, OpfsHandleMultiplexer, Result, VerifiedManifest,
        VerifiedOpfsModelDir, clear_mock_files, compute_sha256_hex, lock_mock_test,
        query_opfs_file_size, register_mock_file,
    };

    #[tokio::test]
    async fn test_close_model_files_handles_quant_suffix_prefix() -> Result<()> {
        let _lock = lock_mock_test();
        clear_mock_files();

        let mux = Arc::new(OpfsHandleMultiplexer::new());
        let quant_key = "org__repo__Q4_K_M__model-Q4_K_M.gguf";
        let other_key = "org__other__model.gguf";
        register_mock_file(quant_key, vec![0x11u8; 64]);
        register_mock_file(other_key, vec![0x22u8; 64]);

        let quant_handle = mux.open_shared_handle(quant_key, false).await?;
        let other_handle = mux.open_shared_handle(other_key, false).await?;
        drop((quant_handle, other_handle));
        assert!(mux.has_cached_handle(quant_key));
        assert!(mux.has_cached_handle(other_key));

        let closed = mux.close_model_files("org/repo:Q4_K_M")?;
        assert_eq!(closed, 1);
        assert!(
            !mux.has_cached_handle(quant_key),
            "close_model_files must close sanitized :QUANT OPFS handles"
        );
        assert!(
            mux.has_cached_handle(other_key),
            "close_model_files must not disturb unrelated model handles"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_download_and_delete_base_repo_preserves_quant_sibling_and_global_manifest()
    -> Result<()> {
        let _lock = lock_mock_test();
        clear_mock_files();

        let mux = Arc::new(OpfsHandleMultiplexer::new());
        let client = HfHubBrowserClient::with_multiplexer(Arc::clone(&mux));

        let cfg_bytes = br#"{"model_type":"gemma4"}"#.to_vec();
        let tok_bytes = br#"{"version":"1.0"}"#.to_vec();
        let st_bytes = vec![0x42u8; 256];
        let st_sha = compute_sha256_hex(&st_bytes);
        let gguf_bytes = vec![0x7Au8; 512];
        let gguf_sha = compute_sha256_hex(&gguf_bytes);

        let base_api = format!(
            r#"{{
                "id": "org/repo",
                "siblings": [
                    {{ "rfilename": "config.json", "size": {} }},
                    {{ "rfilename": "tokenizer.json", "size": {} }},
                    {{ "rfilename": "model.safetensors", "lfs": {{ "oid": "{st_sha}", "size": {} }} }}
                ]
            }}"#,
            cfg_bytes.len(),
            tok_bytes.len(),
            st_bytes.len()
        );
        let quant_api = format!(
            r#"{{
                "id": "org/repo",
                "siblings": [
                    {{ "rfilename": "model-Q4_K_M.gguf", "lfs": {{ "oid": "{gguf_sha}", "size": {} }} }}
                ]
            }}"#,
            gguf_bytes.len()
        );

        client.register_mock_api_json("org/repo", base_api)?;
        client.register_mock_api_json("org/repo:Q4_K_M", quant_api)?;
        client.register_mock_file_bytes("config.json", cfg_bytes)?;
        client.register_mock_file_bytes("tokenizer.json", tok_bytes)?;
        client.register_mock_file_bytes("model.safetensors", st_bytes)?;
        client.register_mock_file_bytes("model-Q4_K_M.gguf", gguf_bytes)?;

        let base_spec = HfRepoSpec::new("org/repo");
        let quant_spec = HfRepoSpec::new("org/repo:Q4_K_M");
        let base_verified = client
            .download_repo_to_opfs(&base_spec, |_progress| {})
            .await?;
        assert_eq!(base_verified.files.len(), 3);
        let quant_verified = client
            .download_repo_to_opfs(&quant_spec, |_progress| {})
            .await?;
        assert_eq!(quant_verified.files.len(), 1);

        let base_shard = base_spec.opfs_file_key("model.safetensors");
        let quant_shard = quant_spec.opfs_file_key("model-Q4_K_M.gguf");
        let global_raw = mux
            .read_all_bytes_ephemeral(VerifiedManifest::FILE_NAME)
            .await?;
        let global = VerifiedManifest::from_json_str(&String::from_utf8_lossy(&global_raw))?;
        assert!(global.files.contains_key(&base_shard));
        assert!(global.files.contains_key(&quant_shard));

        // Deleting `org/repo` must NOT collide with `org/repo:Q4_K_M`.
        client.delete_cached_model("org/repo").await?;
        assert_eq!(query_opfs_file_size(&base_shard).await?, None);
        assert_eq!(query_opfs_file_size(&quant_shard).await?, Some(512));

        let cached = client.list_cached_models().await?;
        assert_eq!(cached.len(), 1);
        assert_eq!(cached[0].repo_id, "org/repo:Q4_K_M");

        let verified_quant_dir =
            VerifiedOpfsModelDir::verify_in_opfs_with_multiplexer("org/repo:Q4_K_M", &mux).await?;
        assert_eq!(
            verified_quant_dir.gguf_shard_paths(),
            vec!["model-Q4_K_M.gguf"]
        );

        let global_after_raw = mux
            .read_all_bytes_ephemeral(VerifiedManifest::FILE_NAME)
            .await?;
        let global_after =
            VerifiedManifest::from_json_str(&String::from_utf8_lossy(&global_after_raw))?;
        assert!(!global_after.files.contains_key(&base_shard));
        assert!(global_after.files.contains_key(&quant_shard));

        // Blank or slash-only repo IDs must not enumerate/remove "__*" partial files.
        mux.write_all_bytes_ephemeral("__sentinel.part", b"keep")
            .await?;
        assert_eq!(client.cancel_and_remove_part_files("").await?, 0);
        assert_eq!(client.cancel_and_remove_part_files("///").await?, 0);
        assert_eq!(query_opfs_file_size("__sentinel.part").await?, Some(4));
        Ok(())
    }
}
