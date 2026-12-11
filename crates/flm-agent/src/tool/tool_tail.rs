//! Submodule `tool_tail` extracted from `tool.rs` (`L113.B`).

/// Implements [`llm_tool::RustTool`] for a [`crate::tool::Tool`] type with strongly-typed parameters and an `md-tmpl` description renderer.
#[macro_export]
macro_rules! impl_rust_tool_for {
    ($tool_ty:ty,llm_tool::EmptyParams, $name_const:expr, $static_desc:expr, $desc_expr:expr) => {
        impl ::llm_tool::RustTool for $tool_ty {
            type Params = ::llm_tool::EmptyParams;
            const NAME: &'static str = $name_const;
            const DESCRIPTION: &'static str = $static_desc;

            fn effect(&self) -> ::llm_tool::ToolEffect {
                <Self as $crate::tool::Tool>::permission(self).to_tool_effect()
            }

            fn provenance(&self) -> ::llm_tool::ToolProvenance {
                <Self as $crate::tool::Tool>::tool_provenance(self)
            }

            fn is_idempotent(&self) -> bool {
                <Self as $crate::tool::Tool>::is_idempotent(self)
                    || matches!(self.effect(), ::llm_tool::ToolEffect::ReadOnly)
            }

            fn output_sanitization(&self) -> ::llm_tool::OutputSanitization {
                <Self as $crate::tool::Tool>::output_sanitization(self)
            }

            fn description(&self) -> ::std::borrow::Cow<'static, str> {
                ::std::borrow::Cow::Owned(
                    <Self as $crate::tool::Tool>::spec(self).description.clone(),
                )
            }

            async fn call(
                &self,
                _params: Self::Params,
                ctx: &::llm_tool::ToolContext,
            ) -> Result<::llm_tool::ToolOutput, ::llm_tool::ToolError> {
                #[derive(::serde::Serialize)]
                struct EmptyToolArgs {}

                let args = ::serde_json::to_value(EmptyToolArgs {}).map_err(|err| {
                    ::llm_tool::ToolError::new(format!("failed serializing empty tool args: {err}"))
                })?;
                let ctx_vault = ctx.get_ext::<::llm_tool::SurrogateVault>();
                let value = $crate::tool_outcome::with_optional_surrogate_vault_scope(
                    ctx_vault.clone(),
                    <Self as $crate::tool::Tool>::execute(self, &args),
                )
                .await
                .map_err(|err| ::llm_tool::ToolError::new(err.to_string()))?;
                let raw_text = match value {
                    ::serde_json::Value::String(s) => s,
                    other => ::serde_json::to_string(&other).map_err(|err| {
                        ::llm_tool::ToolError::new(format!("failed serializing tool output: {err}"))
                    })?,
                };
                let text = $crate::tool_outcome::redact_with_surrogate_vault(
                    ctx_vault.as_ref(),
                    &raw_text,
                )
                .into_owned();
                Ok(::llm_tool::ToolOutput::from(text))
            }
        }
    };
    ($tool_ty:ty, $name_const:expr, $params_ty:ty, $desc_expr:expr) => {
        $crate::impl_rust_tool_for!($tool_ty, $params_ty, $name_const, $name_const, || {
            $desc_expr
        });
    };
    ($tool_ty:ty, $params_ty:ty, $name_const:expr, $static_desc:expr, $desc_expr:expr) => {
        impl ::llm_tool::RustTool for $tool_ty {
            type Params = $params_ty;
            const NAME: &'static str = $name_const;
            const DESCRIPTION: &'static str = $static_desc;

            fn effect(&self) -> ::llm_tool::ToolEffect {
                <Self as $crate::tool::Tool>::permission(self).to_tool_effect()
            }

            fn provenance(&self) -> ::llm_tool::ToolProvenance {
                <Self as $crate::tool::Tool>::tool_provenance(self)
            }

            fn is_idempotent(&self) -> bool {
                <Self as $crate::tool::Tool>::is_idempotent(self)
                    || matches!(self.effect(), ::llm_tool::ToolEffect::ReadOnly)
            }

            fn output_sanitization(&self) -> ::llm_tool::OutputSanitization {
                <Self as $crate::tool::Tool>::output_sanitization(self)
            }

            fn description(&self) -> ::std::borrow::Cow<'static, str> {
                ::std::borrow::Cow::Owned(
                    <Self as $crate::tool::Tool>::spec(self).description.clone(),
                )
            }

            async fn call(
                &self,
                params: Self::Params,
                ctx: &::llm_tool::ToolContext,
            ) -> Result<::llm_tool::ToolOutput, ::llm_tool::ToolError> {
                let args = ::serde_json::to_value::<Self::Params>(params).map_err(|err| {
                    ::llm_tool::ToolError::new(format!("failed serializing tool params: {err}"))
                })?;
                let ctx_vault = ctx.get_ext::<::llm_tool::SurrogateVault>();
                let value = $crate::tool_outcome::with_optional_surrogate_vault_scope(
                    ctx_vault.clone(),
                    <Self as $crate::tool::Tool>::execute(self, &args),
                )
                .await
                .map_err(|err| ::llm_tool::ToolError::new(err.to_string()))?;
                let raw_text = match value {
                    ::serde_json::Value::String(s) => s,
                    other => ::serde_json::to_string(&other).map_err(|err| {
                        ::llm_tool::ToolError::new(format!("failed serializing tool output: {err}"))
                    })?,
                };
                let text = $crate::tool_outcome::redact_with_surrogate_vault(
                    ctx_vault.as_ref(),
                    &raw_text,
                )
                .into_owned();
                Ok(::llm_tool::ToolOutput::from(text))
            }
        }
    };
}

/// Implements [`llm_tool::RustTool`] for a stateful agent tool struct.
#[macro_export]
macro_rules! impl_stateful_llm_tool {
    ($tool_ty:ty, $params_ty:ty, $name_const:expr, $desc_str:expr) => {
        $crate::impl_rust_tool_for!($tool_ty, $params_ty, $name_const, $desc_str, || {
            ($desc_str).to_owned()
        });
    };
    ($tool_ty:ty, $params_ty:ty, $name_const:expr, $desc_str:expr, $render_fn:path) => {
        $crate::impl_rust_tool_for!($tool_ty, $params_ty, $name_const, $desc_str, $render_fn);
    };
}
