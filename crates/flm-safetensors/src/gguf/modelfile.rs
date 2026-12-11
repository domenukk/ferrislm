//! Ollama-compatible `Modelfile` specification parser and formatter (`L115.C.2`).

use std::collections::BTreeMap;

use flm_common::{Error, Result};

/// Parsed Ollama-compatible `Modelfile` specification (`FROM`, `SYSTEM`, `PARAMETER`, `ADAPTER`, `TEMPLATE`, `QUANTIZE`, `L115.C.2`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelfileSpec {
    /// Base model path, `HuggingFace` repo ID, `.gguf`, or `.safetensors` reference (`FROM`).
    pub from: String,
    /// Optional system prompt (`SYSTEM`).
    pub system: Option<String>,
    /// Optional custom chat template (`TEMPLATE`).
    pub template: Option<String>,
    /// Optional `LoRA` adapter path (`ADAPTER`).
    pub adapter: Option<String>,
    /// Optional target quantization scheme (`QUANTIZE`, e.g. `q4_k` or `affine4_packed`).
    pub quantize: Option<String>,
    /// Model runtime parameters (`PARAMETER <key> <value>`).
    pub parameters: BTreeMap<String, String>,
}

impl ModelfileSpec {
    /// Parse a `Modelfile` text document into a structured [`Self`] (`L115.C.2`).
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if `FROM` is missing or a directive is malformed.
    pub fn parse(input: &str) -> Result<Self> {
        let mut spec = Self::default();
        for raw_line in input.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((directive, rest)) = line.split_once(char::is_whitespace) else {
                return Err(Error::Tensor(format!(
                    "malformed Modelfile directive: '{line}'"
                )));
            };
            let val = rest.trim().trim_matches('"').trim_matches('\'');
            match directive.to_ascii_uppercase().as_str() {
                "FROM" => val.clone_into(&mut spec.from),
                "SYSTEM" => spec.system = Some(val.to_owned()),
                "TEMPLATE" => spec.template = Some(val.to_owned()),
                "ADAPTER" => spec.adapter = Some(val.to_owned()),
                "QUANTIZE" => spec.quantize = Some(val.to_owned()),
                "PARAMETER" => {
                    let (k, v) = val.split_once(char::is_whitespace).ok_or_else(|| {
                        Error::Tensor(format!("PARAMETER requires <key> <value>: '{line}'"))
                    })?;
                    spec.parameters
                        .insert(k.trim().to_owned(), v.trim().to_owned());
                }
                other => {
                    return Err(Error::Tensor(format!(
                        "unknown Modelfile directive: '{other}'"
                    )));
                }
            }
        }
        if spec.from.is_empty() {
            return Err(Error::Tensor(
                "Modelfile must contain a FROM directive".to_owned(),
            ));
        }
        Ok(spec)
    }

    /// Render this [`Self`] back into canonical `Modelfile` text format (`L115.C.2`).
    #[must_use]
    pub fn to_modelfile_string(&self) -> String {
        let mut lines = vec![format!("FROM {}", self.from)];
        if let Some(ref sys) = self.system {
            lines.push(format!("SYSTEM \"{sys}\""));
        }
        if let Some(ref tpl) = self.template {
            lines.push(format!("TEMPLATE \"{tpl}\""));
        }
        if let Some(ref adapter) = self.adapter {
            lines.push(format!("ADAPTER {adapter}"));
        }
        if let Some(ref quant) = self.quantize {
            lines.push(format!("QUANTIZE {quant}"));
        }
        for (k, v) in &self.parameters {
            lines.push(format!("PARAMETER {k} {v}"));
        }
        lines.push(String::new());
        lines.join("\n")
    }
}
