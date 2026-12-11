//! `flm create <name> -f <Modelfile>` command implementation (`L115.C.2`).

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use clap::Args;
use flm_common::{Error, Result};
use flm_safetensors::ModelfileSpec;

/// CLI arguments for `flm create <name> -f <Modelfile>` (`L115.C.2`).
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct CreateCliArgs {
    /// Name of the custom model to create (e.g. `custom-tiny`).
    pub name: String,
    /// Path to the `Modelfile` specification (`FROM`, `SYSTEM`, `PARAMETER`, `ADAPTER`, `TEMPLATE`, `QUANTIZE`).
    #[arg(short = 'f', long = "file", default_value = "Modelfile")]
    pub file: PathBuf,
}

/// Execute `flm create <name> -f <modelfile_path>`, parsing `FROM`, `SYSTEM`, `PARAMETER`,
/// `ADAPTER`, `TEMPLATE`, and `QUANTIZE` directives (`L115.C.2`).
///
/// # Errors
/// Returns [`Error`] if reading or parsing the `Modelfile` fails.
pub fn execute_create_from_modelfile(name: &str, modelfile_path: &Path) -> Result<ModelfileSpec> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.chars().any(char::is_whitespace)
        || trimmed.contains("..")
        || trimmed.contains('\\')
    {
        return Err(Error::Config(format!(
            "Invalid custom model name '{name}': must be non-empty without whitespace or '..'"
        )));
    }
    let content = std::fs::read_to_string(modelfile_path).map_err(|e| {
        Error::Io(std::io::Error::new(
            e.kind(),
            format!(
                "Failed to read Modelfile '{}': {e}",
                modelfile_path.display()
            ),
        ))
    })?;
    ModelfileSpec::parse(&content)
}

const STATUS_SUCCESS: &str = "success";

#[derive(Debug, serde::Serialize)]
struct CreateModelfileReportJson<'a> {
    status: &'static str,
    name: &'a str,
    file: &'a Path,
    from: &'a str,
    system: Option<&'a str>,
    template: Option<&'a str>,
    adapter: Option<&'a str>,
    quantize: Option<&'a str>,
    parameters: &'a std::collections::BTreeMap<String, String>,
    canonical_modelfile: &'a str,
}

/// Entrypoint for `flm create <name> -f <Modelfile>` (`L115.C.2`).
///
/// # Errors
/// Returns [`Error`] if the `Modelfile` cannot be read or contains invalid directives.
pub fn run_create_cmd(args: &CreateCliArgs, json_output: bool) -> Result<ModelfileSpec> {
    let spec = execute_create_from_modelfile(&args.name, &args.file)?;
    let canonical = spec.to_modelfile_string();
    if json_output {
        crate::out_json!(&CreateModelfileReportJson {
            status: STATUS_SUCCESS,
            name: &args.name,
            file: &args.file,
            from: &spec.from,
            system: spec.system.as_deref(),
            template: spec.template.as_deref(),
            adapter: spec.adapter.as_deref(),
            quantize: spec.quantize.as_deref(),
            parameters: &spec.parameters,
            canonical_modelfile: &canonical,
        });
    } else {
        crate::out_println!(
            "Created model '{}' from '{}' (Modelfile: {})",
            args.name,
            spec.from,
            args.file.display()
        );
        if let Some(ref sys) = spec.system {
            crate::out_println!("  SYSTEM: {sys}");
        }
        if let Some(ref tmpl) = spec.template {
            crate::out_println!("  TEMPLATE: {tmpl}");
        }
        if let Some(ref adapter) = spec.adapter {
            crate::out_println!("  ADAPTER: {adapter}");
        }
        if let Some(ref quant) = spec.quantize {
            crate::out_println!("  QUANTIZE: {quant}");
        }
        for (k, v) in &spec.parameters {
            crate::out_println!("  PARAMETER {k} {v}");
        }
    }
    Ok(spec)
}
