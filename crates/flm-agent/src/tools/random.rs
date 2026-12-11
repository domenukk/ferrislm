//! Deterministic and pseudo-random generation tool.
//!
//! Supports integers, floats, booleans, and list selection with optional
//! seeding for deterministic turn replay.

use fast_rands::{Rand, RomuDuoJrRand};
use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
    types::ToolName,
};

/// Type of random value to generate.
pub const TYPE_INTEGER: &str = "integer";
/// Float random type.
pub const TYPE_FLOAT: &str = "float";
/// Boolean random type.
pub const TYPE_BOOLEAN: &str = "boolean";
/// Choice random type.
pub const TYPE_CHOICE: &str = "choice";

/// Kind of random value produced by the `random` tool.
///
/// Wire values are the lowercase `TYPE_*` constants, so the generated JSON Schema
/// advertises exactly the four legal values instead of an open-ended string.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum RandomKind {
    /// Uniform float in `[min, max)`, defaulting to `[0.0, 1.0)`.
    #[default]
    Float,
    /// Uniform integer in `[min, max]`, defaulting to `[0, 100]`.
    Integer,
    /// Uniform boolean.
    Boolean,
    /// Uniform selection from the `choices` array.
    Choice,
}

impl RandomKind {
    /// Returns the canonical lowercase wire label for this kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Float => TYPE_FLOAT,
            Self::Integer => TYPE_INTEGER,
            Self::Boolean => TYPE_BOOLEAN,
            Self::Choice => TYPE_CHOICE,
        }
    }
}

/// Strongly typed arguments for the random tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default, schemars::JsonSchema)]
pub struct RandomArgs {
    /// Kind of random value to generate (defaults to [`RandomKind::Float`]).
    #[serde(default, rename = "type")]
    pub random_type: Option<RandomKind>,
    /// Minimum value for integer or float.
    #[serde(default)]
    pub min: Option<f64>,
    /// Maximum value for integer or float.
    #[serde(default)]
    pub max: Option<f64>,
    /// List of options for 'choice' selection.
    #[serde(default)]
    pub choices: Option<Vec<crate::tools::MemoryValue>>,
    /// Optional seed for deterministic generation.
    #[serde(default)]
    pub seed: Option<u64>,
}

/// Strongly typed integer result payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RandomIntegerResult {
    /// Random type tag.
    pub r#type: &'static str,
    /// Generated integer value.
    pub result: i64,
    /// Minimum bound.
    pub min: i64,
    /// Maximum bound.
    pub max: i64,
    /// Seed used, if provided.
    pub seed: Option<u64>,
}

/// Strongly typed float result payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RandomFloatResult {
    /// Random type tag.
    pub r#type: &'static str,
    /// Generated float value.
    pub result: f64,
    /// Minimum bound.
    pub min: f64,
    /// Maximum bound.
    pub max: f64,
    /// Seed used, if provided.
    pub seed: Option<u64>,
}

/// Strongly typed boolean result payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RandomBooleanResult {
    /// Random type tag.
    pub r#type: &'static str,
    /// Generated boolean value.
    pub result: bool,
    /// Seed used, if provided.
    pub seed: Option<u64>,
}

/// Strongly typed choice result payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RandomChoiceResult {
    /// Random type tag.
    pub r#type: &'static str,
    /// Selected choice item.
    pub result: crate::tools::MemoryValue,
    /// Index in original choices array.
    pub index: usize,
    /// Seed used, if provided.
    pub seed: Option<u64>,
}

/// Built-in tool for random number and choice generation.
#[derive(Debug, Clone)]
pub struct RandomTool {
    spec: ToolSpec,
}

impl RandomTool {
    /// Creates a new `RandomTool` instance.
    #[must_use]
    pub fn new() -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_random_description());
        Self { spec }
    }
}

crate::impl_rust_tool_for!(
    RandomTool,
    RandomArgs,
    crate::names::TOOL_NAME_RANDOM,
    "Generate random numbers, booleans, or list choices.",
    crate::prompts::render_tool_random_description
);

impl Default for RandomTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for RandomTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args = RandomArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
            name: self.name().clone(),
            reason: format!("invalid random arguments: {err}"),
        })?;
        let kind = parsed_args.random_type.unwrap_or(RandomKind::Float);
        let seed = parsed_args.seed;

        if let Some(s) = seed {
            let mut rng = RomuDuoJrRand::with_seed(s);
            self.generate_with_rng(&mut rng, kind, &parsed_args, Some(s))
        } else {
            let mut rng = RomuDuoJrRand::new();
            self.generate_with_rng(&mut rng, kind, &parsed_args, None)
        }
    }
}

impl RandomTool {
    // NOLINT: float user arguments are truncated to i64 bounds
    #[expect(
        clippy::cast_possible_truncation,
        reason = "float user arguments are truncated to i64 bounds"
    )]
    fn generate_integer<R: Rand>(
        &self,
        rng: &mut R,
        args: &RandomArgs,
        seed: Option<u64>,
    ) -> Result<serde_json::Value, ToolError> {
        let min = args.min.map_or(0, |m| m as i64);
        let max = args.max.map_or(100, |m| m as i64);

        if min > max {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("min ({min}) cannot be greater than max ({max})"),
            });
        }

        let offset = match i64::try_from(rng.next() % (max.abs_diff(min).saturating_add(1))) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(?err, "random offset exceeded i64::MAX; clamping to 0");
                0i64
            }
        };
        let val = min.saturating_add(offset);
        let res = RandomIntegerResult {
            r#type: TYPE_INTEGER,
            result: val,
            min,
            max,
            seed,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing random integer: {err}"),
        })
    }

    fn generate_float<R: Rand>(
        &self,
        rng: &mut R,
        args: &RandomArgs,
        seed: Option<u64>,
    ) -> Result<serde_json::Value, ToolError> {
        let min = args.min.unwrap_or(0.0);
        let max = args.max.unwrap_or(1.0);

        if min >= max {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("min ({min}) must be strictly less than max ({max})"),
            });
        }

        let val = min + (rng.next_float() * (max - min));
        let res = RandomFloatResult {
            r#type: TYPE_FLOAT,
            result: val,
            min,
            max,
            seed,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing random float: {err}"),
        })
    }

    fn generate_boolean<R: Rand>(
        rng: &mut R,
        seed: Option<u64>,
    ) -> Result<serde_json::Value, ToolError> {
        let val = rng.next().is_multiple_of(2);
        let res = RandomBooleanResult {
            r#type: TYPE_BOOLEAN,
            result: val,
            seed,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: ToolName::new(crate::names::TOOL_NAME_RANDOM),
            message: format!("failed serializing random boolean: {err}"),
        })
    }

    fn generate_choice<R: Rand>(
        &self,
        rng: &mut R,
        args: &RandomArgs,
        seed: Option<u64>,
    ) -> Result<serde_json::Value, ToolError> {
        let choices = args
            .choices
            .as_ref()
            .ok_or_else(|| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "missing required 'choices' array for type 'choice'".to_owned(),
            })?;

        if choices.is_empty() {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "'choices' array cannot be empty".to_owned(),
            });
        }

        let idx = match usize::try_from(rng.next() % (choices.len() as u64)) {
            Ok(i) => i,
            Err(err) => {
                tracing::debug!(
                    ?err,
                    "random choice index conversion failed; falling back to 0"
                );
                0usize
            }
        };
        let chosen = choices
            .get(idx)
            .cloned()
            .unwrap_or(crate::tools::MemoryValue::Null);

        let res = RandomChoiceResult {
            r#type: TYPE_CHOICE,
            result: chosen,
            index: idx,
            seed,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing random choice: {err}"),
        })
    }

    fn generate_with_rng<R: Rand>(
        &self,
        rng: &mut R,
        kind: RandomKind,
        args: &RandomArgs,
        seed: Option<u64>,
    ) -> Result<serde_json::Value, ToolError> {
        match kind {
            RandomKind::Integer => self.generate_integer(rng, args, seed),
            RandomKind::Float => self.generate_float(rng, args, seed),
            RandomKind::Boolean => Self::generate_boolean(rng, seed),
            RandomKind::Choice => self.generate_choice(rng, args, seed),
        }
    }
}
