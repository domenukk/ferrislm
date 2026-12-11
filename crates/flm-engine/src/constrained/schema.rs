#![forbid(unsafe_code)]
//! JSON Schema parsing and compilation into structured constraint nodes.

use flm_common::{Error, Result};
use serde_json::Value;

/// Root compiled schema for constrained decoding.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CompiledSchema {
    /// Root node of the schema hierarchy.
    pub root: SchemaNode,
}

/// Abstract schema AST node representing structural JSON constraints.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SchemaNode {
    /// Any valid JSON value.
    Any,
    /// JSON Object with property constraints.
    Object(ObjectSchema),
    /// JSON Array with element constraints.
    Array(ArraySchema),
    /// JSON String with optional enum, constant, or length bounds.
    String(StringSchema),
    /// JSON Integer with optional range bounds.
    Integer(IntegerSchema),
    /// JSON Number (float or integer) with optional range bounds.
    Number(NumberSchema),
    /// JSON Boolean literal (`true` or `false`).
    Boolean,
    /// JSON Null literal (`null`).
    Null,
    /// Union of alternative sub-schemas (`anyOf` / `oneOf`).
    Union(Vec<Self>),
}

/// Schema constraints for a JSON Object.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ObjectSchema {
    /// Ordered property mappings `(name, sub_schema)`.
    pub properties: Vec<(String, SchemaNode)>,
    /// List of required property keys.
    pub required: Vec<String>,
    /// Whether unspecified properties are permitted.
    pub additional_properties: bool,
}

/// Schema constraints for a JSON Array.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ArraySchema {
    /// Item schema for elements.
    pub items: Option<Box<SchemaNode>>,
    /// Minimum item count.
    pub min_items: Option<usize>,
    /// Maximum item count.
    pub max_items: Option<usize>,
}

/// Schema constraints for a JSON String.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StringSchema {
    /// Fixed set of permitted string enum variants.
    pub enum_values: Option<Vec<String>>,
    /// Fixed exact string constant.
    pub const_value: Option<String>,
    /// Minimum character length.
    pub min_length: Option<usize>,
    /// Maximum character length.
    pub max_length: Option<usize>,
}

/// Schema constraints for a JSON Integer.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct IntegerSchema {
    /// Minimum allowed integer value.
    pub minimum: Option<i64>,
    /// Maximum allowed integer value.
    pub maximum: Option<i64>,
}

/// Schema constraints for a JSON Number (float or integer).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct NumberSchema {
    /// Minimum allowed numeric value.
    pub minimum: Option<i64>,
    /// Maximum allowed numeric value.
    pub maximum: Option<i64>,
}

impl CompiledSchema {
    /// Construct a schema matching any valid JSON value.
    #[must_use]
    pub const fn any() -> Self {
        Self {
            root: SchemaNode::Any,
        }
    }

    /// Construct a schema matching any valid JSON object (`{...}`).
    #[must_use]
    pub const fn json_object() -> Self {
        Self {
            root: SchemaNode::Object(ObjectSchema {
                properties: Vec::new(),
                required: Vec::new(),
                additional_properties: true,
            }),
        }
    }

    /// Validate a JSON Schema value strictly against the normative keyword table (`Track L143.C.2`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if an unsupported keyword or format is present.
    pub fn validate(val: &Value) -> Result<()> {
        crate::grammar::json_schema::validate_json_schema(val)
    }

    /// Compile a `CompiledSchema` from a `serde_json::Value`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if schema properties or types cannot be compiled.
    pub fn from_json(val: &Value) -> Result<Self> {
        crate::grammar::json_schema::compile_json_schema(val)
    }
}

impl std::str::FromStr for CompiledSchema {
    type Err = Error;

    fn from_str(schema_str: &str) -> Result<Self> {
        let value: Value = serde_json::from_str(schema_str)
            .map_err(|e| Error::Config(format!("Failed to parse JSON Schema string: {e}")))?;
        Self::from_json(&value)
    }
}
