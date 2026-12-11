//! Weights and configuration for the speculative prerouter graph tiers.

#![forbid(unsafe_code)]

use graph_device::GraphError;

use crate::kernels::prerouter::{NUM_EXPERTS, PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM};

/// In-memory model parameters and dimensions for the fused prerouter graph.
///
/// Holds the three weight matrices comprising the prerouter:
/// - `w_init`: Direct residual skip projection `[num_experts, feat_dim]`
/// - `w_fc1`: First MLP layer projection `[hidden_dim, feat_dim]`
/// - `w_fc2`: Second MLP layer projection `[num_experts, hidden_dim]`
#[derive(Debug, Clone, PartialEq)]
pub struct PrerouterWeights {
    /// Input feature dimension (e.g. 1792 for the 8B model).
    pub feat_dim: usize,
    /// Intermediate hidden dimension (e.g. 512 for the 8B model).
    pub hidden_dim: usize,
    /// Number of expert prediction logits (e.g. 128 for the 8B model).
    pub num_experts: usize,
    /// Direct residual projection weights `[num_experts, feat_dim]`.
    pub w_init: Vec<f32>,
    /// First MLP layer weights `[hidden_dim, feat_dim]`.
    pub w_fc1: Vec<f32>,
    /// Second MLP layer weights `[num_experts, hidden_dim]`.
    pub w_fc2: Vec<f32>,
}

const MAGIC: [u8; 8] = *b"E0PR\0\0\0\0";
const FORMAT_VERSION: u32 = 1;
const HEADER_SIZE: usize = size_of::<PrerouterWeightsWireHeader>();

/// Canonical wire header for serialized [`PrerouterWeights`] binary payloads.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PrerouterWeightsWireHeader {
    /// 8-byte ASCII magic identifier (`b"E0PR\0\0\0\0"`).
    pub magic: [u8; 8],
    /// Wire format version (little-endian).
    pub version_le: u32,
    /// Input feature dimension (`feat_dim`, little-endian).
    pub feat_dim_le: u32,
    /// Intermediate hidden dimension (`hidden_dim`, little-endian).
    pub hidden_dim_le: u32,
    /// Number of expert prediction logits (`num_experts`, little-endian).
    pub num_experts_le: u32,
}

impl PrerouterWeights {
    /// Constructs a [`PrerouterWeights`] instance with explicit shapes and weight buffers.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::InvalidInputShape`] or [`GraphError::PayloadCorrupted`]
    /// if any weight slice length does not match the specified dimensions.
    pub fn new(
        feat_dim: usize,
        hidden_dim: usize,
        num_experts: usize,
        w_init: Vec<f32>,
        w_fc1: Vec<f32>,
        w_fc2: Vec<f32>,
    ) -> Result<Self, GraphError> {
        let expected_init =
            num_experts
                .checked_mul(feat_dim)
                .ok_or_else(|| GraphError::PayloadCorrupted {
                    reason: "arithmetic overflow computing w_init size".to_owned(),
                })?;
        let expected_fc1 =
            hidden_dim
                .checked_mul(feat_dim)
                .ok_or_else(|| GraphError::PayloadCorrupted {
                    reason: "arithmetic overflow computing w_fc1 size".to_owned(),
                })?;
        let expected_fc2 =
            num_experts
                .checked_mul(hidden_dim)
                .ok_or_else(|| GraphError::PayloadCorrupted {
                    reason: "arithmetic overflow computing w_fc2 size".to_owned(),
                })?;

        if w_init.len() != expected_init {
            return Err(GraphError::InvalidInputShape {
                expected: expected_init,
                actual: w_init.len(),
            });
        }
        if w_fc1.len() != expected_fc1 {
            return Err(GraphError::InvalidInputShape {
                expected: expected_fc1,
                actual: w_fc1.len(),
            });
        }
        if w_fc2.len() != expected_fc2 {
            return Err(GraphError::InvalidInputShape {
                expected: expected_fc2,
                actual: w_fc2.len(),
            });
        }

        Ok(Self {
            feat_dim,
            hidden_dim,
            num_experts,
            w_init,
            w_fc1,
            w_fc2,
        })
    }

    /// Constructs zero-initialized prerouter weights for the given dimensions.
    #[must_use]
    pub fn zeros(feat_dim: usize, hidden_dim: usize, num_experts: usize) -> Self {
        Self {
            feat_dim,
            hidden_dim,
            num_experts,
            w_init: vec![0.0f32; num_experts * feat_dim],
            w_fc1: vec![0.0f32; hidden_dim * feat_dim],
            w_fc2: vec![0.0f32; num_experts * hidden_dim],
        }
    }

    /// Constructs deterministic synthetic non-zero weights for tests and benchmarks.
    #[must_use]
    pub fn synthetic(feat_dim: usize, hidden_dim: usize, num_experts: usize) -> Self {
        let mut w_init = vec![0.0f32; num_experts * feat_dim];
        for (idx_u8, val) in (0..=255u8).cycle().zip(w_init.iter_mut()) {
            let idx = f32::from(idx_u8);
            *val = (idx * 0.05).sin() * 0.02;
        }

        let mut w_fc1 = vec![0.0f32; hidden_dim * feat_dim];
        for (idx_u8, val) in (0..=255u8).cycle().zip(w_fc1.iter_mut()) {
            let idx = f32::from(idx_u8);
            *val = (idx * 0.03).cos() * 0.02;
        }

        let mut w_fc2 = vec![0.0f32; num_experts * hidden_dim];
        for (idx_u8, val) in (0..=255u8).cycle().zip(w_fc2.iter_mut()) {
            let idx = f32::from(idx_u8);
            *val = (idx * 0.07).sin() * 0.02;
        }

        Self {
            feat_dim,
            hidden_dim,
            num_experts,
            w_init,
            w_fc1,
            w_fc2,
        }
    }

    /// Standard conformance test shape: `feat_dim = 4, hidden_dim = 4, num_experts = 4`.
    #[must_use]
    pub fn conformance() -> Self {
        let feat_dim = 4;
        let hidden_dim = 4;
        let num_experts = 4;

        let w_init = vec![
            0.10, -0.05, 0.02, 0.15, //
            -0.08, 0.12, -0.03, 0.05, //
            0.04, -0.06, 0.18, -0.02, //
            0.01, 0.09, -0.11, 0.07, //
        ];
        let w_fc1 = vec![
            0.05, 0.10, -0.02, 0.08, //
            -0.03, 0.07, 0.04, -0.01, //
            0.02, -0.05, 0.12, 0.03, //
            0.06, 0.01, -0.08, 0.09, //
        ];
        let w_fc2 = vec![
            0.12, -0.04, 0.06, 0.01, //
            -0.05, 0.15, -0.02, 0.08, //
            0.03, -0.08, 0.11, -0.04, //
            0.07, 0.02, -0.09, 0.14, //
        ];

        Self {
            feat_dim,
            hidden_dim,
            num_experts,
            w_init,
            w_fc1,
            w_fc2,
        }
    }

    /// Production 8B model configuration: `feat_dim = 1792, hidden_dim = 512, num_experts = 128`.
    #[must_use]
    pub fn default_8b() -> Self {
        Self::synthetic(PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM, NUM_EXPERTS)
    }

    /// Serializes prerouter weights into a binary payload.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::PayloadCorrupted`] if dimension values exceed `u32::MAX`.
    pub fn to_bytes(&self) -> Result<Vec<u8>, GraphError> {
        let feat_dim_u32 =
            u32::try_from(self.feat_dim).map_err(|e| GraphError::PayloadCorrupted {
                reason: format!("feat_dim overflow during serialization: {e}"),
            })?;
        let hidden_dim_u32 =
            u32::try_from(self.hidden_dim).map_err(|e| GraphError::PayloadCorrupted {
                reason: format!("hidden_dim overflow during serialization: {e}"),
            })?;
        let num_experts_u32 =
            u32::try_from(self.num_experts).map_err(|e| GraphError::PayloadCorrupted {
                reason: format!("num_experts overflow during serialization: {e}"),
            })?;

        let total_floats = self.w_init.len() + self.w_fc1.len() + self.w_fc2.len();
        let total_bytes = HEADER_SIZE + total_floats * size_of::<f32>();
        let mut buf = Vec::with_capacity(total_bytes);

        let hdr = PrerouterWeightsWireHeader {
            magic: MAGIC,
            version_le: FORMAT_VERSION.to_le(),
            feat_dim_le: feat_dim_u32.to_le(),
            hidden_dim_le: hidden_dim_u32.to_le(),
            num_experts_le: num_experts_u32.to_le(),
        };

        buf.extend_from_slice(bytemuck::bytes_of(&hdr));
        buf.extend_from_slice(bytemuck::cast_slice(&self.w_init));
        buf.extend_from_slice(bytemuck::cast_slice(&self.w_fc1));
        buf.extend_from_slice(bytemuck::cast_slice(&self.w_fc2));

        Ok(buf)
    }

    fn parse_header(bytes: &[u8]) -> Result<(usize, usize, usize), GraphError> {
        let header_bytes =
            bytes
                .get(..HEADER_SIZE)
                .ok_or_else(|| GraphError::PayloadCorrupted {
                    reason: format!(
                        "payload too small for header: expected >= {HEADER_SIZE}, got {}",
                        bytes.len()
                    ),
                })?;
        let hdr = bytemuck::try_from_bytes::<PrerouterWeightsWireHeader>(header_bytes)
            .copied()
            .unwrap_or_else(|_err| bytemuck::pod_read_unaligned(header_bytes));

        if hdr.magic != MAGIC {
            return Err(GraphError::PayloadCorrupted {
                reason: format!(
                    "invalid magic header: expected {MAGIC:?}, got {:?}",
                    hdr.magic
                ),
            });
        }

        let version = u32::from_le(hdr.version_le);
        if version != FORMAT_VERSION {
            return Err(GraphError::PayloadCorrupted {
                reason: format!("unsupported format version {version}, expected {FORMAT_VERSION}"),
            });
        }

        let feat_dim = usize::try_from(u32::from_le(hdr.feat_dim_le)).map_err(|e| {
            GraphError::PayloadCorrupted {
                reason: format!("feat_dim overflow: {e}"),
            }
        })?;
        let hidden_dim = usize::try_from(u32::from_le(hdr.hidden_dim_le)).map_err(|e| {
            GraphError::PayloadCorrupted {
                reason: format!("hidden_dim overflow: {e}"),
            }
        })?;
        let num_experts = usize::try_from(u32::from_le(hdr.num_experts_le)).map_err(|e| {
            GraphError::PayloadCorrupted {
                reason: format!("num_experts overflow: {e}"),
            }
        })?;

        Ok((feat_dim, hidden_dim, num_experts))
    }

    /// Deserializes prerouter weights from a binary payload.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::PayloadCorrupted`] if the buffer is truncated, has invalid magic,
    /// or length does not match specified dimensions.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GraphError> {
        let (feat_dim, hidden_dim, num_experts) = Self::parse_header(bytes)?;

        let expected_init = num_experts * feat_dim;
        let expected_fc1 = hidden_dim * feat_dim;
        let expected_fc2 = num_experts * hidden_dim;

        let total_floats = expected_init + expected_fc1 + expected_fc2;
        let expected_payload_bytes = total_floats * size_of::<f32>();

        if bytes.len() != HEADER_SIZE + expected_payload_bytes {
            return Err(GraphError::PayloadCorrupted {
                reason: format!(
                    "payload byte size mismatch: expected {}, got {}",
                    HEADER_SIZE + expected_payload_bytes,
                    bytes.len()
                ),
            });
        }

        let payload_bytes =
            bytes
                .get(HEADER_SIZE..)
                .ok_or_else(|| GraphError::PayloadCorrupted {
                    reason: "truncated payload buffer".to_owned(),
                })?;
        let float_slice: &[f32] =
            bytemuck::try_cast_slice(payload_bytes).map_err(|e| GraphError::PayloadCorrupted {
                reason: format!("payload f32 alignment/cast error: {e}"),
            })?;

        let w_init = float_slice
            .get(..expected_init)
            .ok_or_else(|| GraphError::PayloadCorrupted {
                reason: "truncated w_init slice".to_owned(),
            })?
            .to_vec();
        let w_fc1 = float_slice
            .get(expected_init..expected_init + expected_fc1)
            .ok_or_else(|| GraphError::PayloadCorrupted {
                reason: "truncated w_fc1 slice".to_owned(),
            })?
            .to_vec();
        let w_fc2 = float_slice
            .get(expected_init + expected_fc1..)
            .ok_or_else(|| GraphError::PayloadCorrupted {
                reason: "truncated w_fc2 slice".to_owned(),
            })?
            .to_vec();

        Self::new(feat_dim, hidden_dim, num_experts, w_init, w_fc1, w_fc2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_weights_serialization_roundtrip() -> Result<(), GraphError> {
        let conf = PrerouterWeights::conformance();
        let bytes = conf.to_bytes()?;
        let deserialized = PrerouterWeights::from_bytes(&bytes)?;
        assert_eq!(conf, deserialized);

        let default_8b = PrerouterWeights::default_8b();
        let bytes_8b = default_8b.to_bytes()?;
        let deserialized_8b = PrerouterWeights::from_bytes(&bytes_8b)?;
        assert_eq!(default_8b, deserialized_8b);
        Ok(())
    }

    #[test]
    fn test_weights_corrupted_payload() {
        assert!(PrerouterWeights::from_bytes(&[]).is_err());
        assert!(PrerouterWeights::from_bytes(&[0u8; 10]).is_err());
        assert!(PrerouterWeights::from_bytes(&[b'X'; 24]).is_err());
    }
}
