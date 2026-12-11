//! Layout validation and grouping calculations for quantized tensors.

use crate::error::QuantError;

/// Calculate the number of quantization groups for a given input dimension.
///
/// # Errors
/// Returns [`QuantError::InvalidGroupSize`] if `group_size == 0`.
#[inline]
pub const fn num_groups(in_features: usize, group_size: usize) -> Result<usize, QuantError> {
    if group_size == 0 {
        return Err(QuantError::InvalidGroupSize(0));
    }
    Ok(in_features.div_ceil(group_size))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_num_groups_zero_division() {
        assert_eq!(num_groups(128, 0), Err(QuantError::InvalidGroupSize(0)));
        assert_eq!(num_groups(1536, 64), Ok(24));
        assert_eq!(num_groups(512, 64), Ok(8));
    }
}
