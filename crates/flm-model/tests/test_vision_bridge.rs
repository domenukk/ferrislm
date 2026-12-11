// verification-level: V5
//!
//! Vision module tests
#![cfg(test)]

use flm_model::modules::vision::{ImageMimeType, VisionError, VisionPatchProjector};

#[test]
fn test_vision_patch_projector_validation() {
    let patch_size = 14;
    let hidden_size = 32;
    let patch_dim = patch_size * patch_size * 3;

    // Good setup
    let weights = vec![0.1f32; hidden_size * patch_dim];
    let projector = VisionPatchProjector::new(patch_size, hidden_size, weights, None).unwrap();

    // Check format validation
    assert!(projector.validate_format(ImageMimeType::Png).is_ok());
    assert!(projector.validate_format(ImageMimeType::Jpeg).is_ok());

    // Bad setup (wrong weights len)
    let bad_weights = vec![0.1f32; hidden_size * (patch_dim - 1)];
    let result = VisionPatchProjector::new(patch_size, hidden_size, bad_weights, None);
    assert!(matches!(result, Err(VisionError::DimensionMismatch { .. })));
}

#[test]
fn test_vision_patch_projector_resize_pad() {
    let projector =
        VisionPatchProjector::new(14, 32, vec![0.0f32; 32 * 14 * 14 * 3], None).unwrap();

    // 20x10 image, max dim 28 -> scale is 28/20 = 1.4
    // new dims: w=28, h=14
    // nearest multiple of 14: w=28, h=14. No padding needed for these exact dimensions!
    let src = vec![0.0f32; 20 * 10 * 3];
    let (padded, pw, ph) = projector.resize_and_pad(&src, 20, 10, 28).unwrap();
    assert_eq!(pw, 28);
    assert_eq!(ph, 14);
    assert_eq!(padded.len(), 28 * 14 * 3);

    // 15x15 image, max dim 20 -> scale 20/15 = 1.333
    // new dims: w=20, h=20
    // padding to next multiple of 14 -> w=28, h=28
    let src2 = vec![1.0f32; 15 * 15 * 3];
    let (padded2, pw2, ph2) = projector.resize_and_pad(&src2, 15, 15, 20).unwrap();
    assert_eq!(pw2, 28);
    assert_eq!(ph2, 28);
    assert_eq!(padded2.len(), 28 * 28 * 3);
}

#[test]
fn test_vision_patch_projector_projection() {
    let patch_size = 2; // small patch size for testing
    let hidden_size = 4;
    let patch_dim = patch_size * patch_size * 3; // 12

    let mut weights = vec![0.0f32; hidden_size * patch_dim];
    // Set up exact weights: e.g. w[0, 0] = 1, w[1, 1] = 1, etc.
    for h in 0..hidden_size {
        weights[h * patch_dim + h] = 1.0;
    }

    let bias = vec![0.1f32; hidden_size];
    let projector =
        VisionPatchProjector::new(patch_size, hidden_size, weights, Some(bias)).unwrap();

    // 4x4 image, meaning 2x2 = 4 patches
    let width = 4;
    let height = 4;
    let mut image = vec![0.0f32; width * height * 3];

    // Make first pixel of first patch = 1.0 in R channel
    // That goes to input[0] of patch 0. Since weight[0, 0] = 1, Output[patch 0, h=0] = 1.0 + bias = 1.1!
    image[0] = 1.0; // x=0, y=0, c=0

    // Second patch (x=2, y=0)
    image[2 * 3 + 1] = 2.0; // x=2, c=1 (G channel of first pixel of patch 1)

    let output = projector.project(&image, width, height).unwrap();

    assert_eq!(output.len(), 4 * hidden_size);

    // Patch 0
    assert!((output[0] - 1.1).abs() < 1e-4);
    assert!((output[1] - 0.1).abs() < 1e-4);
    assert!((output[2] - 0.1).abs() < 1e-4);
    assert!((output[3] - 0.1).abs() < 1e-4);

    // Patch 1
    // Its first pixel (x=2) G channel is flattened index 1.
    // weight for h=1, index 1 is 1.0. So Output[patch 1, h=1] = 2.0 + 0.1 = 2.1
    let p1_out = &output[hidden_size..2 * hidden_size];
    assert!((p1_out[0] - 0.1).abs() < 1e-4);
    assert!((p1_out[1] - 2.1).abs() < 1e-4);
    assert!((p1_out[2] - 0.1).abs() < 1e-4);
    assert!((p1_out[3] - 0.1).abs() < 1e-4);
}

#[test]
fn test_vision_invalid_dim() {
    let patch_size = 14;
    let hidden_size = 32;
    let patch_dim = patch_size * patch_size * 3;
    let weights = vec![0.0f32; hidden_size * patch_dim];
    let projector = VisionPatchProjector::new(patch_size, hidden_size, weights, None).unwrap();

    let image = vec![0.0f32; 15 * 10 * 3];
    let res = projector.project(&image, 15, 10);
    assert!(matches!(
        res,
        Err(VisionError::InvalidDimensions {
            width: 15,
            height: 10
        })
    ));
}
