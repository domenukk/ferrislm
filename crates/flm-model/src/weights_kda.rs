//! KDA depthwise short-convolution, recurrent weights, and norms tensor expectations.

use flm_common::{DType, KdaSpec, QuantScheme, WeightPart};

use crate::{
    arch::namer::{TensorNamer, TensorRole},
    weights::{ExpectedTensor, WeightMap},
};

pub(crate) fn append_kda_conv_and_norms(
    expected: &mut Vec<ExpectedTensor>,
    namer: &dyn TensorNamer,
    l: usize,
    proj_dim: usize,
    head_dim: usize,
    num_heads: usize,
    conv_kernel: usize,
) {
    let conv_roles = [
        (
            TensorRole::KdaQConv(l),
            "KDA depthwise short conv Q weights",
        ),
        (
            TensorRole::KdaKConv(l),
            "KDA depthwise short conv K weights",
        ),
        (
            TensorRole::KdaVConv(l),
            "KDA depthwise short conv V weights",
        ),
    ];
    for (role, desc) in conv_roles {
        if let Some(name) = namer.name(role, WeightPart::Weight) {
            expected.push(ExpectedTensor::new(
                name.0,
                DType::BF16,
                [proj_dim, 1, conv_kernel],
                desc,
            ));
        }
    }

    if let Some(name) = namer.name(TensorRole::KdaALog(l), WeightPart::Weight) {
        expected.push(ExpectedTensor::new(
            name.0,
            DType::BF16,
            [num_heads],
            "KDA per-head log decay rates",
        ));
    }
    if let Some(name) = namer.name(TensorRole::KdaDtBias(l), WeightPart::Weight) {
        expected.push(ExpectedTensor::new(
            name.0,
            DType::BF16,
            [proj_dim],
            "KDA delta-t bias vector",
        ));
    }

    if let Some(name) = namer.name(TensorRole::KdaONorm(l), WeightPart::Weight) {
        expected.push(ExpectedTensor::new(
            name.0,
            DType::BF16,
            [head_dim],
            "KDA output RMSNorm scale weight",
        ));
    }
}

pub(crate) fn append_kda_expected(
    expected: &mut Vec<ExpectedTensor>,
    namer: &dyn TensorNamer,
    l: usize,
    hidden: usize,
    kda: &KdaSpec,
    quant: &QuantScheme,
) {
    let proj_dim = kda.conv_dim;
    let head_dim = kda.head_dim;
    let num_heads = kda.num_heads.get();
    let conv_kernel = kda.conv_kernel_size;

    if let Some(qkv_name) = namer.name(TensorRole::KdaQkvProj(l), WeightPart::Weight) {
        let is_gigachat4_fused = qkv_name.as_str().ends_with("in_proj_qkvz.weight");
        if is_gigachat4_fused {
            let qkvz_out = proj_dim.saturating_add(num_heads.saturating_mul(head_dim));
            let ba_out = num_heads.saturating_mul(2);
            WeightMap::append_quant_linear(
                expected,
                namer,
                TensorRole::KdaQkvProj(l),
                qkvz_out,
                hidden,
                quant,
                "GigaChat4 GDN fused QKVZ projection",
            );
            WeightMap::append_quant_linear(
                expected,
                namer,
                TensorRole::KdaBProj(l),
                ba_out,
                hidden,
                quant,
                "GigaChat4 GDN fused BA projection",
            );
        } else {
            for (role, out_d, in_d, desc) in [
                (
                    TensorRole::KdaQkvProj(l),
                    proj_dim,
                    hidden,
                    "KDA fused QKV projection",
                ),
                (
                    TensorRole::KdaGProj(l),
                    num_heads * head_dim,
                    hidden,
                    "KDA gate projection",
                ),
                (
                    TensorRole::KdaFProj(l),
                    num_heads,
                    hidden,
                    "KDA forget-gate projection",
                ),
                (
                    TensorRole::KdaBProj(l),
                    num_heads,
                    hidden,
                    "KDA beta projection",
                ),
            ] {
                WeightMap::append_quant_linear(expected, namer, role, out_d, in_d, quant, desc);
            }
        }
        if let Some(name) = namer.name(TensorRole::KdaConv1d(l), WeightPart::Weight) {
            expected.push(ExpectedTensor::new(
                name.0,
                DType::BF16,
                [proj_dim, conv_kernel, 1],
                "KDA fused depthwise conv1d weight",
            ));
        }
        for (role, dim, desc) in [
            (
                TensorRole::KdaALog(l),
                num_heads,
                "KDA per-head log decay rates",
            ),
            (
                TensorRole::KdaDtBias(l),
                num_heads,
                "KDA delta-t bias vector",
            ),
            (
                TensorRole::KdaONorm(l),
                head_dim,
                "KDA output RMSNorm scale weight",
            ),
        ] {
            if let Some(name) = namer.name(role, WeightPart::Weight) {
                expected.push(ExpectedTensor::new(name.0, DType::BF16, [dim], desc));
            }
        }
        WeightMap::append_quant_linear(
            expected,
            namer,
            TensorRole::KdaOProj(l),
            hidden,
            num_heads * head_dim,
            quant,
            "KDA output projection",
        );
    } else {
        for role in [
            TensorRole::KdaQProj(l),
            TensorRole::KdaKProj(l),
            TensorRole::KdaVProj(l),
            TensorRole::KdaFProj(l),
            TensorRole::KdaGProj(l),
        ] {
            WeightMap::append_quant_linear(
                expected,
                namer,
                role,
                proj_dim,
                hidden,
                quant,
                "KDA projection",
            );
        }
        append_kda_conv_and_norms(
            expected,
            namer,
            l,
            proj_dim,
            head_dim,
            num_heads,
            conv_kernel,
        );
        for (role, out_d, in_d, desc) in [
            (
                TensorRole::KdaBProj(l),
                num_heads,
                hidden,
                "KDA beta projection",
            ),
            (
                TensorRole::KdaOProj(l),
                hidden,
                proj_dim,
                "KDA output projection",
            ),
        ] {
            WeightMap::append_quant_linear(expected, namer, role, out_d, in_d, quant, desc);
        }
    }
}
