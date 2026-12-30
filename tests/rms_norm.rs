use candle_core::{DType, Device, Result, Tensor};
use tiny_vllm_rs::model::rms_norm::RmsNorm;

const EPSILON: f64 = 1e-5;
const F32_TOLERANCE: f32 = 1e-5;
// Half a BF16 step near the expected scaled value of 1.70 is 0.00390625.
const BF16_TOLERANCE: f32 = 0.004;

fn assert_close(actual: &[Vec<f32>], expected: &[impl AsRef<[f32]>], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (row, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let expected = expected.as_ref();
        assert_eq!(actual.len(), expected.len());
        for (col, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance,
                "at [{row}, {col}]: expected {expected}, got {actual}"
            );
        }
    }
}

#[test]
fn normalizes_known_f32_values() -> Result<()> {
    let device = &Device::Cpu;
    let layer = RmsNorm::new(Tensor::new(&[1.0f32, 1.0], device)?, 2, EPSILON)?;
    let input = Tensor::new(&[[3.0f32, 4.0], [6.0, 8.0]], device)?;
    let output = layer.forward(&input)?;

    let expected = [[0.848_528, 1.131_37], [0.848_528, 1.131_37]];
    assert_close(&output.to_vec2::<f32>()?, &expected, F32_TOLERANCE);
    Ok(())
}

#[test]
fn normalizes_each_token_independently() -> Result<()> {
    let device = &Device::Cpu;
    let layer = RmsNorm::new(Tensor::new(&[1.0f32, 1.0], device)?, 2, EPSILON)?;
    let input = Tensor::new(&[[3.0f32, 4.0], [0.0, -2.0]], device)?;
    let output = layer.forward(&input)?;

    let expected = [
        [0.848_528, 1.131_37],
        [0.0, -2.0 / (2.0 + EPSILON as f32).sqrt()],
    ];
    assert_close(&output.to_vec2::<f32>()?, &expected, F32_TOLERANCE);
    Ok(())
}

#[test]
fn applies_nonuniform_weights_elementwise() -> Result<()> {
    let device = &Device::Cpu;
    let layer = RmsNorm::new(Tensor::new(&[2.0f32, -0.5], device)?, 2, EPSILON)?;
    let input = Tensor::new(&[[3.0f32, 4.0]], device)?;
    let output = layer.forward(&input)?;

    let denominator = (12.5 + EPSILON as f32).sqrt();
    assert_close(
        &output.to_vec2::<f32>()?,
        &[[6.0 / denominator, -2.0 / denominator]],
        F32_TOLERANCE,
    );
    Ok(())
}

#[test]
fn maps_zero_input_to_zero() -> Result<()> {
    let device = &Device::Cpu;
    let layer = RmsNorm::new(Tensor::new(&[2.0f32, 0.5], device)?, 2, EPSILON)?;
    let input = Tensor::zeros((2, 2), DType::F32, device)?;

    assert_eq!(layer.forward(&input)?.to_vec2::<f32>()?, [[0.0; 2]; 2]);
    Ok(())
}

#[test]
fn preserves_bf16_shape_dtype_and_device() -> Result<()> {
    let device = &Device::Cpu;
    let weights = Tensor::new(&[1.0f32, 1.5], device)?.to_dtype(DType::BF16)?;
    let layer = RmsNorm::new(weights, 2, EPSILON)?;
    let input = Tensor::new(&[[3.0f32, 4.0]], device)?.to_dtype(DType::BF16)?;
    let output = layer.forward(&input)?;

    assert_eq!(output.dims(), input.dims());
    assert_eq!(output.dtype(), DType::BF16);
    assert!(output.device().same_device(device));
    // The second normalized value rounds to 1.1328125 before BF16 scaling by 1.5.
    assert_close(
        &output.to_dtype(DType::F32)?.to_vec2::<f32>()?,
        &[[0.848_528, 1.703_125]],
        BF16_TOLERANCE,
    );
    Ok(())
}

#[test]
fn cpu_and_metal_outputs_are_close() -> Result<()> {
    let metal = Device::new_metal(0)?;
    let values = [[3.0f32, 4.0], [0.0, -2.0]];
    let weights = [2.0f32, 0.5];
    let input = Tensor::new(&values, &Device::Cpu)?;
    let weight = Tensor::new(&weights, &Device::Cpu)?;
    let cpu_output = RmsNorm::new(weight.clone(), 2, EPSILON)?.forward(&input)?;
    let metal_output =
        RmsNorm::new(weight.to_device(&metal)?, 2, EPSILON)?.forward(&input.to_device(&metal)?)?;

    assert_eq!(metal_output.dims(), input.dims());
    assert_eq!(metal_output.dtype(), DType::F32);
    assert!(metal_output.device().same_device(&metal));
    assert_close(
        &metal_output.to_vec2::<f32>()?,
        &cpu_output.to_vec2::<f32>()?,
        F32_TOLERANCE,
    );
    Ok(())
}

#[test]
fn rejects_invalid_constructor_arguments() -> Result<()> {
    let device = &Device::Cpu;
    let weight = Tensor::new(&[1.0f32, 1.0], device)?;
    assert!(RmsNorm::new(Tensor::zeros(0, DType::F32, device)?, 0, EPSILON).is_err());
    assert!(RmsNorm::new(weight.clone(), 3, EPSILON).is_err());
    assert!(RmsNorm::new(weight.reshape((1, 2))?, 2, EPSILON).is_err());
    assert!(RmsNorm::new(weight.to_dtype(DType::F16)?, 2, EPSILON).is_err());

    for epsilon in [0.0, -EPSILON, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(RmsNorm::new(weight.clone(), 2, epsilon).is_err());
    }
    Ok(())
}

#[test]
fn rejects_invalid_forward_arguments() -> Result<()> {
    let device = &Device::Cpu;
    let layer = RmsNorm::new(Tensor::new(&[1.0f32, 1.0], device)?, 2, EPSILON)?;

    assert!(
        layer
            .forward(&Tensor::zeros(2, DType::F32, device)?)
            .is_err()
    );
    assert!(
        layer
            .forward(&Tensor::zeros((1, 1, 2), DType::F32, device)?)
            .is_err()
    );
    assert!(
        layer
            .forward(&Tensor::zeros((1, 3), DType::F32, device)?)
            .is_err()
    );
    assert!(
        layer
            .forward(&Tensor::zeros((0, 2), DType::F32, device)?)
            .is_err()
    );
    assert!(
        layer
            .forward(&Tensor::zeros((1, 2), DType::BF16, device)?)
            .is_err()
    );
    Ok(())
}
