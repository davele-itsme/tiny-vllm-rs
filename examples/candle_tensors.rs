use candle_core::{Device, Result, Tensor};

pub(crate) fn main() -> Result<()> {
    let device = Device::new_metal(0)?;

    let tensor = matrix_multiplication(&device)?;

    println!("Shape: {:?}", tensor.shape());
    println!("DType: {:?}", tensor.dtype());
    println!("Device: {:?}", tensor.device());
    println!("Values: {:?}", tensor.to_vec2::<f32>()?);
    println!("Dimensions: {:?}", tensor.dims());
    println!("Rank: {:?}", tensor.rank());
    println!("Stride: {:?}", tensor.stride());
    println!("Elements: {:?}", tensor.elem_count());
    println!("Contiguous: {:?}", tensor.is_contiguous());

    let matrix = Tensor::new(&[[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]], &device)?;

    let column_values = Tensor::new(&[10.0f32, 20.0, 30.0], &device)?;

    let result = matrix.broadcast_add(&column_values)?;
    let _ = inspect_tensor("Broadcasted", &result);
    let row_values = Tensor::new(&[100.0f32, 200.0], &device)?;
    let reshaped = row_values.reshape((2, 1))?;
    let _ = inspect_tensor("Reshaped", &reshaped);
    let result2 = matrix.broadcast_add(&reshaped)?;
    let _ = inspect_tensor("Result2 broadcasted", &result2);

    let expanded_columns = column_values.broadcast_as((2, 3))?;

    inspect_tensor("Expanded columns", &expanded_columns)?;

    let expanded_rows = reshaped.broadcast_as((2, 3))?;

    inspect_tensor("Expanded rows", &expanded_rows)?;

    let _ = investigate_precision(&device);
    let _ = investigate_precision(&Device::Cpu);
    let _ = investigate_tensor_layout(&device);
    Ok(())
}

fn matrix_multiplication(device: &Device) -> Result<Tensor> {
    let a = Tensor::new(&[[1f32, 2.], [3., 4.]], device)?;
    let b = Tensor::new(&[[5f32, 6.], [7., 8.]], device)?;

    a.matmul(&b)
}

#[cfg(test)]
fn scalar_matrix_multiplication(device: &Device) -> Result<Tensor> {
    let scalar = 2f64;
    let tensor = Tensor::new(&[[1f32, 2., 3.], [4., 5., 6.]], device)?;

    &tensor * scalar
}

#[allow(dead_code)]
fn reshape_matrix(device: &Device) -> Result<Tensor> {
    let tensor = Tensor::new(&[[1f32, 2., 3.], [4., 5., 6.]], device)?;
    tensor.reshape((3, 2))
}

fn investigate_tensor_layout(device: &Device) -> Result<()> {
    let original = Tensor::new(&[[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]], device)?;

    inspect_tensor("Original", &original)?;

    let reshaped = original.reshape((3, 2))?;
    inspect_tensor("Reshaped", &reshaped)?;

    let transposed = original.transpose(0, 1)?;
    inspect_tensor("Transposed", &transposed)?;

    let contiguous = transposed.contiguous()?;
    inspect_tensor("Contiguous", &contiguous)?;

    let flattened = contiguous.flatten_all()?;
    inspect_tensor("Flattened", &flattened)?;

    Ok(())
}

fn inspect_tensor(name: &str, tensor: &Tensor) -> Result<()> {
    println!("--- {} ---", name);
    println!("Shape: {:?}", tensor.dims());
    println!("Strides: {:?}", tensor.stride());
    println!("Contiguous: {}", tensor.is_contiguous());

    match tensor.rank() {
        1 => println!("Values: {:?}", tensor.to_vec1::<f32>()?),
        2 => println!("Values: {:?}", tensor.to_vec2::<f32>()?),
        _ => println!("Unsupported rank"),
    }

    println!();

    Ok(())
}

fn investigate_precision(device: &Device) -> Result<()> {
    let values = [1.0f32, 1.001, 1.234567, 1000.123, 100000.0, 0.00000001];
    let tensor = Tensor::new(&values, device)?;
    let f16 = tensor.to_dtype(candle_core::DType::F16)?;
    let b16 = tensor.to_dtype(candle_core::DType::BF16)?;

    let _ = inspect_tensor("F16", &f16.to_dtype(candle_core::DType::F32)?);
    let _ = inspect_tensor("B16", &b16.to_dtype(candle_core::DType::F32)?);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_matmul_cpu() -> Result<()> {
        let device = Device::Cpu;
        let tensor = matrix_multiplication(&device)?;
        assert!(tensor.device().is_cpu());
        assert_eq!(tensor.to_vec2::<f32>()?, vec![[19f32, 22.0], [43.0, 50.0]]);
        assert_eq!(tensor.dims(), &[2, 2]);

        Ok(())
    }

    #[test]
    fn test_matmul_metal() -> Result<()> {
        let device = Device::new_metal(0)?;
        let tensor = matrix_multiplication(&device)?;
        assert!(tensor.device().is_metal());
        assert_eq!(tensor.to_vec2::<f32>()?, vec![[19f32, 22.], [43., 50.]]);
        assert_eq!(tensor.dims(), &[2, 2]);

        Ok(())
    }

    #[test]
    fn test_scalar_matrix_metall() -> Result<()> {
        let device = Device::new_metal(0)?;
        let tensor = scalar_matrix_multiplication(&device)?;
        assert!(tensor.device().is_metal());
        assert_eq!(
            tensor.to_vec2::<f32>()?,
            vec![[2f32, 4., 6.], [8., 10., 12.]]
        );
        assert_eq!(tensor.dims(), &[2, 3]);

        Ok(())
    }

    #[test]
    fn test_scalar_matrix_cpu() -> Result<()> {
        let device = Device::Cpu;
        let tensor = scalar_matrix_multiplication(&device)?;
        assert!(tensor.device().is_cpu());
        assert_eq!(
            tensor.to_vec2::<f32>()?,
            vec![[2f32, 4., 6.], [8., 10., 12.]]
        );
        assert_eq!(tensor.dims(), &[2, 3]);

        Ok(())
    }
}
