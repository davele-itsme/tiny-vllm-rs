use candle_core::{Device, Result, Tensor};

fn main() -> Result<()> {
    let device = Device::new_metal(0)?;

    let tensor = matrix_multiplication(&device)?;

    println!("Shape: {:?}", tensor.shape());
    println!("DType: {:?}", tensor.dtype());
    println!("Device: {:?}", tensor.device());
    println!("Values: {:?}", tensor.to_vec2::<f32>()?);

    Ok(())
}

fn matrix_multiplication(device: &Device) -> Result<Tensor> {
    let a = Tensor::new(&[[1f32, 2.], [3., 4.]], device)?;
    let b = Tensor::new(&[[5f32, 6.], [7., 8.]], device)?;

    a.matmul(&b)
}

fn scalar_matrix_multiplication(device: &Device) -> Result<Tensor> {
    let scalar = 2f64;
    let tensor = Tensor::new(&[[1f32, 2., 3.], [4., 5., 6.]], device)?;

    &tensor * scalar
}

fn reshape_matrix(device: &Device) -> Result<Tensor> {
    let tensor = Tensor::new(&[[1f32, 2., 3.], [4., 5., 6.]], device)?;
    tensor.reshape((3, 2))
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
