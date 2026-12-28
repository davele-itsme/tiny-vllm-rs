use std::error::Error;
use std::path::Path;

use candle_core::Device;
use tiny_vllm_rs::model::config::LlamaConfig;
use tiny_vllm_rs::model::weights::WeightLoader;

fn main() -> Result<(), Box<dyn Error>> {
    let model_dir = Path::new("models/llama-3.2-1b-instruct");
    let config = LlamaConfig::from_file(model_dir.join("config.json"))?;

    println!("{config:#?}");

    let loader = unsafe { WeightLoader::from_file(model_dir.join("model.safetensors"))? };
    let name = "model.norm.weight";
    let tensor = loader.load(name, &Device::Cpu)?;
    println!("{name}");
    println!("Shape: {:?}", tensor.dims());
    println!("Dtype: {:?}", tensor.dtype());
    println!("Device: {:?}", tensor.device());

    let values = tensor
        .narrow(0, 0, 10)?
        .to_dtype(candle_core::DType::F32)?
        .to_vec1::<f32>()?;

    println!("First 10 weights: {:?}", values);

    Ok(())
}
