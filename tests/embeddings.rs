use candle_core::{DType, Device, Result, Tensor};
use tiny_vllm_rs::model::embeddings::EmbeddingLayer;

fn embedding_weights(device: &Device) -> Result<Tensor> {
    Tensor::new(
        &[
            [1.0f32, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0],
        ],
        device,
    )
}

fn check_embedding_lookup(device: &Device) -> Result<()> {
    let layer = EmbeddingLayer::new(embedding_weights(device)?, 4, 3)?;
    let token_ids = Tensor::new(&[2u32, 0, 2], device)?;
    let output = layer.forward(&token_ids)?;

    assert_eq!(
        output.to_vec2::<f32>()?,
        vec![
            vec![7.0, 8.0, 9.0],
            vec![1.0, 2.0, 3.0],
            vec![7.0, 8.0, 9.0],
        ]
    );
    Ok(())
}

#[test]
fn looks_up_embeddings_on_cpu() -> Result<()> {
    check_embedding_lookup(&Device::Cpu)
}

#[test]
fn looks_up_embeddings_on_metal() -> Result<()> {
    let device = Device::new_metal(0)?;
    check_embedding_lookup(&device)
}

#[test]
fn rejects_invalid_weight_shape() -> Result<()> {
    let weight = embedding_weights(&Device::Cpu)?;
    assert!(EmbeddingLayer::new(weight, 3, 4).is_err());
    Ok(())
}

#[test]
fn rejects_invalid_weight_dtype() -> Result<()> {
    let weight = embedding_weights(&Device::Cpu)?.to_dtype(DType::F16)?;
    assert!(EmbeddingLayer::new(weight, 4, 3).is_err());
    Ok(())
}

#[test]
fn rejects_zero_dimensions() -> Result<()> {
    for (vocab_size, hidden_size) in [(0, 3), (4, 0)] {
        let weight = Tensor::zeros((vocab_size, hidden_size), DType::F32, &Device::Cpu)?;
        assert!(EmbeddingLayer::new(weight, vocab_size, hidden_size).is_err());
    }
    Ok(())
}

#[test]
fn rejects_invalid_token_id_rank() -> Result<()> {
    let layer = EmbeddingLayer::new(embedding_weights(&Device::Cpu)?, 4, 3)?;
    let token_ids = Tensor::new(&[[2u32, 0, 2]], &Device::Cpu)?;
    assert!(layer.forward(&token_ids).is_err());
    Ok(())
}

#[test]
fn rejects_invalid_token_id_dtype() -> Result<()> {
    let layer = EmbeddingLayer::new(embedding_weights(&Device::Cpu)?, 4, 3)?;
    let token_ids = Tensor::new(&[2i64, 0, 2], &Device::Cpu)?;
    assert!(layer.forward(&token_ids).is_err());
    Ok(())
}
