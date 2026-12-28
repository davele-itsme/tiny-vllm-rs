use std::path::Path;

use candle_core::safetensors::MmapedSafetensors;
use candle_core::{Device, Result, Tensor};

pub struct WeightLoader {
    weights: MmapedSafetensors,
}

impl WeightLoader {
    /// # SAFETY
    /// The caller guarantees that the file remains unchanged while mapped.
    pub unsafe fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let weights = unsafe { MmapedSafetensors::new(path)? };
        Ok(Self { weights })
    }

    pub fn load(&self, name: &str, device: &Device) -> Result<Tensor> {
        let tensor = self.weights.load(name, device)?;
        Ok(tensor)
    }
}
