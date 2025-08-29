use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct Config {
    pub data_parallel_size: u32,
    pub model_config: ModelConfig,
    pub training_config: TrainingConfig,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ModelConfig {
    pub model_name: String,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct TrainingConfig {
    pub batch_size: u32,
    pub learning_rate: f32,
    pub epochs: u32,
    pub micro_batch_size: usize,
    pub num_steps: u32,
}
