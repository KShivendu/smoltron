use thiserror::Error;

#[derive(Error, Debug)]
#[expect(unused)]
pub enum SmolError {
    #[error("Distributed training error: {0}")]
    DistributedError(String),
    #[error("Configuration error: {0}")]
    ConfigError(String),
    #[error("Training error: {0}")]
    TrainingError(String),
    #[error("Candle error: {0}")]
    CandleError(#[from] candle_core::Error),
}

pub type SmolResult<T> = Result<T, SmolError>;
