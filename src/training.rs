use std::sync::Arc;

use crate::{
    communication::CommunicationManager, config::TrainingConfig, error::SmolResult,
    parallelism::DataParallel,
};
use candle_core::Tensor;

pub struct DistributedTrainer {
    comm: Arc<CommunicationManager>,
    data_parallel: DataParallel,
    training_config: TrainingConfig,
}

impl DistributedTrainer {
    pub fn new(comm: CommunicationManager, training_config: TrainingConfig) -> Self {
        let comm = Arc::new(comm);
        let data_parallel = DataParallel::new(comm.clone());
        Self {
            comm,
            data_parallel,
            training_config,
        }
    }

    /// A single training step over a batch of data using micro-batching.
    pub async fn train_step(&mut self, batch: &[Tensor]) -> SmolResult<f32> {
        let micro_batches = self.create_micro_batches(batch);
        let mut total_loss = 0.0;
        let mut accumulated_gradients: Vec<Tensor> = Vec::new();

        for micro_batch in &micro_batches {
            let (loss, grads) = self.forward_backward(micro_batch)?;
            total_loss += loss;

            // Accumulate gradients
            if accumulated_gradients.is_empty() {
                accumulated_gradients = grads;
            } else {
                for (accum_grad, grad) in accumulated_gradients.iter_mut().zip(grads.iter()) {
                    *accum_grad = accum_grad.add(grad)?;
                }
            }
        }

        // ToDo: More steps required here

        Ok(total_loss / micro_batches.len() as f32)
    }

    pub fn create_micro_batches(&self, batch: &[Tensor]) -> Vec<Vec<Tensor>> {
        let micro_batch_size = self.training_config.micro_batch_size;
        batch
            .chunks(micro_batch_size)
            .map(|chunk| chunk.to_vec())
            .collect()
    }

    fn forward_backward(&self, _micro_batch: &[Tensor]) -> SmolResult<(f32, Vec<Tensor>)> {
        // Simplified forward/backward pass
        // In practice, this would integrate with the pipeline parallel scheduler
        let loss = 1.0; // Dummy loss
        let gradients = vec![]; // Dummy gradients

        Ok((loss, gradients))
    }
}
