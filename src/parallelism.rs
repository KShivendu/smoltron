use std::sync::Arc;

use candle_core::{Device, Tensor};

use crate::{communication::CommunicationManager, error::SmolResult};

pub struct DataParallel {
    comm: Arc<CommunicationManager>,
}

impl DataParallel {
    pub fn new(comm: Arc<CommunicationManager>) -> Self {
        Self { comm }
    }

    pub fn all_reduce_gradients(&self, gradients: &mut Vec<Tensor>) -> SmolResult<()> {
        for grad in gradients.iter_mut() {
            // let mut buffer = vec![0.0f32; grad.numel()];
            // grad.write_to_slice(&mut buffer)?;
            // self.comm.data_parallel_group.communicator.all_reduce_into(
            //     &buffer[..],
            //     &mut buffer[..],
            //     &mpi::operation::Sum,
            // );
            // let scale = 1.0 / self.comm.data_parallel_group.size as f32;
            // for val in buffer.iter_mut() {
            //     *val *= scale;
            // }
            // *grad = candle_core::Tensor::from_slice(&buffer, grad.shape(), &Device::Cpu)?;
        }
        Ok(())
    }
}
