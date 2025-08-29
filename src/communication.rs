use mpi::traits::Communicator;

use crate::config::Config;

pub struct ProcessGroup {
    pub rank: u32,
    pub size: u32,
    pub world_rank: u32,
    pub world_size: u32,
    pub local_rank: u32,
    pub communicator: mpi::topology::SimpleCommunicator,
}

pub struct CommunicationManager {
    pub data_parallel_group: ProcessGroup,
}

const GPUS_PER_NODE: u32 = 8;

impl CommunicationManager {
    pub fn new(config: &Config, local_rank: u32) -> Self {
        let universe = mpi::initialize().unwrap();
        let world = universe.world();
        let world_rank = world.rank() as u32;
        let world_size = world.size() as u32;

        let dp_size = config.data_parallel_size;

        // Calculate group memberships
        let dp_rank = world_rank / dp_size;

        let data_parallel_group = ProcessGroup {
            rank: dp_rank,
            size: dp_size,
            world_rank: world_rank as u32,
            world_size: world_size as u32,
            local_rank: world_rank % GPUS_PER_NODE,
            communicator: world.duplicate(),
        };

        Self {
            data_parallel_group,
        }
    }
}
