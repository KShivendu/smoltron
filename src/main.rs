mod args;
mod communication;
mod config;
mod error;
mod parallelism;
mod training;

use crate::{communication::CommunicationManager, config::Config, training::DistributedTrainer};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = args::parse_args();

    // Load configuration
    let config_str = std::fs::read_to_string(&args.config)?;
    let config: Config = serde_json::from_str(&config_str)?;

    let comm = CommunicationManager::new(&config, args.rank);
    let mut trainer = DistributedTrainer::new(comm, config.training_config.clone());

    for step in 0..config.training_config.num_steps {
        // Load batch from dataset:
        let batch = vec![]; // Dummy batch
        let loss = trainer.train_step(&batch).await?;

        if step % 100 == 0 {
            println!("Step {}: Loss = {}", step, loss);
        }
        // ToDo: Save checkpoints, evaluate model, etc.
    }

    Ok(())
}
