use clap::Parser;

pub fn parse_args() -> Args {
    Args::parse()
}

#[derive(Parser, Debug)]
#[command(name = "smoltron")]
#[command(about = "Distributed LLM (pre)training framework in Rust")]
pub struct Args {
    #[arg(short, long, default_value = "config.json")]
    pub config: String,

    #[arg(short, long, default_value = "0")]
    /// local rank for distributed training
    pub rank: u32,
}
