mod host;
mod hook;
mod mcp;
mod paths;
mod protocol;
mod process_owner;
mod store;
mod worker;

use clap::{Parser, Subcommand};
use host::{control_request, ensure, send};
use paths::runtime_home;
use serde_json::json;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

#[derive(Debug, Parser)]
#[command(name = "mmem", version, about = "mmem Rust runtime lifecycle proof")]
struct Cli {
    #[arg(long, global = true, env = "MMEM_HOME")]
    home: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Host {
        #[arg(long, env = "MMEM_HOST_IDLE_TTL_SECS", default_value_t = 60)]
        host_idle_ttl_secs: u64,
        #[arg(long, env = "MMEM_MODEL_IDLE_TTL_SECS", default_value_t = 300)]
        model_idle_ttl_secs: u64,
        #[arg(long, env = "MMEM_PYTHON", default_value = "python")]
        python: String,
    },
    Embed {
        #[arg(required = true)]
        texts: Vec<String>,
    },
    Doctor,
    Stop,
    /// Reserved for the later Rust MCP adapter phase.
    Mcp,
    /// Reserved for the later Rust hook adapter phase.
    Hook,
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("mmem: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), String> {
    let home = runtime_home(cli.home.as_deref());
    match cli.command {
        Command::Host {
            host_idle_ttl_secs,
            model_idle_ttl_secs,
            python,
        } => host::run(
            &home,
            Duration::from_secs(host_idle_ttl_secs),
            Duration::from_secs(model_idle_ttl_secs),
            &python,
        ),
        Command::Embed { texts } => {
            ensure(&home, Duration::from_secs(30))?;
            let _ = send(&home, control_request("lease_acquire", json!({})))?;
            let response = send(&home, control_request("embed", json!({"texts": texts})))?;
            let _ = send(&home, control_request("lease_release", json!({}))); 
            if !response.ok {
                return Err(response.error.unwrap_or_else(|| "embed failed".to_owned()));
            }
            println!("{}", serde_json::to_string(&response.payload).map_err(|err| format!("encode embed result: {err}"))?);
            Ok(())
        }
        Command::Doctor => {
            let payload = match send(&home, control_request("health", json!({}))) {
                Ok(response) => json!({"home": home, "host": response.payload, "reachable": response.ok}),
                Err(error) => json!({"home": home, "host": null, "reachable": false, "error": error}),
            };
            println!("{}", serde_json::to_string_pretty(&payload).map_err(|err| format!("encode doctor result: {err}"))?);
            Ok(())
        }
        Command::Stop => {
            let response = send(&home, control_request("stop", json!({})))?;
            if !response.ok {
                return Err(response.error.unwrap_or_else(|| "host stop failed".to_owned()));
            }
            Ok(())
        }
        Command::Mcp => mcp::run(&home),
        Command::Hook => hook::run(&home),
    }
}
