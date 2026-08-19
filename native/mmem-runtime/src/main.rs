mod hierarchy_index;
mod hook;
mod host;
mod lexical;
mod mcp;
mod paths;
mod process_owner;
mod protocol;
mod qdrant_dense;
mod retrieval;
mod store;
mod timing;
mod worker;

use clap::{Parser, Subcommand};
use host::{control_request, ensure, send};
use paths::runtime_home;
use serde_json::json;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

#[derive(Debug, Parser)]
#[command(
    name = "mmem",
    version,
    about = "mmem Rust host, MCP, and hook runtime"
)]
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
    /// Run the native MCP stdio adapter.
    Mcp,
    /// Run one fail-open lifecycle hook from stdin.
    Hook {
        /// Replay records retained by the fail-open hook DLQ.
        #[arg(long)]
        drain: bool,
    },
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
            let lease = send(&home, control_request("lease_acquire", json!({})))?;
            let lease_id = lease
                .payload
                .get("lease_id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_owned();
            let response = send(&home, control_request("embed", json!({"texts": texts})))?;
            let _ = send(
                &home,
                control_request("lease_release", json!({"lease_id": lease_id})),
            );
            if !response.ok {
                return Err(response.error.unwrap_or_else(|| "embed failed".to_owned()));
            }
            println!(
                "{}",
                serde_json::to_string(&response.payload)
                    .map_err(|err| format!("encode embed result: {err}"))?
            );
            Ok(())
        }
        Command::Doctor => {
            let payload = match send(&home, control_request("health", json!({}))) {
                Ok(response) => {
                    json!({"home": home, "host": response.payload, "reachable": response.ok})
                }
                Err(error) => {
                    json!({"home": home, "host": null, "reachable": false, "error": error})
                }
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&payload)
                    .map_err(|err| format!("encode doctor result: {err}"))?
            );
            Ok(())
        }
        Command::Stop => {
            let response = send(&home, control_request("stop", json!({})))?;
            if !response.ok {
                return Err(response
                    .error
                    .unwrap_or_else(|| "host stop failed".to_owned()));
            }
            Ok(())
        }
        Command::Mcp => mcp::run(&home),
        Command::Hook { drain } => {
            if drain {
                hook::drain(&home)
            } else {
                hook::run(&home)
            }
        }
    }
}
