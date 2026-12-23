//! `vaultgate-core`: the Rust decision core's command line.
//!
//! ```text
//! vaultgate-core authenticate --station door-1 --level general [--claim USER] [--language pt]
//! vaultgate-core audit verify
//! ```
//!
//! It reads the same configuration, key and database as the Python `vaultgate`
//! CLI, prints the same lines and uses the same exit status: 0 on success
//! (access granted, audit chain intact), 1 when access is denied or the chain
//! is broken, 2 on usage or configuration errors. Enrolment stays in Python,
//! next to the reference pipeline. When the policy asks for a liveness challenge, the
//! head turns to make are printed to standard error before the capture starts.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use clap::{Parser, Subcommand, ValueEnum};
use vaultgate_core::access::AccessController;
use vaultgate_core::canonical::hex;
use vaultgate_core::config::{Level, load_policy, load_thresholds};
use vaultgate_core::engine::PolicyEngine;
use vaultgate_core::issuing::{Language, prompt};
use vaultgate_core::lockout::Micros;
use vaultgate_core::store::{connect, load_key, verify_audit};
use vaultgate_core::vision::{acquire, loopback_target};
use vaultgate_proto::v1::{AuthRequest, DecisionReason};

#[derive(Parser)]
#[command(name = "vaultgate-core", version, about = "VaultGate decision core")]
struct Cli {
    #[arg(long, default_value = "data/db/vaultgate.db")]
    db: PathBuf,
    #[arg(long, default_value = "data/keys/templates.key")]
    key: PathBuf,
    #[arg(long, default_value = "config/policy.yaml")]
    policy: PathBuf,
    #[arg(long, default_value = "config/thresholds.yaml")]
    thresholds: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run one access attempt at a station.
    Authenticate {
        #[arg(long, value_parser = station_id)]
        station: String,
        #[arg(long, value_enum)]
        level: LevelArg,
        /// Claimed identity (required at minister).
        #[arg(long, value_parser = user_id)]
        claim: Option<String>,
        /// Vision service address (literal loopback ip:port).
        #[arg(long, default_value = "127.0.0.1:50051")]
        vision: String,
        /// Vision deadline in seconds; a liveness challenge adds its own duration.
        #[arg(long, default_value_t = 2.0)]
        timeout: f64,
        /// Language of the liveness instructions.
        #[arg(long, value_enum, default_value = "en")]
        language: LanguageArg,
    },
    /// Inspect the audit log.
    Audit {
        #[command(subcommand)]
        command: AuditCommand,
    },
}

#[derive(Subcommand)]
enum AuditCommand {
    /// Check the hash chain.
    Verify,
}

#[derive(Clone, Copy, ValueEnum)]
enum LevelArg {
    General,
    Director,
    Minister,
}

impl From<LevelArg> for Level {
    fn from(level: LevelArg) -> Self {
        match level {
            LevelArg::General => Level::General,
            LevelArg::Director => Level::Director,
            LevelArg::Minister => Level::Minister,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum LanguageArg {
    En,
    Pt,
}

impl From<LanguageArg> for Language {
    fn from(language: LanguageArg) -> Self {
        match language {
            LanguageArg::En => Language::En,
            LanguageArg::Pt => Language::Pt,
        }
    }
}

fn identifier(value: &str, first: fn(char) -> bool, rest: fn(char) -> bool) -> bool {
    let mut chars = value.chars();
    value.len() <= 64 && chars.next().is_some_and(first) && chars.all(rest)
}

fn station_id(value: &str) -> Result<String, String> {
    let rest = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-');
    if identifier(value, |c| c.is_ascii_alphanumeric(), rest) {
        Ok(value.to_owned())
    } else {
        Err(format!("invalid station id {value:?}"))
    }
}

fn user_id(value: &str) -> Result<String, String> {
    let first = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit();
    let rest =
        |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-');
    if identifier(value, first, rest) {
        Ok(value.to_owned())
    } else {
        Err(format!("invalid user id {value:?}"))
    }
}

fn now() -> Micros {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|elapsed| Micros::try_from(elapsed.as_micros()).ok())
        .unwrap_or(0)
}

fn request_id() -> Result<String, String> {
    let mut bytes = [0_u8; 16];
    getrandom::fill(&mut bytes).map_err(|e| format!("no randomness: {e}"))?;
    Ok(hex(&bytes))
}

fn open_db(path: &Path) -> Result<rusqlite::Connection, String> {
    if !path.is_file() {
        return Err(format!(
            "no database at {}; run `vaultgate init`",
            path.display()
        ));
    }
    connect(path).map_err(|e| e.to_string())
}

fn authenticate(
    cli: &Cli,
    station: &str,
    level: Level,
    claim: Option<&String>,
    vision: &str,
    timeout: f64,
    language: Language,
) -> Result<ExitCode, String> {
    let db = open_db(&cli.db)?;
    let key = load_key(&cli.key).map_err(|e| e.to_string())?;
    let policy = load_policy(&cli.policy).map_err(|e| e.to_string())?;
    let thresholds = load_thresholds(&cli.thresholds).map_err(|e| e.to_string())?;
    let engine = PolicyEngine::new(policy, thresholds).map_err(|e| e.to_string())?;
    let address = loopback_target(vision)?;
    let deadline = Duration::try_from_secs_f64(timeout).map_err(|e| format!("timeout: {e}"))?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("cannot start the runtime: {e}"))?;
    let request = AuthRequest {
        request_id: request_id()?,
        station_id: station.to_owned(),
        requested_level: level as i32,
        claimed_user_id: claim.cloned(),
        ..AuthRequest::default()
    };
    let decision = AccessController::new(db, engine, key).attempt(
        request,
        |station, challenge| {
            if let Some(challenge) = challenge {
                eprintln!("{}", prompt(challenge, language));
            }
            runtime.block_on(acquire(address, station, challenge, deadline))
        },
        now,
    );
    let audit = if decision.audit_id.is_empty() {
        "not recorded".to_owned()
    } else {
        format!("audit record {}", decision.audit_id)
    };
    if decision.granted {
        let clearance = Level::from_value(decision.effective_level).map_or("?", Level::key);
        println!(
            "GRANTED {} ({clearance}); {audit}",
            decision.matched_user_id
        );
        return Ok(ExitCode::SUCCESS);
    }
    let reason = DecisionReason::try_from(decision.reason).unwrap_or(DecisionReason::Unspecified);
    let name = reason.as_str_name().trim_start_matches("DECISION_REASON_");
    println!("DENIED {name}; {audit}");
    Ok(ExitCode::from(1))
}

fn audit_verify(cli: &Cli) -> Result<ExitCode, String> {
    let db = open_db(&cli.db)?;
    let result = verify_audit(&db).map_err(|e| e.to_string())?;
    match result.broken_at {
        None => {
            println!("audit chain intact: {} records", result.records);
            Ok(ExitCode::SUCCESS)
        }
        Some(broken) => {
            println!(
                "audit chain broken at record {broken}: {} ({} earlier records are intact)",
                result.problem, result.records
            );
            Ok(ExitCode::from(1))
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let outcome = match &cli.command {
        Command::Authenticate {
            station,
            level,
            claim,
            vision,
            timeout,
            language,
        } => authenticate(
            &cli,
            station,
            (*level).into(),
            claim.as_ref(),
            vision,
            *timeout,
            (*language).into(),
        ),
        Command::Audit {
            command: AuditCommand::Verify,
        } => audit_verify(&cli),
    };
    outcome.unwrap_or_else(|error| {
        eprintln!("error: {error}");
        ExitCode::from(2)
    })
}
