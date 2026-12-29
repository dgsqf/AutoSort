//! Native Slint Desktop Application & Headless CLI Entrypoint for `raw_culler_rs`.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod controller;
mod image_loader;
mod loupe_viz;

slint::include_modules!();

use clap::Parser;
use controller::AppController;
use culler_core::{AppConfig, ExportLinkMode, LicenseTier, PhotoshootSources};
use culler_db::Database;
use culler_models::{ensure_models_ready_async, ModelsManager};
use culler_pipeline::run_full_pipeline;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use tracing::info;

#[derive(Debug, Parser)]
#[command(
    name = "raw-culler",
    version,
    about = "100% Local AI Camera RAW Photo Culling Studio (Slint + ONNX Runtime + LibRaw)"
)]
struct CliArgs {
    /// Path to the local SQLite database
    #[arg(long)]
    db: Option<PathBuf>,

    /// Directory containing verified ONNX model weights (`./models/`)
    #[arg(long)]
    models_dir: Option<PathBuf>,

    /// Output root folder for non-destructive RAW links/copies and Adobe `.xmp` sidecars
    #[arg(long)]
    out_dir: Option<PathBuf>,

    /// Copy RAW files into `out/` instead of creating hardlinks/symlinks
    #[arg(long)]
    copy: bool,

    /// Run with deterministic mock ONNX models (no `.onnx` download or ORT library required)
    #[arg(long)]
    mock_models: bool,

    /// Activate Pro tier UI capabilities
    #[arg(long)]
    pro: bool,

    /// Optional headless batch execution folder (runs all 5 phases without opening a GUI window)
    #[arg(long)]
    headless_folder: Option<PathBuf>,
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info,ort=warn")),
        )
        .init();

    let args = CliArgs::parse();
    let mut config = AppConfig::default();

    if let Some(db_path) = args.db {
        config.db_path = db_path;
    }
    if let Some(models_dir) = args.models_dir {
        config.models.models_dir = models_dir;
    }
    if let Some(out_dir) = args.out_dir {
        config.out_dir = out_dir;
    }
    if args.copy {
        config.export_mode = ExportLinkMode::Copy;
    }
    if args.mock_models || cfg!(feature = "mock-models") {
        config.mock_models = true;
    }
    if args.pro {
        config.license_tier = LicenseTier::Pro;
    }

    config.ensure_dirs()?;
    let db = Database::open(&config.db_path)?;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .worker_threads(2)
        .build()?;

    // Headless batch mode for CLI / CI end-to-end verification
    if let Some(folder) = args.headless_folder {
        runtime.block_on(ensure_models_ready_async(
            config.models.clone(),
            config.mock_models,
            None,
        ))?;

        let name = folder
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Headless Shoot");
        let shoot = db.create_photoshoot(
            name,
            &PhotoshootSources {
                files: vec![],
                folders: vec![folder.to_string_lossy().to_string()],
                recursive: true,
            },
            Some(&config.out_dir),
        )?;
        let mgr = ModelsManager::new(config.models.clone(), config.mock_models);
        let cancel = AtomicBool::new(false);
        let report = run_full_pipeline(shoot.id, &db, &mgr, &config, &cancel, |prog| {
            if let Some(line) = prog.log_line {
                info!("{line}");
            }
        })?;
        info!(
            "Headless culling complete in {:.2}s: {} ingested, {} classified, {} exported ({} .xmp)",
            report.elapsed_secs,
            report.ingest.discovered,
            report.classify.processed,
            report.export.exported_files,
            report.export.xmp_written
        );
        return Ok(());
    }

    // Native Slint Desktop Application
    let window = MainWindow::new()?;
    let _controller = AppController::attach(&window, db, config, runtime.handle().clone());
    window.run()?;
    Ok(())
}
