mod audio;
mod config;
mod converter;
mod engine;
mod inference;
mod ui;

use anyhow::Result;
use config::AppConfig;
use tracing_subscriber::EnvFilter;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cfg = AppConfig::load_or_default();
    let native_options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1020.0, 700.0])
            .with_min_inner_size([840.0, 580.0])
            .with_title("w-okada-rs v1.0 — Realtime Voice Changer"),
        ..Default::default()
    };

    eframe::run_native(
        "w-okada-rs",
        native_options,
        Box::new(move |cc| Ok(Box::new(ui::VoiceChangerApp::new(cc, cfg)))),
    )
    .map_err(|e| anyhow::anyhow!("Failed to start desktop UI: {e}"))
}
