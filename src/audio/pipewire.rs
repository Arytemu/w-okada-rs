use anyhow::Result;
#[cfg(target_os = "linux")]
use std::process::{Child, Command, Stdio};
#[cfg(target_os = "linux")]
use std::thread;
#[cfg(target_os = "linux")]
use std::time::Duration;
#[cfg(target_os = "linux")]
use tracing::{info, warn};

pub const SINK_NAME: &str = "VoxShift_Sink";
pub const MIC_NAME: &str = "VoxShift_Mic";

pub struct PipeWireVirtualMic {
    #[cfg(target_os = "linux")]
    child: Option<Child>,
}

impl Default for PipeWireVirtualMic {
    fn default() -> Self {
        Self {
            #[cfg(target_os = "linux")]
            child: None,
        }
    }
}

impl PipeWireVirtualMic {
    /// Checks whether `VoxShift_Sink` is currently present in PipeWire.
    pub fn is_active() -> bool {
        #[cfg(target_os = "linux")]
        {
            if let Ok(out) = Command::new("pw-link").arg("-io").output() {
                let text = String::from_utf8_lossy(&out.stdout);
                return text.contains(&format!("{SINK_NAME}:playback_FL"));
            }
            false
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Starts a clean `pw-loopback` virtual sink + virtual microphone if not already active,
    /// unmutes both, and sets their volume to 100%.
    pub fn ensure_running(&mut self) -> Result<()> {
        #[cfg(not(target_os = "linux"))]
        {
            Ok(())
        }
        #[cfg(target_os = "linux")]
        {
            if Self::is_active() {
                Self::unmute_and_max_volume();
                return Ok(());
            }

            let capture_props = format!(
                "node.name={SINK_NAME} media.class=Audio/Sink node.description=\"VoxShift Virtual Cable\""
            );
            let playback_props = format!(
                "node.name={MIC_NAME} media.class=Audio/Source node.description=\"VoxShift Microphone\" device.class=sound"
            );

            let child = Command::new("pw-loopback")
                .arg(format!("--capture-props={capture_props}"))
                .arg(format!("--playback-props={playback_props}"))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| {
                    anyhow::anyhow!(
                        "Не удалось запустить pw-loopback ({e}). Убедитесь, что установлен PipeWire."
                    )
                })?;

            self.child = Some(child);
            thread::sleep(Duration::from_millis(450));
            Self::unmute_and_max_volume();
            info!("PipeWire virtual mic '{MIC_NAME}' is ready");
            Ok(())
        }
    }

    #[cfg(target_os = "linux")]
    fn unmute_and_max_volume() {
        for args in [
            ["set-sink-mute", SINK_NAME, "0"],
            ["set-sink-volume", SINK_NAME, "100%"],
            ["set-source-mute", MIC_NAME, "0"],
            ["set-source-volume", MIC_NAME, "100%"],
        ] {
            let _ = Command::new("pactl")
                .args(args)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }

    /// Links primary `w-okada-rs` ALSA playback ports to `VoxShift_Sink` and disconnects them
    /// from default speakers/headphones while keeping Monitor ports intact.
    pub fn route_app_output_to_virtual_mic() -> Result<usize> {
        #[cfg(not(target_os = "linux"))]
        {
            Ok(0)
        }
        #[cfg(target_os = "linux")]
        {
            let out = Command::new("pw-link").arg("-l").output()?;
            let text = String::from_utf8_lossy(&out.stdout);

            let mut current_source: Option<String> = None;
            let mut app_outputs: Vec<String> = Vec::new();
            let mut to_disconnect: Vec<(String, String)> = Vec::new();

            for raw_line in text.lines() {
                if !raw_line.starts_with(' ') && !raw_line.starts_with('\t') {
                    let port = raw_line.trim().to_string();
                    if port.starts_with("alsa_playback.") && port.contains("w-okada") {
                        app_outputs.push(port.clone());
                        current_source = Some(port);
                    } else {
                        current_source = None;
                    }
                } else if let Some(ref src) = current_source {
                    let trimmed = raw_line.trim();
                    if let Some(target) = trimmed.strip_prefix("|->") {
                        let target = target.trim().to_string();
                        if !target.starts_with(SINK_NAME) {
                            to_disconnect.push((src.clone(), target));
                        }
                    }
                }
            }

            if app_outputs.is_empty() {
                let out_ports = Command::new("pw-link").arg("-o").output()?;
                for line in String::from_utf8_lossy(&out_ports.stdout).lines() {
                    let port = line.trim();
                    if port.starts_with("alsa_playback.") && port.contains("w-okada") {
                        app_outputs.push(port.to_string());
                    }
                }
            }

            let primary_ports: Vec<&String> = app_outputs.iter().take(2).collect();
            for (src, dst) in to_disconnect {
                if !primary_ports.iter().any(|p| *p == &src) {
                    continue;
                }
                let _ = Command::new("pw-link")
                    .args(["-d", &src, &dst])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }

            let mut linked = 0usize;
            for src in app_outputs.iter().take(2) {
                let target = if src.ends_with("FR") || src.ends_with("_2") {
                    format!("{SINK_NAME}:playback_FR")
                } else {
                    format!("{SINK_NAME}:playback_FL")
                };
                match Command::new("pw-link")
                    .args([src, &target])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                {
                    Ok(_) => linked += 1,
                    Err(e) => warn!("pw-link failed for {src} -> {target}: {e}"),
                }
            }

            info!("Routed {linked} PipeWire output port(s) to {SINK_NAME}");
            Ok(linked)
        }
    }
}

impl Drop for PipeWireVirtualMic {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}
