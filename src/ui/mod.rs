use crate::audio::pipewire::{PipeWireVirtualMic, MIC_NAME, SINK_NAME};
use crate::audio::{list_audio_devices, DeviceInventory};
use crate::config::{AppConfig, ExecutionBackend, F0Method, LatencyPreset};
use crate::converter::ModelConverter;
use crate::engine::{LiveParams, VoiceEngine};
use egui::{Color32, ProgressBar, RichText};
use std::path::Path;
use std::thread;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Connection,
    VoiceModel,
    Converter,
    Performance,
}

pub struct VoiceChangerApp {
    cfg: AppConfig,
    engine: VoiceEngine,
    devices: DeviceInventory,
    pw_mic: PipeWireVirtualMic,
    pw_auto_route: bool,
    pw_active: bool,
    converter: ModelConverter,
    conv_input_pth: String,
    conv_output_onnx: String,
    active_tab: Tab,
    status_banner: Option<(String, bool)>, // (message, is_error)
}

impl VoiceChangerApp {
    pub fn new(_cc: &eframe::CreationContext<'_>, mut cfg: AppConfig) -> Self {
        let devices = list_audio_devices().unwrap_or(DeviceInventory {
            inputs: vec![],
            outputs: vec![],
        });

        // Auto-select sensible defaults on first launch
        if cfg.audio.input_device.is_empty() {
            if let Some(pw) = devices.inputs.iter().find(|d| d.name == "pipewire") {
                cfg.audio.input_device = pw.name.clone();
            } else if let Some(def) = devices.inputs.iter().find(|d| d.is_default) {
                cfg.audio.input_device = def.name.clone();
            }
        }
        if cfg.audio.output_device.is_empty() {
            if let Some(virt) = devices.outputs.iter().find(|d| d.is_virtual_cable) {
                cfg.audio.output_device = virt.name.clone();
            } else if let Some(pw) = devices.outputs.iter().find(|d| d.name == "pipewire") {
                cfg.audio.output_device = pw.name.clone();
            } else if let Some(def) = devices.outputs.iter().find(|d| d.is_default) {
                cfg.audio.output_device = def.name.clone();
            }
        }

        let pw_active = PipeWireVirtualMic::is_active();
        let engine = VoiceEngine::new(&cfg);
        Self {
            cfg,
            engine,
            devices,
            pw_mic: PipeWireVirtualMic::default(),
            pw_auto_route: cfg!(target_os = "linux"),
            pw_active,
            converter: ModelConverter::default(),
            conv_input_pth: String::new(),
            conv_output_onnx: String::new(),
            active_tab: Tab::Connection,
            status_banner: None,
        }
    }

    fn refresh_devices(&mut self) {
        if let Ok(inv) = list_audio_devices() {
            self.devices = inv;
            self.pw_active = PipeWireVirtualMic::is_active();
            self.status_banner = Some(("Список аудио-устройств обновлён".into(), false));
        }
    }

    fn start_engine_with_routing(&mut self, passthrough_only: bool) {
        if cfg!(target_os = "linux") && self.pw_auto_route {
            if let Err(e) = self.pw_mic.ensure_running() {
                self.status_banner = Some((format!("Ошибка PipeWire: {e}"), true));
                return;
            }
            self.pw_active = PipeWireVirtualMic::is_active();
        }

        if let Err(e) = self.engine.start(&self.cfg, passthrough_only) {
            self.status_banner = Some((format!("Ошибка запуска: {e}"), true));
            return;
        }

        if cfg!(target_os = "linux") && self.pw_auto_route {
            thread::spawn(|| {
                thread::sleep(Duration::from_millis(400));
                let _ = PipeWireVirtualMic::route_app_output_to_virtual_mic();
            });
            self.status_banner = Some((
                if passthrough_only {
                    format!("Тест активен — звук направлен в «VoxShift Microphone» ({MIC_NAME})")
                } else {
                    format!("Голос активен — выберите «VoxShift Microphone» ({MIC_NAME}) в Vesktop / Discord")
                },
                false,
            ));
        } else if passthrough_only {
            self.status_banner = Some((
                "Режим проверки микрофона и виртуального кабеля активен".into(),
                false,
            ));
        } else {
            self.status_banner = None;
        }
    }

    fn sync_live_params(&self) {
        let mut live = self.engine.live.write();
        let bypass = live.bypass;
        let muted = live.muted;
        *live = LiveParams::from(&self.cfg);
        live.bypass = bypass;
        live.muted = muted;
    }

    fn db_to_norm(db: f32) -> f32 {
        ((db + 60.0) / 60.0).clamp(0.0, 1.0)
    }

    fn poll_converter_results(&mut self) {
        let mut st = self.converter.state.lock();
        if let Some(out_onnx) = st.last_output_onnx.take() {
            self.cfg.voice.rvc_model_path = out_onnx.clone();
            let _ = self.cfg.save();
            self.status_banner = Some((
                format!("Готово! Модель {out_onnx} подставлена во вкладку «Голос и Модель»"),
                false,
            ));
        }
        if let Some(cv_onnx) = st.last_contentvec_onnx.take() {
            self.cfg.voice.contentvec_model_path = cv_onnx.clone();
            let _ = self.cfg.save();
            self.status_banner = Some((
                format!("ContentVec 768ch скачан и выбран: {cv_onnx}"),
                false,
            ));
        }
    }
}

impl eframe::App for VoiceChangerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_converter_results();

        let telem = self.engine.telemetry.read().clone();
        let conv_busy = self.converter.state.lock().busy;
        if telem.running || conv_busy {
            ctx.request_repaint_after(Duration::from_millis(33));
        }

        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.heading("w-okada-rs");
                ui.label(RichText::new("v1.0 • Native Rust").weak().size(12.0));
                ui.separator();

                if telem.running {
                    if ui
                        .button(RichText::new("⏹ Остановить").color(Color32::LIGHT_RED))
                        .clicked()
                    {
                        self.engine.stop();
                    }
                } else {
                    let has_models = !self.cfg.voice.rvc_model_path.is_empty()
                        && !self.cfg.voice.contentvec_model_path.is_empty();
                    if ui
                        .add_enabled(
                            has_models,
                            egui::Button::new(
                                RichText::new("▶ Запустить Voice Changer")
                                    .color(Color32::LIGHT_GREEN),
                            ),
                        )
                        .on_disabled_hover_text("Выберите или сконвертируйте RVC .onnx и скачайте ContentVec")
                        .clicked()
                    {
                        self.start_engine_with_routing(false);
                    }

                    if ui.button("🎙 Тест микрофона (без AI)").clicked() {
                        self.start_engine_with_routing(true);
                    }
                }

                ui.separator();
                let mut live = self.engine.live.write();
                ui.toggle_value(&mut live.bypass, "Bypass (Свой голос)");
                ui.toggle_value(&mut live.muted, "Mute");
                drop(live);

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("💾 Сохранить").clicked() {
                        match self.cfg.save() {
                            Ok(path) => {
                                self.status_banner = Some((
                                    format!("Сохранено: {}", path.display()),
                                    false,
                                ));
                            }
                            Err(e) => {
                                self.status_banner =
                                    Some((format!("Ошибка сохранения: {e}"), true));
                            }
                        }
                    }
                });
            });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label("Вход:");
                ui.add(
                    ProgressBar::new(Self::db_to_norm(telem.input_db))
                        .desired_width(120.0)
                        .text(format!("{:.0} dB", telem.input_db)),
                );
                ui.label("Выход:");
                ui.add(
                    ProgressBar::new(Self::db_to_norm(telem.output_db))
                        .desired_width(120.0)
                        .text(format!("{:.0} dB", telem.output_db)),
                );

                ui.separator();
                let perf_color = if !telem.running {
                    Color32::GRAY
                } else if telem.inference_ms <= telem.budget_ms * 0.85 {
                    Color32::LIGHT_GREEN
                } else if telem.inference_ms <= telem.budget_ms {
                    Color32::YELLOW
                } else {
                    Color32::LIGHT_RED
                };
                ui.label(
                    RichText::new(format!(
                        "Инференс: {:.1} ms / бюджет {:.0} ms | Underruns: {}",
                        telem.inference_ms, telem.budget_ms, telem.underrun_count
                    ))
                    .color(perf_color),
                );
            });

            if let Some((msg, is_err)) = &self.status_banner {
                let color = if *is_err {
                    Color32::LIGHT_RED
                } else {
                    Color32::LIGHT_BLUE
                };
                ui.label(RichText::new(msg).color(color));
            }
            if let Some(err) = &telem.last_error {
                ui.label(RichText::new(format!("Ошибка движка: {err}")).color(Color32::LIGHT_RED));
            }
            ui.add_space(4.0);
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(
                    &mut self.active_tab,
                    Tab::Connection,
                    "1. Подключение",
                );
                ui.selectable_value(
                    &mut self.active_tab,
                    Tab::VoiceModel,
                    "2. Голос и Модель",
                );
                ui.selectable_value(
                    &mut self.active_tab,
                    Tab::Converter,
                    "3. Конвертер (.pth → .onnx)",
                );
                ui.selectable_value(
                    &mut self.active_tab,
                    Tab::Performance,
                    "4. Производительность (ms / GPU)",
                );
            });
            ui.separator();

            egui::ScrollArea::vertical().show(ui, |ui| match self.active_tab {
                Tab::Connection => self.render_connection_tab(ui),
                Tab::VoiceModel => self.render_voice_tab(ui),
                Tab::Converter => self.render_converter_tab(ui),
                Tab::Performance => self.render_performance_tab(ui),
            });
        });
    }
}

impl VoiceChangerApp {
    fn render_connection_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("Пошаговое подключение аудио");
            if ui.button("🔄 Обновить устройства").clicked() {
                self.refresh_devices();
            }
        });
        ui.label("Без путаницы между Client и Server: выберите микрофон и виртуальный кабель напрямую.");
        ui.add_space(8.0);

        ui.group(|ui| {
            ui.label(RichText::new("Шаг 1. Ваш реальный микрофон (Input)").strong());
            if cfg!(target_os = "linux") {
                ui.label(
                    RichText::new("Совет для Linux/PipeWire: оставьте «pipewire» — он работает без заиканий с USB-гарнитурами.")
                        .weak()
                        .size(12.0),
                );
            }
            egui::ComboBox::from_id_salt("in_dev_combo")
                .selected_text(if self.cfg.audio.input_device.is_empty() {
                    "Системный по умолчанию"
                } else {
                    &self.cfg.audio.input_device
                })
                .width(520.0)
                .show_ui(ui, |ui| {
                    for dev in &self.devices.inputs {
                        let label = if dev.is_default {
                            format!("{} [по умолчанию]", dev.name)
                        } else {
                            dev.name.clone()
                        };
                        ui.selectable_value(
                            &mut self.cfg.audio.input_device,
                            dev.name.clone(),
                            label,
                        );
                    }
                });
        });

        ui.add_space(6.0);

        ui.group(|ui| {
            ui.label(
                RichText::new("Шаг 2. Виртуальный микрофон для Vesktop / Discord / OBS (Output)")
                    .strong(),
            );

            if cfg!(target_os = "linux") {
                ui.horizontal(|ui| {
                    if self.pw_active {
                        ui.label(
                            RichText::new(format!(
                                "● PipeWire микрофон «VoxShift Microphone» ({MIC_NAME}) активен"
                            ))
                            .color(Color32::LIGHT_GREEN),
                        );
                    } else {
                        ui.label(
                            RichText::new("○ Виртуальный микрофон PipeWire ещё не создан")
                                .color(Color32::YELLOW),
                        );
                    }

                    if ui.button("🎙 Создать сейчас").clicked() {
                        match self.pw_mic.ensure_running() {
                            Ok(()) => {
                                self.pw_active = PipeWireVirtualMic::is_active();
                                self.status_banner = Some((
                                    format!(
                                        "Создан виртуальный микрофон «VoxShift Microphone» ({MIC_NAME})"
                                    ),
                                    false,
                                ));
                            }
                            Err(e) => {
                                self.status_banner =
                                    Some((format!("Ошибка создания PipeWire микрофона: {e}"), true));
                            }
                        }
                    }

                    if ui.button("🔗 Переподключить провода").clicked() {
                        match PipeWireVirtualMic::route_app_output_to_virtual_mic() {
                            Ok(n) => {
                                self.status_banner = Some((
                                    format!("Подключено портов к {SINK_NAME}: {n}"),
                                    n == 0,
                                ));
                            }
                            Err(e) => {
                                self.status_banner = Some((format!("Ошибка pw-link: {e}"), true));
                            }
                        }
                    }
                });

                ui.checkbox(
                    &mut self.pw_auto_route,
                    "Автоматически создавать и направлять звук в «VoxShift Microphone» при запуске",
                );
            } else {
                let has_virtual = self.devices.outputs.iter().any(|d| d.is_virtual_cable);
                if !has_virtual {
                    ui.label(
                        RichText::new(
                            "Виртуальный кабель не найден! Установите VB-Cable (Windows) или BlackHole 2ch (macOS).",
                        )
                        .color(Color32::YELLOW),
                    );
                }
            }

            egui::ComboBox::from_id_salt("out_dev_combo")
                .selected_text(if self.cfg.audio.output_device.is_empty() {
                    "Системный по умолчанию"
                } else {
                    &self.cfg.audio.output_device
                })
                .width(520.0)
                .show_ui(ui, |ui| {
                    for dev in &self.devices.outputs {
                        let tag = if dev.is_virtual_cable {
                            " [Виртуальный кабель]"
                        } else if dev.is_default {
                            " [по умолчанию]"
                        } else {
                            ""
                        };
                        ui.selectable_value(
                            &mut self.cfg.audio.output_device,
                            dev.name.clone(),
                            format!("{}{}", dev.name, tag),
                        );
                    }
                });
        });

        ui.add_space(6.0);

        ui.group(|ui| {
            ui.checkbox(
                &mut self.cfg.audio.monitor_enabled,
                "Шаг 3. Слышать себя в наушниках (Monitor)",
            );
            if self.cfg.audio.monitor_enabled {
                egui::ComboBox::from_id_salt("mon_dev_combo")
                    .selected_text(if self.cfg.audio.monitor_device.is_empty() {
                        "Выберите наушники..."
                    } else {
                        &self.cfg.audio.monitor_device
                    })
                    .width(520.0)
                    .show_ui(ui, |ui| {
                        for dev in &self.devices.outputs {
                            ui.selectable_value(
                                &mut self.cfg.audio.monitor_device,
                                dev.name.clone(),
                                &dev.name,
                            );
                        }
                    });
                ui.add(
                    egui::Slider::new(&mut self.cfg.audio.monitor_volume, 0.0..=1.5)
                        .text("Громкость монитора"),
                );
            }
        });

        ui.add_space(10.0);
        egui::CollapsingHeader::new("Шпаргалка: как подключить к Vesktop / Discord / OBS")
            .default_open(true)
            .show(ui, |ui| {
                ui.label("• Linux (PipeWire): оставьте Input/Output = «pipewire» и галочку авто-маршрутизации. В Discord/Vesktop выберите «VoxShift Microphone».");
                ui.label("• Windows: установите VB-Cable, выберите здесь «CABLE Input (VB-Audio)», а в Discord — «CABLE Output».");
                ui.label("• macOS: установите BlackHole 2ch, выберите его здесь и в настройках входа Discord/OBS.");
            });
    }

    fn render_voice_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Модели ONNX и настройка голоса");
        ui.add_space(6.0);

        egui::Grid::new("models_grid")
            .num_columns(3)
            .spacing([8.0, 8.0])
            .show(ui, |ui| {
                ui.label("RVC Модель (.onnx):");
                ui.text_edit_singleline(&mut self.cfg.voice.rvc_model_path);
                if ui.button("Обзор...").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("ONNX", &["onnx"])
                        .pick_file()
                    {
                        self.cfg.voice.rvc_model_path = p.display().to_string();
                    }
                }
                ui.end_row();

                ui.label("ContentVec 768ch (.onnx):");
                ui.text_edit_singleline(&mut self.cfg.voice.contentvec_model_path);
                if ui.button("Обзор...").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("ONNX", &["onnx"])
                        .pick_file()
                    {
                        self.cfg.voice.contentvec_model_path = p.display().to_string();
                    }
                }
                ui.end_row();

                ui.label("RMVPE F0 (.onnx, опц.):");
                ui.text_edit_singleline(&mut self.cfg.voice.rmvpe_model_path);
                if ui.button("Обзор...").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("ONNX", &["onnx"])
                        .pick_file()
                    {
                        self.cfg.voice.rmvpe_model_path = p.display().to_string();
                    }
                }
                ui.end_row();
            });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.button("🔄 Есть только .pth? Открыть Конвертер").clicked() {
                self.active_tab = Tab::Converter;
            }
            let busy = self.converter.state.lock().busy;
            if ui
                .add_enabled(!busy, egui::Button::new("⬇ Скачать ContentVec 768ch"))
                .clicked()
            {
                self.converter.start_download_contentvec();
                self.active_tab = Tab::Converter;
            }
        });

        ui.add_space(12.0);
        let mut changed = false;
        changed |= ui
            .add(
                egui::Slider::new(&mut self.cfg.voice.pitch_semitones, -24.0..=24.0)
                    .step_by(0.5)
                    .text("Сдвиг тона / Pitch (полутона)"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut self.cfg.audio.noise_gate_db, -80.0..=-10.0)
                    .text("Порог шумоподавления / Noise Gate (dB)"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut self.cfg.audio.input_gain_db, -20.0..=20.0)
                    .text("Усиление входа / Input Gain (dB)"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut self.cfg.audio.output_gain_db, -20.0..=20.0)
                    .text("Усиление выхода / Output Gain (dB)"),
            )
            .changed();

        ui.horizontal(|ui| {
            ui.label("Алгоритм определения тона (F0):");
            changed |= ui
                .radio_value(
                    &mut self.cfg.voice.f0_method,
                    F0Method::YinFast,
                    "YIN Fast (встроенный Rust, мин. задержка)",
                )
                .changed();
            changed |= ui
                .radio_value(
                    &mut self.cfg.voice.f0_method,
                    F0Method::RmvpeOnnx,
                    "RMVPE ONNX (если загружена модель)",
                )
                .changed();
        });

        if changed {
            self.sync_live_params();
        }
    }

    fn render_converter_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Встроенный преобразователь RVC (.pth → .onnx)");
        ui.label("Выберите любой RVC v1/v2 чекпоинт (.pth) — программа сама подготовит изолированное окружение (один раз) и экспортирует готовую ONNX-модель.");
        ui.add_space(8.0);

        let st = self.converter.state.lock().clone();

        ui.group(|ui| {
            egui::Grid::new("converter_grid")
                .num_columns(3)
                .spacing([8.0, 8.0])
                .show(ui, |ui| {
                    ui.label("Входной файл (.pth):");
                    ui.text_edit_singleline(&mut self.conv_input_pth);
                    if ui.add_enabled(!st.busy, egui::Button::new("Выбрать .pth...")).clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("PyTorch RVC", &["pth"])
                            .pick_file()
                        {
                            let in_str = p.display().to_string();
                            let out_path = Path::new(&in_str).with_extension("onnx");
                            self.conv_input_pth = in_str;
                            self.conv_output_onnx = out_path.display().to_string();
                        }
                    }
                    ui.end_row();

                    ui.label("Сохранить как (.onnx):");
                    ui.text_edit_singleline(&mut self.conv_output_onnx);
                    if ui.add_enabled(!st.busy, egui::Button::new("Куда...")).clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("ONNX", &["onnx"])
                            .save_file()
                        {
                            self.conv_output_onnx = p.display().to_string();
                        }
                    }
                    ui.end_row();
                });

            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let can_convert = !st.busy
                    && !self.conv_input_pth.trim().is_empty()
                    && !self.conv_output_onnx.trim().is_empty();

                if ui
                    .add_enabled(
                        can_convert,
                        egui::Button::new(
                            RichText::new("🔄 Конвертировать .pth → .onnx")
                                .color(Color32::LIGHT_GREEN),
                        ),
                    )
                    .clicked()
                {
                    self.converter.start_pth_to_onnx(
                        self.conv_input_pth.clone(),
                        self.conv_output_onnx.clone(),
                    );
                }

                if ui
                    .add_enabled(!st.busy, egui::Button::new("⬇ Скачать базовый ContentVec 768ch (~360 МБ)"))
                    .clicked()
                {
                    self.converter.start_download_contentvec();
                }

                if st.busy {
                    ui.spinner();
                }
            });
        });

        ui.add_space(8.0);
        if !st.stage.is_empty() {
            let color = if st.last_error.is_some() {
                Color32::LIGHT_RED
            } else if st.busy {
                Color32::YELLOW
            } else {
                Color32::LIGHT_GREEN
            };
            ui.label(RichText::new(format!("Статус: {}", st.stage)).color(color));
        }

        ui.add_space(4.0);
        ui.group(|ui| {
            ui.label(RichText::new("Лог конвертера / загрузки").strong());
            egui::ScrollArea::vertical()
                .max_height(260.0)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    if st.logs.is_empty() {
                        ui.label(RichText::new("Здесь появится ход экспорта...").weak());
                    } else {
                        for line in &st.logs {
                            ui.monospace(line);
                        }
                    }
                });
        });
    }

    fn render_performance_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Задержка и аппаратное ускорение");
        ui.label("Все размеры буферов задаются в миллисекундах (изменения применяются при следующем запуске).");
        ui.add_space(8.0);

        ui.horizontal(|ui| {
            ui.label("Пресет задержки:");
            for (preset, name) in [
                (LatencyPreset::UltraLow, "⚡ Ultra Low (35 ms)"),
                (LatencyPreset::Balanced, "⚖ Balanced (60 ms)"),
                (LatencyPreset::HighQuality, "🎧 High Quality (100 ms)"),
                (LatencyPreset::SafeGpu, "🛡 Safe / GTX 1650 (150 ms)"),
            ] {
                if ui
                    .selectable_label(self.cfg.latency.preset == preset, name)
                    .clicked()
                {
                    self.cfg.latency.preset = preset;
                    preset.apply(&mut self.cfg.latency);
                }
            }
        });

        ui.add_space(8.0);
        if ui
            .add(
                egui::Slider::new(&mut self.cfg.latency.chunk_ms, 15.0..=250.0)
                    .text("Chunk Size (размер блока, ms)"),
            )
            .changed()
            | ui.add(
                egui::Slider::new(&mut self.cfg.latency.context_ms, 40.0..=400.0)
                    .text("Context / Extra (контекст модели, ms)"),
            )
            .changed()
            | ui.add(
                egui::Slider::new(&mut self.cfg.latency.crossfade_ms, 4.0..=30.0)
                    .text("Crossfade (сглаживание стыков, ms)"),
            )
            .changed()
        {
            self.cfg.latency.preset = LatencyPreset::Custom;
        }

        ui.add_space(12.0);
        ui.horizontal(|ui| {
            ui.label("Ускоритель ONNX Runtime:");
            for (backend, label) in [
                (ExecutionBackend::Auto, "Auto"),
                (ExecutionBackend::Cuda, "NVIDIA CUDA"),
                (ExecutionBackend::DirectMl, "DirectML (Win)"),
                (ExecutionBackend::CoreMl, "CoreML (macOS)"),
                (ExecutionBackend::Cpu, "CPU"),
            ] {
                ui.selectable_value(&mut self.cfg.inference.backend, backend, label);
            }
        });

        ui.add(
            egui::Slider::new(&mut self.cfg.inference.intra_threads, 1..=16)
                .text("CPU потоки инференса"),
        );
    }
}
