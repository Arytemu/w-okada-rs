use anyhow::{Context, Result};
use directories::ProjectDirs;
use parking_lot::Mutex;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::thread;

const EXPORT_SCRIPT: &str = include_str!("../scripts/export_rvc_onnx.py");
const RVC_REPO_URL: &str = "https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI";
pub const CONTENTVEC_768_URL: &str =
    "https://huggingface.co/TigreGotico/voiceclonnx-rvc/resolve/main/contentvec_768l12.onnx";

#[derive(Debug, Clone, Default)]
pub struct ConverterState {
    pub busy: bool,
    pub stage: String,
    pub logs: Vec<String>,
    pub last_output_onnx: Option<String>,
    pub last_contentvec_onnx: Option<String>,
    pub last_error: Option<String>,
}

impl ConverterState {
    fn push_log(&mut self, line: impl Into<String>) {
        self.logs.push(line.into());
        if self.logs.len() > 250 {
            let excess = self.logs.len() - 250;
            self.logs.drain(0..excess);
        }
    }
}

pub struct ModelConverter {
    pub state: Arc<Mutex<ConverterState>>,
}

impl Default for ModelConverter {
    fn default() -> Self {
        Self {
            state: Arc::new(Mutex::new(ConverterState::default())),
        }
    }
}

impl ModelConverter {
    pub fn cache_dir() -> Result<PathBuf> {
        let dirs = ProjectDirs::from("io", "voxshift", "w-okada-rs")
            .context("Не удалось определить системную папку кэша")?;
        let dir = dirs.cache_dir().join("converter");
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    pub fn models_dir() -> Result<PathBuf> {
        let dirs = ProjectDirs::from("io", "voxshift", "w-okada-rs")
            .context("Не удалось определить системную папку данных")?;
        let dir = dirs.data_local_dir().join("models");
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    /// Starts background `.pth -> .onnx` conversion using an isolated cached Python venv.
    pub fn start_pth_to_onnx(&self, input_pth: String, output_onnx: String) {
        {
            let mut st = self.state.lock();
            if st.busy {
                return;
            }
            st.busy = true;
            st.last_error = None;
            st.last_output_onnx = None;
            st.logs.clear();
            st.stage = "Подготовка окружения конвертера...".into();
        }

        let state = self.state.clone();
        thread::spawn(move || {
            let res = run_conversion_pipeline(&state, &input_pth, &output_onnx);
            let mut st = state.lock();
            st.busy = false;
            match res {
                Ok(()) => {
                    st.stage = "Готово! Модель успешно сконвертирована.".into();
                    st.last_output_onnx = Some(output_onnx);
                }
                Err(e) => {
                    st.stage = "Ошибка конвертации".into();
                    st.last_error = Some(e.to_string());
                    st.push_log(format!("ERROR: {e}"));
                }
            }
        });
    }

    /// Downloads `contentvec_768l12.onnx` (RVC v2, 768 channels) into the app models folder.
    pub fn start_download_contentvec(&self) {
        {
            let mut st = self.state.lock();
            if st.busy {
                return;
            }
            st.busy = true;
            st.last_error = None;
            st.last_contentvec_onnx = None;
            st.logs.clear();
            st.stage = "Скачивание contentvec_768l12.onnx (~360 МБ)...".into();
        }

        let state = self.state.clone();
        thread::spawn(move || {
            let res = (|| -> Result<String> {
                let models_dir = Self::models_dir()?;
                let dest = models_dir.join("contentvec_768l12.onnx");
                let dest_str = dest.display().to_string();

                state
                    .lock()
                    .push_log(format!("Сохранение в {dest_str}..."));

                run_logged_command(
                    &state,
                    "curl",
                    &["-L", "--fail", "--progress-bar", "-o", &dest_str, CONTENTVEC_768_URL],
                    &models_dir,
                )
                .context("Не удалось скачать contentvec_768l12.onnx через curl")?;

                Ok(dest_str)
            })();

            let mut st = state.lock();
            st.busy = false;
            match res {
                Ok(path) => {
                    st.stage = "ContentVec 768ch успешно скачан!".into();
                    st.last_contentvec_onnx = Some(path);
                }
                Err(e) => {
                    st.stage = "Ошибка скачивания ContentVec".into();
                    st.last_error = Some(e.to_string());
                    st.push_log(format!("ERROR: {e}"));
                }
            }
        });
    }
}

fn system_python() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "python"
    }
    #[cfg(not(target_os = "windows"))]
    {
        "python3"
    }
}

fn venv_python(venv_dir: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        venv_dir.join("Scripts").join("python.exe")
    }
    #[cfg(not(target_os = "windows"))]
    {
        venv_dir.join("bin").join("python3")
    }
}

fn run_conversion_pipeline(
    state: &Arc<Mutex<ConverterState>>,
    input_pth: &str,
    output_onnx: &str,
) -> Result<()> {
    if !Path::new(input_pth).exists() {
        anyhow::bail!("Входной файл не найден: {input_pth}");
    }

    let cache_dir = ModelConverter::cache_dir()?;
    let repo_dir = cache_dir.join("rvc_repo");
    let venv_dir = cache_dir.join("venv");
    let script_path = repo_dir.join("export_rvc_onnx.py");

    // Step 1: Clone RVC architecture definitions once
    if !repo_dir.join("infer").join("module").join("models.py").exists() {
        if repo_dir.exists() {
            let _ = fs::remove_dir_all(&repo_dir);
        }
        state.lock().stage = "Шаг 1/3: Загрузка архитектуры RVC (однократно)...".into();
        let repo_str = repo_dir.display().to_string();
        run_logged_command(
            state,
            "git",
            &["clone", "--depth=1", RVC_REPO_URL, &repo_str],
            &cache_dir,
        )
        .context("Не удалось клонировать RVC WebUI (убедитесь, что установлен git)")?;
    }

    // Write embedded exporter script
    fs::write(&script_path, EXPORT_SCRIPT)?;

    // Step 2: Create isolated Python venv & install CPU torch + onnx + scipy once
    let py_bin = venv_python(&venv_dir);
    let deps_marker = venv_dir.join(".deps_ready_v1");

    if !py_bin.exists() {
        state.lock().stage = "Шаг 2/3: Создание Python-окружения (однократно)...".into();
        let venv_str = venv_dir.display().to_string();
        run_logged_command(
            state,
            system_python(),
            &["-m", "venv", &venv_str],
            &cache_dir,
        )
        .context("Не удалось создать Python venv (убедитесь, что установлен Python 3.10+)")?;
    }

    if !deps_marker.exists() {
        state.lock().stage =
            "Шаг 2/3: Установка torch (CPU), onnx и scipy (однократно, ~250 МБ)...".into();
        let py_str = py_bin.display().to_string();
        run_logged_command(
            state,
            &py_str,
            &[
                "-m",
                "pip",
                "install",
                "--no-input",
                "torch",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
            ],
            &cache_dir,
        )
        .context("Не удалось установить PyTorch CPU")?;

        run_logged_command(
            state,
            &py_str,
            &["-m", "pip", "install", "--no-input", "onnx", "onnxscript", "scipy"],
            &cache_dir,
        )
        .context("Не удалось установить onnx / onnxscript / scipy")?;

        fs::write(&deps_marker, "ok")?;
    }

    // Step 3: Run export
    state.lock().stage = "Шаг 3/3: Экспорт .pth -> .onnx...".into();
    let py_str = py_bin.display().to_string();
    let script_str = script_path.display().to_string();
    run_logged_command(
        state,
        &py_str,
        &[&script_str, input_pth, output_onnx],
        &repo_dir,
    )
    .context("Экспорт ONNX завершился с ошибкой")?;

    if !Path::new(output_onnx).exists() {
        anyhow::bail!("Файл {output_onnx} не был создан");
    }
    Ok(())
}

fn run_logged_command(
    state: &Arc<Mutex<ConverterState>>,
    program: &str,
    args: &[&str],
    cwd: &Path,
) -> Result<()> {
    state
        .lock()
        .push_log(format!("$ {} {}", program, args.join(" ")));

    let mut child = Command::new(program)
        .args(args)
        .current_dir(cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("Не удалось запустить `{program}`"))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let state_out = state.clone();
    let t_out = thread::spawn(move || {
        if let Some(out) = stdout {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                state_out.lock().push_log(line);
            }
        }
    });

    let state_err = state.clone();
    let t_err = thread::spawn(move || {
        if let Some(err) = stderr {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                state_err.lock().push_log(line);
            }
        }
    });

    let status = child.wait()?;
    let _ = t_out.join();
    let _ = t_err.join();

    if !status.success() {
        anyhow::bail!("Команда `{program}` завершилась с кодом {status}");
    }
    Ok(())
}
