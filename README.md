# w-okada-rs v1.0 — Десктопный Voice Changer на Rust

Нативная кроссплатформенная переработка [W-Okada Voice Changer](https://github.com/w-okada/voice-changer) на Rust (`eframe`/`egui` + `cpal` + `ort` ONNX Runtime) для **Windows**, **macOS** и **Linux**.

## Что нового в v1.0

- **Встроенный конвертер `.pth → .onnx`** прямо в интерфейсе (вкладка **«3. Конвертер»**): выберите любую RVC v1/v2 модель `.pth`, и приложение само создаст изолированное окружение, экспортирует `.onnx` и подставит его в настройки.
- **Загрузка `contentvec_768l12.onnx` в один клик** (базовая модель RVC v2 на 768 каналов).
- **Авто-подключение виртуального микрофона PipeWire на Linux**: сам создаёт `VoxShift Microphone` (`pw-loopback`), снимает Mute и перенаправляет выход приложения через `pw-link`.
- **Пресеты в миллисекундах** (`Ultra Low 35 ms`, `Balanced 60 ms`, `High Quality 100 ms`, `Safe / GTX 1650 150 ms`) и мягкий `Noise Gate` (`-75 dB` по умолчанию).
- **Оптимизация CUDA (cuDNN 9)**: использует `Heuristic` и ограниченный workspace, чтобы не переполнять 4 ГБ VRAM на GTX 1650 и ноутбучных GPU.

## Готовые релизы (GitHub Releases)

При создании тега `v*` GitHub Actions (`.github/workflows/release.yml`) автоматически собирает и публикует архивы:

| Платформа | Архив | Ускоритель | Виртуальный кабель |
| --- | --- | --- | --- |
| **Windows x64** | `w-okada-rs-windows-x86_64-directml.zip` | DirectML (AMD / Intel / NVIDIA) | [VB-Cable](https://vb-audio.com/Cable/) |
| **Windows x64** | `w-okada-rs-windows-x86_64-cuda.zip` | NVIDIA CUDA 13 + cuDNN 9 | [VB-Cable](https://vb-audio.com/Cable/) |
| **macOS Apple Silicon** | `w-okada-rs-macos-arm64-coreml.tar.gz` | Apple CoreML (M1/M2/M3/M4) | [BlackHole 2ch](https://existential.audio/blackhole/) |
| **macOS Intel** | `w-okada-rs-macos-x86_64-cpu.tar.gz` | CPU | [BlackHole 2ch](https://existential.audio/blackhole/) |
| **Linux x64** | `w-okada-rs-linux-x86_64-cuda.tar.gz` | NVIDIA CUDA 13 + cuDNN 9 | Автоматически (PipeWire `VoxShift Microphone`) |
| **Linux x64** | `w-okada-rs-linux-x86_64-cpu.tar.gz` | CPU | Автоматически (PipeWire `VoxShift Microphone`) |

## Как выпустить релиз на GitHub

```bash
git init
git add .
git commit -m "Release w-okada-rs v1.0.0"
git remote add origin https://github.com/<ваш-логин>/w-okada-rs.git
git push -u origin main
git tag v1.0.0
git push origin v1.0.0
```

После пуша тега `v1.0.0` откройте вкладку **Actions** → **Release (Windows, macOS, Linux)** — через ~5–8 минут все сборки появятся в разделе **Releases**.

## Локальная сборка

- **Linux (CUDA):** `LD_LIBRARY_PATH=/opt/cuda/lib64:/usr/lib cargo run --release --features cuda`
- **Windows (DirectML):** `cargo build --release --features directml`
- **macOS (CoreML):** `cargo build --release --features coreml`
- **Универсально (CPU):** `cargo build --release`
