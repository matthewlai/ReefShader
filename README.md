![ReefShader Icon](./data/logo.webp)

---

<p align="center" style="font-size: 1.5em">Making Dive Videos Colourful Again</p>

![UI Screenshot](doc/images/screenshot.webp)

Making action camera dive videos look good is hard. This app makes it easier by automating many of the post-processing steps that are required on underwater videos, that are hard to do with conventional video editors.

Available on macOS, Windows, and Linux. I can currently only test on macOS. Instructions for other platforms are AI-generated. Let me know if they are broken!

GPU-accelerated on all platforms supported by [wgpu](https://github.com/gfx-rs/wgpu) (Vulkan, Metal, DX12).

[Downloads](https://github.com/matthewlai/ReefShader/releases)

> [!NOTE]
> **MacOS** will refuse to run the program out of the box because it hasn't been signed with an Apple Developer identity (which requires paying them $100/year!).
>
> Once you have tried opening it once, you can override it in System Settings -> Privacy & Security -> Security -> Open Anyway.

Instructions for building from source below.

## Features

### Colour Correction

Colour correction and haze removal using Ancuti Fusion or Underwater Dark Channel Prior + Histogram stretching. See [THEORY.md](doc/THEORY.md) for more details. Ancuti Fusion is a very sophisticated colour corrector that gets much better results in tricky shots compared to histogram-stretching methods used by basic colour correcting apps.

### Index-of-Refraction-aware Stabilisation (GyroFlow)

In-camera stabilisation doesn't work very well because water slows down light, and the water-air interface creates distortion that the camera can't account for.

As long as you shoot with in-camera stabilisation off, but still recording motion (how to do this [depends on your camera](https://docs.gyroflow.xyz/app/getting-started/supported-cameras)), we use GyroFlow to perform the correct lens undistortion and stabilisation.

[THEORY.md](doc/THEORY.md) has more details.

### Subsurface Cloud Telemetry Overlay

ReefShader can overlay dive site names, depth, date, and time onto the video, by cross-referencing Subsurface Cloud. You must upload your dive profiles to Subsurface Cloud for this to work.

### Colour Profiles

ReefShader supports all colour operations in linear colours, which is more physically accurate, and we use 16-bit colours throughout for maximum information preservation.

Supported colour profiles:

* Rec.709 (which is what most cameras are supposed to output in "normal" mode)
* DJI D-Log M (using [Zeb Gardner's excellent reverse-engineered transfer LUT](https://www.zebgardner.com/photo-and-video-editing/d-log-m-color-management-lut-comparison), included with his permission)

## Camera Support

There are a two different aspects to camera support. First of all, the camera must be supported by GyroFlow. If your camera is not supported by GyroFlow, get it supported there first. GyroFlow supports almost all popular action cameras.

Secondly, if you are filming with a flat/log profile (which is recommended for maximum colour accuracy after intensive white balancing), the transfer function needs to be known (either as a LUT or as an equation). We currently only support DJI Osmo Action cameras, but the intention is to also support GoPro GP-Log GP-Log 2. Contribution of test clips welcomed (shoot with those colour settings, HyperSmooth off, 1 second clip).

## Recommended Camera Settings

I personally use and recommend the following:
* **MOST IMPORTANT:** Disable in-camera stabilisation **(!!!)**. That's GoPro HyperSmooth, DJI RockSteady, etc
* **But** record with motion data. How to do that [depends on your camera](https://docs.gyroflow.xyz/app/getting-started/supported-cameras)
* Highest resolution to allow for zooming/cropping
* 50/60 FPS to reduce maximum shutter time
* Use a 10-bit flat/log profile for better colour correction headroom, since underwater videos require extreme colour correction. If it's not DJI, let me know what it is and I can try implementing it, assuming the log transfer function is documented/known

Currently only DJI Osmo Action 6 has been extensively tested. Osmo Action 4 and 5 should also work. For GoPros, I should be able to add and test support if someone can send me some footage with motion data included and HyperSmooth turned off.

If you are buying a new action camera, I recommend DJI, as they have better low light performance than GoPro, which is really important for diving videos.

## Workspace Layout

- `crates/reefshader-core`: Core processing pipeline (`wgpu` compute shaders, `gyroflow-core` stabilization, FFmpeg video I/O, interactive preview).
- `crates/reefshader-cli`: Command-line interface (`reefshader-cli`).
- `crates/reefshader-gui`: Desktop GUI (`reefshader`).

## Building

### Prerequisites (All Platforms)

1. Install the stable [Rust toolchain](https://rustup.rs/).
2. Clone `ReefShader` and the `wgpu_input` branch of `matthewlai/gyroflow` into sibling directories (currently required by the local `gyroflow-core` path dependency in `Cargo.toml`):

```bash
git clone https://github.com/matthewlai/ReefShader.git
git clone -b wgpu_input https://github.com/matthewlai/gyroflow.git
cd ReefShader
```

### macOS

Install FFmpeg and `pkg-config` via Homebrew, then build with Cargo:

```bash
brew install ffmpeg pkg-config
cargo build --release --bin reefshader
cargo build --release --bin reefshader-cli
```

### Linux (Ubuntu / Debian)

Install FFmpeg development libraries, Clang (for `bindgen`), and GUI/system dependencies, then build with Cargo:

```bash
sudo apt-get update
sudo apt-get install -y \
  pkg-config clang libclang-dev \
  libavcodec-dev libavformat-dev libavutil-dev \
  libswscale-dev libswresample-dev libavfilter-dev libavdevice-dev \
  libssl-dev libdbus-1-dev libfontconfig1-dev \
  libwayland-dev libxkbcommon-dev libx11-dev \
  libxcb-shape0-dev libxcb-xfixes0-dev \
  mesa-vulkan-drivers

cargo build --release --bin reefshader
cargo build --release --bin reefshader-cli
```

`mesa-vulkan-drivers` provides both hardware Vulkan drivers (for Intel/AMD GPUs) and Mesa **Lavapipe**, a CPU software Vulkan implementation.

### Windows

1. Install [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (with the **Desktop development with C++** workload) and [LLVM](https://releases.llvm.org/) (so `C:\Program Files\LLVM\bin\libclang.dll` is available).
2. Download a **GPL shared** Windows FFmpeg build (e.g. `ffmpeg-n9.1-latest-win64-gpl-shared-9.1.zip` from [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds/releases)) and extract it to `C:\ffmpeg` (containing `include\`, `lib\`, and `bin\`).
3. Set the environment variables and build in PowerShell:

```powershell
$env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
$env:FFMPEG_DIR = "C:\ffmpeg"
$env:PATH = "C:\ffmpeg\bin;$env:PATH"

cargo build --release --bin reefshader
cargo build --release --bin reefshader-cli
```

Keep `C:\ffmpeg\bin` on your `PATH` (or copy the FFmpeg `.dll` files next to the compiled `.exe`) when running the binaries.

## Usage (GUI)

```bash
cargo run --release --bin reefshader
```

## Usage (CLI)

```bash
cargo run --bin reefshader-cli -- --input dive.mp4 --output dive_corrected.mp4
```

Run `cargo run --bin reefshader-cli -- --help` for all options.

## Acknowledgements

1. [GyroFlow](https://gyroflow.xyz/) is doing all the hard work with lens correction and stabilisation.
2. Cross-platform GPU support is based on [wgpu](https://github.com/gfx-rs/wgpu).

## Contributing

Please see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Copyright (C) 2026 Matthew Lai

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.