# ReefShader: Making Dive Videos Colourful Again

![Manta](doc/images/manta.jpg)

Making action camera dive videos look good is hard. This app makes it easier by automating many of the post-processing steps that are required on underwater videos, that are hard to do with conventional video editors.

Currently MacOS-only, and requires command line build.

![UI Screenshot](doc/images/screenshot.jpg)

## Colour Correction

Colour correction and haze removal using Acuti Fusion or Underwater Dark Channel Prior + Histogram stretching. See [THEORY.md](doc/THEORY.md) for more details. Acuti Fusion is a very sophisticated colour corrector that gets much better results in tricky shots compared to histogram-stretching methods used by basic colour correcting apps.

## Index-of-Refraction-aware Stabilisation

In-camera stabilisation doesn't work very well because water slows down light, and the water-air interface creates distortion that the camera can't account for.

As long as you shoot with in-camera stabilisation off, but still recording motion (how to do this [depends on your camera](https://docs.gyroflow.xyz/app/getting-started/supported-cameras)), we use Gyroflow to perform the correct lens undistortion and stabilisation.

[THEORY.md](doc/THEORY.md) has more details.

## Subsurface Cloud Telemetry Overlay

We can overlay dive site names, depth, time, etc (others like deco status can be easily added if there is demand) onto the video, by cross-referencing Subsurface Cloud. You must upload your dive profiles to Subsurface Cloud for this to work.

## Colour Profiles

We perform all colour operations in linear colours, which is more physically accurate, and we use 16-bit colours throughout for maximum information preservation.

Currently we support:
    * Rec.709 (which is what most cameras are supposed to output in "normal" mode)
    * DJI D-Log M (using [Zeb Gardner's excellent reverse-engineered transfer LUT](https://www.zebgardner.com/photo-and-video-editing/d-log-m-color-management-lut-comparison), included with his permission)
    * TODO GoPro GP-Log and GP-Log 2 (video contributions welcome so I can test this)

## Recommended Camera Settings

I personally use and recommend the following:
* **MOST IMPORTANT:** Disable in-camera stabilisation **(!!!)**. That's GoPro HyperSmooth, DJI RockSteady, etc
* **But** record with motion data. How to do that [depends on your camera](https://docs.gyroflow.xyz/app/getting-started/supported-cameras)
* Highest resolution to allow for zooming/cropping
* 50/60 FPS to reduce maximum shutter time. 25/30 FPS will often result in the camera using a long shutter time and more motion blur, which looks weird with stabilisation
* Use a 10-bit flat/log profile for better colour correction headroom, since underwater videos require extreme colour correction. If it's not DJI, let me know what it is and I can try implementing it, if the log transfer function is documented/known

Currently only DJI Osmo Action 6 has been extensively tested. Osmo Action 4 and 5 should also work. For GoPros, I should be able to add and test support if someone can send me some footage with motion data and HyperSmooth turned off.

If you are buying a new action camera, I recommend DJI, as they have better low light performance than GoPro, which is really important for diving videos.

## Workspace Layout

- `crates/reefshader-core`: Core processing pipeline (`wgpu` compute shaders, `gyroflow-core` stabilization, FFmpeg video I/O, interactive preview).
- `crates/reefshader-cli`: Command-line interface (`reefshader`).
- `crates/reefshader-gui`: Desktop GUI.

## Building (macOS)

Install FFmpeg and `pkg-config` via Homebrew, then build with Cargo:

```bash
brew install ffmpeg pkg-config
cargo build --release --bin reefshader
```

## Usage (GUI)

```bash
cargo run --release --bin reefshader-gui
```

## Usage (CLI)

```bash
cargo run --bin reefshader -- --input dive.mp4 --output dive_corrected.mp4
```

Run `cargo run --bin reefshader -- --help` for all options.

## Acknowledgements

1. Gyroflow is doing all the hard work with lens correction and stabilisation.
2. Cross-platform GPU support is based on [wgpu](https://github.com/gfx-rs/wgpu).

## Contributing

Please see [CONTRIBUTING.md](CONTRIBUTING.md).
