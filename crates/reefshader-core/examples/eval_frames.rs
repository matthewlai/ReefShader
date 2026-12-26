use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use reefshader_core::colour::ColourPipeline;
use reefshader_core::config::ProcessingConfig;

fn load_png_rgba16(path: &Path) -> (u32, u32, Vec<u16>) {
    let decoder = png::Decoder::new(std::io::BufReader::new(File::open(path).unwrap()));
    let mut reader = decoder.read_info().unwrap();
    let info = reader.info();
    let w = info.width;
    let h = info.height;
    let bit_depth = info.bit_depth;
    let color_type = info.color_type;

    let mut raw = vec![0u8; reader.output_buffer_size().unwrap()];
    let frame_info = reader.next_frame(&mut raw).unwrap();
    let bytes = &raw[..frame_info.buffer_size()];

    let mut rgba16 = vec![0u16; (w as usize) * (h as usize) * 4];
    match (bit_depth, color_type) {
        (png::BitDepth::Sixteen, png::ColorType::Rgba) => {
            for (dst, chunk) in rgba16.iter_mut().zip(bytes.chunks_exact(2)) {
                *dst = u16::from_be_bytes([chunk[0], chunk[1]]);
            }
        }
        (png::BitDepth::Sixteen, png::ColorType::Rgb) => {
            for (dst, chunk) in rgba16.chunks_exact_mut(4).zip(bytes.chunks_exact(6)) {
                dst[0] = u16::from_be_bytes([chunk[0], chunk[1]]);
                dst[1] = u16::from_be_bytes([chunk[2], chunk[3]]);
                dst[2] = u16::from_be_bytes([chunk[4], chunk[5]]);
                dst[3] = 65535;
            }
        }
        (png::BitDepth::Eight, png::ColorType::Rgba) => {
            for (dst, &b) in rgba16.iter_mut().zip(bytes.iter()) {
                *dst = u16::from(b) * 257;
            }
        }
        (png::BitDepth::Eight, png::ColorType::Rgb) => {
            for (dst, chunk) in rgba16.chunks_exact_mut(4).zip(bytes.chunks_exact(3)) {
                dst[0] = u16::from(chunk[0]) * 257;
                dst[1] = u16::from(chunk[1]) * 257;
                dst[2] = u16::from(chunk[2]) * 257;
                dst[3] = 65535;
            }
        }
        other => panic!("Unsupported PNG format {other:?} in {}", path.display()),
    }
    (w, h, rgba16)
}

fn save_png_rgba8(path: &Path, w: u32, h: u32, rgba16: &[u16]) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let mut rgba8 = vec![0u8; rgba16.len()];
    for (dst, px) in rgba8.chunks_exact_mut(4).zip(rgba16.chunks_exact(4)) {
        dst[0] = (px[0] >> 8) as u8;
        dst[1] = (px[1] >> 8) as u8;
        dst[2] = (px[2] >> 8) as u8;
        dst[3] = 255;
    }
    let file = File::create(path).unwrap();
    let mut enc = png::Encoder::new(BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(&rgba8).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut in_dir = PathBuf::new();
    let mut out_dir = PathBuf::new();
    let mut cfg = ProcessingConfig::default();
    cfg.gyroflow.enabled = false;
    cfg.colour_norm.temporal_smoothing = 0.0;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--in-dir" => {
                i += 1;
                in_dir = PathBuf::from(&args[i]);
            }
            "--out-dir" => {
                i += 1;
                out_dir = PathBuf::from(&args[i]);
            }
            "--lut" => {
                i += 1;
                cfg.lut.profile = reefshader_core::config::InputColourConfig::Explicit(
                    reefshader_core::config::ColourProfile::CustomLut,
                );
                cfg.lut.custom_path = Some(PathBuf::from(&args[i]));
            }
            "--colour-norm" => {
                i += 1;
                cfg.colour_norm.enabled = args[i].parse().unwrap();
            }
            "--max-gain" => {
                i += 1;
                cfg.colour_norm.max_gain = args[i].parse().unwrap();
            }
            "--q-low" => {
                i += 1;
                cfg.colour_norm.quantile_low = args[i].parse().unwrap();
            }
            "--q-high" => {
                i += 1;
                cfg.colour_norm.quantile_high = args[i].parse().unwrap();
            }
            "--gamma" => {
                i += 1;
                cfg.gamma.gamma = args[i].parse().unwrap();
            }
            "--dehaze" => {
                i += 1;
                cfg.colour_norm.dehaze = args[i].parse().unwrap();
            }
            "--highlight-rolloff" => {
                i += 1;
                cfg.colour_norm.highlight_rolloff = args[i].parse().unwrap();
            }
            "--max-channel-ratio" => {
                i += 1;
                cfg.colour_norm.max_channel_ratio = args[i].parse().unwrap();
            }
            "--method" => {
                i += 1;
                cfg.colour_norm.method =
                    reefshader_core::config::ColourNormMethod::parse(&args[i]).unwrap();
            }
            "--ancuti-compensation" => {
                i += 1;
                cfg.colour_norm.ancuti.compensation = args[i].parse().unwrap();
            }
            "--ancuti-gamma" => {
                i += 1;
                cfg.colour_norm.ancuti.gamma_contrast = args[i].parse().unwrap();
            }
            "--ancuti-sharpen" => {
                i += 1;
                cfg.colour_norm.ancuti.sharpen_strength = args[i].parse().unwrap();
            }
            "--ancuti-levels" => {
                i += 1;
                cfg.colour_norm.ancuti.pyramid_levels = args[i].parse().unwrap();
            }
            "--cpu" => {
                cfg.force_cpu = true;
            }
            other => panic!("Unknown arg: {other}"),
        }
        i += 1;
    }

    let mut files: Vec<PathBuf> = std::fs::read_dir(&in_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("png"))
        .collect();
    files.sort();

    let mut pipeline = ColourPipeline::new(cfg.force_cpu).unwrap();
    for file in files {
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        let (w, h, mut buf) = load_png_rgba16(&file);
        pipeline.reset_temporal_state();
        pipeline.process_rgba16(&mut buf, w, h, &cfg).unwrap();
        let mins = pipeline.last_mins();
        let maxs = pipeline.last_maxs();
        let gains = pipeline.last_gains();
        println!(
            "{name}: mins=[{:.3},{:.3},{:.3}] maxs=[{:.3},{:.3},{:.3}] gains=[{:.2},{:.2},{:.2}]",
            mins[0], mins[1], mins[2], maxs[0], maxs[1], maxs[2], gains[0], gains[1], gains[2]
        );
        save_png_rgba8(&out_dir.join(&name), w, h, &buf);
    }
}
