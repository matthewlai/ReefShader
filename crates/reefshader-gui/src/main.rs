mod credentials;
mod state;
mod ui;
mod worker;

use anyhow::Result;

fn load_app_icon() -> Result<egui::IconData> {
    const ICON_PNG: &[u8] = include_bytes!("../../../data/icon.png");
    let mut decoder = png::Decoder::new(std::io::Cursor::new(ICON_PNG));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info()?;
    let buf_size = reader
        .output_buffer_size()
        .ok_or_else(|| anyhow::anyhow!("icon PNG buffer size overflow"))?;
    let mut buf = vec![0; buf_size];
    let info = reader.next_frame(&mut buf)?;
    let bytes = &buf[..info.buffer_size()];
    let rgba = match info.color_type {
        png::ColorType::Rgba => bytes.to_vec(),
        png::ColorType::Rgb => bytes
            .chunks_exact(3)
            .flat_map(|rgb| [rgb[0], rgb[1], rgb[2], 255])
            .collect(),
        other => anyhow::bail!("Unsupported icon PNG color type: {other:?}"),
    };
    Ok(egui::IconData {
        rgba,
        width: info.width,
        height: info.height,
    })
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    reefshader_core::init()?;

    let icon = load_app_icon()?;

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("ReefShader")
            .with_icon(icon)
            .with_inner_size([1360.0, 840.0])
            .with_min_inner_size([960.0, 600.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };

    eframe::run_native(
        "ReefShader",
        native_options,
        Box::new(|cc| Ok(Box::new(ui::ReefShaderApp::new(cc)))),
    )
    .map_err(|e| anyhow::anyhow!("eframe error: {e}"))?;

    Ok(())
}
