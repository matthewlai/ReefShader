fn main() {
    println!("cargo:rerun-if-changed=../../data/icon.png");

    #[cfg(windows)]
    embed_windows_icon();
}

#[cfg(windows)]
fn embed_windows_icon() {
    use std::path::PathBuf;

    let png_bytes = std::fs::read("../../data/icon.png")
        .expect("Failed to read ../../data/icon.png for Windows icon");
    let png_len = u32::try_from(png_bytes.len()).expect("icon.png exceeds u32 length");

    // 22-byte ICO header (ICONDIR + 1 ICONDIRENTRY) wrapping the 256x256 PNG directly.
    // Width/height byte 0 denotes 256px in the ICO specification.
    let mut ico = Vec::with_capacity(22 + png_bytes.len());
    ico.extend_from_slice(&0u16.to_le_bytes()); // reserved
    ico.extend_from_slice(&1u16.to_le_bytes()); // type = 1 (icon)
    ico.extend_from_slice(&1u16.to_le_bytes()); // count = 1 image
    ico.push(0); // width = 256
    ico.push(0); // height = 256
    ico.push(0); // color palette count
    ico.push(0); // reserved
    ico.extend_from_slice(&1u16.to_le_bytes()); // color planes
    ico.extend_from_slice(&32u16.to_le_bytes()); // bits per pixel
    ico.extend_from_slice(&png_len.to_le_bytes()); // image data size
    ico.extend_from_slice(&22u32.to_le_bytes()); // image data offset
    ico.extend_from_slice(&png_bytes);

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR not set"));
    let ico_path = out_dir.join("reefshader.ico");
    std::fs::write(&ico_path, &ico).expect("Failed to write reefshader.ico");

    let mut res = winresource::WindowsResource::new();
    res.set_icon(ico_path.to_str().expect("Non-UTF8 OUT_DIR path"));
    res.compile().expect("Failed to compile Windows icon resource");
}
