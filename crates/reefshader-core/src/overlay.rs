use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use ab_glyph::{Font, FontVec, GlyphId, PxScale, ScaleFont};
pub use reefshader_dive::DiveLog;
use reefshader_dive::{Dive, DiveSite, NaiveDateTime};

use crate::config::{DEFAULT_DIVE_OVERLAY_FONT, DiveOverlayConfig, OverlayFontWeight};
use crate::error::{ReefShaderError, Result};

const BUNDLED_HACK_FONT: &str = "Hack Mono (Bundled)";

#[derive(Debug, Clone)]
enum FontFaceData {
    Bundled(&'static [u8]),
    File { path: PathBuf, face_index: u32 },
}

#[derive(Debug, Clone)]
struct FontFaceEntry {
    weight: u16,
    data: FontFaceData,
}

static FONT_CATALOG: OnceLock<BTreeMap<String, Vec<FontFaceEntry>>> = OnceLock::new();

fn font_catalog() -> &'static BTreeMap<String, Vec<FontFaceEntry>> {
    FONT_CATALOG.get_or_init(discover_fonts)
}

/// Return all available overlay font family names (bundled fonts first, then installed system fonts).
pub fn available_overlay_fonts() -> Vec<String> {
    let catalog = font_catalog();
    let mut names = Vec::with_capacity(catalog.len());
    for bundled in [DEFAULT_DIVE_OVERLAY_FONT, BUNDLED_HACK_FONT] {
        if catalog.contains_key(bundled) {
            names.push(bundled.to_string());
        }
    }
    for name in catalog.keys() {
        if name != DEFAULT_DIVE_OVERLAY_FONT && name != BUNDLED_HACK_FONT {
            names.push(name.clone());
        }
    }
    names
}

fn discover_fonts() -> BTreeMap<String, Vec<FontFaceEntry>> {
    let mut catalog: BTreeMap<String, Vec<FontFaceEntry>> = BTreeMap::new();
    catalog.insert(
        DEFAULT_DIVE_OVERLAY_FONT.to_string(),
        vec![FontFaceEntry {
            weight: 300,
            data: FontFaceData::Bundled(epaint_default_fonts::UBUNTU_LIGHT),
        }],
    );
    catalog.insert(
        BUNDLED_HACK_FONT.to_string(),
        vec![FontFaceEntry {
            weight: 400,
            data: FontFaceData::Bundled(epaint_default_fonts::HACK_REGULAR),
        }],
    );

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    #[cfg(target_os = "macos")]
    {
        search_dirs.push(PathBuf::from("/System/Library/Fonts"));
        search_dirs.push(PathBuf::from("/System/Library/Fonts/Supplemental"));
        search_dirs.push(PathBuf::from("/Library/Fonts"));
        if let Ok(home) = std::env::var("HOME") {
            search_dirs.push(PathBuf::from(home).join("Library/Fonts"));
        }
    }
    #[cfg(target_os = "linux")]
    {
        search_dirs.push(PathBuf::from("/usr/share/fonts"));
        search_dirs.push(PathBuf::from("/usr/local/share/fonts"));
        if let Ok(home) = std::env::var("HOME") {
            search_dirs.push(PathBuf::from(home).join(".local/share/fonts"));
        }
    }
    #[cfg(target_os = "windows")]
    {
        search_dirs.push(PathBuf::from(r"C:\Windows\Fonts"));
    }

    for dir in search_dirs {
        scan_font_dir(&dir, 0, &mut catalog);
    }

    catalog
}

fn scan_font_dir(dir: &Path, depth: usize, catalog: &mut BTreeMap<String, Vec<FontFaceEntry>>) {
    if depth > 3 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            scan_font_dir(&path, depth + 1, catalog);
            continue;
        }
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        let lower = ext.to_ascii_lowercase();
        if !matches!(lower.as_str(), "ttf" | "otf" | "ttc") {
            continue;
        }
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let face_count = ttf_parser::fonts_in_collection(&bytes).unwrap_or(1);
        for face_index in 0..face_count {
            let Ok(face) = ttf_parser::Face::parse(&bytes, face_index) else {
                continue;
            };
            // Skip italic/oblique faces so the family list stays clean.
            if face.style() != ttf_parser::Style::Normal {
                continue;
            }
            // Require basic ASCII digit + letter coverage so symbol/emoji/braille fonts are excluded.
            if face.glyph_index('A').is_none() || face.glyph_index('0').is_none() {
                continue;
            }
            let Some(family) = extract_family_name(&face) else {
                continue;
            };
            if family.starts_with('.')
                || family.contains("Emoji")
                || family.contains("Braille")
                || family.contains("Symbols")
                || family.contains("LastResort")
                || family.contains("Keyboard")
            {
                continue;
            }
            let weight = face.weight().to_number();
            catalog.entry(family).or_default().push(FontFaceEntry {
                weight,
                data: FontFaceData::File {
                    path: path.clone(),
                    face_index,
                },
            });
        }
    }
}

fn extract_family_name(face: &ttf_parser::Face<'_>) -> Option<String> {
    let mut typographic: Option<String> = None;
    let mut legacy: Option<String> = None;
    for name in face.names() {
        if !name.is_unicode() {
            continue;
        }
        let id = name.name_id;
        if id == ttf_parser::name_id::TYPOGRAPHIC_FAMILY && typographic.is_none() {
            if let Some(s) = name.to_string() {
                let t = s.trim();
                if !t.is_empty() {
                    typographic = Some(t.to_string());
                }
            }
        } else if id == ttf_parser::name_id::FAMILY && legacy.is_none() {
            if let Some(s) = name.to_string() {
                let t = s.trim();
                if !t.is_empty() {
                    legacy = Some(t.to_string());
                }
            }
        }
    }
    typographic.or(legacy)
}

struct LoadedOverlayFont {
    font: FontVec,
    loaded_weight: u16,
    target_weight: u16,
}

fn load_overlay_font(family: &str, weight: OverlayFontWeight) -> Result<LoadedOverlayFont> {
    let catalog = font_catalog();
    let faces = catalog.get(family).ok_or_else(|| {
        ReefShaderError::Message(format!(
            "Overlay font '{family}' not found (available: {} fonts)",
            catalog.len()
        ))
    })?;
    let target = weight.numeric();
    let best = faces
        .iter()
        .min_by_key(|f| f.weight.abs_diff(target))
        .ok_or_else(|| {
            ReefShaderError::Message(format!("Overlay font '{family}' has no usable faces"))
        })?;

    let font = match &best.data {
        FontFaceData::Bundled(bytes) => FontVec::try_from_vec(bytes.to_vec()).map_err(|e| {
            ReefShaderError::Message(format!("Failed to load bundled font '{family}': {e}"))
        })?,
        FontFaceData::File { path, face_index } => {
            let bytes = std::fs::read(path)?;
            FontVec::try_from_vec_and_index(bytes, *face_index).map_err(|e| {
                ReefShaderError::Message(format!(
                    "Failed to load font '{family}' from {}: {e}",
                    path.display()
                ))
            })?
        }
    };

    Ok(LoadedOverlayFont {
        font,
        loaded_weight: best.weight,
        target_weight: target,
    })
}

/// Supported telemetry overlay fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayField {
    DiveSiteName,
    Depth,
    LocalDate,
    LocalTime,
}

/// Parsed multi-line overlay layout (`"dive_site_name,depth|local_time"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayTemplate {
    pub lines: Vec<Vec<OverlayField>>,
}

impl OverlayTemplate {
    pub fn parse(spec: &str) -> Result<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(ReefShaderError::Message(
                "Dive overlay format cannot be empty (e.g. 'dive_site_name,depth|local_time')"
                    .to_string(),
            ));
        }

        let mut lines = Vec::new();
        for raw_line in trimmed.split('|') {
            let mut fields = Vec::new();
            for raw_field in raw_line.split(',') {
                let name = raw_field.trim();
                if name.is_empty() {
                    continue;
                }
                let field = match name {
                    "dive_site_name" => OverlayField::DiveSiteName,
                    "depth" => OverlayField::Depth,
                    "local_date" => OverlayField::LocalDate,
                    "local_time" => OverlayField::LocalTime,
                    other => {
                        return Err(ReefShaderError::Message(format!(
                            "Unknown dive overlay field '{other}'. Supported fields: dive_site_name, depth, local_date, local_time"
                        )));
                    }
                };
                fields.push(field);
            }
            if !fields.is_empty() {
                lines.push(fields);
            }
        }

        if lines.is_empty() {
            return Err(ReefShaderError::Message(
                "Dive overlay format produced no fields".to_string(),
            ));
        }

        Ok(Self { lines })
    }
}

/// Parse a timezone offset string into signed minutes from UTC.
/// Accepts `UTC`, `Z`, `+10`, `+10:00`, `-05:30`, `UTC+10:00`, `UTC-04:00`, etc.
pub fn parse_tz_offset_mins(input: &str) -> Result<i32> {
    let s = input.trim();
    let s = s
        .strip_prefix("UTC")
        .or_else(|| s.strip_prefix("utc"))
        .unwrap_or(s)
        .trim();

    if s.is_empty() || s.eq_ignore_ascii_case("z") {
        return Ok(0);
    }

    let (sign, rest) = if let Some(r) = s.strip_prefix('+') {
        (1i32, r)
    } else if let Some(r) = s.strip_prefix('-') {
        (-1i32, r)
    } else {
        return Err(ReefShaderError::Message(format!(
            "Invalid timezone offset '{input}': expected UTC, Z, or ±HH[:MM] (e.g. +10:00, -05:00)"
        )));
    };

    let (hours, mins) = if let Some((h, m)) = rest.split_once(':') {
        let h: i32 = h.parse().map_err(|_| {
            ReefShaderError::Message(format!("Invalid hours in timezone offset '{input}'"))
        })?;
        let m: i32 = m.parse().map_err(|_| {
            ReefShaderError::Message(format!("Invalid minutes in timezone offset '{input}'"))
        })?;
        (h, m)
    } else {
        let h: i32 = rest.parse().map_err(|_| {
            ReefShaderError::Message(format!("Invalid hours in timezone offset '{input}'"))
        })?;
        (h, 0)
    };

    if hours < 0 || hours > 14 || mins < 0 || mins > 59 {
        return Err(ReefShaderError::Message(format!(
            "Timezone offset '{input}' out of range (-12:00..=+14:00)"
        )));
    }
    let total = sign * (hours * 60 + mins);
    if !(-12 * 60..=14 * 60).contains(&total) {
        return Err(ReefShaderError::Message(format!(
            "Timezone offset '{input}' out of range (-12:00..=+14:00)"
        )));
    }
    Ok(total)
}

/// Format a UTC offset in minutes as `UTC+10:00`, `UTC-05:00`, `UTC+00:00`, etc.
pub fn format_tz_offset_mins(offset_mins: i32) -> String {
    let sign = if offset_mins < 0 { '-' } else { '+' };
    let abs = offset_mins.abs();
    let h = abs / 60;
    let m = abs % 60;
    format!("UTC{sign}{h:02}:{m:02}")
}

/// Standard UTC timezone offsets (in minutes) suitable for UI selectors.
pub const STANDARD_TZ_OFFSETS_MINS: &[i32] = &[
    -12 * 60,
    -11 * 60,
    -10 * 60,
    -9 * 60 - 30,
    -9 * 60,
    -8 * 60,
    -7 * 60,
    -6 * 60,
    -5 * 60,
    -4 * 60,
    -3 * 60 - 30,
    -3 * 60,
    -2 * 60,
    -1 * 60,
    0,
    1 * 60,
    2 * 60,
    3 * 60,
    3 * 60 + 30,
    4 * 60,
    4 * 60 + 30,
    5 * 60,
    5 * 60 + 30,
    5 * 60 + 45,
    6 * 60,
    6 * 60 + 30,
    7 * 60,
    8 * 60,
    8 * 60 + 45,
    9 * 60,
    9 * 60 + 30,
    10 * 60,
    10 * 60 + 30,
    11 * 60,
    12 * 60,
    12 * 60 + 45,
    13 * 60,
    14 * 60,
];

/// Summary of a dive matched to a video clip (for UI status indicators).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiveMatchSummary {
    pub dive_number: Option<u32>,
    pub site_name: Option<String>,
    pub start_time: String,
}

/// Check whether a video clip matches a dive in an already-loaded `DiveLog` using `creation_time`.
pub fn check_dive_match_with_log(
    video_path: &Path,
    creation_time: Option<&str>,
    config: &DiveOverlayConfig,
    log: &DiveLog,
) -> Result<DiveMatchSummary> {
    let creation_str = creation_time.ok_or_else(|| {
        ReefShaderError::Message(format!(
            "Video {} has no creation_time metadata",
            video_path.display()
        ))
    })?;

    let (parsed_dt, frac_s) = NaiveDateTime::parse_rfc3339_utc(creation_str)?;
    let camera_tz_secs = i64::from(config.camera_tz_offset_mins) * 60;
    let computer_tz_secs = i64::from(config.computer_tz_offset_mins) * 60;
    let true_utc_dt = parsed_dt.shifted_secs(-camera_tz_secs);

    let matched = log.find_dive_at(
        true_utc_dt,
        frac_s,
        computer_tz_secs,
        config.clock_offset_secs,
    )?;

    Ok(DiveMatchSummary {
        dive_number: matched.dive.number,
        site_name: matched
            .site
            .map(|s| s.name.trim().to_string())
            .filter(|s| !s.is_empty()),
        start_time: matched.dive.start_time.to_string(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OverlayTheme {
    /// White text & accent bar with dark drop shadow (for dark/midtone backgrounds).
    LightOnDark,
    /// Dark text & accent bar with light drop shadow (for bright backgrounds).
    DarkOnLight,
}

/// Pre-matched dive overlay context for a single video clip, with rasterized bitmap caching.
pub struct DiveOverlayRenderer {
    template: OverlayTemplate,
    dive: Dive,
    site: Option<DiveSite>,
    /// True UTC start time of the video clip in Unix seconds.
    video_true_utc_secs: f64,
    /// Elapsed seconds into the dive at video time `0.0s`.
    dive_start_elapsed_s: f64,
    /// Display timezone offset in seconds for `local_time`.
    display_tz_offset_secs: f64,
    /// Relative font size multiplier (`1.0` = default).
    font_scale: f32,
    /// Loaded font face and target weight for rasterization.
    loaded_font: LoadedOverlayFont,
    /// Active contrast theme (tracks hysteresis to prevent flicker on borderline frames).
    active_theme: Option<OverlayTheme>,
    /// Cached rasterized overlay bitmap for the last rendered text, theme & frame dimensions.
    cached_bitmap: Option<CachedOverlayBitmap>,
}

struct CachedOverlayBitmap {
    lines: Vec<String>,
    theme: OverlayTheme,
    frame_w: u32,
    frame_h: u32,
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
    /// Straight-alpha RGBA8 pixels (`width * height * 4`).
    rgba8: Vec<u8>,
}

impl DiveOverlayRenderer {
    /// Prepare an overlay renderer for a video clip by loading the Subsurface logbook from disk.
    pub fn prepare(
        video_path: &Path,
        creation_time: Option<&str>,
        config: &DiveOverlayConfig,
    ) -> Result<Self> {
        let log_dir = config.dive_log_dir.as_deref().ok_or_else(|| {
            ReefShaderError::Message(
                "Dive overlay is enabled, but no Subsurface dive log is loaded. Enter your Subsurface Cloud credentials and press Load Dives."
                    .to_string(),
            )
        })?;
        let log = Arc::new(DiveLog::load_dir(log_dir)?);
        Self::prepare_with_log(video_path, creation_time, config, &log)
    }

    /// Prepare an overlay renderer using an already-loaded `DiveLog` (fast for GUI preview).
    pub fn prepare_with_log(
        video_path: &Path,
        creation_time: Option<&str>,
        config: &DiveOverlayConfig,
        log: &DiveLog,
    ) -> Result<Self> {
        let template = OverlayTemplate::parse(&config.format)?;
        if !config.font_scale.is_finite() || config.font_scale <= 0.0 {
            return Err(ReefShaderError::Message(format!(
                "Dive overlay font_scale must be finite and > 0 (got {})",
                config.font_scale
            )));
        }
        let loaded_font = load_overlay_font(&config.font_family, config.font_weight)?;
        let creation_str = creation_time.ok_or_else(|| {
            ReefShaderError::Message(format!(
                "Video {} has no creation_time metadata; cannot match dive log",
                video_path.display()
            ))
        })?;

        // Parse the camera's creation_time (typically written with a `Z` suffix).
        // `camera_tz_offset_mins` specifies the timezone the camera clock was actually recording in,
        // so subtracting it yields the true UTC instant of video start.
        let (parsed_dt, frac_s) = NaiveDateTime::parse_rfc3339_utc(creation_str)?;
        let camera_tz_secs = i64::from(config.camera_tz_offset_mins) * 60;
        let computer_tz_secs = i64::from(config.computer_tz_offset_mins) * 60;
        let true_utc_dt = parsed_dt.shifted_secs(-camera_tz_secs);
        let video_true_utc_secs = true_utc_dt.to_unix_secs() as f64 + frac_s;

        // Match true UTC converted into the dive computer's timezone against Subsurface timestamps.
        let matched = log.find_dive_at(
            true_utc_dt,
            frac_s,
            computer_tz_secs,
            config.clock_offset_secs,
        )?;

        Ok(Self {
            template,
            dive: matched.dive.clone(),
            site: matched.site.cloned(),
            video_true_utc_secs,
            dive_start_elapsed_s: matched.elapsed_s,
            display_tz_offset_secs: f64::from(config.display_tz_offset_mins) * 60.0,
            font_scale: config.font_scale,
            loaded_font,
            active_theme: None,
            cached_bitmap: None,
        })
    }

    /// Format the text lines for a frame at `frame_time_secs` from the start of the video.
    pub fn format_lines_at(&self, frame_time_secs: f64) -> Result<Vec<String>> {
        let elapsed_s = (self.dive_start_elapsed_s + frame_time_secs).max(0.0);
        let snap = self.dive.telemetry_at(elapsed_s)?;

        let display_unix = (self.video_true_utc_secs + frame_time_secs + self.display_tz_offset_secs)
            .floor() as i64;
        let display_dt = NaiveDateTime::from_unix_secs(display_unix);

        let mut rendered = Vec::with_capacity(self.template.lines.len());
        for line_fields in &self.template.lines {
            let mut parts: Vec<String> = Vec::with_capacity(line_fields.len());
            for &field in line_fields {
                match field {
                    OverlayField::DiveSiteName => {
                        if let Some(name) = self
                            .site
                            .as_ref()
                            .map(|s| s.name.trim())
                            .filter(|s| !s.is_empty())
                        {
                            parts.push(name.to_string());
                        }
                    }
                    OverlayField::Depth => {
                        parts.push(format!("{:.1} m", snap.depth_m));
                    }
                    OverlayField::LocalDate => {
                        parts.push(format!(
                            "{:04}-{:02}-{:02}",
                            display_dt.year, display_dt.month, display_dt.day
                        ));
                    }
                    OverlayField::LocalTime => {
                        parts.push(format!(
                            "{:02}:{:02}:{:02}",
                            display_dt.hour, display_dt.minute, display_dt.second
                        ));
                    }
                }
            }
            if !parts.is_empty() {
                rendered.push(parts.join("  ·  "));
            }
        }
        Ok(rendered)
    }

    /// Composite the understated telemetry overlay onto an `RGBA16` frame buffer in place.
    /// Automatically switches between light-on-dark and dark-on-light contrast based on the
    /// average luminance in the overlay region (with hysteresis to avoid flicker).
    pub fn composite_rgba16(
        &mut self,
        rgba16: &mut [u16],
        frame_w: u32,
        frame_h: u32,
        frame_time_secs: f64,
    ) -> Result<()> {
        let lines = self.format_lines_at(frame_time_secs)?;
        if lines.is_empty() {
            return Ok(());
        }

        // Determine the overlay bounding rect to sample background luminance.
        let (x0, y0, width, height) = match &self.cached_bitmap {
            Some(c) if c.frame_w == frame_w && c.frame_h == frame_h && c.lines == lines => {
                (c.x0, c.y0, c.width, c.height)
            }
            _ => {
                let initial_theme = self.active_theme.unwrap_or(OverlayTheme::LightOnDark);
                let bmp = rasterize_overlay(
                    &lines,
                    frame_w,
                    frame_h,
                    self.font_scale,
                    &self.loaded_font,
                    initial_theme,
                )?;
                let rect = (bmp.x0, bmp.y0, bmp.width, bmp.height);
                self.cached_bitmap = Some(bmp);
                rect
            }
        };

        let mean_luma =
            region_mean_luminance_rgba16(rgba16, frame_w, frame_h, x0, y0, width, height);
        let theme = select_theme_with_hysteresis(self.active_theme, mean_luma);
        self.active_theme = Some(theme);

        let needs_reraster = match &self.cached_bitmap {
            Some(c) => {
                c.frame_w != frame_w
                    || c.frame_h != frame_h
                    || c.lines != lines
                    || c.theme != theme
            }
            None => true,
        };
        if needs_reraster {
            self.cached_bitmap = Some(rasterize_overlay(
                &lines,
                frame_w,
                frame_h,
                self.font_scale,
                &self.loaded_font,
                theme,
            )?);
        }

        let bmp = self.cached_bitmap.as_ref().unwrap();
        blend_rgba8_onto_rgba16(
            rgba16,
            frame_w,
            frame_h,
            &bmp.rgba8,
            bmp.x0,
            bmp.y0,
            bmp.width,
            bmp.height,
        );
        Ok(())
    }

    /// Renders the telemetry overlay at target output dimensions `(out_w, out_h)` as a standalone
    /// straight-alpha `RGBA8` layer, sampling background luminance from the corresponding cropped
    /// region of the uncropped `RGBA16` preview buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn render_for_crop(
        &mut self,
        rgba16: &[u16],
        buf_w: u32,
        buf_h: u32,
        crop_rect: crate::crop::CropRect,
        out_w: u32,
        out_h: u32,
        frame_time_secs: f64,
    ) -> Result<Option<RenderedOverlay>> {
        let lines = self.format_lines_at(frame_time_secs)?;
        if lines.is_empty() || out_w == 0 || out_h == 0 {
            return Ok(None);
        }

        let (x0, y0, width, height) = match &self.cached_bitmap {
            Some(c) if c.frame_w == out_w && c.frame_h == out_h && c.lines == lines => {
                (c.x0, c.y0, c.width, c.height)
            }
            _ => {
                let initial_theme = self.active_theme.unwrap_or(OverlayTheme::LightOnDark);
                let bmp = rasterize_overlay(
                    &lines,
                    out_w,
                    out_h,
                    self.font_scale,
                    &self.loaded_font,
                    initial_theme,
                )?;
                let rect = (bmp.x0, bmp.y0, bmp.width, bmp.height);
                self.cached_bitmap = Some(bmp);
                rect
            }
        };

        // Map the overlay's bounding box in output coordinates back into the uncropped preview buffer
        // to sample the actual background luminance behind the text.
        let nx0 = crop_rect.x0 + (f64::from(x0) / f64::from(out_w)) * crop_rect.width;
        let ny0 = crop_rect.y0 + (f64::from(y0) / f64::from(out_h)) * crop_rect.height;
        let nw = (f64::from(width) / f64::from(out_w)) * crop_rect.width;
        let nh = (f64::from(height) / f64::from(out_h)) * crop_rect.height;

        let sample_x = (nx0 * f64::from(buf_w)).round().clamp(0.0, f64::from(buf_w)) as u32;
        let sample_y = (ny0 * f64::from(buf_h)).round().clamp(0.0, f64::from(buf_h)) as u32;
        let sample_w = ((nw * f64::from(buf_w)).round() as u32)
            .max(1)
            .min(buf_w.saturating_sub(sample_x));
        let sample_h = ((nh * f64::from(buf_h)).round() as u32)
            .max(1)
            .min(buf_h.saturating_sub(sample_y));

        let mean_luma = region_mean_luminance_rgba16(
            rgba16, buf_w, buf_h, sample_x, sample_y, sample_w, sample_h,
        );
        let theme = select_theme_with_hysteresis(self.active_theme, mean_luma);
        self.active_theme = Some(theme);

        let needs_reraster = match &self.cached_bitmap {
            Some(c) => {
                c.frame_w != out_w
                    || c.frame_h != out_h
                    || c.lines != lines
                    || c.theme != theme
            }
            None => true,
        };
        if needs_reraster {
            self.cached_bitmap = Some(rasterize_overlay(
                &lines,
                out_w,
                out_h,
                self.font_scale,
                &self.loaded_font,
                theme,
            )?);
        }

        let bmp = self.cached_bitmap.as_ref().unwrap();
        Ok(Some(RenderedOverlay {
            frame_w: out_w,
            frame_h: out_h,
            x0: bmp.x0,
            y0: bmp.y0,
            width: bmp.width,
            height: bmp.height,
            rgba8: bmp.rgba8.clone(),
        }))
    }
}

/// Rasterized RGBA8 telemetry overlay positioned within a target frame of `(frame_w, frame_h)`.
#[derive(Debug, Clone)]
pub struct RenderedOverlay {
    pub frame_w: u32,
    pub frame_h: u32,
    pub x0: u32,
    pub y0: u32,
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// Compute average Rec. 709 relative luminance in `[0.0, 1.0]` over a sub-rectangle of an RGBA16 frame.
fn region_mean_luminance_rgba16(
    rgba16: &[u16],
    frame_w: u32,
    frame_h: u32,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
) -> f32 {
    let x_end = (x0 + w).min(frame_w) as usize;
    let y_end = (y0 + h).min(frame_h) as usize;
    let x_start = (x0 as usize).min(x_end);
    let y_start = (y0 as usize).min(y_end);
    let fw = frame_w as usize;

    let mut sum = 0.0f64;
    let mut count = 0u64;
    // Stride by 2 pixels in both axes for fast sampling with negligible accuracy loss.
    let mut y = y_start;
    while y < y_end {
        let row = y * fw;
        let mut x = x_start;
        while x < x_end {
            let off = (row + x) * 4;
            let r = f64::from(rgba16[off]);
            let g = f64::from(rgba16[off + 1]);
            let b = f64::from(rgba16[off + 2]);
            sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
            count += 1;
            x += 2;
        }
        y += 2;
    }

    if count == 0 {
        0.0
    } else {
        (sum / (count as f64 * 65535.0)) as f32
    }
}

fn select_theme_with_hysteresis(current: Option<OverlayTheme>, mean_luma: f32) -> OverlayTheme {
    const ENTER_DARK_TEXT_LUMA: f32 = 0.65;
    const EXIT_DARK_TEXT_LUMA: f32 = 0.52;
    const INITIAL_THRESHOLD: f32 = 0.60;

    match current {
        None => {
            if mean_luma >= INITIAL_THRESHOLD {
                OverlayTheme::DarkOnLight
            } else {
                OverlayTheme::LightOnDark
            }
        }
        Some(OverlayTheme::LightOnDark) => {
            if mean_luma > ENTER_DARK_TEXT_LUMA {
                OverlayTheme::DarkOnLight
            } else {
                OverlayTheme::LightOnDark
            }
        }
        Some(OverlayTheme::DarkOnLight) => {
            if mean_luma < EXIT_DARK_TEXT_LUMA {
                OverlayTheme::LightOnDark
            } else {
                OverlayTheme::DarkOnLight
            }
        }
    }
}

fn rasterize_overlay(
    lines: &[String],
    frame_w: u32,
    frame_h: u32,
    font_scale: f32,
    loaded_font: &LoadedOverlayFont,
    theme: OverlayTheme,
) -> Result<CachedOverlayBitmap> {
    let font = &loaded_font.font;

    // If the selected font family doesn't ship a native face as heavy as requested,
    // apply subtle horizontal stem emboldening proportional to the weight gap.
    let weight_deficit = loaded_font
        .target_weight
        .saturating_sub(loaded_font.loaded_weight);
    let faux_bold_passes: u32 = if weight_deficit >= 350 {
        2
    } else if weight_deficit >= 125 {
        1
    } else {
        0
    };

    let fh = frame_h as f32;
    let fw = frame_w as f32;

    // Proportional sizing so the overlay stays understated and consistent across 480p / 1080p / 4K.
    let primary_px = (fh * 0.030 * font_scale).clamp(10.0, 240.0);
    let secondary_px = (fh * 0.023 * font_scale).clamp(8.0, 190.0);
    let line_gap = (primary_px * 0.30).round();
    let bar_w = (fh * 0.0028 * font_scale).clamp(2.0, 12.0).round();
    let bar_gap = (primary_px * 0.45).round();
    let shadow_pad = (primary_px * 0.14).ceil().max(2.0);
    let shadow_offset = (primary_px * 0.055).round().max(1.0);

    struct LineLayout {
        glyphs: Vec<ab_glyph::Glyph>,
        scale: PxScale,
        ascent: f32,
        height: f32,
        width: f32,
        alpha: f32,
    }

    let mut layouts = Vec::with_capacity(lines.len());
    let mut max_text_w = 0.0f32;
    let mut total_text_h = 0.0f32;

    for (idx, text) in lines.iter().enumerate() {
        let px = if idx == 0 { primary_px } else { secondary_px };
        let scale = PxScale::from(px);
        let scaled = font.as_scaled(scale);
        let ascent = scaled.ascent();
        let descent = scaled.descent();
        let line_h = (ascent - descent).ceil();

        let mut caret_x = 0.0f32;
        let mut prev_glyph: Option<GlyphId> = None;
        let mut glyphs = Vec::with_capacity(text.len());

        for ch in text.chars() {
            let gid = font.glyph_id(ch);
            if let Some(prev) = prev_glyph {
                caret_x += scaled.kern(prev, gid);
            }
            glyphs.push(gid.with_scale_and_position(scale, ab_glyph::point(caret_x, 0.0)));
            caret_x += scaled.h_advance(gid);
            prev_glyph = Some(gid);
        }

        max_text_w = max_text_w.max(caret_x.ceil());
        if idx > 0 {
            total_text_h += line_gap;
        }
        total_text_h += line_h;

        let alpha = if idx == 0 { 0.94 } else { 0.78 };
        layouts.push(LineLayout {
            glyphs,
            scale,
            ascent,
            height: line_h,
            width: caret_x.ceil(),
            alpha,
        });
    }

    let _ = layouts.iter().map(|l| l.width).fold(0.0f32, f32::max);

    let pad = shadow_pad as u32 + 2;
    let bar_w_u = bar_w as u32;
    let bar_gap_u = bar_gap as u32;
    let text_x0 = pad + bar_w_u + bar_gap_u;

    let bmp_w = (text_x0 + max_text_w.ceil() as u32 + pad + shadow_offset as u32).min(frame_w);
    let bmp_h = (pad * 2 + total_text_h.ceil() as u32 + shadow_offset as u32).min(frame_h);

    let mut rgba8 = vec![0u8; (bmp_w as usize) * (bmp_h as usize) * 4];

    let (fg_rgb, shadow_rgb, bar_fg, bar_shadow) = match theme {
        OverlayTheme::LightOnDark => (
            (1.0f32, 1.0f32, 1.0f32),
            (0.0f32, 0.0f32, 0.0f32),
            [255u8, 255, 255, 185],
            [0u8, 0, 0, 110],
        ),
        OverlayTheme::DarkOnLight => (
            (0.06f32, 0.07f32, 0.09f32),
            (1.0f32, 1.0f32, 1.0f32),
            [16u8, 18, 22, 185],
            [255u8, 255, 255, 130],
        ),
    };

    // Draw subtle vertical accent bar (with soft shadow) spanning the text block height.
    let bar_top = (pad as f32 + primary_px * 0.10).round() as u32;
    let bar_bottom = (pad as f32 + total_text_h - secondary_px * 0.08)
        .round()
        .max((bar_top + 4) as f32) as u32;
    let so = shadow_offset as u32;
    fill_rect_over(
        &mut rgba8,
        bmp_w,
        bmp_h,
        pad + so,
        bar_top + so,
        bar_w_u,
        bar_bottom.saturating_sub(bar_top),
        bar_shadow,
    );
    fill_rect_over(
        &mut rgba8,
        bmp_w,
        bmp_h,
        pad,
        bar_top,
        bar_w_u,
        bar_bottom.saturating_sub(bar_top),
        bar_fg,
    );

    // Draw each line: soft shadow pass first, then crisp foreground text.
    let mut cursor_y = pad as f32;
    for layout in &layouts {
        let baseline_y = cursor_y + layout.ascent;
        let text_alpha = layout.alpha;

        // Soft shadow pass (slight offset + subtle 1px halo for readability)
        let shadow_offsets = [
            (shadow_offset, shadow_offset, 0.48f32),
            (shadow_offset + 1.0, shadow_offset, 0.20f32),
            (shadow_offset, shadow_offset + 1.0, 0.20f32),
        ];

        for glyph in &layout.glyphs {
            let positioned = glyph.id.with_scale_and_position(
                layout.scale,
                ab_glyph::point(text_x0 as f32 + glyph.position.x, baseline_y),
            );
            let Some(outlined) = font.outline_glyph(positioned) else {
                continue;
            };
            let bounds = outlined.px_bounds();

            for &(ox, oy, sa) in &shadow_offsets {
                let bx = bounds.min.x + ox;
                let by = bounds.min.y + oy;
                outlined.draw(|gx, gy, cov| {
                    let px = bx as i32 + gx as i32;
                    let py = by as i32 + gy as i32;
                    if px >= 0 && py >= 0 && (px as u32) < bmp_w && (py as u32) < bmp_h {
                        let a = (cov * sa * text_alpha).clamp(0.0, 1.0);
                        if a > 0.001 {
                            blend_pixel_over(
                                &mut rgba8,
                                bmp_w,
                                px as u32,
                                py as u32,
                                shadow_rgb.0,
                                shadow_rgb.1,
                                shadow_rgb.2,
                                a,
                            );
                        }
                    }
                });
            }
        }

        // Foreground text pass (with optional subtle horizontal emboldening if native weight unavailable)
        for glyph in &layout.glyphs {
            let positioned = glyph.id.with_scale_and_position(
                layout.scale,
                ab_glyph::point(text_x0 as f32 + glyph.position.x, baseline_y),
            );
            let Some(outlined) = font.outline_glyph(positioned) else {
                continue;
            };
            let bounds = outlined.px_bounds();
            let bx = bounds.min.x;
            let by = bounds.min.y;
            for pass in 0..=faux_bold_passes {
                let extra_x = pass as i32;
                let pass_alpha = if pass == 0 { text_alpha } else { text_alpha * 0.65 };
                outlined.draw(|gx, gy, cov| {
                    let px = bx as i32 + gx as i32 + extra_x;
                    let py = by as i32 + gy as i32;
                    if px >= 0 && py >= 0 && (px as u32) < bmp_w && (py as u32) < bmp_h {
                        let a = (cov * pass_alpha).clamp(0.0, 1.0);
                        if a > 0.001 {
                            blend_pixel_over(
                                &mut rgba8,
                                bmp_w,
                                px as u32,
                                py as u32,
                                fg_rgb.0,
                                fg_rgb.1,
                                fg_rgb.2,
                                a,
                            );
                        }
                    }
                });
            }
        }

        cursor_y += layout.height + line_gap;
    }

    // Anchor bottom-left with clean safe margins.
    let margin_x = (fw * 0.032).round() as u32;
    let margin_y = (fh * 0.040).round() as u32;
    let x0 = margin_x.saturating_sub(pad).min(frame_w.saturating_sub(bmp_w));
    let y0 = frame_h
        .saturating_sub(margin_y)
        .saturating_sub(bmp_h);

    Ok(CachedOverlayBitmap {
        lines: lines.to_vec(),
        theme,
        frame_w,
        frame_h,
        x0,
        y0,
        width: bmp_w,
        height: bmp_h,
        rgba8,
    })
}

fn fill_rect_over(
    buf: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    rgba: [u8; 4],
) {
    let r = f32::from(rgba[0]) / 255.0;
    let g = f32::from(rgba[1]) / 255.0;
    let b = f32::from(rgba[2]) / 255.0;
    let a = f32::from(rgba[3]) / 255.0;
    let y_end = (y + h).min(buf_h);
    let x_end = (x + w).min(buf_w);
    for py in y..y_end {
        for px in x..x_end {
            blend_pixel_over(buf, buf_w, px, py, r, g, b, a);
        }
    }
}

/// Porter-Duff source-over blend onto a straight-alpha RGBA8 buffer.
fn blend_pixel_over(
    buf: &mut [u8],
    buf_w: u32,
    x: u32,
    y: u32,
    sr: f32,
    sg: f32,
    sb: f32,
    sa: f32,
) {
    let idx = ((y as usize) * (buf_w as usize) + (x as usize)) * 4;
    let da = f32::from(buf[idx + 3]) / 255.0;
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1e-6 {
        return;
    }
    let dr = f32::from(buf[idx]) / 255.0;
    let dg = f32::from(buf[idx + 1]) / 255.0;
    let db = f32::from(buf[idx + 2]) / 255.0;
    let out_r = (sr * sa + dr * da * (1.0 - sa)) / out_a;
    let out_g = (sg * sa + dg * da * (1.0 - sa)) / out_a;
    let out_b = (sb * sa + db * da * (1.0 - sa)) / out_a;
    buf[idx] = (out_r.clamp(0.0, 1.0) * 255.0).round() as u8;
    buf[idx + 1] = (out_g.clamp(0.0, 1.0) * 255.0).round() as u8;
    buf[idx + 2] = (out_b.clamp(0.0, 1.0) * 255.0).round() as u8;
    buf[idx + 3] = (out_a.clamp(0.0, 1.0) * 255.0).round() as u8;
}

#[allow(clippy::too_many_arguments)]
fn blend_rgba8_onto_rgba16(
    dst: &mut [u16],
    dst_w: u32,
    dst_h: u32,
    src: &[u8],
    x0: u32,
    y0: u32,
    src_w: u32,
    src_h: u32,
) {
    let dw = dst_w as usize;
    let sw = src_w as usize;
    let copy_h = src_h.min(dst_h.saturating_sub(y0)) as usize;
    let copy_w = src_w.min(dst_w.saturating_sub(x0)) as usize;

    for sy in 0..copy_h {
        let dy = y0 as usize + sy;
        let src_row = sy * sw * 4;
        let dst_row = (dy * dw + x0 as usize) * 4;
        for sx in 0..copy_w {
            let s_off = src_row + sx * 4;
            let a8 = src[s_off + 3];
            if a8 == 0 {
                continue;
            }
            let d_off = dst_row + sx * 4;
            let sa = u32::from(a8);
            let inv_a = 255 - sa;
            for c in 0..3 {
                let s16 = u32::from(src[s_off + c]) * 257;
                let d16 = u32::from(dst[d_off + c]);
                dst[d_off + c] = ((s16 * sa + d16 * inv_a + 127) / 255) as u16;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_valid_and_invalid_overlay_templates() {
        let t = OverlayTemplate::parse("dive_site_name,depth|local_date,local_time").unwrap();
        assert_eq!(
            t.lines,
            vec![
                vec![OverlayField::DiveSiteName, OverlayField::Depth],
                vec![OverlayField::LocalDate, OverlayField::LocalTime],
            ]
        );

        assert!(OverlayTemplate::parse("").is_err());
        assert!(OverlayTemplate::parse("depth,unknown_field").is_err());
    }

    #[test]
    fn parse_and_format_tz_offsets() {
        assert_eq!(parse_tz_offset_mins("UTC").unwrap(), 0);
        assert_eq!(parse_tz_offset_mins("Z").unwrap(), 0);
        assert_eq!(parse_tz_offset_mins("+10:00").unwrap(), 600);
        assert_eq!(parse_tz_offset_mins("UTC+10:00").unwrap(), 600);
        assert_eq!(parse_tz_offset_mins("+10").unwrap(), 600);
        assert_eq!(parse_tz_offset_mins("-05:30").unwrap(), -330);
        assert_eq!(format_tz_offset_mins(600), "UTC+10:00");
        assert_eq!(format_tz_offset_mins(-330), "UTC-05:30");
        assert_eq!(format_tz_offset_mins(0), "UTC+00:00");

        assert!(parse_tz_offset_mins("10:00").is_err());
        assert!(parse_tz_offset_mins("+15:00").is_err());
    }

    #[test]
    fn overlay_formats_and_composites_wobbegong_with_independent_timezones() {
        let log_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../test_files/subsurface_dives");
        let cfg = DiveOverlayConfig {
            enabled: true,
            dive_log_dir: Some(log_dir),
            format: "dive_site_name,depth|local_date,local_time".to_string(),
            font_family: DEFAULT_DIVE_OVERLAY_FONT.to_string(),
            font_scale: 1.0,
            font_weight: OverlayFontWeight::Light,
            computer_tz_offset_mins: 0,       // Shearwater Teric stored in UTC
            camera_tz_offset_mins: 0,         // DJI Osmo Action 6 stored in UTC
            display_tz_offset_mins: 10 * 60,  // Display in Brisbane UTC+10:00
            clock_offset_secs: 0.0,
        };

        let mut renderer = DiveOverlayRenderer::prepare(
            Path::new("wobbegong.mp4"),
            Some("2026-12-15T00:58:29.000000Z"),
            &cfg,
        )
        .unwrap();

        let lines = renderer.format_lines_at(0.0).unwrap();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("·"), "expected site · depth, got: {}", lines[0]);
        assert!(lines[0].ends_with(" m"), "expected depth in meters, got: {}", lines[0]);
        assert_eq!(lines[1], "2026-12-15  ·  10:58:29");

        // 5 seconds later, local_time advances by 5 seconds.
        let lines_5s = renderer.format_lines_at(5.0).unwrap();
        assert_eq!(lines_5s[1], "2026-12-15  ·  10:58:34");

        // Compositing onto a black frame should choose LightOnDark (white text).
        let mut dark_frame = vec![0u16; 640 * 480 * 4];
        renderer.composite_rgba16(&mut dark_frame, 640, 480, 0.0).unwrap();
        assert_eq!(renderer.active_theme, Some(OverlayTheme::LightOnDark));
        let lit_pixels = dark_frame
            .chunks_exact(4)
            .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
            .count();
        assert!(lit_pixels > 50, "expected white overlay pixels on dark frame, got {lit_pixels}");

        // Compositing onto a bright white frame should switch to DarkOnLight (dark text).
        let mut bright_frame = vec![65535u16; 640 * 480 * 4];
        renderer.composite_rgba16(&mut bright_frame, 640, 480, 0.0).unwrap();
        assert_eq!(renderer.active_theme, Some(OverlayTheme::DarkOnLight));
        let darkened_pixels = bright_frame
            .chunks_exact(4)
            .filter(|px| px[0] < 60000 || px[1] < 60000 || px[2] < 60000)
            .count();
        assert!(
            darkened_pixels > 50,
            "expected dark overlay pixels on bright frame, got {darkened_pixels}"
        );
    }

    #[test]
    fn font_discovery_and_weight_loading() {
        let fonts = available_overlay_fonts();
        assert!(fonts.iter().any(|f| f == DEFAULT_DIVE_OVERLAY_FONT));
        assert!(fonts.iter().any(|f| f == BUNDLED_HACK_FONT));

        // Loading a bundled font at Bold succeeds and triggers faux-bold when native Bold is absent.
        let bold = load_overlay_font(DEFAULT_DIVE_OVERLAY_FONT, OverlayFontWeight::Bold).unwrap();
        assert_eq!(bold.target_weight, 700);
        assert_eq!(bold.loaded_weight, 300);

        // Unknown font family must fail early.
        assert!(load_overlay_font("NoSuchFontFamilyXYZ", OverlayFontWeight::Regular).is_err());
    }
}
