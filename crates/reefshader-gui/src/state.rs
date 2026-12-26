use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

use reefshader_core::config::{
    ColourNormConfig, CropConfig, DiveOverlayConfig, EncodeConfig, GammaConfig, GyroflowConfig,
    LutConfig, OutputConfig, ProcessingConfig, ScalingConfig,
};
use serde::{Deserialize, Serialize};

pub const ALLOWED_VIDEO_EXTENSIONS: &[&str] = &["mp4", "mov", "mkv", "avi", "m4v"];

pub const STORAGE_KEY: &str = "reefshader_gui_state_v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PreviewMode {
    Processed,
    Original,
    SplitWipe,
}

impl Default for PreviewMode {
    fn default() -> Self {
        Self::Processed
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum FileStatus {
    Idle,
    Queued,
    Processing {
        frames_done: usize,
        total_frames: usize,
        fps: f64,
    },
    Done {
        elapsed_secs: f64,
    },
    Failed(String),
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipLook {
    #[serde(default)]
    pub crop: CropConfig,
    #[serde(default)]
    pub lut: LutConfig,
    pub colour_norm: ColourNormConfig,
    pub gamma: GammaConfig,
    pub gyroflow: GyroflowConfig,
}

impl Default for ClipLook {
    fn default() -> Self {
        Self {
            crop: CropConfig::default(),
            lut: LutConfig::default(),
            colour_norm: ColourNormConfig::default(),
            gamma: GammaConfig::default(),
            gyroflow: GyroflowConfig::default(),
        }
    }
}

impl ClipLook {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlobalExportConfig {
    pub scaling: ScalingConfig,
    pub output: OutputConfig,
    pub encode: EncodeConfig,
    #[serde(default)]
    pub dive_overlay: DiveOverlayConfig,
    pub force_cpu: bool,
}

impl Default for GlobalExportConfig {
    fn default() -> Self {
        Self {
            scaling: ScalingConfig::default(),
            output: OutputConfig::default(),
            encode: EncodeConfig::default(),
            dive_overlay: DiveOverlayConfig::default(),
            force_cpu: false,
        }
    }
}

pub fn build_processing_config(look: &ClipLook, global: &GlobalExportConfig) -> ProcessingConfig {
    ProcessingConfig {
        scaling: global.scaling.clone(),
        crop: look.crop,
        lut: look.lut.clone(),
        gamma: look.gamma.clone(),
        colour_norm: look.colour_norm.clone(),
        gyroflow: look.gyroflow.clone(),
        output: global.output.clone(),
        encode: global.encode.clone(),
        dive_overlay: global.dive_overlay.clone(),
        force_cpu: global.force_cpu,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiveMatchStatus {
    /// Dive overlay is disabled or no Subsurface dive log has been loaded.
    NotConfigured,
    /// Background worker is currently checking this clip against the dive log.
    Checking,
    /// A matching dive was found for this clip.
    Found {
        dive_number: Option<u32>,
        site_name: Option<String>,
        start_time: String,
    },
    /// No matching dive was found (or metadata/log loading failed).
    NotFound(String),
}

#[derive(Debug, Clone)]
pub struct FileEntry {
    pub path: PathBuf,
    pub export_enabled: bool,
    pub look: ClipLook,
    pub status: FileStatus,
    pub dive_match: DiveMatchStatus,
}

impl FileEntry {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            export_enabled: true,
            look: ClipLook::default(),
            status: FileStatus::Idle,
            dive_match: DiveMatchStatus::NotConfigured,
        }
    }

    pub fn with_look(path: PathBuf, look: ClipLook) -> Self {
        Self {
            path,
            export_enabled: true,
            look,
            status: FileStatus::Idle,
            dive_match: DiveMatchStatus::NotConfigured,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistedState {
    pub opened_files: Vec<PathBuf>,
    pub output_dir: String,
    #[serde(default)]
    pub global_export: GlobalExportConfig,
    #[serde(default)]
    pub clip_looks: HashMap<PathBuf, ClipLook>,
    #[serde(default)]
    pub subsurface_email: String,
    #[serde(default)]
    pub subsurface_has_saved_password: bool,
    pub preview_mode: PreviewMode,
    pub split_position: f32,
}

impl Default for PersistedState {
    fn default() -> Self {
        Self {
            opened_files: Vec::new(),
            output_dir: "processed/".to_string(),
            global_export: GlobalExportConfig::default(),
            clip_looks: HashMap::new(),
            subsurface_email: String::new(),
            subsurface_has_saved_password: false,
            preview_mode: PreviewMode::Processed,
            split_position: 0.5,
        }
    }
}

pub fn is_supported_video(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            let lower = ext.to_ascii_lowercase();
            ALLOWED_VIDEO_EXTENSIONS.contains(&lower.as_str())
        })
}

pub fn collect_videos_in_dir(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut videos: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.is_file() && is_supported_video(p))
        .collect();
    videos.sort();
    videos
}

pub fn common_path_prefix(paths: &[PathBuf]) -> PathBuf {
    if paths.is_empty() {
        return PathBuf::new();
    }
    if paths.len() == 1 {
        return paths[0]
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
    }

    let first_parent = paths[0].parent().unwrap_or_else(|| Path::new(""));
    let mut common: Vec<Component<'_>> = first_parent.components().collect();

    for path in &paths[1..] {
        let parent = path.parent().unwrap_or_else(|| Path::new(""));
        let comps: Vec<Component<'_>> = parent.components().collect();
        let match_len = common
            .iter()
            .zip(comps.iter())
            .take_while(|(a, b)| a == b)
            .count();
        common.truncate(match_len);
    }

    let mut out = PathBuf::new();
    for c in common {
        out.push(c.as_os_str());
    }
    out
}

pub fn display_relative_name(path: &Path, prefix: &Path) -> String {
    if !prefix.as_os_str().is_empty() {
        if let Ok(rel) = path.strip_prefix(prefix) {
            return rel.to_string_lossy().into_owned();
        }
    }
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string_lossy().into_owned())
}

pub fn resolve_output_path(input: &Path, common_prefix: &Path, output_dir: &str) -> PathBuf {
    let trimmed = output_dir.trim();
    let rel = if !common_prefix.as_os_str().is_empty() {
        input
            .strip_prefix(common_prefix)
            .map(Path::to_path_buf)
            .unwrap_or_else(|_| {
                input
                    .file_name()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| input.to_path_buf())
            })
    } else {
        input
            .file_name()
            .map(PathBuf::from)
            .unwrap_or_else(|| input.to_path_buf())
    };

    let out_base = Path::new(trimmed);
    if out_base.is_absolute() {
        out_base.join(rel)
    } else if !common_prefix.as_os_str().is_empty() {
        common_prefix.join(out_base).join(rel)
    } else if let Some(parent) = input.parent() {
        parent.join(out_base).join(rel)
    } else {
        out_base.join(rel)
    }
}

pub fn format_duration(seconds: f64, total_seconds: Option<f64>) -> String {
    let clamped = seconds.max(0.0);
    let total_ms = (clamped * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_secs = total_ms / 1000;
    let secs = total_secs % 60;
    let total_mins = total_secs / 60;
    let mins = total_mins % 60;
    let hours = total_mins / 60;

    let ref_secs = total_seconds.unwrap_or(clamped);
    if ref_secs >= 3600.0 {
        format!("{hours}:{mins:02}:{secs:02}.{ms:03}")
    } else {
        format!("{mins:02}:{secs:02}.{ms:03}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_video_extension_check_is_case_insensitive() {
        assert!(is_supported_video(Path::new("/dives/clip.MP4")));
        assert!(is_supported_video(Path::new("/dives/clip.mov")));
        assert!(is_supported_video(Path::new("/dives/clip.mkv")));
        assert!(!is_supported_video(Path::new("/dives/notes.txt")));
        assert!(!is_supported_video(Path::new("/dives/photo.jpg")));
    }

    #[test]
    fn common_prefix_handles_single_and_nested_paths() {
        let single = vec![PathBuf::from("/a/b/clip1.mp4")];
        assert_eq!(common_path_prefix(&single), PathBuf::from("/a/b"));

        let nested = vec![
            PathBuf::from("/a/b/day1/clip1.mp4"),
            PathBuf::from("/a/b/day2/clip2.mp4"),
        ];
        assert_eq!(common_path_prefix(&nested), PathBuf::from("/a/b"));
        assert_eq!(
            display_relative_name(&nested[0], Path::new("/a/b")),
            "day1/clip1.mp4"
        );
    }

    #[test]
    fn resolve_output_path_supports_relative_and_absolute() {
        let input = Path::new("/dives/day1/clip.mp4");
        let prefix = Path::new("/dives");

        assert_eq!(
            resolve_output_path(input, prefix, "processed/"),
            PathBuf::from("/dives/processed/day1/clip.mp4")
        );
        assert_eq!(
            resolve_output_path(input, prefix, "/tmp/out"),
            PathBuf::from("/tmp/out/day1/clip.mp4")
        );
    }

    #[test]
    fn format_duration_formats_minutes_and_hours() {
        assert_eq!(format_duration(65.25, Some(120.0)), "01:05.250");
        assert_eq!(format_duration(65.25, Some(4000.0)), "0:01:05.250");
        assert_eq!(format_duration(3661.5, None), "1:01:01.500");
    }
}
