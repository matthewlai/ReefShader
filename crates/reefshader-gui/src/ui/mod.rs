mod config_panel;
mod file_panel;
mod preview_panel;

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use egui::{ColorImage, TextureHandle, TextureOptions};
use reefshader_core::colour::ColourBackend;
use reefshader_core::config::{FixedColourNorm, ProcessingConfig};
use reefshader_core::overlay::available_overlay_fonts;
use reefshader_core::preview::PreviewFrame;
use reefshader_core::video::{EncoderInfo, VideoMetadata, available_encoders};

const PREFETCH_BUFFER_FRAMES: usize = 4;

use crate::credentials::{load_subsurface_password, save_subsurface_password};
use crate::state::{
    ClipLook, DiveMatchStatus, FileEntry, FileStatus, GlobalExportConfig, PersistedState,
    PreviewMode, STORAGE_KEY, build_processing_config, collect_videos_in_dir, common_path_prefix,
    is_supported_video, resolve_output_path,
};
use crate::ui::config_panel::SubsurfaceCloudState;
use crate::ui::preview_panel::BatchProgressView;
use crate::worker::{WorkerCommand, WorkerEvent, WorkerHandle};

struct BatchRuntime {
    cancel: Arc<AtomicBool>,
    total_files: usize,
    completed_files: usize,
    active_file_num: usize,
    active_filename: String,
    frames_done: usize,
    total_frames: usize,
    fps: f64,
}

pub struct ReefShaderApp {
    worker: WorkerHandle,
    available_encoders: Vec<EncoderInfo>,
    available_fonts: Vec<String>,

    files: Vec<FileEntry>,
    active_index: Option<usize>,
    output_dir: String,
    global_export: GlobalExportConfig,
    preview_mode: PreviewMode,
    split_position: f32,

    metadata: Option<VideoMetadata>,
    colour_backend: Option<ColourBackend>,
    lens_profile_name: Option<String>,
    processed_tex: Option<TextureHandle>,
    original_tex: Option<TextureHandle>,
    processed_desat_tex: Option<TextureHandle>,
    original_desat_tex: Option<TextureHandle>,
    overlay_tex: Option<TextureHandle>,
    overlay_norm_rect: Option<egui::Rect>,
    last_process_ms: Option<f64>,
    last_frame_dims: Option<(u32, u32)>,
    last_colour_params: Option<FixedColourNorm>,
    last_exposure_gain: Option<f32>,
    viewport_size: (u32, u32),

    is_playing: bool,
    frame_in_flight: bool,
    playback_eof_reached: bool,
    next_present_at: Option<Instant>,
    pending_frames: VecDeque<PreviewFrame>,
    current_time_secs: f64,
    current_frame_index: usize,

    error_message: Option<String>,
    status_message: Option<String>,
    batch: Option<BatchRuntime>,
    last_dive_match_key: Option<(Option<PathBuf>, i32, i32, i64)>,

    subsurface_email: String,
    subsurface_password: String,
    subsurface_has_saved_password: bool,
    subsurface_syncing: bool,
    subsurface_status: Option<String>,
    subsurface_error: Option<String>,
}

impl ReefShaderApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.all_styles_mut(|style| {
            style
                .text_styles
                .insert(egui::TextStyle::Small, egui::FontId::proportional(11.5));
        });

        let persisted: PersistedState = cc
            .storage
            .and_then(|s| s.get_string(STORAGE_KEY))
            .and_then(|json| serde_json::from_str(&json).ok())
            .unwrap_or_default();

        let mut clip_looks = persisted.clip_looks;
        let files: Vec<FileEntry> = persisted
            .opened_files
            .into_iter()
            .filter(|p| p.is_file())
            .map(|p| {
                let look = clip_looks.remove(&p).unwrap_or_default();
                FileEntry::with_look(p, look)
            })
            .collect();

        let worker = WorkerHandle::spawn(cc.egui_ctx.clone());
        let encoders = available_encoders();
        let fonts = available_overlay_fonts();

        let subsurface_email = persisted.subsurface_email;
        let subsurface_has_saved_password =
            persisted.subsurface_has_saved_password && !subsurface_email.trim().is_empty();
        let subsurface_password = String::new();
        let mut subsurface_status = None;
        let mut subsurface_error = None;
        let mut global_export = persisted.global_export;
        // Local repo storage is managed exclusively by the application cache.
        global_export.dive_overlay.dive_log_dir = None;

        if !subsurface_email.trim().is_empty() {
            match reefshader_dive::existing_cloud_cache_dir(&subsurface_email) {
                Ok(Some(cache_dir)) => match reefshader_dive::DiveLog::load_dir(&cache_dir) {
                    Ok(log) => {
                        let count = log.dives.len();
                        subsurface_status = Some(format!(
                            "Cached: {count} dive{}",
                            if count == 1 { "" } else { "s" }
                        ));
                        global_export.dive_overlay.dive_log_dir = Some(cache_dir);
                    }
                    Err(err) => {
                        subsurface_error = Some(format!(
                            "Cached dive log could not be read ({err}); press Load Dives to re-sync."
                        ));
                    }
                },
                Ok(None) => {}
                Err(err) => {
                    if subsurface_error.is_none() {
                        subsurface_error = Some(err.to_string());
                    }
                }
            }
        }

        let mut app = Self {
            worker,
            available_encoders: encoders,
            available_fonts: fonts,
            files,
            active_index: None,
            output_dir: persisted.output_dir,
            global_export,
            preview_mode: persisted.preview_mode,
            split_position: persisted.split_position.clamp(0.02, 0.98),
            metadata: None,
            colour_backend: None,
            lens_profile_name: None,
            processed_tex: None,
            original_tex: None,
            processed_desat_tex: None,
            original_desat_tex: None,
            overlay_tex: None,
            overlay_norm_rect: None,
            last_process_ms: None,
            last_frame_dims: None,
            last_colour_params: None,
            last_exposure_gain: None,
            viewport_size: (1280, 720),
            is_playing: false,
            frame_in_flight: false,
            playback_eof_reached: false,
            next_present_at: None,
            pending_frames: VecDeque::new(),
            current_time_secs: 0.0,
            current_frame_index: 0,
            error_message: None,
            status_message: None,
            batch: None,
            last_dive_match_key: None,
            subsurface_email,
            subsurface_password,
            subsurface_has_saved_password,
            subsurface_syncing: false,
            subsurface_status,
            subsurface_error,
        };

        if !app.files.is_empty() {
            app.select_preview_index(0);
            app.refresh_dive_matches();
        }

        app
    }

    fn dive_match_key(&self) -> (Option<PathBuf>, i32, i32, i64) {
        let d = &self.global_export.dive_overlay;
        (
            d.dive_log_dir.clone(),
            d.computer_tz_offset_mins,
            d.camera_tz_offset_mins,
            (d.clock_offset_secs * 1000.0).round() as i64,
        )
    }

    fn refresh_dive_matches(&mut self) {
        self.last_dive_match_key = Some(self.dive_match_key());
        if self.files.is_empty() {
            return;
        }
        if self.global_export.dive_overlay.dive_log_dir.is_none() {
            for entry in &mut self.files {
                entry.dive_match = DiveMatchStatus::NotConfigured;
            }
            return;
        }
        let paths: Vec<PathBuf> = self.files.iter().map(|f| f.path.clone()).collect();
        for entry in &mut self.files {
            entry.dive_match = DiveMatchStatus::Checking;
        }
        self.worker.send(WorkerCommand::CheckDiveMatches {
            paths,
            config: self.global_export.dive_overlay.clone(),
        });
    }

    fn add_paths(&mut self, incoming: Vec<PathBuf>) {
        let was_empty = self.files.is_empty();
        let mut added_paths = Vec::new();
        for path in incoming {
            let expanded = if path.is_dir() {
                collect_videos_in_dir(&path)
            } else if path.is_file() && is_supported_video(&path) {
                vec![path]
            } else {
                Vec::new()
            };
            for video in expanded {
                if !self.files.iter().any(|f| f.path == video) {
                    let mut entry = FileEntry::new(video.clone());
                    if self.global_export.dive_overlay.dive_log_dir.is_some() {
                        entry.dive_match = DiveMatchStatus::Checking;
                    }
                    self.files.push(entry);
                    added_paths.push(video);
                }
            }
        }
        if was_empty && !self.files.is_empty() {
            self.select_preview_index(0);
        }
        if !added_paths.is_empty() && self.global_export.dive_overlay.dive_log_dir.is_some() {
            self.worker.send(WorkerCommand::CheckDiveMatches {
                paths: added_paths,
                config: self.global_export.dive_overlay.clone(),
            });
        }
    }

    fn active_processing_config(&self) -> ProcessingConfig {
        let look = self
            .active_index
            .and_then(|idx| self.files.get(idx))
            .map(|f| &f.look)
            .cloned()
            .unwrap_or_default();
        build_processing_config(&look, &self.global_export)
    }

    fn stop_playback(&mut self) {
        self.is_playing = false;
        self.next_present_at = None;
        self.playback_eof_reached = false;
        self.pending_frames.clear();
    }

    fn present_frame(&mut self, ctx: &egui::Context, frame: PreviewFrame) {
        self.current_time_secs = frame.frame_time_secs;
        self.current_frame_index = frame.frame_index;
        self.last_process_ms = Some(frame.process_ms);
        self.last_frame_dims = Some((frame.width, frame.height));
        self.last_colour_params = Some(frame.colour_params);
        self.last_exposure_gain = Some(frame.exposure_gain);
        if frame.lens_profile_name.is_some() {
            self.lens_profile_name = frame.lens_profile_name;
        }

        let dims = [frame.width as usize, frame.height as usize];
        let proc_desat = desaturate_rgba8(&frame.processed_rgba8);
        let orig_desat = desaturate_rgba8(&frame.original_rgba8);

        let proc_img = ColorImage::from_rgba_unmultiplied(dims, &frame.processed_rgba8);
        let orig_img = ColorImage::from_rgba_unmultiplied(dims, &frame.original_rgba8);
        let proc_desat_img = ColorImage::from_rgba_unmultiplied(dims, &proc_desat);
        let orig_desat_img = ColorImage::from_rgba_unmultiplied(dims, &orig_desat);

        match &mut self.processed_tex {
            Some(tex) => tex.set(proc_img, TextureOptions::LINEAR),
            None => {
                self.processed_tex = Some(ctx.load_texture(
                    "preview_processed",
                    proc_img,
                    TextureOptions::LINEAR,
                ));
            }
        }
        match &mut self.original_tex {
            Some(tex) => tex.set(orig_img, TextureOptions::LINEAR),
            None => {
                self.original_tex = Some(ctx.load_texture(
                    "preview_original",
                    orig_img,
                    TextureOptions::LINEAR,
                ));
            }
        }
        match &mut self.processed_desat_tex {
            Some(tex) => tex.set(proc_desat_img, TextureOptions::LINEAR),
            None => {
                self.processed_desat_tex = Some(ctx.load_texture(
                    "preview_processed_desat",
                    proc_desat_img,
                    TextureOptions::LINEAR,
                ));
            }
        }
        match &mut self.original_desat_tex {
            Some(tex) => tex.set(orig_desat_img, TextureOptions::LINEAR),
            None => {
                self.original_desat_tex = Some(ctx.load_texture(
                    "preview_original_desat",
                    orig_desat_img,
                    TextureOptions::LINEAR,
                ));
            }
        }

        if let Some(ov) = frame.overlay {
            if ov.width > 0 && ov.height > 0 && ov.frame_w > 0 && ov.frame_h > 0 {
                let ov_img = ColorImage::from_rgba_unmultiplied(
                    [ov.width as usize, ov.height as usize],
                    &ov.rgba8,
                );
                match &mut self.overlay_tex {
                    Some(tex) => tex.set(ov_img, TextureOptions::LINEAR),
                    None => {
                        self.overlay_tex = Some(ctx.load_texture(
                            "preview_dive_overlay",
                            ov_img,
                            TextureOptions::LINEAR,
                        ));
                    }
                }
                let fw = ov.frame_w as f32;
                let fh = ov.frame_h as f32;
                self.overlay_norm_rect = Some(egui::Rect::from_min_max(
                    egui::Pos2::new(ov.x0 as f32 / fw, ov.y0 as f32 / fh),
                    egui::Pos2::new(
                        (ov.x0 + ov.width) as f32 / fw,
                        (ov.y0 + ov.height) as f32 / fh,
                    ),
                ));
            } else {
                self.overlay_norm_rect = None;
            }
        } else {
            self.overlay_norm_rect = None;
        }
    }

    fn frame_duration(&self) -> Duration {
        let fps = self
            .metadata
            .as_ref()
            .map(|m| m.fps.max(1.0))
            .unwrap_or(30.0);
        Duration::from_secs_f64(1.0 / fps)
    }

    fn reset_or_select_after_removal(&mut self, fallback_idx: usize) {
        self.stop_playback();
        if self.files.is_empty() {
            self.active_index = None;
            self.metadata = None;
            self.lens_profile_name = None;
            self.processed_tex = None;
            self.original_tex = None;
            self.processed_desat_tex = None;
            self.original_desat_tex = None;
            self.overlay_tex = None;
            self.overlay_norm_rect = None;
            self.last_process_ms = None;
            self.last_frame_dims = None;
            self.last_colour_params = None;
            self.last_exposure_gain = None;
            self.current_time_secs = 0.0;
            self.current_frame_index = 0;
            self.worker.send(WorkerCommand::UnloadVideo);
        } else {
            let next_idx = fallback_idx.min(self.files.len() - 1);
            self.select_preview_index(next_idx);
        }
    }

    fn remove_active_file(&mut self) {
        let Some(idx) = self.active_index else {
            return;
        };
        if idx >= self.files.len() {
            return;
        }
        self.files.remove(idx);
        self.reset_or_select_after_removal(idx);
    }

    fn remove_checked_files(&mut self) {
        let prev_active_idx = self.active_index;
        let prev_active_path = prev_active_idx
            .and_then(|idx| self.files.get(idx))
            .map(|f| f.path.clone());

        self.files.retain(|f| !f.export_enabled);

        if let Some(active_path) = prev_active_path {
            if let Some(new_idx) = self.files.iter().position(|f| f.path == active_path) {
                self.active_index = Some(new_idx);
                return;
            }
        }

        self.reset_or_select_after_removal(prev_active_idx.unwrap_or(0));
    }

    fn select_preview_index(&mut self, idx: usize) {
        let Some(path) = self.files.get(idx).map(|e| e.path.clone()) else {
            return;
        };
        self.active_index = Some(idx);
        self.stop_playback();
        self.error_message = None;
        self.lens_profile_name = None;
        self.current_time_secs = 0.0;
        self.current_frame_index = 0;
        self.frame_in_flight = true;
        let config = self.active_processing_config();
        self.worker.send(WorkerCommand::LoadVideo {
            path,
            config,
            max_preview_size: self.viewport_size,
        });
    }

    fn request_reprocess(&mut self) {
        if self.active_index.is_none() || self.batch.is_some() {
            return;
        }
        self.error_message = None;
        self.frame_in_flight = true;
        let config = self.active_processing_config();
        self.worker.send(WorkerCommand::ReprocessCurrent {
            config,
            max_preview_size: self.viewport_size,
        });
    }

    fn start_batch_export(&mut self) {
        self.stop_playback();
        self.error_message = None;

        let all_paths: Vec<PathBuf> = self.files.iter().map(|f| f.path.clone()).collect();
        let prefix = common_path_prefix(&all_paths);

        let mut jobs = Vec::new();
        for (idx, entry) in self.files.iter_mut().enumerate() {
            if entry.export_enabled {
                entry.status = FileStatus::Queued;
                let out = resolve_output_path(&entry.path, &prefix, &self.output_dir);
                let cfg = build_processing_config(&entry.look, &self.global_export);
                jobs.push((idx, entry.path.clone(), out, cfg));
            }
        }

        if jobs.is_empty() {
            return;
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let total_files = jobs.len();
        self.batch = Some(BatchRuntime {
            cancel: Arc::clone(&cancel),
            total_files,
            completed_files: 0,
            active_file_num: 1,
            active_filename: String::new(),
            frames_done: 0,
            total_frames: 0,
            fps: 0.0,
        });

        self.worker.send(WorkerCommand::StartBatch { jobs, cancel });
    }

    fn handle_worker_events(&mut self, ctx: &egui::Context) {
        for evt in self.worker.poll_events() {
            match evt {
                WorkerEvent::VideoLoaded {
                    metadata,
                    colour_backend,
                } => {
                    self.metadata = Some(metadata);
                    self.colour_backend = Some(colour_backend);
                }
                WorkerEvent::FrameReady(frame) => {
                    self.frame_in_flight = false;
                    if self.is_playing {
                        if self.next_present_at.is_none() {
                            self.present_frame(ctx, frame);
                            self.next_present_at = Some(Instant::now() + self.frame_duration());
                        } else {
                            self.pending_frames.push_back(frame);
                        }
                        ctx.request_repaint();
                    } else {
                        self.present_frame(ctx, frame);
                    }
                }
                WorkerEvent::FrameAnalyzed(fixed) => {
                    if let Some(entry) = self.active_index.and_then(|i| self.files.get_mut(i)) {
                        entry.look.colour_norm.fixed = Some(fixed);
                    }
                    self.request_reprocess();
                }
                WorkerEvent::SnapshotSaved {
                    output_path,
                    width,
                    height,
                } => {
                    self.status_message = Some(format!(
                        "Saved snapshot ({width}×{height}) → {}",
                        output_path.display()
                    ));
                }
                WorkerEvent::PlaybackEof => {
                    self.frame_in_flight = false;
                    if self.is_playing && !self.pending_frames.is_empty() {
                        self.playback_eof_reached = true;
                    } else {
                        self.stop_playback();
                        if let Some(meta) = &self.metadata {
                            self.current_time_secs = meta.duration_ms / 1000.0;
                            self.current_frame_index = meta.frame_count;
                        }
                    }
                }
                WorkerEvent::PreviewError { message } => {
                    self.frame_in_flight = false;
                    self.stop_playback();
                    self.error_message = Some(message);
                }
                WorkerEvent::BatchFileStarted { index, input } => {
                    self.active_index = Some(index);
                    if let Some(entry) = self.files.get_mut(index) {
                        entry.status = FileStatus::Processing {
                            frames_done: 0,
                            total_frames: 0,
                            fps: 0.0,
                        };
                    }
                    if let Some(batch) = self.batch.as_mut() {
                        batch.active_file_num = batch.completed_files + 1;
                        batch.active_filename = input
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| input.to_string_lossy().into_owned());
                        batch.frames_done = 0;
                        batch.total_frames = 0;
                        batch.fps = 0.0;
                    }
                }
                WorkerEvent::BatchFileProgress { index, progress } => {
                    if let Some(entry) = self.files.get_mut(index) {
                        entry.status = FileStatus::Processing {
                            frames_done: progress.frames_processed,
                            total_frames: progress.total_frames,
                            fps: progress.fps,
                        };
                    }
                    if let Some(batch) = self.batch.as_mut() {
                        batch.frames_done = progress.frames_processed;
                        batch.total_frames = progress.total_frames;
                        batch.fps = progress.fps;
                    }
                    self.current_time_secs = progress.frame_time_secs;
                    self.current_frame_index = progress.frames_processed;

                    if let Some(pf) = progress.preview {
                        let img = ColorImage::from_rgba_unmultiplied(
                            [pf.width as usize, pf.height as usize],
                            &pf.rgba8,
                        );
                        match &mut self.processed_tex {
                            Some(tex) => tex.set(img, TextureOptions::LINEAR),
                            None => {
                                self.processed_tex = Some(ctx.load_texture(
                                    "preview_processed",
                                    img,
                                    TextureOptions::LINEAR,
                                ));
                            }
                        }
                    }
                }
                WorkerEvent::BatchFileFinished {
                    index,
                    result,
                    cancelled,
                } => {
                    if let Some(entry) = self.files.get_mut(index) {
                        if cancelled {
                            entry.status = FileStatus::Cancelled;
                        } else {
                            match result {
                                Ok(summary) => {
                                    entry.status = FileStatus::Done {
                                        elapsed_secs: summary.elapsed_secs,
                                    };
                                    entry.export_enabled = false;
                                }
                                Err(err) => {
                                    entry.status = FileStatus::Failed(err.clone());
                                    self.error_message = Some(format!(
                                        "Export failed for {}: {err}",
                                        entry.path.display()
                                    ));
                                }
                            }
                        }
                    }
                    if let Some(batch) = self.batch.as_mut() {
                        batch.completed_files += 1;
                    }
                }
                WorkerEvent::BatchFinished { cancelled } => {
                    if cancelled {
                        for entry in &mut self.files {
                            if matches!(entry.status, FileStatus::Queued) {
                                entry.status = FileStatus::Cancelled;
                            }
                        }
                    }
                    self.batch = None;
                    if let Some(idx) = self.active_index {
                        self.select_preview_index(idx);
                    }
                }
                WorkerEvent::DiveMatchesChecked { results } => {
                    for (path, status) in results {
                        if let Some(entry) = self.files.iter_mut().find(|f| f.path == path) {
                            entry.dive_match = status;
                        }
                    }
                }
                WorkerEvent::SubsurfaceSynced { result } => {
                    self.subsurface_syncing = false;
                    match result {
                        Ok(sync_res) => {
                            let count = sync_res.dive_count;
                            self.subsurface_error = None;
                            self.subsurface_status = Some(format!(
                                "Loaded {count} dive{}",
                                if count == 1 { "" } else { "s" }
                            ));
                            self.global_export.dive_overlay.dive_log_dir = Some(sync_res.repo_dir);
                            self.refresh_dive_matches();
                            self.request_reprocess();
                        }
                        Err(err) => {
                            self.subsurface_status = None;
                            self.subsurface_error = Some(err);
                        }
                    }
                }
            }
        }
    }

    fn drive_playback(&mut self, ctx: &egui::Context) {
        if !self.is_playing || self.batch.is_some() {
            return;
        }
        let now = Instant::now();
        let frame_dt = self.frame_duration();

        if let Some(due) = self.next_present_at {
            if now >= due {
                if let Some(frame) = self.pending_frames.pop_front() {
                    self.present_frame(ctx, frame);
                    let next_due = due + frame_dt;
                    // If the buffer ran dry on a slow keyframe, pace from `now + frame_dt`
                    // rather than `now` so we never burst back-to-back fast frames.
                    let scheduled = if next_due < now {
                        now + frame_dt
                    } else {
                        next_due
                    };
                    self.next_present_at = Some(scheduled);
                    ctx.request_repaint_after(scheduled.saturating_duration_since(now));
                } else if self.playback_eof_reached {
                    self.stop_playback();
                    if let Some(meta) = &self.metadata {
                        self.current_time_secs = meta.duration_ms / 1000.0;
                        self.current_frame_index = meta.frame_count;
                    }
                    return;
                }
            } else {
                ctx.request_repaint_after(due - now);
            }
        }

        if !self.frame_in_flight
            && !self.playback_eof_reached
            && self.pending_frames.len() < PREFETCH_BUFFER_FRAMES
        {
            self.frame_in_flight = true;
            let config = self.active_processing_config();
            self.worker.send(WorkerCommand::NextFrame {
                config,
                max_preview_size: self.viewport_size,
                streaming: true,
            });
        }
    }

    fn toggle_play(&mut self) {
        if self.metadata.is_none() || self.batch.is_some() {
            return;
        }
        if !self.is_playing {
            self.is_playing = true;
            self.playback_eof_reached = false;
            self.pending_frames.clear();
            let at_end = self
                .metadata
                .as_ref()
                .is_some_and(|m| self.current_time_secs >= (m.duration_ms / 1000.0) - 0.05);
            if at_end {
                self.next_present_at = None;
                self.frame_in_flight = true;
                let config = self.active_processing_config();
                self.worker.send(WorkerCommand::Seek {
                    time_secs: 0.0,
                    config,
                    max_preview_size: self.viewport_size,
                });
            } else {
                self.next_present_at = Some(Instant::now() + self.frame_duration());
            }
        } else {
            let had_buffered = !self.pending_frames.is_empty();
            self.stop_playback();
            if had_buffered {
                // Re-sync the decoder to the frame currently shown on screen so tweaking sliders
                // while paused reprocesses this exact frame.
                self.frame_in_flight = true;
                let config = self.active_processing_config();
                self.worker.send(WorkerCommand::Seek {
                    time_secs: self.current_time_secs,
                    config,
                    max_preview_size: self.viewport_size,
                });
            }
        }
    }
}

impl eframe::App for ReefShaderApp {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        let clip_looks: HashMap<PathBuf, ClipLook> = self
            .files
            .iter()
            .filter(|f| !f.look.is_default())
            .map(|f| (f.path.clone(), f.look.clone()))
            .collect();
        let state = PersistedState {
            opened_files: self.files.iter().map(|f| f.path.clone()).collect(),
            output_dir: self.output_dir.clone(),
            global_export: self.global_export.clone(),
            clip_looks,
            subsurface_email: self.subsurface_email.clone(),
            subsurface_has_saved_password: self.subsurface_has_saved_password,
            preview_mode: self.preview_mode,
            split_position: self.split_position,
        };
        if let Ok(json) = serde_json::to_string(&state) {
            storage.set_string(STORAGE_KEY, json);
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.handle_worker_events(&ctx);

        // Handle drag-and-drop video files/folders
        if self.batch.is_none() {
            let dropped: Vec<PathBuf> = ctx.input(|i| {
                i.raw
                    .dropped_files
                    .iter()
                    .map(|f| f.path().to_path_buf())
                    .filter(|p| !p.as_os_str().is_empty())
                    .collect()
            });
            if !dropped.is_empty() {
                self.add_paths(dropped);
            }
        }

        // Keyboard shortcuts when no text box is focused
        let wants_kb = ctx.egui_wants_keyboard_input();
        let mut peek_original = false;
        if !wants_kb && self.batch.is_none() {
            if ctx.input(|i| i.key_pressed(egui::Key::Space)) {
                self.toggle_play();
            }
            if ctx.input(|i| i.key_pressed(egui::Key::ArrowLeft)) && self.metadata.is_some() {
                self.stop_playback();
                self.frame_in_flight = true;
                let config = self.active_processing_config();
                self.worker.send(WorkerCommand::StepFrame {
                    delta: -1,
                    config,
                    max_preview_size: self.viewport_size,
                });
            }
            if ctx.input(|i| i.key_pressed(egui::Key::ArrowRight)) && self.metadata.is_some() {
                self.stop_playback();
                self.frame_in_flight = true;
                let config = self.active_processing_config();
                self.worker.send(WorkerCommand::StepFrame {
                    delta: 1,
                    config,
                    max_preview_size: self.viewport_size,
                });
            }
            peek_original = ctx.input(|i| i.key_down(egui::Key::Backslash));
        }

        let is_exporting = self.batch.is_some();

        // Left Panel: Input Files + Media Info
        let file_actions = egui::Panel::left("file_panel")
            .resizable(true)
            .default_size(270.0)
            .min_size(210.0)
            .show(ui, |ui| {
                file_panel::show_file_panel(
                    ui,
                    &mut self.files,
                    self.active_index,
                    self.metadata.as_ref(),
                    self.colour_backend,
                    self.lens_profile_name.as_deref(),
                    is_exporting,
                )
            })
            .inner;

        // Right Panel: Clip Settings + Global Export Settings
        let checked_count = self.files.iter().filter(|f| f.export_enabled).count();
        let active_look = self
            .active_index
            .and_then(|idx| self.files.get_mut(idx))
            .map(|f| &mut f.look);
        let prev_subsurface_email = self.subsurface_email.clone();
        let config_actions = egui::Panel::right("config_panel")
            .resizable(true)
            .default_size(330.0)
            .min_size(260.0)
            .show(ui, |ui| {
                config_panel::show_config_panel(
                    ui,
                    active_look,
                    &mut self.global_export,
                    SubsurfaceCloudState {
                        email: &mut self.subsurface_email,
                        password: &mut self.subsurface_password,
                        has_saved_password: self.subsurface_has_saved_password,
                        syncing: self.subsurface_syncing,
                        status: self.subsurface_status.as_deref(),
                        error: self.subsurface_error.as_deref(),
                    },
                    &self.available_encoders,
                    &self.available_fonts,
                    self.metadata.as_ref().map(|m| m.detected_colour_profile),
                    self.last_colour_params,
                    self.last_exposure_gain,
                    checked_count,
                    is_exporting,
                )
            })
            .inner;
        if self.subsurface_email != prev_subsurface_email {
            self.subsurface_has_saved_password = false;
        }

        // Center Panel: Preview Viewport + Transport + Export Bar
        let batch_view = self.batch.as_ref().map(|b| BatchProgressView {
            active_file_num: b.active_file_num,
            total_files: b.total_files,
            active_filename: b.active_filename.clone(),
            frames_done: b.frames_done,
            total_frames: b.total_frames,
            fps: b.fps,
        });

        let mut active_crop = self
            .active_index
            .and_then(|idx| self.files.get(idx))
            .map(|f| f.look.crop);

        let preview_actions = egui::CentralPanel::default()
            .show(ui, |ui| {
                let overlay_layer = self
                    .overlay_tex
                    .as_ref()
                    .zip(self.overlay_norm_rect);
                preview_panel::show_preview_panel(
                    ui,
                    &self.files,
                    self.active_index,
                    self.metadata.as_ref(),
                    self.processed_tex.as_ref(),
                    self.original_tex.as_ref(),
                    self.processed_desat_tex.as_ref(),
                    self.original_desat_tex.as_ref(),
                    overlay_layer,
                    &mut self.preview_mode,
                    &mut self.split_position,
                    active_crop.as_mut(),
                    self.global_export.output.aspect_ratio,
                    peek_original,
                    self.is_playing,
                    self.current_time_secs,
                    self.current_frame_index,
                    self.last_process_ms,
                    self.last_frame_dims,
                    self.global_export.output.side_by_side,
                    self.error_message.as_deref(),
                    self.status_message.as_deref(),
                    &mut self.output_dir,
                    is_exporting,
                    batch_view.as_ref(),
                )
            })
            .inner;

        if preview_actions.crop_changed {
            if let (Some(idx), Some(crop)) = (self.active_index, active_crop) {
                if let Some(entry) = self.files.get_mut(idx) {
                    entry.look.crop = crop;
                }
            }
        }

        self.viewport_size = preview_actions.viewport_size;

        // Apply actions from panels
        if !file_actions.add_paths.is_empty() {
            self.add_paths(file_actions.add_paths);
        }
        if file_actions.remove_active {
            self.remove_active_file();
        }
        if file_actions.remove_checked {
            self.remove_checked_files();
        }
        if let Some(idx) = file_actions.select_preview_index {
            if self.active_index != Some(idx) {
                self.select_preview_index(idx);
            }
        }
        if preview_actions.dismiss_error {
            self.error_message = None;
        }
        if preview_actions.dismiss_status {
            self.status_message = None;
        }
        if preview_actions.disable_gyroflow {
            if let Some(entry) = self.active_index.and_then(|i| self.files.get_mut(i)) {
                entry.look.gyroflow.enabled = false;
            }
            self.request_reprocess();
        } else if config_actions.analyze_current_frame {
            if self.active_index.is_some() && !is_exporting {
                self.error_message = None;
                let config = self.active_processing_config();
                self.worker.send(WorkerCommand::AnalyzeCurrentFrame {
                    config,
                    max_preview_size: self.viewport_size,
                });
            }
        } else if config_actions.preview_changed
            || (preview_actions.crop_changed && self.global_export.dive_overlay.enabled)
        {
            self.request_reprocess();
        }
        if config_actions.load_dives && !self.subsurface_syncing && !is_exporting {
            self.subsurface_error = None;
            let resolved_password = if !self.subsurface_password.is_empty() {
                match save_subsurface_password(&self.subsurface_email, &self.subsurface_password) {
                    Ok(()) => {
                        self.subsurface_has_saved_password = true;
                    }
                    Err(err) => {
                        log::warn!("{err}");
                        self.error_message = Some(err);
                    }
                }
                Some(self.subsurface_password.clone())
            } else if self.subsurface_has_saved_password {
                match load_subsurface_password(&self.subsurface_email) {
                    Ok(Some(pw)) => {
                        self.subsurface_password = pw.clone();
                        Some(pw)
                    }
                    Ok(None) => {
                        self.subsurface_has_saved_password = false;
                        self.subsurface_error = Some(
                            "No saved password found in OS keychain; please enter your password."
                                .to_string(),
                        );
                        None
                    }
                    Err(err) => {
                        self.subsurface_error = Some(err);
                        None
                    }
                }
            } else {
                self.subsurface_error =
                    Some("Please enter your Subsurface Cloud password.".to_string());
                None
            };

            if let Some(password) = resolved_password {
                self.subsurface_syncing = true;
                self.subsurface_status = Some("Syncing Subsurface Cloud…".to_string());
                self.worker.send(WorkerCommand::SyncSubsurfaceCloud {
                    email: self.subsurface_email.clone(),
                    password,
                });
            }
        }
        if config_actions.apply_look_to_checked {
            if let Some(src_look) = self
                .active_index
                .and_then(|i| self.files.get(i))
                .map(|f| f.look.clone())
            {
                let mut count = 0usize;
                for entry in &mut self.files {
                    if entry.export_enabled {
                        entry.look = src_look.clone();
                        count += 1;
                    }
                }
                self.status_message = Some(format!(
                    "Applied clip settings to {count} checked clip{}.",
                    if count == 1 { "" } else { "s" }
                ));
            }
        }
        if let Some(output_path) = preview_actions.save_snapshot {
            if let Some(input_path) = self
                .active_index
                .and_then(|idx| self.files.get(idx))
                .map(|f| f.path.clone())
            {
                self.stop_playback();
                self.error_message = None;
                self.status_message = Some("Exporting full-resolution snapshot…".to_string());
                let config = self.active_processing_config();
                self.worker.send(WorkerCommand::SaveSnapshot {
                    path: input_path,
                    time_secs: self.current_time_secs,
                    output_path,
                    config,
                });
            }
        }
        if preview_actions.toggle_play {
            self.toggle_play();
        }
        if let Some(seek_secs) = preview_actions.seek_to_secs {
            self.stop_playback();
            self.current_time_secs = seek_secs;
            self.frame_in_flight = true;
            let config = self.active_processing_config();
            self.worker.send(WorkerCommand::Seek {
                time_secs: seek_secs,
                config,
                max_preview_size: self.viewport_size,
            });
        }
        if let Some(delta) = preview_actions.step_delta {
            self.stop_playback();
            self.frame_in_flight = true;
            let config = self.active_processing_config();
            self.worker.send(WorkerCommand::StepFrame {
                delta,
                config,
                max_preview_size: self.viewport_size,
            });
        }
        if preview_actions.start_batch {
            self.start_batch_export();
        }
        if preview_actions.cancel_batch {
            if let Some(batch) = &self.batch {
                batch.cancel.store(true, Ordering::Relaxed);
            }
        }

        if self.last_dive_match_key.as_ref() != Some(&self.dive_match_key()) {
            self.refresh_dive_matches();
        }

        self.drive_playback(&ctx);
    }
}

fn desaturate_rgba8(rgba: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; rgba.len()];
    for (dst, px) in out.chunks_exact_mut(4).zip(rgba.chunks_exact(4)) {
        // Rec. 709 luma approximation: 0.2126 R + 0.7152 G + 0.0722 B
        let luma = ((54u32 * u32::from(px[0])
            + 183u32 * u32::from(px[1])
            + 19u32 * u32::from(px[2]))
            >> 8) as u8;
        dst[0] = luma;
        dst[1] = luma;
        dst[2] = luma;
        dst[3] = px[3];
    }
    out
}
