mod config_panel;
mod file_panel;
mod preview_panel;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use egui::{ColorImage, TextureHandle, TextureOptions};
use reefshader_core::colour::ColourBackend;
use reefshader_core::config::ProcessingConfig;
use reefshader_core::video::{EncoderInfo, VideoMetadata, available_encoders};

use crate::state::{
    FileEntry, FileStatus, PersistedState, PreviewMode, STORAGE_KEY, collect_videos_in_dir,
    common_path_prefix, is_supported_video, resolve_output_path,
};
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

    files: Vec<FileEntry>,
    active_index: Option<usize>,
    output_dir: String,
    config: ProcessingConfig,
    preview_mode: PreviewMode,
    split_position: f32,
    advanced_options: bool,

    metadata: Option<VideoMetadata>,
    colour_backend: Option<ColourBackend>,
    lens_profile_name: Option<String>,
    processed_tex: Option<TextureHandle>,
    original_tex: Option<TextureHandle>,
    last_process_ms: Option<f64>,
    last_frame_dims: Option<(u32, u32)>,
    viewport_size: (u32, u32),

    is_playing: bool,
    frame_in_flight: bool,
    next_frame_at: Option<Instant>,
    current_time_secs: f64,
    current_frame_index: usize,

    error_message: Option<String>,
    batch: Option<BatchRuntime>,
}

impl ReefShaderApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let persisted: PersistedState = cc
            .storage
            .and_then(|s| s.get_string(STORAGE_KEY))
            .and_then(|json| serde_json::from_str(&json).ok())
            .unwrap_or_default();

        let files: Vec<FileEntry> = persisted
            .opened_files
            .into_iter()
            .filter(|p| p.is_file())
            .map(FileEntry::new)
            .collect();

        let worker = WorkerHandle::spawn(cc.egui_ctx.clone());
        let encoders = available_encoders();

        let mut app = Self {
            worker,
            available_encoders: encoders,
            files,
            active_index: None,
            output_dir: persisted.output_dir,
            config: persisted.config,
            preview_mode: persisted.preview_mode,
            split_position: persisted.split_position.clamp(0.02, 0.98),
            advanced_options: persisted.advanced_options,
            metadata: None,
            colour_backend: None,
            lens_profile_name: None,
            processed_tex: None,
            original_tex: None,
            last_process_ms: None,
            last_frame_dims: None,
            viewport_size: (1280, 720),
            is_playing: false,
            frame_in_flight: false,
            next_frame_at: None,
            current_time_secs: 0.0,
            current_frame_index: 0,
            error_message: None,
            batch: None,
        };

        if !app.files.is_empty() {
            app.select_preview_index(0);
        }

        app
    }

    fn add_paths(&mut self, incoming: Vec<PathBuf>) {
        let was_empty = self.files.is_empty();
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
                    self.files.push(FileEntry::new(video));
                }
            }
        }
        if was_empty && !self.files.is_empty() {
            self.select_preview_index(0);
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
        self.is_playing = false;
        self.next_frame_at = None;
        if self.files.is_empty() {
            self.active_index = None;
            self.metadata = None;
            self.lens_profile_name = None;
            self.processed_tex = None;
            self.original_tex = None;
            self.last_process_ms = None;
            self.last_frame_dims = None;
            self.current_time_secs = 0.0;
            self.current_frame_index = 0;
            self.worker.send(WorkerCommand::UnloadVideo);
        } else {
            let next_idx = idx.min(self.files.len() - 1);
            self.select_preview_index(next_idx);
        }
    }

    fn select_preview_index(&mut self, idx: usize) {
        let Some(entry) = self.files.get(idx) else {
            return;
        };
        self.active_index = Some(idx);
        self.is_playing = false;
        self.next_frame_at = None;
        self.error_message = None;
        self.lens_profile_name = None;
        self.current_time_secs = 0.0;
        self.current_frame_index = 0;
        self.frame_in_flight = true;
        self.worker.send(WorkerCommand::LoadVideo {
            path: entry.path.clone(),
            config: self.config.clone(),
            max_preview_size: self.viewport_size,
        });
    }

    fn request_reprocess(&mut self) {
        if self.active_index.is_none() || self.batch.is_some() {
            return;
        }
        self.error_message = None;
        self.frame_in_flight = true;
        self.worker.send(WorkerCommand::ReprocessCurrent {
            config: self.config.clone(),
            max_preview_size: self.viewport_size,
        });
    }

    fn start_batch_export(&mut self) {
        self.is_playing = false;
        self.next_frame_at = None;
        self.error_message = None;

        let all_paths: Vec<PathBuf> = self.files.iter().map(|f| f.path.clone()).collect();
        let prefix = common_path_prefix(&all_paths);

        let mut jobs = Vec::new();
        for (idx, entry) in self.files.iter_mut().enumerate() {
            if entry.export_enabled {
                entry.status = FileStatus::Queued;
                let out = resolve_output_path(&entry.path, &prefix, &self.output_dir);
                jobs.push((idx, entry.path.clone(), out));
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

        self.worker.send(WorkerCommand::StartBatch {
            jobs,
            config: self.config.clone(),
            cancel,
        });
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
                    self.current_time_secs = frame.frame_time_secs;
                    self.current_frame_index = frame.frame_index;
                    self.last_process_ms = Some(frame.process_ms);
                    self.last_frame_dims = Some((frame.width, frame.height));
                    if frame.lens_profile_name.is_some() {
                        self.lens_profile_name = frame.lens_profile_name;
                    }

                    let proc_img = ColorImage::from_rgba_unmultiplied(
                        [frame.width as usize, frame.height as usize],
                        &frame.processed_rgba8,
                    );
                    let orig_img = ColorImage::from_rgba_unmultiplied(
                        [frame.width as usize, frame.height as usize],
                        &frame.original_rgba8,
                    );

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

                    if self.is_playing {
                        if let Some(meta) = &self.metadata {
                            let frame_dt = Duration::from_secs_f64(1.0 / meta.fps.max(1.0));
                            self.next_frame_at = Some(Instant::now() + frame_dt);
                        }
                    }
                }
                WorkerEvent::PlaybackEof => {
                    self.frame_in_flight = false;
                    self.is_playing = false;
                    self.next_frame_at = None;
                    if let Some(meta) = &self.metadata {
                        self.current_time_secs = meta.duration_ms / 1000.0;
                        self.current_frame_index = meta.frame_count;
                    }
                }
                WorkerEvent::PreviewError { message } => {
                    self.frame_in_flight = false;
                    self.is_playing = false;
                    self.next_frame_at = None;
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
            }
        }
    }

    fn drive_playback(&mut self, ctx: &egui::Context) {
        if !self.is_playing || self.batch.is_some() || self.frame_in_flight {
            return;
        }
        let now = Instant::now();
        if let Some(due) = self.next_frame_at {
            if now < due {
                ctx.request_repaint_after(due - now);
                return;
            }
        }
        self.frame_in_flight = true;
        self.worker.send(WorkerCommand::NextFrame {
            config: self.config.clone(),
            max_preview_size: self.viewport_size,
            streaming: true,
        });
    }

    fn toggle_play(&mut self) {
        if self.metadata.is_none() || self.batch.is_some() {
            return;
        }
        self.is_playing = !self.is_playing;
        if self.is_playing {
            let at_end = self
                .metadata
                .as_ref()
                .is_some_and(|m| self.current_time_secs >= (m.duration_ms / 1000.0) - 0.05);
            if at_end {
                self.frame_in_flight = true;
                self.worker.send(WorkerCommand::Seek {
                    time_secs: 0.0,
                    config: self.config.clone(),
                    max_preview_size: self.viewport_size,
                });
            } else {
                self.next_frame_at = Some(Instant::now());
            }
        } else {
            self.next_frame_at = None;
        }
    }
}

impl eframe::App for ReefShaderApp {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        let state = PersistedState {
            opened_files: self.files.iter().map(|f| f.path.clone()).collect(),
            output_dir: self.output_dir.clone(),
            config: self.config.clone(),
            preview_mode: self.preview_mode,
            split_position: self.split_position,
            advanced_options: self.advanced_options,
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
                self.is_playing = false;
                self.frame_in_flight = true;
                self.worker.send(WorkerCommand::StepFrame {
                    delta: -1,
                    config: self.config.clone(),
                    max_preview_size: self.viewport_size,
                });
            }
            if ctx.input(|i| i.key_pressed(egui::Key::ArrowRight)) && self.metadata.is_some() {
                self.is_playing = false;
                self.frame_in_flight = true;
                self.worker.send(WorkerCommand::StepFrame {
                    delta: 1,
                    config: self.config.clone(),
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

        // Right Panel: Processing & Encode Settings
        let config_changed = egui::Panel::right("config_panel")
            .resizable(true)
            .default_size(330.0)
            .min_size(260.0)
            .show(ui, |ui| {
                config_panel::show_config_panel(
                    ui,
                    &mut self.config,
                    &self.available_encoders,
                    &mut self.advanced_options,
                    is_exporting,
                )
            })
            .inner;

        // Center Panel: Preview Viewport + Transport + Export Bar
        let batch_view = self.batch.as_ref().map(|b| BatchProgressView {
            active_file_num: b.active_file_num,
            total_files: b.total_files,
            active_filename: b.active_filename.clone(),
            frames_done: b.frames_done,
            total_frames: b.total_frames,
            fps: b.fps,
        });

        let preview_actions = egui::CentralPanel::default()
            .show(ui, |ui| {
                preview_panel::show_preview_panel(
                    ui,
                    &self.files,
                    self.active_index,
                    self.metadata.as_ref(),
                    self.processed_tex.as_ref(),
                    self.original_tex.as_ref(),
                    &mut self.preview_mode,
                    &mut self.split_position,
                    peek_original,
                    self.is_playing,
                    self.current_time_secs,
                    self.current_frame_index,
                    self.last_process_ms,
                    self.last_frame_dims,
                    self.error_message.as_deref(),
                    &mut self.output_dir,
                    is_exporting,
                    batch_view.as_ref(),
                )
            })
            .inner;

        self.viewport_size = preview_actions.viewport_size;

        // Apply actions from panels
        if !file_actions.add_paths.is_empty() {
            self.add_paths(file_actions.add_paths);
        }
        if file_actions.remove_active {
            self.remove_active_file();
        }
        if let Some(idx) = file_actions.select_preview_index {
            if self.active_index != Some(idx) {
                self.select_preview_index(idx);
            }
        }
        if preview_actions.dismiss_error {
            self.error_message = None;
        }
        if preview_actions.disable_gyroflow {
            self.config.gyroflow.enabled = false;
            self.request_reprocess();
        } else if config_changed {
            self.request_reprocess();
        }
        if preview_actions.toggle_play {
            self.toggle_play();
        }
        if let Some(seek_secs) = preview_actions.seek_to_secs {
            self.is_playing = false;
            self.next_frame_at = None;
            self.current_time_secs = seek_secs;
            self.frame_in_flight = true;
            self.worker.send(WorkerCommand::Seek {
                time_secs: seek_secs,
                config: self.config.clone(),
                max_preview_size: self.viewport_size,
            });
        }
        if let Some(delta) = preview_actions.step_delta {
            self.is_playing = false;
            self.next_frame_at = None;
            self.frame_in_flight = true;
            self.worker.send(WorkerCommand::StepFrame {
                delta,
                config: self.config.clone(),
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

        self.drive_playback(&ctx);
    }
}
