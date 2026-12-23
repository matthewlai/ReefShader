use std::path::PathBuf;

use egui::{Color32, Pos2, Rect, RichText, Sense, Stroke, TextureHandle, Ui, Vec2};
use reefshader_core::video::VideoMetadata;

use crate::state::{FileEntry, FileStatus, PreviewMode, common_path_prefix, format_duration, resolve_output_path};

pub struct PreviewPanelActions {
    pub toggle_play: bool,
    pub seek_to_secs: Option<f64>,
    pub step_delta: Option<i32>,
    pub dismiss_error: bool,
    pub dismiss_status: bool,
    pub disable_gyroflow: bool,
    pub save_snapshot: Option<PathBuf>,
    pub start_batch: bool,
    pub cancel_batch: bool,
    pub viewport_size: (u32, u32),
}

impl Default for PreviewPanelActions {
    fn default() -> Self {
        Self {
            toggle_play: false,
            seek_to_secs: None,
            step_delta: None,
            dismiss_error: false,
            dismiss_status: false,
            disable_gyroflow: false,
            save_snapshot: None,
            start_batch: false,
            cancel_batch: false,
            viewport_size: (1280, 720),
        }
    }
}

pub struct BatchProgressView {
    pub active_file_num: usize,
    pub total_files: usize,
    pub active_filename: String,
    pub frames_done: usize,
    pub total_frames: usize,
    pub fps: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn show_preview_panel(
    ui: &mut Ui,
    files: &[FileEntry],
    active_index: Option<usize>,
    metadata: Option<&VideoMetadata>,
    processed_tex: Option<&TextureHandle>,
    original_tex: Option<&TextureHandle>,
    preview_mode: &mut PreviewMode,
    split_position: &mut f32,
    peek_original: bool,
    is_playing: bool,
    current_time_secs: f64,
    current_frame_index: usize,
    last_process_ms: Option<f64>,
    last_frame_dims: Option<(u32, u32)>,
    side_by_side_export: bool,
    error_message: Option<&str>,
    status_message: Option<&str>,
    output_dir: &mut String,
    is_exporting: bool,
    batch_progress: Option<&BatchProgressView>,
) -> PreviewPanelActions {
    let mut actions = PreviewPanelActions::default();

    // Header bar: active filename + compare mode segmented control + timing
    ui.horizontal(|ui| {
        if let Some(idx) = active_index {
            if let Some(entry) = files.get(idx) {
                let name = entry
                    .path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| entry.path.to_string_lossy().into_owned());
                ui.label(RichText::new(name).strong())
                    .on_hover_text(entry.path.to_string_lossy().as_ref());
            }
        } else {
            ui.label(RichText::new("No video selected").weak());
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add_enabled_ui(!is_exporting, |ui| {
                let has_video = metadata.is_some();
                if ui
                    .add_enabled(has_video, egui::Button::new("Snapshot…"))
                    .on_hover_text(if side_by_side_export {
                        "Save full-resolution side-by-side JPEG snapshot of current frame"
                    } else {
                        "Save full-resolution processed JPEG snapshot of current frame"
                    })
                    .clicked()
                {
                    let stem = active_index
                        .and_then(|idx| files.get(idx))
                        .and_then(|f| f.path.file_stem())
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "snapshot".to_string());
                    let suffix = if side_by_side_export { "_sbs" } else { "" };
                    let default_name = format!("{stem}_frame_{current_frame_index:05}{suffix}.jpg");
                    if let Some(save_path) = rfd::FileDialog::new()
                        .set_title("Save Full-Resolution Snapshot")
                        .set_file_name(default_name)
                        .add_filter("JPEG Image", &["jpg", "jpeg"])
                        .save_file()
                    {
                        actions.save_snapshot = Some(save_path);
                    }
                }
                ui.separator();
                ui.selectable_value(preview_mode, PreviewMode::SplitWipe, "Split Wipe");
                ui.selectable_value(preview_mode, PreviewMode::Original, "Original");
                ui.selectable_value(preview_mode, PreviewMode::Processed, "Processed");
            });

            if let (Some(ms), Some((w, h))) = (last_process_ms, last_frame_dims) {
                ui.separator();
                ui.label(
                    RichText::new(format!("{ms:.1} ms · {w}×{h}"))
                        .small()
                        .monospace()
                        .weak(),
                );
            }
        });
    });

    // Error banner
    if let Some(err) = error_message {
        // Status banner (e.g. snapshot saved)
    if let Some(status) = status_message {
        ui.add_space(4.0);
        egui::Frame::new()
            .fill(Color32::from_rgb(24, 60, 38))
            .stroke(Stroke::new(1.0, Color32::from_rgb(75, 175, 110)))
            .corner_radius(4.0)
            .inner_margin(8.0)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(status)
                            .color(Color32::from_rgb(210, 250, 220))
                            .small(),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Dismiss").clicked() {
                            actions.dismiss_status = true;
                        }
                    });
                });
            });
    }

    ui.add_space(4.0);
        egui::Frame::new()
            .fill(Color32::from_rgb(75, 24, 24))
            .stroke(Stroke::new(1.0, Color32::from_rgb(200, 75, 75)))
            .corner_radius(4.0)
            .inner_margin(8.0)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(err)
                            .color(Color32::from_rgb(255, 210, 210))
                            .small(),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Dismiss").clicked() {
                            actions.dismiss_error = true;
                        }
                        if err.contains("IMU") || err.contains("gyro") || err.contains("Gyroflow") {
                            if ui.small_button("Disable Gyroflow").clicked() {
                                actions.disable_gyroflow = true;
                                actions.dismiss_error = true;
                            }
                        }
                    });
                });
            });
    }

    // Status banner (e.g. snapshot saved)
    if let Some(status) = status_message {
        ui.add_space(4.0);
        egui::Frame::new()
            .fill(Color32::from_rgb(24, 60, 38))
            .stroke(Stroke::new(1.0, Color32::from_rgb(75, 175, 110)))
            .corner_radius(4.0)
            .inner_margin(8.0)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(status)
                            .color(Color32::from_rgb(210, 250, 220))
                            .small(),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Dismiss").clicked() {
                            actions.dismiss_status = true;
                        }
                    });
                });
            });
    }

    ui.add_space(4.0);

    // Reserve space for transport + export bar at the bottom
    let bottom_controls_height = if is_exporting { 120.0 } else { 95.0 };
    let viewport_height = (ui.available_height() - bottom_controls_height).max(200.0);
    let viewport_width = ui.available_width().max(200.0);

    actions.viewport_size = (
        (viewport_width.round() as u32).clamp(320, 1920),
        (viewport_height.round() as u32).clamp(240, 1080),
    );

    let (vp_rect, vp_resp) = ui.allocate_exact_size(
        Vec2::new(viewport_width, viewport_height),
        Sense::click_and_drag(),
    );

    let painter = ui.painter_at(vp_rect);
    painter.rect_filled(vp_rect, 4.0, Color32::from_rgb(16, 18, 22));

    let effective_mode = if is_exporting {
        PreviewMode::Processed
    } else if peek_original {
        PreviewMode::Original
    } else {
        *preview_mode
    };

    if let Some(proc_tex) = processed_tex {
        let tex_size = proc_tex.resolution_vec2();
        let img_rect = fit_aspect_rect(vp_rect, tex_size);

        match effective_mode {
            PreviewMode::Processed => {
                painter.image(
                    proc_tex.id(),
                    img_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            PreviewMode::Original => {
                let tex = original_tex.unwrap_or(proc_tex);
                painter.image(
                    tex.id(),
                    img_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
                draw_corner_badge(&painter, img_rect.left_top() + Vec2::new(8.0, 8.0), "Original");
            }
            PreviewMode::SplitWipe => {
                if (vp_resp.dragged() || vp_resp.clicked()) && img_rect.width() > 1.0 {
                    if let Some(pos) = vp_resp.interact_pointer_pos() {
                        *split_position =
                            ((pos.x - img_rect.left()) / img_rect.width()).clamp(0.02, 0.98);
                    }
                }
                let split_x = img_rect.left() + img_rect.width() * *split_position;
                let left_rect = Rect::from_min_max(
                    img_rect.left_top(),
                    Pos2::new(split_x, img_rect.bottom()),
                );
                let right_rect = Rect::from_min_max(
                    Pos2::new(split_x, img_rect.top()),
                    img_rect.right_bottom(),
                );

                let orig = original_tex.unwrap_or(proc_tex);
                painter.image(
                    orig.id(),
                    left_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(*split_position, 1.0)),
                    Color32::WHITE,
                );
                painter.image(
                    proc_tex.id(),
                    right_rect,
                    Rect::from_min_max(Pos2::new(*split_position, 0.0), Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );

                // Divider line + handle
                painter.line_segment(
                    [
                        Pos2::new(split_x, img_rect.top()),
                        Pos2::new(split_x, img_rect.bottom()),
                    ],
                    Stroke::new(2.0, Color32::WHITE),
                );
                let handle_center = Pos2::new(split_x, img_rect.center().y);
                painter.circle_filled(handle_center, 11.0, Color32::from_rgba_unmultiplied(20, 24, 30, 210));
                painter.circle_stroke(handle_center, 11.0, Stroke::new(1.5, Color32::WHITE));
                painter.text(
                    handle_center,
                    egui::Align2::CENTER_CENTER,
                    "↔",
                    egui::FontId::proportional(13.0),
                    Color32::WHITE,
                );

                draw_corner_badge(&painter, img_rect.left_top() + Vec2::new(8.0, 8.0), "Original");
                draw_corner_badge_right(
                    &painter,
                    img_rect.right_top() + Vec2::new(-8.0, 8.0),
                    "Processed",
                );
            }
        }
    } else {
        painter.text(
            vp_rect.center(),
            egui::Align2::CENTER_CENTER,
            "Drop underwater video files here or click Add Files…",
            egui::FontId::proportional(15.0),
            Color32::from_gray(140),
        );
    }

    ui.add_space(6.0);

    // Transport bar
    let has_video = metadata.is_some();
    let duration_secs = metadata
        .map(|m| (m.duration_ms / 1000.0).max(0.001))
        .unwrap_or(1.0);
    let total_frames = metadata.map(|m| m.frame_count).unwrap_or(0);

    ui.add_enabled_ui(has_video && !is_exporting, |ui| {
        ui.horizontal(|ui| {
            if ui
                .button("⏮")
                .on_hover_text("Previous frame (Left Arrow)")
                .clicked()
            {
                actions.step_delta = Some(-1);
            }

            let play_label = if is_playing { "⏸" } else { "▶" };
            if ui
                .button(play_label)
                .on_hover_text("Play / Pause (Space)")
                .clicked()
            {
                actions.toggle_play = true;
            }

            if ui
                .button("⏭")
                .on_hover_text("Next frame (Right Arrow)")
                .clicked()
            {
                actions.step_delta = Some(1);
            }

            let mut slider_time = current_time_secs.clamp(0.0, duration_secs);
            let time_text = format!(
                "{} / {}",
                format_duration(slider_time, Some(duration_secs)),
                format_duration(duration_secs, Some(duration_secs))
            );
            let frame_text = format!("Frame {current_frame_index}/{total_frames}");

            let slider_width = (ui.available_width() - 280.0).max(80.0);
            ui.spacing_mut().slider_width = slider_width;
            let resp = ui.add(
                egui::Slider::new(&mut slider_time, 0.0..=duration_secs)
                    .show_value(false)
                    .trailing_fill(true),
            );
            if resp.changed() {
                actions.seek_to_secs = Some(slider_time);
            }

            ui.label(RichText::new(time_text).monospace().small());
            ui.label(RichText::new(frame_text).monospace().small().weak());
        });
    });

    ui.separator();

    // Output path + Process / Cancel bar
    let queued_count = files.iter().filter(|f| f.export_enabled).count();
    let paths: Vec<PathBuf> = files.iter().map(|f| f.path.clone()).collect();
    let prefix = common_path_prefix(&paths);

    ui.horizontal(|ui| {
        ui.label("Output dir:");
        ui.add_enabled_ui(!is_exporting, |ui| {
            let text_width = (ui.available_width() - 250.0).max(120.0);
            ui.add_sized(
                Vec2::new(text_width, 22.0),
                egui::TextEdit::singleline(output_dir).hint_text("processed/ or /abs/path"),
            );
            if ui.button("Browse…").clicked() {
                if let Some(dir) = rfd::FileDialog::new()
                    .set_title("Choose Output Directory")
                    .pick_folder()
                {
                    *output_dir = dir.to_string_lossy().into_owned();
                }
            }
        });

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if is_exporting {
                let cancel_btn = egui::Button::new(
                    RichText::new("Cancel Processing").color(Color32::WHITE),
                )
                .fill(Color32::from_rgb(175, 50, 50));
                if ui.add(cancel_btn).clicked() {
                    actions.cancel_batch = true;
                }
            } else {
                let can_start = queued_count > 0 && !output_dir.trim().is_empty();
                let label = format!("Process Queued ({queued_count})");
                let process_btn = egui::Button::new(RichText::new(label).strong())
                    .fill(if can_start {
                        Color32::from_rgb(35, 115, 185)
                    } else {
                        Color32::from_gray(55)
                    });
                if ui.add_enabled(can_start, process_btn).clicked() {
                    actions.start_batch = true;
                }
            }
        });
    });

    // Resolved output path preview or live batch progress bar
    if let Some(bp) = batch_progress {
        let frac = if bp.total_frames > 0 {
            (bp.frames_done as f32 / bp.total_frames as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let remaining_frames = bp.total_frames.saturating_sub(bp.frames_done);
        let eta_text = if bp.fps > 0.1 {
            format_duration(remaining_frames as f64 / bp.fps, None)
        } else {
            "--:--".to_string()
        };
        let bar_text = format!(
            "File {}/{}: {} — {}/{} frames ({:.1} fps, ETA {})",
            bp.active_file_num,
            bp.total_files,
            bp.active_filename,
            bp.frames_done,
            bp.total_frames,
            bp.fps,
            eta_text
        );
        ui.add(
            egui::ProgressBar::new(frac)
                .text(bar_text)
                .animate(true),
        );
    } else if let Some(idx) = active_index {
        if let Some(entry) = files.get(idx) {
            let resolved = resolve_output_path(&entry.path, &prefix, output_dir);
            let done_summary = match &entry.status {
                FileStatus::Done { elapsed_secs } => {
                    format!("  (Last export finished in {elapsed_secs:.1}s)")
                }
                _ => String::new(),
            };
            ui.label(
                RichText::new(format!("→ {}{done_summary}", resolved.display()))
                    .small()
                    .weak(),
            );
        }
    }

    actions
}

fn fit_aspect_rect(container: Rect, content_size: Vec2) -> Rect {
    if content_size.x <= 0.0 || content_size.y <= 0.0 {
        return container;
    }
    let scale = (container.width() / content_size.x).min(container.height() / content_size.y);
    let size = content_size * scale;
    Rect::from_center_size(container.center(), size)
}

fn draw_corner_badge(painter: &egui::Painter, pos: Pos2, text: &str) {
    let galley = painter.layout_no_wrap(
        text.to_string(),
        egui::FontId::proportional(12.0),
        Color32::WHITE,
    );
    let rect = Rect::from_min_size(pos, galley.size() + Vec2::new(10.0, 4.0));
    painter.rect_filled(rect, 3.0, Color32::from_rgba_unmultiplied(0, 0, 0, 160));
    painter.galley(pos + Vec2::new(5.0, 2.0), galley, Color32::WHITE);
}

fn draw_corner_badge_right(painter: &egui::Painter, right_top: Pos2, text: &str) {
    let galley = painter.layout_no_wrap(
        text.to_string(),
        egui::FontId::proportional(12.0),
        Color32::WHITE,
    );
    let size = galley.size() + Vec2::new(10.0, 4.0);
    let min = Pos2::new(right_top.x - size.x, right_top.y);
    let rect = Rect::from_min_size(min, size);
    painter.rect_filled(rect, 3.0, Color32::from_rgba_unmultiplied(0, 0, 0, 160));
    painter.galley(min + Vec2::new(5.0, 2.0), galley, Color32::WHITE);
}
