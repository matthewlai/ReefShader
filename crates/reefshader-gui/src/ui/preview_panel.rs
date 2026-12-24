use std::path::PathBuf;

use egui::{Color32, CursorIcon, Pos2, Rect, RichText, Sense, Stroke, TextureHandle, Ui, Vec2};
use reefshader_core::config::{AspectRatio, CropConfig, MAX_CROP_ZOOM};
use reefshader_core::crop::{base_crop_size, compute_crop_rect, max_pan_offsets};
use reefshader_core::video::VideoMetadata;

use crate::state::{FileEntry, FileStatus, PreviewMode, common_path_prefix, format_duration, resolve_output_path};

pub struct PreviewPanelActions {
    pub toggle_play: bool,
    pub seek_to_secs: Option<f64>,
    pub step_delta: Option<i32>,
    pub dismiss_error: bool,
    pub dismiss_status: bool,
    pub disable_gyroflow: bool,
    pub crop_changed: bool,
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
            crop_changed: false,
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
    processed_desat_tex: Option<&TextureHandle>,
    original_desat_tex: Option<&TextureHandle>,
    overlay_layer: Option<(&TextureHandle, Rect)>,
    preview_mode: &mut PreviewMode,
    split_position: &mut f32,
    mut active_crop: Option<&mut CropConfig>,
    aspect_ratio: AspectRatio,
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

            if !is_exporting {
                if let Some(crop) = active_crop.as_deref_mut() {
                    if !crop.is_default() {
                        ui.separator();
                        if ui
                            .small_button("Reset Crop")
                            .on_hover_text("Reset zoom and pan framing for this clip")
                            .clicked()
                        {
                            *crop = CropConfig::default();
                            actions.crop_changed = true;
                        }
                        ui.label(
                            RichText::new(format!("{:.2}×", crop.zoom))
                                .small()
                                .monospace()
                                .weak(),
                        );
                    }
                }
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
        // Inset the cropping window inside the viewport so the surrounding out-of-crop region
        // is always visible on all four sides (when not exporting).
        let crop_window = if !is_exporting {
            if let Some(meta) = metadata {
                let pad_x = (vp_rect.width() * 0.10).max(28.0).min(vp_rect.width() * 0.25);
                let pad_y = (vp_rect.height() * 0.10).max(24.0).min(vp_rect.height() * 0.25);
                let crop_bounds = vp_rect.shrink2(Vec2::new(pad_x, pad_y));
                let target_aspect = aspect_ratio
                    .ratio()
                    .unwrap_or_else(|| f64::from(meta.width) / f64::from(meta.height));
                fit_aspect_rect(crop_bounds, Vec2::new(target_aspect as f32, 1.0))
            } else {
                fit_aspect_rect(vp_rect, tex_size)
            }
        } else {
            fit_aspect_rect(vp_rect, tex_size)
        };

        // Zoom via trackpad pinch or mouse scroll wheel when hovering the preview viewport
        if !is_exporting && vp_resp.hovered() {
            if let (Some(meta), Some(crop)) = (metadata, active_crop.as_deref_mut()) {
                let (pinch, scroll_y, hover_pos) = ui.ctx().input(|i| {
                    (i.zoom_delta(), i.smooth_scroll_delta.y, i.pointer.hover_pos())
                });
                let zoom_factor = if (pinch - 1.0).abs() > 1e-4 {
                    Some(pinch)
                } else if scroll_y.abs() > 0.1 {
                    Some((scroll_y * 0.0025).exp())
                } else {
                    None
                };

                if let Some(factor) = zoom_factor {
                    if apply_zoom_at_pointer(
                        crop,
                        meta,
                        aspect_ratio,
                        crop_window,
                        hover_pos,
                        factor,
                    ) {
                        actions.crop_changed = true;
                    }
                }
            }
        }

        let can_pan = if !is_exporting {
            match (metadata, active_crop.as_deref()) {
                (Some(meta), Some(crop)) => {
                    max_pan_offsets(meta.width, meta.height, aspect_ratio, crop.zoom)
                        .is_ok_and(|(mx, my)| mx > 1e-5 || my > 1e-5)
                }
                _ => false,
            }
        } else {
            false
        };

        // Handle drag interactions before computing final full_frame_rect so movement is 0-latency.
        match effective_mode {
            PreviewMode::Processed | PreviewMode::Original => {
                if !is_exporting && can_pan {
                    if vp_resp.dragged_by(egui::PointerButton::Primary) {
                        ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
                        if let (Some(meta), Some(crop)) = (metadata, active_crop.as_deref_mut()) {
                            if apply_pan_drag(
                                crop,
                                meta,
                                aspect_ratio,
                                crop_window,
                                vp_resp.drag_delta(),
                            ) {
                                actions.crop_changed = true;
                            }
                        }
                    } else if vp_resp.hovered() {
                        ui.ctx().set_cursor_icon(CursorIcon::Grab);
                    }
                }
            }
            PreviewMode::SplitWipe => {
                let split_x_before = crop_window.left() + crop_window.width() * *split_position;
                let drag_mode_id = vp_resp.id.with("split_drag_mode");
                // 0 = none, 1 = wipe divider, 2 = pan crop
                if vp_resp.drag_started_by(egui::PointerButton::Primary) || vp_resp.clicked() {
                    let near_divider = vp_resp
                        .interact_pointer_pos()
                        .is_some_and(|p| (p.x - split_x_before).abs() <= 14.0);
                    let mode: u8 = if near_divider || !can_pan { 1 } else { 2 };
                    ui.data_mut(|d| d.insert_temp(drag_mode_id, mode));
                }

                let drag_mode: u8 = ui.data(|d| d.get_temp(drag_mode_id).unwrap_or(0));
                if vp_resp.dragged_by(egui::PointerButton::Primary) || vp_resp.clicked() {
                    if drag_mode == 1 && crop_window.width() > 1.0 {
                        ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
                        if let Some(pos) = vp_resp.interact_pointer_pos() {
                            *split_position = ((pos.x - crop_window.left()) / crop_window.width())
                                .clamp(0.02, 0.98);
                        }
                    } else if drag_mode == 2 && can_pan {
                        ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
                        if let (Some(meta), Some(crop)) = (metadata, active_crop.as_deref_mut()) {
                            if apply_pan_drag(
                                crop,
                                meta,
                                aspect_ratio,
                                crop_window,
                                vp_resp.drag_delta(),
                            ) {
                                actions.crop_changed = true;
                            }
                        }
                    }
                } else if vp_resp.hovered() {
                    let near_divider = vp_resp
                        .hover_pos()
                        .is_some_and(|p| (p.x - split_x_before).abs() <= 14.0);
                    if near_divider {
                        ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
                    } else if can_pan {
                        ui.ctx().set_cursor_icon(CursorIcon::Grab);
                    }
                }
                if vp_resp.drag_stopped() {
                    ui.data_mut(|d| d.remove_temp::<u8>(drag_mode_id));
                }
            }
        }

        // Compute screen rectangle of the full uncropped frame such that `target_crop_rect`
        // aligns 1:1 with `crop_window`.
        let full_frame_rect = if !is_exporting {
            match (metadata, active_crop.as_deref()) {
                (Some(meta), Some(crop)) => {
                    if let Ok(target) =
                        compute_crop_rect(meta.width, meta.height, aspect_ratio, crop)
                    {
                        let full_w = crop_window.width() / target.width as f32;
                        let full_h = crop_window.height() / target.height as f32;
                        let full_left = crop_window.left() - target.x0 as f32 * full_w;
                        let full_top = crop_window.top() - target.y0 as f32 * full_h;
                        Rect::from_min_size(
                            Pos2::new(full_left, full_top),
                            Vec2::new(full_w, full_h),
                        )
                    } else {
                        crop_window
                    }
                }
                _ => crop_window,
            }
        } else {
            crop_window
        };

        let uv_full = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        let surround_tint = Color32::from_gray(180);
        let overlay_screen = if !is_exporting {
            overlay_layer.map(|(tex, norm)| {
                let rect = Rect::from_min_max(
                    Pos2::new(
                        crop_window.left() + norm.min.x * crop_window.width(),
                        crop_window.top() + norm.min.y * crop_window.height(),
                    ),
                    Pos2::new(
                        crop_window.left() + norm.max.x * crop_window.width(),
                        crop_window.top() + norm.max.y * crop_window.height(),
                    ),
                );
                (tex, rect)
            })
        } else {
            None
        };

        match effective_mode {
            PreviewMode::Processed => {
                if !is_exporting {
                    let desat = processed_desat_tex.unwrap_or(proc_tex);
                    painter.image(desat.id(), full_frame_rect, uv_full, surround_tint);
                }
                let crop_painter = ui.painter_at(crop_window);
                crop_painter.image(proc_tex.id(), full_frame_rect, uv_full, Color32::WHITE);
                if let Some((ov_tex, ov_rect)) = overlay_screen {
                    crop_painter.image(ov_tex.id(), ov_rect, uv_full, Color32::WHITE);
                }
            }
            PreviewMode::Original => {
                let tex = original_tex.unwrap_or(proc_tex);
                if !is_exporting {
                    let desat = original_desat_tex.unwrap_or(tex);
                    painter.image(desat.id(), full_frame_rect, uv_full, surround_tint);
                }
                ui.painter_at(crop_window)
                    .image(tex.id(), full_frame_rect, uv_full, Color32::WHITE);
                draw_corner_badge(
                    &painter,
                    crop_window.left_top() + Vec2::new(8.0, 8.0),
                    "Original",
                );
            }
            PreviewMode::SplitWipe => {
                let split_x = crop_window.left() + crop_window.width() * *split_position;
                let orig = original_tex.unwrap_or(proc_tex);

                if !is_exporting {
                    let orig_desat = original_desat_tex.unwrap_or(orig);
                    let proc_desat = processed_desat_tex.unwrap_or(proc_tex);
                    let vp_left = Rect::from_min_max(
                        vp_rect.left_top(),
                        Pos2::new(split_x, vp_rect.bottom()),
                    );
                    let vp_right = Rect::from_min_max(
                        Pos2::new(split_x, vp_rect.top()),
                        vp_rect.right_bottom(),
                    );
                    ui.painter_at(vp_left)
                        .image(orig_desat.id(), full_frame_rect, uv_full, surround_tint);
                    ui.painter_at(vp_right)
                        .image(proc_desat.id(), full_frame_rect, uv_full, surround_tint);
                }

                let left_rect = Rect::from_min_max(
                    crop_window.left_top(),
                    Pos2::new(split_x, crop_window.bottom()),
                );
                let right_rect = Rect::from_min_max(
                    Pos2::new(split_x, crop_window.top()),
                    crop_window.right_bottom(),
                );
                ui.painter_at(left_rect)
                    .image(orig.id(), full_frame_rect, uv_full, Color32::WHITE);
                let right_painter = ui.painter_at(right_rect);
                right_painter.image(proc_tex.id(), full_frame_rect, uv_full, Color32::WHITE);
                if let Some((ov_tex, ov_rect)) = overlay_screen {
                    right_painter.image(ov_tex.id(), ov_rect, uv_full, Color32::WHITE);
                }

                // Divider line + handle
                painter.line_segment(
                    [
                        Pos2::new(split_x, crop_window.top()),
                        Pos2::new(split_x, crop_window.bottom()),
                    ],
                    Stroke::new(2.0, Color32::WHITE),
                );
                let handle_center = Pos2::new(split_x, crop_window.center().y);
                painter.circle_filled(
                    handle_center,
                    11.0,
                    Color32::from_rgba_unmultiplied(20, 24, 30, 210),
                );
                painter.circle_stroke(handle_center, 11.0, Stroke::new(1.5, Color32::WHITE));
                painter.text(
                    handle_center,
                    egui::Align2::CENTER_CENTER,
                    "↔",
                    egui::FontId::proportional(13.0),
                    Color32::WHITE,
                );

                draw_corner_badge(
                    &painter,
                    crop_window.left_top() + Vec2::new(8.0, 8.0),
                    "Original",
                );
                draw_corner_badge_right(
                    &painter,
                    crop_window.right_top() + Vec2::new(-8.0, 8.0),
                    "Processed",
                );
            }
        }

        // Crisp border around the active cropping window
        painter.rect_stroke(
            crop_window,
            0.0,
            Stroke::new(
                if is_exporting { 1.0 } else { 1.5 },
                Color32::from_rgba_unmultiplied(255, 255, 255, if is_exporting { 40 } else { 200 }),
            ),
            egui::StrokeKind::Outside,
        );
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

fn apply_zoom_at_pointer(
    crop: &mut CropConfig,
    meta: &VideoMetadata,
    aspect_ratio: AspectRatio,
    img_rect: Rect,
    pointer_pos: Option<Pos2>,
    factor: f32,
) -> bool {
    let Ok(old_rect) = compute_crop_rect(meta.width, meta.height, aspect_ratio, crop) else {
        return false;
    };
    let new_zoom = (crop.zoom * factor).clamp(1.0, MAX_CROP_ZOOM);
    let (u, v) = match pointer_pos {
        Some(p) if img_rect.contains(p) && img_rect.width() > 1.0 && img_rect.height() > 1.0 => (
            ((p.x - img_rect.left()) / img_rect.width()) as f64,
            ((p.y - img_rect.top()) / img_rect.height()) as f64,
        ),
        _ => (0.5, 0.5),
    };
    let (Ok((base_w, base_h)), Ok((max_px, max_py))) = (
        base_crop_size(meta.width, meta.height, aspect_ratio),
        max_pan_offsets(meta.width, meta.height, aspect_ratio, new_zoom),
    ) else {
        return false;
    };
    let anchor_x = old_rect.x0 + u * old_rect.width;
    let anchor_y = old_rect.y0 + v * old_rect.height;
    let new_w = base_w / f64::from(new_zoom);
    let new_h = base_h / f64::from(new_zoom);
    let new_cx = anchor_x + (0.5 - u) * new_w;
    let new_cy = anchor_y + (0.5 - v) * new_h;
    let new_pan_x = (new_cx - 0.5).clamp(-max_px, max_px) as f32;
    let new_pan_y = (new_cy - 0.5).clamp(-max_py, max_py) as f32;

    if (new_zoom - crop.zoom).abs() > 1e-5
        || (new_pan_x - crop.pan_x).abs() > 1e-5
        || (new_pan_y - crop.pan_y).abs() > 1e-5
    {
        crop.zoom = new_zoom;
        crop.pan_x = new_pan_x;
        crop.pan_y = new_pan_y;
        true
    } else {
        false
    }
}

fn apply_pan_drag(
    crop: &mut CropConfig,
    meta: &VideoMetadata,
    aspect_ratio: AspectRatio,
    img_rect: Rect,
    delta: Vec2,
) -> bool {
    if img_rect.width() <= 1.0 || img_rect.height() <= 1.0 {
        return false;
    }
    let Ok(cur_rect) = compute_crop_rect(meta.width, meta.height, aspect_ratio, crop) else {
        return false;
    };
    let Ok((max_px, max_py)) = max_pan_offsets(meta.width, meta.height, aspect_ratio, crop.zoom)
    else {
        return false;
    };
    let dx = -(delta.x as f64) * (cur_rect.width / img_rect.width() as f64);
    let dy = -(delta.y as f64) * (cur_rect.height / img_rect.height() as f64);
    let new_pan_x = (f64::from(crop.pan_x) + dx).clamp(-max_px, max_px) as f32;
    let new_pan_y = (f64::from(crop.pan_y) + dy).clamp(-max_py, max_py) as f32;
    if (new_pan_x - crop.pan_x).abs() > 1e-5 || (new_pan_y - crop.pan_y).abs() > 1e-5 {
        crop.pan_x = new_pan_x;
        crop.pan_y = new_pan_y;
        true
    } else {
        false
    }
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
