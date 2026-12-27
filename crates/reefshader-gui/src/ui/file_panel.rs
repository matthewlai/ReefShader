use std::path::PathBuf;

use egui::{Color32, RichText, Ui};
use reefshader_core::gpu::GpuAdapterInfo;
use reefshader_core::video::VideoMetadata;

use crate::state::{
    ALLOWED_VIDEO_EXTENSIONS, DiveMatchStatus, FileEntry, FileStatus, collect_videos_in_dir,
    common_path_prefix, display_relative_name, format_duration,
};

#[derive(Default)]
pub struct FilePanelActions {
    pub add_paths: Vec<PathBuf>,
    pub remove_active: bool,
    pub remove_checked: bool,
    pub select_preview_index: Option<usize>,
}

#[allow(clippy::too_many_arguments)]
pub fn show_file_panel(
    ui: &mut Ui,
    files: &mut [FileEntry],
    active_index: Option<usize>,
    metadata: Option<&VideoMetadata>,
    gpu_info: Option<&GpuAdapterInfo>,
    lens_profile_name: Option<&str>,
    is_exporting: bool,
) -> FilePanelActions {
    let mut actions = FilePanelActions::default();

    // Dock Media Info at the bottom of the left panel first so it automatically sizes to fit its
    // contents and the file list ScrollArea cleanly takes the remaining height above it.
    egui::Panel::bottom("media_info_panel")
        .resizable(false)
        .show_separator_line(true)
        .frame(egui::Frame::NONE.inner_margin(egui::Margin {
            left: 0,
            right: 0,
            top: 8,
            bottom: 4,
        }))
        .show(ui, |ui| {
            ui.heading("Media Info");
            ui.add_space(4.0);

            if let Some(meta) = metadata {
                egui::Grid::new("media_info_grid")
                    .num_columns(2)
                    .spacing([8.0, 3.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new("Resolution").weak());
                        ui.label(format!("{} × {}", meta.width, meta.height));
                        ui.end_row();

                        ui.label(RichText::new("Frame rate").weak());
                        ui.label(format!("{:.2} fps", meta.fps));
                        ui.end_row();

                        ui.label(RichText::new("Duration").weak());
                        ui.label(format_duration(meta.duration_ms / 1000.0, None));
                        ui.end_row();

                        ui.label(RichText::new("Frames").weak());
                        ui.label(format!("{}", meta.frame_count));
                        ui.end_row();

                        ui.label(RichText::new("Decoder").weak());
                        ui.label(&meta.decoder_name);
                        ui.end_row();

                        if let Some(gpu) = gpu_info {
                            ui.label(RichText::new("GPU").weak());
                            let text = if gpu.is_software_fallback {
                                RichText::new(gpu.display_label())
                                    .small()
                                    .strong()
                                    .color(Color32::from_rgb(235, 85, 85))
                            } else {
                                RichText::new(gpu.display_label()).small()
                            };
                            ui.add(egui::Label::new(text).wrap());
                            ui.end_row();
                        }

                        if let Some(profile) = lens_profile_name {
                            ui.label(RichText::new("Camera / Lens").weak());
                            ui.add(egui::Label::new(RichText::new(profile).small()).wrap());
                            ui.end_row();
                        }
                    });
            } else {
                ui.label(RichText::new("Select a video to inspect.").weak());
            }
        });

    ui.heading("Input Files");
    ui.add_space(4.0);

    ui.add_enabled_ui(!is_exporting, |ui| {
        ui.horizontal(|ui| {
            if ui.button("Add Files…").clicked() {
                if let Some(paths) = rfd::FileDialog::new()
                    .set_title("Add Video Files")
                    .add_filter("Videos", ALLOWED_VIDEO_EXTENSIONS)
                    .pick_files()
                {
                    actions.add_paths.extend(paths);
                }
            }
            if ui.button("Add Folder…").clicked() {
                if let Some(dir) = rfd::FileDialog::new()
                    .set_title("Add All Videos in Folder")
                    .pick_folder()
                {
                    actions.add_paths.extend(collect_videos_in_dir(&dir));
                }
            }
        });
        ui.horizontal(|ui| {
            let has_active = active_index.is_some_and(|idx| idx < files.len());
            if ui
                .add_enabled(has_active, egui::Button::new("Remove"))
                .on_hover_text("Remove the currently highlighted video from the list")
                .clicked()
            {
                actions.remove_active = true;
            }
            let any_checked = files.iter().any(|f| f.export_enabled);
            if ui
                .add_enabled(any_checked, egui::Button::new("Remove Selected"))
                .on_hover_text("Remove all checked videos from the list")
                .clicked()
            {
                actions.remove_checked = true;
            }
        });
    });

    ui.add_space(4.0);

    let paths: Vec<PathBuf> = files.iter().map(|f| f.path.clone()).collect();
    let prefix = common_path_prefix(&paths);

    if !files.is_empty() {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(prefix.to_string_lossy().as_ref())
                    .small()
                    .weak(),
            );
        });
        ui.add_enabled_ui(!is_exporting, |ui| {
            ui.horizontal(|ui| {
                let queued_count = files.iter().filter(|f| f.export_enabled).count();
                ui.label(RichText::new(format!("Queue: {queued_count}/{}", files.len())).small());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("None").clicked() {
                        for f in files.iter_mut() {
                            f.export_enabled = false;
                        }
                    }
                    if ui.small_button("All").clicked() {
                        for f in files.iter_mut() {
                            f.export_enabled = true;
                        }
                    }
                });
            });
        });
    }

    if !files.is_empty() {
        ui.separator();
        ui.horizontal(|ui| {
            ui.add_space(24.0);
            ui.label(RichText::new("Clip").small().weak());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_sized(
                    egui::Vec2::new(34.0, 16.0),
                    egui::Label::new(RichText::new("Dive").small().weak()),
                );
            });
        });
    }

    ui.separator();

    egui::ScrollArea::vertical()
        .id_salt("input_files_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if files.is_empty() {
                ui.add_space(16.0);
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new("No videos added yet.").weak());
                    ui.label(RichText::new("Drag & drop files or folders here.").small().weak());
                });
            } else {
                for (idx, entry) in files.iter_mut().enumerate() {
                    let is_active = active_index == Some(idx);
                    let short_name = display_relative_name(&entry.path, &prefix);

                    ui.horizontal(|ui| {
                        ui.add_enabled_ui(!is_exporting, |ui| {
                            ui.checkbox(&mut entry.export_enabled, "");
                        });

                        let resp = ui
                            .selectable_label(is_active, &short_name)
                            .on_hover_text(entry.path.to_string_lossy().as_ref());
                        if resp.clicked() && !is_exporting {
                            actions.select_preview_index = Some(idx);
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            // Dedicated Dive match column (rightmost, fixed width for alignment)
                            ui.allocate_ui_with_layout(
                                egui::Vec2::new(34.0, 18.0),
                                egui::Layout::centered_and_justified(egui::Direction::LeftToRight),
                                |ui| match &entry.dive_match {
                                    DiveMatchStatus::NotConfigured => {
                                        ui.label(RichText::new("—").small().weak()).on_hover_text(
                                            "Select a Subsurface dive log folder in Export Settings to match dives",
                                        );
                                    }
                                    DiveMatchStatus::Checking => {
                                        ui.label(RichText::new("…").small().weak())
                                            .on_hover_text("Checking Subsurface dive log…");
                                    }
                                    DiveMatchStatus::Found {
                                        dive_number,
                                        site_name,
                                        start_time,
                                    } => {
                                        let num = dive_number
                                            .map(|n| format!("#{n}"))
                                            .unwrap_or_else(|| "Dive".to_string());
                                        let tooltip = match site_name {
                                            Some(site) => {
                                                format!("{num} — {site}\nStart: {start_time}")
                                            }
                                            None => format!("{num}\nStart: {start_time}"),
                                        };
                                        ui.label(
                                            RichText::new("✓")
                                                .strong()
                                                .color(Color32::from_rgb(80, 210, 120)),
                                        )
                                        .on_hover_text(tooltip);
                                    }
                                    DiveMatchStatus::NotFound(reason) => {
                                        ui.label(
                                            RichText::new("✗")
                                                .strong()
                                                .color(Color32::from_rgb(240, 110, 100)),
                                        )
                                        .on_hover_text(format!("No matching dive:\n{reason}"));
                                    }
                                },
                            );

                            match &entry.status {
                                FileStatus::Idle => {}
                                FileStatus::Queued => {
                                    ui.label(RichText::new("queued").small().weak());
                                }
                                FileStatus::Processing {
                                    frames_done,
                                    total_frames,
                                    ..
                                } => {
                                    let pct = if *total_frames > 0 {
                                        ((*frames_done as f64 / *total_frames as f64) * 100.0)
                                            .clamp(0.0, 100.0)
                                    } else {
                                        0.0
                                    };
                                    ui.label(
                                        RichText::new(format!("{pct:.0}%"))
                                            .small()
                                            .color(Color32::from_rgb(90, 180, 255)),
                                    );
                                }
                                FileStatus::Done { elapsed_secs } => {
                                    ui.label(
                                        RichText::new("✓")
                                            .strong()
                                            .color(Color32::from_rgb(80, 210, 120)),
                                    )
                                    .on_hover_text(format!("Done in {elapsed_secs:.1}s"));
                                }
                                FileStatus::Failed(err) => {
                                    ui.label(
                                        RichText::new("✗")
                                            .strong()
                                            .color(Color32::from_rgb(240, 90, 90)),
                                    )
                                    .on_hover_text(err);
                                }
                                FileStatus::Cancelled => {
                                    ui.label(
                                        RichText::new("—")
                                            .small()
                                            .color(Color32::from_rgb(230, 180, 80)),
                                    )
                                    .on_hover_text("Cancelled");
                                }
                            }

                            if entry.look.colour_norm.fixed.is_some() {
                                ui.label(
                                    RichText::new("fixed")
                                        .small()
                                        .color(Color32::from_rgb(230, 185, 95)),
                                )
                                .on_hover_text("Custom fixed RGB levels for this clip");
                            } else if !entry.look.is_default() {
                                ui.label(
                                    RichText::new("•")
                                        .strong()
                                        .color(Color32::from_rgb(130, 195, 255)),
                                )
                                .on_hover_text("Custom per-clip settings");
                            }
                        });
                    });
                }
            }
        });

    actions
}
