use egui::{Color32, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2};
use reefshader_core::config::{FixedColourNorm, OverlayFontWeight};
use reefshader_core::video::EncoderInfo;

use crate::state::{ClipLook, GlobalExportConfig};

#[derive(Debug, Default)]
pub struct ConfigPanelActions {
    pub preview_changed: bool,
    pub analyze_current_frame: bool,
    pub apply_look_to_checked: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdaptiveZoomMode {
    Off,
    Static,
    Dynamic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScalingPreset {
    Original,
    Uhd4K,
    Fhd1080,
    Hd720,
    Custom,
}

/// Renders the right-hand configuration panel:
/// - **Clip Settings** (per-clip Colour Normalisation, Gamma, Gyroflow)
/// - **Export Settings (All Clips)** (global Resolution Scaling, Output & Encoding)
#[allow(clippy::too_many_arguments)]
pub fn show_config_panel(
    ui: &mut Ui,
    mut clip_look: Option<&mut ClipLook>,
    global_export: &mut GlobalExportConfig,
    available_encoders: &[EncoderInfo],
    available_fonts: &[String],
    last_colour_gains: Option<[f32; 3]>,
    last_colour_mins: Option<[f32; 3]>,
    last_colour_maxs: Option<[f32; 3]>,
    checked_count: usize,
    is_exporting: bool,
) -> ConfigPanelActions {
    let mut preview_changed = false;
    let mut analyze_current_frame = false;
    let mut apply_look_to_checked = false;

    let has_clip = clip_look.is_some();

    egui::ScrollArea::vertical()
        .id_salt("config_panel_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.add_enabled_ui(!is_exporting, |ui| {
                // --- Per-clip processing settings ---
                ui.horizontal(|ui| {
                    ui.heading("Clip Settings");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(has_clip, egui::Button::new("Reset").small())
                            .on_hover_text(
                                "Reset this clip's colour, gamma, and Gyroflow settings to defaults",
                            )
                            .clicked()
                        {
                            if let Some(look) = clip_look.as_deref_mut() {
                                *look = ClipLook::default();
                                preview_changed = true;
                            }
                        }
                        if ui
                            .add_enabled(
                                has_clip && checked_count > 0,
                                egui::Button::new("Apply to Checked").small(),
                            )
                            .on_hover_text(
                                "Copy this clip's colour, gamma, and Gyroflow settings to all checked clips",
                            )
                            .clicked()
                        {
                            apply_look_to_checked = true;
                        }
                    });
                });
                ui.separator();

                if let Some(config) = clip_look {
                // 0. Input LUT (first colour stage, e.g. D-Log M -> Rec.709)
                section_frame(ui, |ui| {
                    if ui
                        .checkbox(
                            &mut config.lut.enabled,
                            RichText::new("Input LUT").strong(),
                        )
                        .changed()
                    {
                        preview_changed = true;
                    }

                    ui.add_enabled_ui(config.lut.enabled, |ui| {
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label("LUT File:");
                            let label = config
                                .lut
                                .path
                                .as_ref()
                                .and_then(|p| p.file_name())
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_else(|| "Not selected".to_string());
                            ui.label(RichText::new(label).small().weak());
                        });
                        ui.horizontal(|ui| {
                            if ui.small_button("Browse .cube…").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_title("Select 3D LUT (.cube)")
                                    .add_filter("3D LUT (.cube)", &["cube"])
                                    .pick_file()
                                {
                                    config.lut.path = Some(path);
                                    preview_changed = true;
                                }
                            }
                            if config.lut.path.is_some() && ui.small_button("Clear").clicked() {
                                config.lut.path = None;
                                preview_changed = true;
                            }
                        });
                        ui.label(
                            RichText::new("Applied before colour normalisation and gamma.")
                                .small()
                                .weak(),
                        );
                    });
                });

                ui.add_space(6.0);

                // 1. Colour Normalisation
                section_frame(ui, |ui| {
                    if ui
                        .checkbox(
                            &mut config.colour_norm.enabled,
                            RichText::new("Colour Normalisation").strong(),
                        )
                        .changed()
                    {
                        preview_changed = true;
                    }

                    ui.add_enabled_ui(config.colour_norm.enabled, |ui| {
                        ui.add_space(4.0);
                        let is_fixed = config.colour_norm.fixed.is_some();

                        ui.add_enabled_ui(!is_fixed, |ui| {
                            if labeled_slider(
                                ui,
                                "Max Gain",
                                &mut config.colour_norm.max_gain,
                                1.0..=25.0,
                                0.1,
                            ) {
                                preview_changed = true;
                            }
                            if labeled_slider(
                                ui,
                                "Temporal Smoothing",
                                &mut config.colour_norm.temporal_smoothing,
                                0.0..=0.999,
                                0.001,
                            ) {
                                preview_changed = true;
                            }
                        });

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            let mut fixed_mode = config.colour_norm.fixed.is_some();
                            if ui.checkbox(&mut fixed_mode, "Fixed RGB levels").changed() {
                                if fixed_mode {
                                    config.colour_norm.fixed = Some(FixedColourNorm {
                                        mins: last_colour_mins.unwrap_or([0.0; 3]),
                                        maxs: last_colour_maxs.unwrap_or([1.0; 3]),
                                    });
                                } else {
                                    config.colour_norm.fixed = None;
                                }
                                preview_changed = true;
                            }
                            if config.colour_norm.fixed.is_some() {
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .add_enabled(
                                                has_clip,
                                                egui::Button::new("Analyze Frame").small(),
                                            )
                                            .on_hover_text(
                                                "Analyze the current frame and set black/white points to automatic values",
                                            )
                                            .clicked()
                                        {
                                            analyze_current_frame = true;
                                        }
                                    },
                                );
                            }
                        });

                        ui.add_space(2.0);
                        let is_fixed_interactive = config.colour_norm.fixed.is_some();
                        let channel_specs = [
                            (
                                "R",
                                Color32::from_rgb(78, 24, 24),
                                Color32::from_rgb(215, 68, 68),
                                Color32::from_rgb(245, 120, 120),
                            ),
                            (
                                "G",
                                Color32::from_rgb(22, 70, 30),
                                Color32::from_rgb(62, 185, 86),
                                Color32::from_rgb(115, 225, 135),
                            ),
                            (
                                "B",
                                Color32::from_rgb(22, 44, 86),
                                Color32::from_rgb(68, 138, 235),
                                Color32::from_rgb(115, 175, 250),
                            ),
                        ];

                        let mut display_mins = config
                            .colour_norm
                            .fixed
                            .map(|f| f.mins)
                            .or(last_colour_mins)
                            .unwrap_or([0.0; 3]);
                        let mut display_maxs = config
                            .colour_norm
                            .fixed
                            .map(|f| f.maxs)
                            .or(last_colour_maxs)
                            .unwrap_or([1.0; 3]);
                        let display_gains = last_colour_gains.unwrap_or([1.0; 3]);

                        let mut fixed_edited = false;
                        for (c, &(label, rail_bg, active_fill, label_color)) in
                            channel_specs.iter().enumerate()
                        {
                            if rgb_levels_bar(
                                ui,
                                label,
                                rail_bg,
                                active_fill,
                                label_color,
                                &mut display_mins[c],
                                &mut display_maxs[c],
                                display_gains[c],
                                is_fixed_interactive,
                            ) {
                                fixed_edited = true;
                            }
                            ui.add_space(2.0);
                        }

                        if fixed_edited {
                            if let Some(ref mut fixed) = config.colour_norm.fixed {
                                fixed.mins = display_mins;
                                fixed.maxs = display_maxs;
                                preview_changed = true;
                            }
                        }

                        egui::CollapsingHeader::new(RichText::new("Advanced").small())
                            .id_salt("colour_norm_advanced")
                            .default_open(false)
                            .show(ui, |ui| {
                                if labeled_slider(
                                    ui,
                                    "Blackpoint",
                                    &mut config.colour_norm.blackpoint,
                                    0.0..=0.45,
                                    0.01,
                                ) {
                                    if config.colour_norm.whitepoint
                                        <= config.colour_norm.blackpoint + 0.05
                                    {
                                        config.colour_norm.whitepoint =
                                            (config.colour_norm.blackpoint + 0.05).min(1.0);
                                    }
                                    preview_changed = true;
                                }
                                if labeled_slider(
                                    ui,
                                    "Whitepoint",
                                    &mut config.colour_norm.whitepoint,
                                    0.55..=1.0,
                                    0.01,
                                ) {
                                    if config.colour_norm.blackpoint
                                        >= config.colour_norm.whitepoint - 0.05
                                    {
                                        config.colour_norm.blackpoint =
                                            (config.colour_norm.whitepoint - 0.05).max(0.0);
                                    }
                                    preview_changed = true;
                                }
                                if labeled_slider(
                                    ui,
                                    "Quantile Low",
                                    &mut config.colour_norm.quantile_low,
                                    0.0..=0.1,
                                    0.0005,
                                ) {
                                    preview_changed = true;
                                }
                                if labeled_slider(
                                    ui,
                                    "Quantile High",
                                    &mut config.colour_norm.quantile_high,
                                    0.9..=1.0,
                                    0.001,
                                ) {
                                    preview_changed = true;
                                }
                                ui.horizontal(|ui| {
                                    ui.label("Downsample Window");
                                    if ui
                                        .add(
                                            egui::DragValue::new(
                                                &mut config.colour_norm.downsample_win,
                                            )
                                            .range(1..=16),
                                        )
                                        .changed()
                                    {
                                        preview_changed = true;
                                    }
                                });
                            });
                    });
                });

                ui.add_space(6.0);

                // 2. Gamma (Contrast) Correction
                section_frame(ui, |ui| {
                    if ui
                        .checkbox(
                            &mut config.gamma.enabled,
                            RichText::new("Gamma (Contrast) Correction").strong(),
                        )
                        .changed()
                    {
                        preview_changed = true;
                    }
                    ui.add_enabled_ui(config.gamma.enabled, |ui| {
                        ui.add_space(4.0);
                        if labeled_slider(ui, "Gamma", &mut config.gamma.gamma, 0.5..=2.0, 0.01) {
                            preview_changed = true;
                        }
                    });
                });

                ui.add_space(6.0);

                // 3. Gyroflow Stabilisation
                section_frame(ui, |ui| {
                    if ui
                        .checkbox(
                            &mut config.gyroflow.enabled,
                            RichText::new("Gyroflow Stabilisation").strong(),
                        )
                        .changed()
                    {
                        preview_changed = true;
                    }

                    ui.add_enabled_ui(config.gyroflow.enabled, |ui| {
                        ui.add_space(4.0);
                        if ui
                            .checkbox(
                                &mut config.gyroflow.underwater,
                                "Underwater Lens Correction",
                            )
                            .changed()
                        {
                            preview_changed = true;
                        }

                        ui.add_space(2.0);
                        if labeled_slider_f64(
                            ui,
                            "Smoothness",
                            &mut config.gyroflow.smoothness,
                            0.0..=1.0,
                            0.01,
                        ) {
                            preview_changed = true;
                        }

                        egui::CollapsingHeader::new(RichText::new("Advanced").small())
                            .id_salt("gyroflow_advanced")
                            .default_open(false)
                            .show(ui, |ui| {
                                ui.add_enabled_ui(config.gyroflow.underwater, |ui| {
                                    if labeled_slider_f64(
                                        ui,
                                        "Refraction Index",
                                        &mut config.gyroflow.light_refraction_coefficient,
                                        1.00..=1.60,
                                        0.01,
                                    ) {
                                        preview_changed = true;
                                    }
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new("Presets:").small().weak());
                                        if ui.small_button("Water 1.33").clicked() {
                                            config.gyroflow.light_refraction_coefficient = 1.33;
                                            preview_changed = true;
                                        }
                                        if ui.small_button("Salt 1.34").clicked() {
                                            config.gyroflow.light_refraction_coefficient = 1.34;
                                            preview_changed = true;
                                        }
                                    });
                                });

                                ui.add_space(2.0);
                                // Adaptive Zoom mode
                                let mut zoom_mode = if config.gyroflow.adaptive_zoom < 0.0 {
                                    AdaptiveZoomMode::Off
                                } else if config.gyroflow.adaptive_zoom == 0.0 {
                                    AdaptiveZoomMode::Static
                                } else {
                                    AdaptiveZoomMode::Dynamic
                                };
                                let prev_zoom_mode = zoom_mode;
                                ui.horizontal(|ui| {
                                    ui.label("Adaptive Zoom");
                                    egui::ComboBox::from_id_salt("adaptive_zoom_mode")
                                        .selected_text(match zoom_mode {
                                            AdaptiveZoomMode::Off => "Off",
                                            AdaptiveZoomMode::Static => "Static",
                                            AdaptiveZoomMode::Dynamic => "Dynamic",
                                        })
                                        .show_ui(ui, |ui| {
                                            ui.selectable_value(
                                                &mut zoom_mode,
                                                AdaptiveZoomMode::Off,
                                                "Off",
                                            );
                                            ui.selectable_value(
                                                &mut zoom_mode,
                                                AdaptiveZoomMode::Static,
                                                "Static",
                                            );
                                            ui.selectable_value(
                                                &mut zoom_mode,
                                                AdaptiveZoomMode::Dynamic,
                                                "Dynamic",
                                            );
                                        });
                                });
                                if zoom_mode != prev_zoom_mode {
                                    config.gyroflow.adaptive_zoom = match zoom_mode {
                                        AdaptiveZoomMode::Off => -1.0,
                                        AdaptiveZoomMode::Static => 0.0,
                                        AdaptiveZoomMode::Dynamic => 4.0,
                                    };
                                    preview_changed = true;
                                }
                                if zoom_mode == AdaptiveZoomMode::Dynamic {
                                    if labeled_slider_f64(
                                        ui,
                                        "Zoom Window (s)",
                                        &mut config.gyroflow.adaptive_zoom,
                                        0.5..=15.0,
                                        0.5,
                                    ) {
                                        preview_changed = true;
                                    }
                                }

                                // Horizon Lock
                                let mut hl_enabled = config.gyroflow.horizon_lock.is_some();
                                if ui.checkbox(&mut hl_enabled, "Horizon Lock").changed() {
                                    config.gyroflow.horizon_lock =
                                        if hl_enabled { Some(100.0) } else { None };
                                    preview_changed = true;
                                }
                                if let Some(ref mut lock_pct) = config.gyroflow.horizon_lock {
                                    if labeled_slider_f64(
                                        ui,
                                        "Lock Strength (%)",
                                        lock_pct,
                                        0.0..=100.0,
                                        1.0,
                                    ) {
                                        preview_changed = true;
                                    }
                                }

                                // Custom Lens Profile
                                ui.add_space(2.0);
                                ui.horizontal(|ui| {
                                    ui.label("Lens Profile:");
                                    let label = config
                                        .gyroflow
                                        .lens_profile
                                        .as_ref()
                                        .and_then(|p| p.file_name())
                                        .map(|n| n.to_string_lossy().into_owned())
                                        .unwrap_or_else(|| "Auto-detect".to_string());
                                    ui.label(RichText::new(label).small().weak());
                                });
                                ui.horizontal(|ui| {
                                    if ui.small_button("Browse JSON…").clicked() {
                                        if let Some(path) = rfd::FileDialog::new()
                                            .set_title("Select Gyroflow Lens Profile")
                                            .add_filter("Lens Profile JSON", &["json"])
                                            .pick_file()
                                        {
                                            config.gyroflow.lens_profile = Some(path);
                                            preview_changed = true;
                                        }
                                    }
                                    if config.gyroflow.lens_profile.is_some()
                                        && ui.small_button("Clear").clicked()
                                    {
                                        config.gyroflow.lens_profile = None;
                                        preview_changed = true;
                                    }
                                });
                            });
                    });
                });

                } else {
                    ui.label(
                        RichText::new("Select a clip to edit its colour & stabilization settings.")
                            .small()
                            .weak(),
                    );
                }

                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.heading("Export Settings");
                    ui.label(RichText::new("(All Clips)").small().weak());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("Reset")
                            .on_hover_text("Reset scaling, output mode, and encoding settings")
                            .clicked()
                        {
                            *global_export = GlobalExportConfig::default();
                            preview_changed = true;
                        }
                    });
                });
                ui.separator();

                // 4. Resolution Scaling
                section_frame(ui, |ui| {
                    let prev_enabled = global_export.scaling.enabled;
                    ui.checkbox(
                        &mut global_export.scaling.enabled,
                        RichText::new("Resolution Scaling").strong(),
                    );
                    if global_export.scaling.enabled
                        && !prev_enabled
                        && global_export.scaling.width.is_none()
                    {
                        global_export.scaling.width = Some(1920);
                    }

                    ui.add_enabled_ui(global_export.scaling.enabled, |ui| {
                        ui.add_space(4.0);
                        let mut preset = match global_export.scaling.width {
                            None => ScalingPreset::Original,
                            Some(3840) => ScalingPreset::Uhd4K,
                            Some(1920) => ScalingPreset::Fhd1080,
                            Some(1280) => ScalingPreset::Hd720,
                            Some(_) => ScalingPreset::Custom,
                        };
                        let prev_preset = preset;
                        ui.horizontal(|ui| {
                            ui.label("Target Width");
                            egui::ComboBox::from_id_salt("scaling_width_preset")
                                .selected_text(match preset {
                                    ScalingPreset::Original => "Original",
                                    ScalingPreset::Uhd4K => "3840 (4K)",
                                    ScalingPreset::Fhd1080 => "1920 (1080p)",
                                    ScalingPreset::Hd720 => "1280 (720p)",
                                    ScalingPreset::Custom => "Custom",
                                })
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut preset,
                                        ScalingPreset::Uhd4K,
                                        "3840 (4K)",
                                    );
                                    ui.selectable_value(
                                        &mut preset,
                                        ScalingPreset::Fhd1080,
                                        "1920 (1080p)",
                                    );
                                    ui.selectable_value(
                                        &mut preset,
                                        ScalingPreset::Hd720,
                                        "1280 (720p)",
                                    );
                                    ui.selectable_value(
                                        &mut preset,
                                        ScalingPreset::Custom,
                                        "Custom",
                                    );
                                });
                        });
                        if preset != prev_preset {
                            global_export.scaling.width = match preset {
                                ScalingPreset::Original => None,
                                ScalingPreset::Uhd4K => Some(3840),
                                ScalingPreset::Fhd1080 => Some(1920),
                                ScalingPreset::Hd720 => Some(1280),
                                ScalingPreset::Custom => {
                                    Some(global_export.scaling.width.unwrap_or(1920))
                                }
                            };
                        }
                        if preset == ScalingPreset::Custom {
                            let mut w = global_export.scaling.width.unwrap_or(1920);
                            ui.horizontal(|ui| {
                                ui.label("Custom Width (px)");
                                if ui
                                    .add(egui::DragValue::new(&mut w).range(160..=7680).speed(16))
                                    .changed()
                                {
                                    global_export.scaling.width = Some(w);
                                }
                            });
                        }
                        ui.label(
                            RichText::new("Height is computed automatically to preserve aspect ratio.")
                                .small()
                                .weak(),
                        );
                    });
                });

                ui.add_space(6.0);

                // 4b. Dive Telemetry Overlay
                section_frame(ui, |ui| {
                    if ui
                        .checkbox(
                            &mut global_export.dive_overlay.enabled,
                            RichText::new("Dive Telemetry Overlay").strong(),
                        )
                        .changed()
                    {
                        preview_changed = true;
                    }

                    ui.add_enabled_ui(global_export.dive_overlay.enabled, |ui| {
                        ui.add_space(4.0);

                        // Subsurface log directory
                        ui.horizontal(|ui| {
                            ui.label("Subsurface Log:");
                            let label = global_export
                                .dive_overlay
                                .dive_log_dir
                                .as_ref()
                                .and_then(|p| p.file_name())
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_else(|| "Not selected".to_string());
                            ui.label(RichText::new(label).small().weak());
                        });
                        ui.horizontal(|ui| {
                            if ui.small_button("Browse Folder…").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_title("Select Subsurface Dive Log Directory")
                                    .pick_folder()
                                {
                                    global_export.dive_overlay.dive_log_dir = Some(path);
                                    preview_changed = true;
                                }
                            }
                            if global_export.dive_overlay.dive_log_dir.is_some()
                                && ui.small_button("Clear").clicked()
                            {
                                global_export.dive_overlay.dive_log_dir = None;
                                preview_changed = true;
                            }
                        });

                        ui.add_space(4.0);

                        // Format string
                        ui.label("Format:");
                        let fmt_resp = ui.add(
                            egui::TextEdit::singleline(&mut global_export.dive_overlay.format)
                                .desired_width(f32::INFINITY)
                                .font(egui::TextStyle::Monospace),
                        );
                        if fmt_resp.changed() {
                            preview_changed = true;
                        }
                        if let Err(err) = reefshader_core::overlay::OverlayTemplate::parse(
                            &global_export.dive_overlay.format,
                        ) {
                            ui.label(
                                RichText::new(err.to_string())
                                    .small()
                                    .color(Color32::from_rgb(230, 120, 100)),
                            );
                        } else {
                            ui.label(
                                RichText::new(
                                    "Fields: dive_site_name, depth, local_date, local_time (comma = same line, | = new line)",
                                )
                                .small()
                                .weak(),
                            );
                        }

                        ui.add_space(4.0);

                        // Typography: Font, Weight, Size
                        ui.horizontal(|ui| {
                            ui.label("Font");
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    egui::ComboBox::from_id_salt("dive_overlay_font_combo")
                                        .selected_text(&global_export.dive_overlay.font_family)
                                        .width(170.0)
                                        .show_ui(ui, |ui| {
                                            for family in available_fonts {
                                                if ui
                                                    .selectable_value(
                                                        &mut global_export.dive_overlay.font_family,
                                                        family.clone(),
                                                        family,
                                                    )
                                                    .changed()
                                                {
                                                    preview_changed = true;
                                                }
                                            }
                                        });
                                },
                            );
                        });

                        ui.horizontal(|ui| {
                            ui.label("Weight");
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    egui::ComboBox::from_id_salt("dive_overlay_weight_combo")
                                        .selected_text(
                                            global_export.dive_overlay.font_weight.label(),
                                        )
                                        .width(110.0)
                                        .show_ui(ui, |ui| {
                                            for &weight in OverlayFontWeight::ALL {
                                                if ui
                                                    .selectable_value(
                                                        &mut global_export.dive_overlay.font_weight,
                                                        weight,
                                                        weight.label(),
                                                    )
                                                    .changed()
                                                {
                                                    preview_changed = true;
                                                }
                                            }
                                        });
                                },
                            );
                        });

                        if labeled_slider(
                            ui,
                            "Font Size",
                            &mut global_export.dive_overlay.font_scale,
                            0.5..=2.5,
                            0.05,
                        ) {
                            preview_changed = true;
                        }

                        ui.add_space(4.0);

                        // Three independent timezone selectors
                        if tz_offset_combo(
                            ui,
                            "Computer TZ",
                            "dive_computer_tz_combo",
                            &mut global_export.dive_overlay.computer_tz_offset_mins,
                        ) {
                            preview_changed = true;
                        }
                        if tz_offset_combo(
                            ui,
                            "Camera TZ",
                            "dive_camera_tz_combo",
                            &mut global_export.dive_overlay.camera_tz_offset_mins,
                        ) {
                            preview_changed = true;
                        }
                        if tz_offset_combo(
                            ui,
                            "Display TZ",
                            "dive_display_tz_combo",
                            &mut global_export.dive_overlay.display_tz_offset_mins,
                        ) {
                            preview_changed = true;
                        }

                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            ui.label("Clock Offset (s)");
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .add(
                                            egui::DragValue::new(
                                                &mut global_export.dive_overlay.clock_offset_secs,
                                            )
                                            .range(-3600.0..=3600.0)
                                            .speed(0.5)
                                            .suffix(" s"),
                                        )
                                        .changed()
                                    {
                                        preview_changed = true;
                                    }
                                },
                            );
                        });
                    });
                });

                ui.add_space(6.0);

                // 5. Output & Encoding
                section_frame(ui, |ui| {
                    ui.label(RichText::new("Output & Encoding").strong());
                    ui.add_space(4.0);

                    ui.checkbox(
                        &mut global_export.output.side_by_side,
                        "Side-by-side export (processed / original)",
                    );

                    ui.add_space(4.0);
                    let selected_codec_label = match global_export.encode.codec.as_deref() {
                        None => "Auto (Best Available)".to_string(),
                        Some(name) => available_encoders
                            .iter()
                            .find(|e| e.name == name)
                            .map(|e| e.display_name.clone())
                            .unwrap_or_else(|| name.to_string()),
                    };

                    ui.horizontal(|ui| {
                        ui.label("Codec");
                        egui::ComboBox::from_id_salt("encode_codec_combo")
                            .selected_text(selected_codec_label)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut global_export.encode.codec,
                                    None,
                                    "Auto (Best Available)",
                                );
                                for enc in available_encoders {
                                    ui.selectable_value(
                                        &mut global_export.encode.codec,
                                        Some(enc.name.clone()),
                                        &enc.display_name,
                                    );
                                }
                            });
                    });

                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        ui.label("Bitrate (Mbps)");
                        ui.add(
                            egui::Slider::new(&mut global_export.encode.bitrate_mbps, 1..=200)
                                .clamping(egui::SliderClamping::Always),
                        );
                    });

                    egui::CollapsingHeader::new(RichText::new("Advanced").small())
                        .id_salt("encode_advanced")
                        .default_open(false)
                        .show(ui, |ui| {
                            if ui
                                .checkbox(
                                    &mut global_export.force_cpu,
                                    "Force CPU processing (disable GPU)",
                                )
                                .changed()
                            {
                                preview_changed = true;
                            }
                        });
                });
            });
        });

    ConfigPanelActions {
        preview_changed,
        analyze_current_frame,
        apply_look_to_checked,
    }
}

fn section_frame(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui)) {
    egui::Frame::group(ui.style())
        .inner_margin(8.0)
        .corner_radius(4.0)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add_contents(ui);
        });
}

fn labeled_slider(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    step: f64,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(label);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add(
                    egui::Slider::new(value, range)
                        .step_by(step)
                        .clamping(egui::SliderClamping::Always),
                )
                .changed()
            {
                changed = true;
            }
        });
    });
    changed
}

#[allow(clippy::too_many_arguments)]
fn rgb_levels_bar(
    ui: &mut Ui,
    label: &str,
    rail_bg: Color32,
    active_fill: Color32,
    label_color: Color32,
    min_val: &mut f32,
    max_val: &mut f32,
    gain: f32,
    interactive: bool,
) -> bool {
    let mut changed = false;
    let enabled = interactive && ui.is_enabled();

    ui.horizontal(|ui| {
        ui.add_sized(
            Vec2::new(14.0, 18.0),
            egui::Label::new(RichText::new(label).strong().color(label_color)),
        );

        const GAIN_LABEL_WIDTH: f32 = 52.0;
        let spacing = ui.spacing().item_spacing.x;
        let bar_width = (ui.available_width() - GAIN_LABEL_WIDTH - spacing - 2.0).max(60.0);
        let bar_height = 18.0;
        let sense = if enabled {
            Sense::click_and_drag()
        } else {
            Sense::hover()
        };
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(bar_width, bar_height), sense);

        let pad_x = 6.0;
        let track_left = rect.left() + pad_x;
        let track_right = rect.right() - pad_x;
        let track_width = (track_right - track_left).max(1.0);

        let min_gap = 0.005f32;
        if enabled {
            let drag_id = resp.id.with("active_thumb");
            if resp.drag_started() || resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let norm = ((pos.x - track_left) / track_width).clamp(0.0, 1.0);
                    let dist_min = (norm - *min_val).abs();
                    let dist_max = (norm - *max_val).abs();
                    let thumb: u8 = if dist_min <= dist_max { 0 } else { 1 };
                    ui.data_mut(|d| d.insert_temp(drag_id, thumb));
                }
            }
            if resp.dragged() || resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let norm = ((pos.x - track_left) / track_width).clamp(0.0, 1.0);
                    let thumb: u8 = ui.data(|d| d.get_temp(drag_id).unwrap_or(0));
                    if thumb == 0 {
                        let new_min = norm.clamp(0.0, (*max_val - min_gap).max(0.0));
                        if (new_min - *min_val).abs() > 1e-5 {
                            *min_val = new_min;
                            changed = true;
                        }
                    } else {
                        let new_max = norm.clamp((*min_val + min_gap).min(1.0), 1.0);
                        if (new_max - *max_val).abs() > 1e-5 {
                            *max_val = new_max;
                            changed = true;
                        }
                    }
                }
            }
            if resp.drag_stopped() {
                ui.data_mut(|d| d.remove_temp::<u8>(drag_id));
            }
        }

        // Paint channel-coloured rail, active [min, max] span, and dual thumbs
        let painter = ui.painter();
        let bg = if enabled {
            rail_bg
        } else {
            rail_bg.linear_multiply(0.65)
        };
        let fill = if enabled {
            active_fill
        } else {
            active_fill.linear_multiply(0.65)
        };

        painter.rect_filled(rect, 4.0, bg);
        painter.rect_stroke(
            rect,
            4.0,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 35)),
            egui::StrokeKind::Inside,
        );

        let min_x = track_left + (*min_val).clamp(0.0, 1.0) * track_width;
        let max_x = track_left + (*max_val).clamp(0.0, 1.0) * track_width;
        let span_rect = Rect::from_min_max(
            Pos2::new(min_x, rect.top() + 2.0),
            Pos2::new(max_x.max(min_x + 2.0), rect.bottom() - 2.0),
        );
        painter.rect_filled(span_rect, 2.0, fill);

        // Left thumb (black point: dark core, light outline)
        let left_thumb = Rect::from_center_size(
            Pos2::new(min_x, rect.center().y),
            Vec2::new(7.0, bar_height - 2.0),
        );
        painter.rect_filled(left_thumb, 2.0, Color32::from_rgb(20, 22, 26));
        painter.rect_stroke(
            left_thumb,
            2.0,
            Stroke::new(
                1.5,
                if enabled {
                    Color32::WHITE
                } else {
                    Color32::from_gray(170)
                },
            ),
            egui::StrokeKind::Inside,
        );

        // Right thumb (white point: bright core, dark outline)
        let right_thumb = Rect::from_center_size(
            Pos2::new(max_x, rect.center().y),
            Vec2::new(7.0, bar_height - 2.0),
        );
        painter.rect_filled(
            right_thumb,
            2.0,
            if enabled {
                Color32::WHITE
            } else {
                Color32::from_gray(190)
            },
        );
        painter.rect_stroke(
            right_thumb,
            2.0,
            Stroke::new(1.5, Color32::from_rgb(20, 22, 26)),
            egui::StrokeKind::Inside,
        );

        resp.on_hover_text(format!(
            "{label} channel — Black: {:.3}, White: {:.3} (Gain: {:.2}×){}",
            *min_val,
            *max_val,
            gain,
            if enabled {
                "\nDrag left handle for black point, right handle for white point"
            } else {
                "\nEnable 'Fixed RGB levels' to adjust"
            }
        ));

        let gain_text = if gain >= 100.0 {
            format!("{gain:.0}×")
        } else if gain >= 10.0 {
            format!("{gain:.1}×")
        } else {
            format!("{gain:.2}×")
        };
        ui.add_sized(
            Vec2::new(GAIN_LABEL_WIDTH, 18.0),
            egui::Label::new(RichText::new(gain_text).small().monospace().weak()).truncate(),
        );
    });

    changed
}

fn tz_offset_combo(ui: &mut Ui, label: &str, id_salt: &str, offset_mins: &mut i32) -> bool {
    let mut changed = false;
    let selected = reefshader_core::overlay::format_tz_offset_mins(*offset_mins);
    ui.horizontal(|ui| {
        ui.label(label);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            egui::ComboBox::from_id_salt(id_salt)
                .selected_text(selected)
                .width(105.0)
                .show_ui(ui, |ui| {
                    for &mins in reefshader_core::overlay::STANDARD_TZ_OFFSETS_MINS {
                        let text = reefshader_core::overlay::format_tz_offset_mins(mins);
                        if ui.selectable_value(offset_mins, mins, text).changed() {
                            changed = true;
                        }
                    }
                });
        });
    });
    changed
}

fn labeled_slider_f64(
    ui: &mut Ui,
    label: &str,
    value: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    step: f64,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(label);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add(
                    egui::Slider::new(value, range)
                        .step_by(step)
                        .clamping(egui::SliderClamping::Always),
                )
                .changed()
            {
                changed = true;
            }
        });
    });
    changed
}
