use std::path::PathBuf;

use egui::{Color32, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2};
use reefshader_core::config::{
    AUTO_WB_B_MAX, AUTO_WB_B_MIN, AUTO_WB_R_MIN, AspectRatio, ColourNormMethod,
    ColourProfile, FixedColourNorm, InputColourConfig, OutputBitDepth, OverlayFontWeight,
    RateControlMode, encoder_quality_spec, is_h264_encoder,
};
use reefshader_core::video::EncoderInfo;

use crate::state::{ClipLook, GlobalExportConfig};

#[derive(Debug, Default)]
pub struct ConfigPanelActions {
    pub preview_changed: bool,
    pub analyze_current_frame: bool,
    pub apply_look_to_checked: bool,
    pub load_dives: bool,
}

pub struct SubsurfaceCloudState<'a> {
    pub email: &'a mut String,
    pub password: &'a mut String,
    pub has_saved_password: bool,
    pub syncing: bool,
    pub status: Option<&'a str>,
    pub error: Option<&'a str>,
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
    subsurface_cloud: SubsurfaceCloudState<'_>,
    available_encoders: &[EncoderInfo],
    available_fonts: &[String],
    detected_colour_profile: Option<ColourProfile>,
    last_colour_params: Option<FixedColourNorm>,
    last_exposure_gain: Option<f32>,
    checked_count: usize,
    is_exporting: bool,
) -> ConfigPanelActions {
    let mut preview_changed = false;
    let mut analyze_current_frame = false;
    let mut apply_look_to_checked = false;
    let mut load_dives = false;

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
                // 0. Input Colour Profile (first colour stage, e.g. D-Log M -> Rec.709)
                section_frame(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Colour Profile").strong());
                        ui.with_layout(
                            egui::Layout::right_to_left(egui::Align::Center),
                            |ui| {
                                let prev = config.lut.profile;
                                egui::ComboBox::from_id_salt("colour_profile_combo")
                                    .selected_text(config.lut.profile.label())
                                    .width(135.0)
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(
                                            &mut config.lut.profile,
                                            InputColourConfig::Auto,
                                            InputColourConfig::Auto.label(),
                                        );
                                        for &profile in ColourProfile::ALL {
                                            ui.selectable_value(
                                                &mut config.lut.profile,
                                                InputColourConfig::Explicit(profile),
                                                profile.label(),
                                            );
                                        }
                                    });
                                if config.lut.profile != prev {
                                    preview_changed = true;
                                }
                            },
                        );
                    });

                    ui.add_space(4.0);
                    match config.lut.profile {
                        InputColourConfig::Auto => {
                            let detected_text = match detected_colour_profile {
                                Some(profile) => format!("Detected: {}", profile.label()),
                                None => "Detecting…".to_string(),
                            };
                            ui.label(RichText::new(detected_text).small().weak());
                        }
                        InputColourConfig::Explicit(ColourProfile::CustomLut) => {
                            let mut path_str = config
                                .lut
                                .custom_path
                                .as_ref()
                                .map(|p| p.to_string_lossy().into_owned())
                                .unwrap_or_default();
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut path_str)
                                    .desired_width(f32::INFINITY)
                                    .hint_text("Path to .cube 3D LUT file…"),
                            );
                            if resp.changed() {
                                let trimmed = path_str.trim();
                                config.lut.custom_path = if trimmed.is_empty() {
                                    None
                                } else {
                                    Some(PathBuf::from(trimmed))
                                };
                                preview_changed = true;
                            }
                            ui.add_space(2.0);
                            ui.horizontal(|ui| {
                                if ui.small_button("Browse .cube…").clicked() {
                                    if let Some(path) = rfd::FileDialog::new()
                                        .set_title("Select 3D LUT (.cube)")
                                        .add_filter("3D LUT (.cube)", &["cube"])
                                        .pick_file()
                                    {
                                        config.lut.custom_path = Some(path);
                                        preview_changed = true;
                                    }
                                }
                                if config.lut.custom_path.is_some()
                                    && ui.small_button("Clear").clicked()
                                {
                                    config.lut.custom_path = None;
                                    preview_changed = true;
                                }
                            });
                        }
                        InputColourConfig::Explicit(profile) => {
                            ui.label(RichText::new(profile.description()).small().weak());
                        }
                    }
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
                        ui.horizontal(|ui| {
                            ui.label("Method");
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let prev = config.colour_norm.method;
                                    egui::ComboBox::from_id_salt("colour_norm_method_combo")
                                        .selected_text(config.colour_norm.method.label())
                                        .width(155.0)
                                        .show_ui(ui, |ui| {
                                            for &method in ColourNormMethod::ALL {
                                                ui.selectable_value(
                                                    &mut config.colour_norm.method,
                                                    method,
                                                    method.label(),
                                                );
                                            }
                                        });
                                    if config.colour_norm.method != prev {
                                        preview_changed = true;
                                    }
                                },
                            );
                        });
                        ui.add_space(2.0);

                        match config.colour_norm.method {
                            ColourNormMethod::Ancuti => {
                                if labeled_slider_tip(
                                    ui,
                                    "Compensation",
                                    "Red/blue channel compensation strength from green (Ancuti 2018 alpha)",
                                    &mut config.colour_norm.ancuti.compensation,
                                    0.0..=2.0,
                                    0.05,
                                ) {
                                    preview_changed = true;
                                }
                                if labeled_slider_tip(
                                    ui,
                                    "Contrast Gamma",
                                    "Gamma exponent for the first fusion input (global contrast)",
                                    &mut config.colour_norm.ancuti.gamma_contrast,
                                    0.8..=3.0,
                                    0.05,
                                ) {
                                    preview_changed = true;
                                }
                                if labeled_slider_tip(
                                    ui,
                                    "Sharpen Strength",
                                    "Unsharp-mask detail strength for the second fusion input",
                                    &mut config.colour_norm.ancuti.sharpen_strength,
                                    0.0..=2.5,
                                    0.05,
                                ) {
                                    preview_changed = true;
                                }
                                if labeled_slider_tip(
                                    ui,
                                    "Max WB Gain",
                                    "Maximum Gray-World white-balance channel gain",
                                    &mut config.colour_norm.max_gain,
                                    1.0..=10.0,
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
                                egui::CollapsingHeader::new(RichText::new("Advanced").small())
                                    .id_salt("ancuti_advanced")
                                    .default_open(false)
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.label("Pyramid Levels");
                                            if ui
                                                .add(
                                                    egui::DragValue::new(
                                                        &mut config
                                                            .colour_norm
                                                            .ancuti
                                                            .pyramid_levels,
                                                    )
                                                    .range(1..=8),
                                                )
                                                .changed()
                                            {
                                                preview_changed = true;
                                            }
                                        });
                                    });
                            }
                            ColourNormMethod::Udcp => {
                        let is_fixed = config.colour_norm.fixed.is_some();

                        if labeled_slider_tip(
                            ui,
                            "Dehaze",
                            "Linear-light Underwater Dark Channel Prior (UDCP) backscatter removal strength",
                            &mut config.colour_norm.dehaze,
                            0.0..=1.0,
                            0.05,
                        ) {
                            preview_changed = true;
                        }
                        if labeled_slider_tip(
                            ui,
                            "Highlight Roll-off",
                            "Filmic highlight shoulder knee in linear light (1.0 = hard clip)",
                            &mut config.colour_norm.highlight_rolloff,
                            0.40..=1.0,
                            0.02,
                        ) {
                            preview_changed = true;
                        }

                        if labeled_slider_tip(
                            ui,
                            "Max Gain",
                            "Maximum luminance exposure gain",
                            &mut config.colour_norm.max_gain,
                            1.0..=25.0,
                            0.1,
                        ) {
                            preview_changed = true;
                        }
                        if labeled_slider_tip(
                            ui,
                            "Max Red WB Ratio",
                            "Maximum red-to-green white-balance gain multiplier",
                            &mut config.colour_norm.max_channel_ratio,
                            1.0..=4.0,
                            0.05,
                        ) {
                            preview_changed = true;
                        }

                        ui.add_enabled_ui(!is_fixed, |ui| {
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

                        let max_wb_r = config.colour_norm.auto_wb_r_max();
                        if let Some(ref mut fixed) = config.colour_norm.fixed {
                            let clamped_r = fixed.wb_r.clamp(AUTO_WB_R_MIN, max_wb_r);
                            let clamped_b = fixed.wb_b.clamp(AUTO_WB_B_MIN, AUTO_WB_B_MAX);
                            if (clamped_r - fixed.wb_r).abs() > 1e-5
                                || (clamped_b - fixed.wb_b).abs() > 1e-5
                            {
                                fixed.wb_r = clamped_r;
                                fixed.wb_b = clamped_b;
                                preview_changed = true;
                            }
                        }

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            let mut fixed_mode = config.colour_norm.fixed.is_some();
                            if ui.checkbox(&mut fixed_mode, "Fixed colour levels").changed() {
                                if fixed_mode {
                                    let mut initial = last_colour_params.unwrap_or_default();
                                    initial.wb_r = initial.wb_r.clamp(AUTO_WB_R_MIN, max_wb_r);
                                    initial.wb_b =
                                        initial.wb_b.clamp(AUTO_WB_B_MIN, AUTO_WB_B_MAX);
                                    config.colour_norm.fixed = Some(initial);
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
                                                "Analyze the current frame and lock white balance & luminance levels to automatic values",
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
                        let mut display_params = config
                            .colour_norm
                            .fixed
                            .or(last_colour_params)
                            .unwrap_or_default();
                        display_params.wb_r = display_params.wb_r.clamp(AUTO_WB_R_MIN, max_wb_r);
                        display_params.wb_b =
                            display_params.wb_b.clamp(AUTO_WB_B_MIN, AUTO_WB_B_MAX);
                        let display_exposure = last_exposure_gain.unwrap_or(1.0);

                        let mut fixed_edited = false;
                        ui.add_enabled_ui(is_fixed_interactive, |ui| {
                            if labeled_slider_tip(
                                ui,
                                "Red WB",
                                "Red white-balance gain relative to green (green WB is fixed at 1.0)",
                                &mut display_params.wb_r,
                                AUTO_WB_R_MIN..=max_wb_r,
                                0.01,
                            ) {
                                fixed_edited = true;
                            }
                            if labeled_slider_tip(
                                ui,
                                "Blue WB",
                                "Blue white-balance gain relative to green (green WB is fixed at 1.0)",
                                &mut display_params.wb_b,
                                AUTO_WB_B_MIN..=AUTO_WB_B_MAX,
                                0.01,
                            ) {
                                fixed_edited = true;
                            }
                        });

                        ui.add_space(2.0);
                        if rgb_levels_bar(
                            ui,
                            "Y",
                            Color32::from_rgb(48, 52, 58),
                            Color32::from_rgb(165, 175, 190),
                            Color32::from_rgb(220, 225, 232),
                            &mut display_params.luma_min,
                            &mut display_params.luma_max,
                            display_exposure,
                            is_fixed_interactive,
                        ) {
                            fixed_edited = true;
                        }

                        if fixed_edited {
                            if let Some(ref mut fixed) = config.colour_norm.fixed {
                                *fixed = display_params;
                                preview_changed = true;
                            }
                        }

                        egui::CollapsingHeader::new(RichText::new("Advanced").small())
                            .id_salt("colour_norm_advanced")
                            .default_open(false)
                            .show(ui, |ui| {
                                ui.add_enabled_ui(!is_fixed, |ui| {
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
                            }
                        }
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
                        let mut underwater =
                            (config.gyroflow.light_refraction_coefficient - 1.0).abs() > 1e-6;
                        if ui
                            .checkbox(&mut underwater, "Underwater Lens Correction")
                            .changed()
                        {
                            config.gyroflow.light_refraction_coefficient =
                                if underwater { 1.33 } else { 1.0 };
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
                                ui.add_enabled_ui(underwater, |ui| {
                                    if labeled_slider_f64(
                                        ui,
                                        "Refraction Index",
                                        &mut config.gyroflow.light_refraction_coefficient,
                                        1.01..=1.60,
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
                            let managed_log_dir = global_export.dive_overlay.dive_log_dir.clone();
                            *global_export = GlobalExportConfig::default();
                            global_export.dive_overlay.dive_log_dir = managed_log_dir;
                            preview_changed = true;
                        }
                    });
                });
                ui.separator();

                // 4. Aspect Ratio & Resolution Scaling
                section_frame(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Aspect Ratio").strong());
                        ui.with_layout(
                            egui::Layout::right_to_left(egui::Align::Center),
                            |ui| {
                                let prev_ar = global_export.output.aspect_ratio;
                                egui::ComboBox::from_id_salt("export_aspect_ratio_combo")
                                    .selected_text(global_export.output.aspect_ratio.label())
                                    .width(155.0)
                                    .show_ui(ui, |ui| {
                                        for &ar in AspectRatio::ALL {
                                            ui.selectable_value(
                                                &mut global_export.output.aspect_ratio,
                                                ar,
                                                ar.label(),
                                            );
                                        }
                                    });
                                if global_export.output.aspect_ratio != prev_ar {
                                    preview_changed = true;
                                }
                            },
                        );
                    });
                    ui.label(
                        RichText::new("Scroll or pinch in the preview to zoom; drag to pan crop.")
                            .small()
                            .weak(),
                    );

                    ui.add_space(6.0);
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
                            RichText::new(
                                "Height is computed automatically from the target aspect ratio.",
                            )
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

                        // Subsurface Cloud credentials & sync
                        ui.label(RichText::new("Subsurface Cloud").small().strong());
                        ui.add_space(2.0);
                        ui.add_enabled_ui(!subsurface_cloud.syncing, |ui| {
                            egui::Grid::new("subsurface_cloud_grid")
                                .num_columns(2)
                                .spacing([6.0, 4.0])
                                .show(ui, |ui| {
                                    ui.label("Email");
                                    ui.add(
                                        egui::TextEdit::singleline(subsurface_cloud.email)
                                            .desired_width(f32::INFINITY)
                                            .hint_text("you@example.com"),
                                    );
                                    ui.end_row();

                                    ui.label("Password");
                                    let pw_hint = if subsurface_cloud.has_saved_password
                                        && subsurface_cloud.password.is_empty()
                                    {
                                        "Saved in keychain (leave blank to use)"
                                    } else {
                                        "Subsurface Cloud password"
                                    };
                                    ui.add(
                                        egui::TextEdit::singleline(subsurface_cloud.password)
                                            .password(true)
                                            .desired_width(f32::INFINITY)
                                            .hint_text(pw_hint),
                                    );
                                    ui.end_row();
                                });
                        });

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            let can_sync = !subsurface_cloud.syncing
                                && !subsurface_cloud.email.trim().is_empty()
                                && (!subsurface_cloud.password.is_empty()
                                    || subsurface_cloud.has_saved_password);
                            let btn_label = if subsurface_cloud.syncing {
                                "Syncing…"
                            } else {
                                "Load Dives"
                            };
                            if ui
                                .add_enabled(can_sync, egui::Button::new(btn_label).small())
                                .on_hover_text(
                                    "Clone or pull your Subsurface Cloud dive log into the local cache",
                                )
                                .clicked()
                            {
                                load_dives = true;
                            }
                            if subsurface_cloud.syncing {
                                ui.spinner();
                            }
                        });

                        if let Some(err) = subsurface_cloud.error {
                            ui.add_space(2.0);
                            ui.label(
                                RichText::new(err)
                                    .small()
                                    .color(Color32::from_rgb(230, 120, 100)),
                            );
                        } else if let Some(status) = subsurface_cloud.status {
                            ui.add_space(2.0);
                            ui.label(RichText::new(status).small().weak());
                        } else {
                            ui.add_space(2.0);
                            ui.label(
                                RichText::new("Press Load Dives to sync from Subsurface Cloud.")
                                    .small()
                                    .weak(),
                            );
                        }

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

                    let prev_effective_codec = global_export
                        .encode
                        .codec
                        .as_deref()
                        .or_else(|| available_encoders.first().map(|e| e.name.as_str()))
                        .map(str::to_string);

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

                    let effective_codec = global_export
                        .encode
                        .codec
                        .as_deref()
                        .or_else(|| available_encoders.first().map(|e| e.name.as_str()));

                    if prev_effective_codec.as_deref() != effective_codec {
                        let prev_spec = prev_effective_codec
                            .as_deref()
                            .and_then(encoder_quality_spec);
                        let new_spec = effective_codec.and_then(encoder_quality_spec);
                        if prev_spec != new_spec {
                            global_export.encode.quality = new_spec.map(|s| s.default);
                        }
                    }

                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        ui.label("Bit Depth");
                        egui::ComboBox::from_id_salt("encode_bit_depth_combo")
                            .selected_text(global_export.encode.bit_depth.label())
                            .show_ui(ui, |ui| {
                                for &depth in OutputBitDepth::ALL {
                                    ui.selectable_value(
                                        &mut global_export.encode.bit_depth,
                                        depth,
                                        depth.label(),
                                    );
                                }
                            });
                    });

                    if global_export.encode.bit_depth == OutputBitDepth::Bit10
                        && effective_codec.is_some_and(is_h264_encoder)
                    {
                        ui.label(
                            RichText::new(
                                "Warning: 10-bit H.264 is not well supported by most players or hardware encoders. Consider HEVC for 10-bit.",
                            )
                            .small()
                            .color(Color32::from_rgb(235, 165, 65)),
                        );
                    }

                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        ui.label("Rate Control");
                        egui::ComboBox::from_id_salt("encode_rate_control_combo")
                            .selected_text(global_export.encode.rate_control.label())
                            .show_ui(ui, |ui| {
                                for &mode in RateControlMode::ALL {
                                    ui.selectable_value(
                                        &mut global_export.encode.rate_control,
                                        mode,
                                        mode.label(),
                                    );
                                }
                            });
                    });

                    ui.add_space(2.0);
                    match global_export.encode.rate_control {
                        RateControlMode::Bitrate => {
                            ui.horizontal(|ui| {
                                ui.label("Bitrate (Mbps)");
                                ui.add(
                                    egui::Slider::new(
                                        &mut global_export.encode.bitrate_mbps,
                                        1..=200,
                                    )
                                    .clamping(egui::SliderClamping::Always),
                                );
                            });
                        }
                        RateControlMode::Quality => {
                            if let Some(spec) = effective_codec.and_then(encoder_quality_spec) {
                                let mut q = global_export
                                    .encode
                                    .quality
                                    .unwrap_or(spec.default)
                                    .clamp(spec.min, spec.max);
                                if global_export.encode.quality != Some(q) {
                                    global_export.encode.quality = Some(q);
                                }
                                ui.horizontal(|ui| {
                                    ui.label(spec.param_label);
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut q, spec.min..=spec.max)
                                                .clamping(egui::SliderClamping::Always),
                                        )
                                        .changed()
                                    {
                                        global_export.encode.quality = Some(q);
                                    }
                                });
                                let dir_hint = if spec.higher_is_better {
                                    "higher = better"
                                } else {
                                    "lower = better"
                                };
                                ui.label(
                                    RichText::new(format!(
                                        "Range {}–{} ({}, default {})",
                                        spec.min, spec.max, dir_hint, spec.default
                                    ))
                                    .small()
                                    .weak(),
                                );
                            } else {
                                ui.label(
                                    RichText::new("No quality scale defined for selected encoder.")
                                        .small()
                                        .color(Color32::from_rgb(230, 140, 80)),
                                );
                            }
                        }
                    }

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
        load_dives,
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

fn labeled_slider_tip(
    ui: &mut Ui,
    label: &str,
    tooltip: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    step: f64,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(label).on_hover_text(tooltip);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add(
                    egui::Slider::new(value, range)
                        .step_by(step)
                        .clamping(egui::SliderClamping::Always),
                )
                .on_hover_text(tooltip)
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
            "Luminance ({label}) — Black: {:.3}, White: {:.3} (Exposure: {:.2}×){}",
            *min_val,
            *max_val,
            gain,
            if enabled {
                "\nDrag left handle for black level, right handle for white level"
            } else {
                "\nEnable 'Fixed colour levels' to adjust"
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
