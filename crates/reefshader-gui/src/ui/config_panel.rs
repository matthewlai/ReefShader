use egui::{RichText, Ui};
use reefshader_core::config::ProcessingConfig;
use reefshader_core::video::EncoderInfo;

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

/// Renders the right-hand configuration panel.
/// Returns `true` if any processing parameter that affects preview changed.
pub fn show_config_panel(
    ui: &mut Ui,
    config: &mut ProcessingConfig,
    available_encoders: &[EncoderInfo],
    advanced_options: &mut bool,
    is_exporting: bool,
) -> bool {
    let mut preview_changed = false;

    ui.horizontal(|ui| {
        ui.heading("Settings");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add_enabled_ui(!is_exporting, |ui| {
                if ui.small_button("Reset Defaults").clicked() {
                    *config = ProcessingConfig::default();
                    preview_changed = true;
                }
            });
        });
    });

    ui.checkbox(advanced_options, "Advanced options");

    ui.separator();

    egui::ScrollArea::vertical()
        .id_salt("config_panel_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.add_enabled_ui(!is_exporting, |ui| {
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

                        if *advanced_options {
                            egui::CollapsingHeader::new(RichText::new("Advanced").small())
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
                        let underwater_label = if *advanced_options {
                            "Underwater Lens Correction"
                        } else {
                            "Underwater Lens Correction (n = 1.33)"
                        };
                        if ui
                            .checkbox(&mut config.gyroflow.underwater, underwater_label)
                            .changed()
                        {
                            if !*advanced_options && config.gyroflow.underwater {
                                config.gyroflow.light_refraction_coefficient = 1.33;
                            }
                            preview_changed = true;
                        }

                        if *advanced_options && config.gyroflow.underwater {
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

                        if *advanced_options {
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
                        }
                    });
                });

                ui.add_space(6.0);

                // 4. Resolution Scaling
                section_frame(ui, |ui| {
                    let prev_enabled = config.scaling.enabled;
                    ui.checkbox(
                        &mut config.scaling.enabled,
                        RichText::new("Resolution Scaling").strong(),
                    );
                    if config.scaling.enabled && !prev_enabled && config.scaling.width.is_none() {
                        config.scaling.width = Some(1920);
                    }

                    ui.add_enabled_ui(config.scaling.enabled, |ui| {
                        ui.add_space(4.0);
                        let mut preset = match config.scaling.width {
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
                            config.scaling.width = match preset {
                                ScalingPreset::Original => None,
                                ScalingPreset::Uhd4K => Some(3840),
                                ScalingPreset::Fhd1080 => Some(1920),
                                ScalingPreset::Hd720 => Some(1280),
                                ScalingPreset::Custom => Some(config.scaling.width.unwrap_or(1920)),
                            };
                        }
                        if preset == ScalingPreset::Custom {
                            let mut w = config.scaling.width.unwrap_or(1920);
                            ui.horizontal(|ui| {
                                ui.label("Custom Width (px)");
                                if ui.add(egui::DragValue::new(&mut w).range(160..=7680).speed(16)).changed() {
                                    config.scaling.width = Some(w);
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

                // 5. Output & Encoding
                section_frame(ui, |ui| {
                    ui.label(RichText::new("Output & Encoding").strong());
                    ui.add_space(4.0);

                    ui.checkbox(
                        &mut config.output.side_by_side,
                        "Side-by-side export (processed / original)",
                    );

                    ui.add_space(4.0);
                    let selected_codec_label = match config.encode.codec.as_deref() {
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
                                    &mut config.encode.codec,
                                    None,
                                    "Auto (Best Available)",
                                );
                                for enc in available_encoders {
                                    ui.selectable_value(
                                        &mut config.encode.codec,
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
                            egui::Slider::new(&mut config.encode.bitrate_mbps, 1..=200)
                                .clamping(egui::SliderClamping::Always),
                        );
                    });

                    if *advanced_options {
                        ui.add_space(4.0);
                        if ui
                            .checkbox(&mut config.force_cpu, "Force CPU processing (disable GPU)")
                            .changed()
                        {
                            preview_changed = true;
                        }
                    }
                });
            });
        });

    preview_changed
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
