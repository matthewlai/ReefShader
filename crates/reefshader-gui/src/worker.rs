use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread::{self, JoinHandle};

use reefshader_core::colour::{ColourBackend, ColourPipeline};
use reefshader_core::config::{DiveOverlayConfig, FixedColourNorm, ProcessingConfig};
use reefshader_core::error::ReefShaderError;
use reefshader_core::overlay::{DiveLog, check_dive_match_with_log};
use reefshader_core::preview::{PreviewFrame, PreviewSession, export_snapshot_jpeg};
use reefshader_core::video::{
    ProcessSummary, TranscodeProgress, VideoMetadata, probe_creation_time,
};
use reefshader_dive::{CloudSyncResult, sync_subsurface_cloud};

use crate::state::DiveMatchStatus;

#[derive(Debug)]
pub enum WorkerCommand {
    LoadVideo {
        path: PathBuf,
        config: ProcessingConfig,
        max_preview_size: (u32, u32),
    },
    Seek {
        time_secs: f64,
        config: ProcessingConfig,
        max_preview_size: (u32, u32),
    },
    StepFrame {
        delta: i32,
        config: ProcessingConfig,
        max_preview_size: (u32, u32),
    },
    NextFrame {
        config: ProcessingConfig,
        max_preview_size: (u32, u32),
        streaming: bool,
    },
    ReprocessCurrent {
        config: ProcessingConfig,
        max_preview_size: (u32, u32),
    },
    AnalyzeCurrentFrame {
        config: ProcessingConfig,
        max_preview_size: (u32, u32),
    },
    SaveSnapshot {
        path: PathBuf,
        time_secs: f64,
        output_path: PathBuf,
        config: ProcessingConfig,
    },
    UnloadVideo,
    StartBatch {
        jobs: Vec<(usize, PathBuf, PathBuf, ProcessingConfig)>,
        cancel: Arc<AtomicBool>,
    },
    CheckDiveMatches {
        paths: Vec<PathBuf>,
        config: DiveOverlayConfig,
    },
    SyncSubsurfaceCloud {
        email: String,
        password: String,
    },
    Shutdown,
}

#[derive(Debug)]
pub enum WorkerEvent {
    VideoLoaded {
        metadata: VideoMetadata,
        colour_backend: ColourBackend,
    },
    FrameReady(PreviewFrame),
    FrameAnalyzed(FixedColourNorm),
    SnapshotSaved {
        output_path: PathBuf,
        width: u32,
        height: u32,
    },
    PlaybackEof,
    PreviewError {
        message: String,
    },
    BatchFileStarted {
        index: usize,
        input: PathBuf,
    },
    BatchFileProgress {
        index: usize,
        progress: TranscodeProgress,
    },
    BatchFileFinished {
        index: usize,
        result: Result<ProcessSummary, String>,
        cancelled: bool,
    },
    BatchFinished {
        cancelled: bool,
    },
    DiveMatchesChecked {
        results: Vec<(PathBuf, DiveMatchStatus)>,
    },
    SubsurfaceSynced {
        result: Result<CloudSyncResult, String>,
    },
}

pub struct WorkerHandle {
    cmd_tx: Sender<WorkerCommand>,
    evt_rx: Receiver<WorkerEvent>,
    join_handle: Option<JoinHandle<()>>,
}

impl WorkerHandle {
    pub fn spawn(egui_ctx: egui::Context) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let (evt_tx, evt_rx) = mpsc::channel();

        let join_handle = thread::Builder::new()
            .name("reefshader-worker".to_string())
            .spawn(move || worker_loop(cmd_rx, evt_tx, egui_ctx))
            .expect("Failed to spawn ReefShader worker thread");

        Self {
            cmd_tx,
            evt_rx,
            join_handle: Some(join_handle),
        }
    }

    pub fn send(&self, cmd: WorkerCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn poll_events(&self) -> Vec<WorkerEvent> {
        let mut events = Vec::new();
        while let Ok(evt) = self.evt_rx.try_recv() {
            events.push(evt);
        }
        events
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(WorkerCommand::Shutdown);
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

fn ensure_pipeline(
    slot: &mut Option<(bool, ColourPipeline)>,
    force_cpu: bool,
) -> Result<&mut ColourPipeline, ReefShaderError> {
    let needs_new = match slot {
        Some((cached_cpu, _)) => *cached_cpu != force_cpu,
        None => true,
    };
    if needs_new {
        let pipeline = ColourPipeline::new(force_cpu)?;
        *slot = Some((force_cpu, pipeline));
    }
    Ok(&mut slot.as_mut().unwrap().1)
}

fn send_event(tx: &Sender<WorkerEvent>, ctx: &egui::Context, evt: WorkerEvent) {
    let _ = tx.send(evt);
    ctx.request_repaint();
}

fn worker_loop(cmd_rx: Receiver<WorkerCommand>, evt_tx: Sender<WorkerEvent>, ctx: egui::Context) {
    let mut session: Option<PreviewSession> = None;
    let mut pipeline_slot: Option<(bool, ColourPipeline)> = None;
    let mut dive_log_cache: Option<(PathBuf, DiveLog)> = None;
    let mut creation_time_cache: HashMap<PathBuf, Option<String>> = HashMap::new();

    while let Ok(mut cmd) = cmd_rx.recv() {
        // Coalesce bursty Seek / ReprocessCurrent commands so slider drags stay fluid.
        loop {
            match cmd {
                WorkerCommand::Seek { .. } | WorkerCommand::ReprocessCurrent { .. } => {
                    match cmd_rx.try_recv() {
                        Ok(next_cmd) => match next_cmd {
                            WorkerCommand::Seek { .. }
                            | WorkerCommand::ReprocessCurrent { .. }
                            | WorkerCommand::LoadVideo { .. }
                            | WorkerCommand::UnloadVideo
                            | WorkerCommand::Shutdown => {
                                cmd = next_cmd;
                                continue;
                            }
                            other => {
                                // Process current cmd first, then handle `other`?
                                // In practice UI won't mix batch start with seek; run `other` next.
                                handle_command(
                                    cmd,
                                    &mut session,
                                    &mut pipeline_slot,
                                    &mut dive_log_cache,
                                    &mut creation_time_cache,
                                    &evt_tx,
                                    &ctx,
                                );
                                cmd = other;
                                break;
                            }
                        },
                        Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
                    }
                }
                _ => break,
            }
        }

        if matches!(cmd, WorkerCommand::Shutdown) {
            break;
        }

        handle_command(
            cmd,
            &mut session,
            &mut pipeline_slot,
            &mut dive_log_cache,
            &mut creation_time_cache,
            &evt_tx,
            &ctx,
        );
    }
}

fn handle_command(
    cmd: WorkerCommand,
    session: &mut Option<PreviewSession>,
    pipeline_slot: &mut Option<(bool, ColourPipeline)>,
    dive_log_cache: &mut Option<(PathBuf, DiveLog)>,
    creation_time_cache: &mut HashMap<PathBuf, Option<String>>,
    evt_tx: &Sender<WorkerEvent>,
    ctx: &egui::Context,
) {
    match cmd {
        WorkerCommand::LoadVideo {
            path,
            config,
            max_preview_size,
        } => {
            *session = None;
            match PreviewSession::open(&path) {
                Ok(mut new_session) => {
                    let metadata = new_session.metadata().clone();
                    match ensure_pipeline(pipeline_slot, config.force_cpu) {
                        Ok(pipeline) => {
                            let colour_backend = pipeline.backend();
                            send_event(
                                evt_tx,
                                ctx,
                                WorkerEvent::VideoLoaded {
                                    metadata,
                                    colour_backend,
                                },
                            );
                            match new_session.render_current_frame(
                                &config,
                                pipeline,
                                max_preview_size,
                                false,
                            ) {
                                Ok(frame) => {
                                    send_event(evt_tx, ctx, WorkerEvent::FrameReady(frame));
                                }
                                Err(err) => {
                                    send_event(
                                        evt_tx,
                                        ctx,
                                        WorkerEvent::PreviewError {
                                            message: err.to_string(),
                                        },
                                    );
                                }
                            }
                            *session = Some(new_session);
                        }
                        Err(err) => {
                            send_event(
                                evt_tx,
                                ctx,
                                WorkerEvent::PreviewError {
                                    message: err.to_string(),
                                },
                            );
                            *session = Some(new_session);
                        }
                    }
                }
                Err(err) => {
                    send_event(
                        evt_tx,
                        ctx,
                        WorkerEvent::PreviewError {
                            message: format!("Failed to open {}: {err}", path.display()),
                        },
                    );
                }
            }
        }
        WorkerCommand::Seek {
            time_secs,
            config,
            max_preview_size,
        } => {
            let Some(sess) = session.as_mut() else {
                return;
            };
            match sess.seek_to_secs(time_secs) {
                Ok(true) => match ensure_pipeline(pipeline_slot, config.force_cpu) {
                    Ok(pipeline) => {
                        match sess.render_current_frame(&config, pipeline, max_preview_size, false)
                        {
                            Ok(frame) => send_event(evt_tx, ctx, WorkerEvent::FrameReady(frame)),
                            Err(err) => send_event(
                                evt_tx,
                                ctx,
                                WorkerEvent::PreviewError {
                                    message: err.to_string(),
                                },
                            ),
                        }
                    }
                    Err(err) => send_event(
                        evt_tx,
                        ctx,
                        WorkerEvent::PreviewError {
                            message: err.to_string(),
                        },
                    ),
                },
                Ok(false) => send_event(evt_tx, ctx, WorkerEvent::PlaybackEof),
                Err(err) => send_event(
                    evt_tx,
                    ctx,
                    WorkerEvent::PreviewError {
                        message: format!("Seek failed: {err}"),
                    },
                ),
            }
        }
        WorkerCommand::StepFrame {
            delta,
            config,
            max_preview_size,
        } => {
            let Some(sess) = session.as_mut() else {
                return;
            };
            let decoded = if delta > 0 {
                let mut ok = true;
                for _ in 0..delta {
                    match sess.decode_next_frame() {
                        Ok(true) => {}
                        Ok(false) => {
                            ok = false;
                            break;
                        }
                        Err(err) => {
                            send_event(
                                evt_tx,
                                ctx,
                                WorkerEvent::PreviewError {
                                    message: err.to_string(),
                                },
                            );
                            return;
                        }
                    }
                }
                Ok(ok)
            } else if delta < 0 {
                let step = 1.0 / sess.metadata().fps.max(1.0);
                let target = (sess.current_time_secs() + (delta as f64) * step).max(0.0);
                sess.seek_to_secs(target)
            } else {
                Ok(sess.has_cached_frame())
            };

            match decoded {
                Ok(true) => match ensure_pipeline(pipeline_slot, config.force_cpu) {
                    Ok(pipeline) => {
                        match sess.render_current_frame(&config, pipeline, max_preview_size, false)
                        {
                            Ok(frame) => send_event(evt_tx, ctx, WorkerEvent::FrameReady(frame)),
                            Err(err) => send_event(
                                evt_tx,
                                ctx,
                                WorkerEvent::PreviewError {
                                    message: err.to_string(),
                                },
                            ),
                        }
                    }
                    Err(err) => send_event(
                        evt_tx,
                        ctx,
                        WorkerEvent::PreviewError {
                            message: err.to_string(),
                        },
                    ),
                },
                Ok(false) => send_event(evt_tx, ctx, WorkerEvent::PlaybackEof),
                Err(err) => send_event(
                    evt_tx,
                    ctx,
                    WorkerEvent::PreviewError {
                        message: err.to_string(),
                    },
                ),
            }
        }
        WorkerCommand::NextFrame {
            config,
            max_preview_size,
            streaming,
        } => {
            let Some(sess) = session.as_mut() else {
                return;
            };
            match sess.decode_next_frame() {
                Ok(true) => match ensure_pipeline(pipeline_slot, config.force_cpu) {
                    Ok(pipeline) => {
                        match sess.render_current_frame(
                            &config,
                            pipeline,
                            max_preview_size,
                            streaming,
                        ) {
                            Ok(frame) => send_event(evt_tx, ctx, WorkerEvent::FrameReady(frame)),
                            Err(err) => send_event(
                                evt_tx,
                                ctx,
                                WorkerEvent::PreviewError {
                                    message: err.to_string(),
                                },
                            ),
                        }
                    }
                    Err(err) => send_event(
                        evt_tx,
                        ctx,
                        WorkerEvent::PreviewError {
                            message: err.to_string(),
                        },
                    ),
                },
                Ok(false) => send_event(evt_tx, ctx, WorkerEvent::PlaybackEof),
                Err(err) => send_event(
                    evt_tx,
                    ctx,
                    WorkerEvent::PreviewError {
                        message: err.to_string(),
                    },
                ),
            }
        }
        WorkerCommand::ReprocessCurrent {
            config,
            max_preview_size,
        } => {
            let Some(sess) = session.as_mut() else {
                return;
            };
            match ensure_pipeline(pipeline_slot, config.force_cpu) {
                Ok(pipeline) => {
                    match sess.render_current_frame(&config, pipeline, max_preview_size, false) {
                        Ok(frame) => send_event(evt_tx, ctx, WorkerEvent::FrameReady(frame)),
                        Err(err) => send_event(
                            evt_tx,
                            ctx,
                            WorkerEvent::PreviewError {
                                message: err.to_string(),
                            },
                        ),
                    }
                }
                Err(err) => send_event(
                    evt_tx,
                    ctx,
                    WorkerEvent::PreviewError {
                        message: err.to_string(),
                    },
                ),
            }
        }
        WorkerCommand::AnalyzeCurrentFrame {
            config,
            max_preview_size,
        } => {
            let Some(sess) = session.as_mut() else {
                return;
            };
            match ensure_pipeline(pipeline_slot, config.force_cpu) {
                Ok(pipeline) => {
                    match sess.analyze_current_frame(&config, pipeline, max_preview_size) {
                        Ok(fixed) => send_event(evt_tx, ctx, WorkerEvent::FrameAnalyzed(fixed)),
                        Err(err) => send_event(
                            evt_tx,
                            ctx,
                            WorkerEvent::PreviewError {
                                message: err.to_string(),
                            },
                        ),
                    }
                }
                Err(err) => send_event(
                    evt_tx,
                    ctx,
                    WorkerEvent::PreviewError {
                        message: err.to_string(),
                    },
                ),
            }
        }
        WorkerCommand::SaveSnapshot {
            path,
            time_secs,
            output_path,
            config,
        } => match ensure_pipeline(pipeline_slot, config.force_cpu) {
            Ok(pipeline) => {
                match export_snapshot_jpeg(&path, time_secs, &output_path, &config, pipeline) {
                    Ok((width, height)) => send_event(
                        evt_tx,
                        ctx,
                        WorkerEvent::SnapshotSaved {
                            output_path,
                            width,
                            height,
                        },
                    ),
                    Err(err) => send_event(
                        evt_tx,
                        ctx,
                        WorkerEvent::PreviewError {
                            message: format!("Snapshot failed: {err}"),
                        },
                    ),
                }
            }
            Err(err) => send_event(
                evt_tx,
                ctx,
                WorkerEvent::PreviewError {
                    message: format!("Snapshot failed: {err}"),
                },
            ),
        },
        WorkerCommand::UnloadVideo => {
            *session = None;
        }
        WorkerCommand::StartBatch { jobs, cancel } => {
            let mut batch_cancelled = false;
            for (index, input, output, config) in jobs {
                if cancel.load(Ordering::Relaxed) {
                    batch_cancelled = true;
                    break;
                }
                send_event(
                    evt_tx,
                    ctx,
                    WorkerEvent::BatchFileStarted {
                        index,
                        input: input.clone(),
                    },
                );

                let mut on_progress = |progress: TranscodeProgress| {
                    send_event(
                        evt_tx,
                        ctx,
                        WorkerEvent::BatchFileProgress { index, progress },
                    );
                };

                let res = reefshader_core::process_video_with_progress(
                    &input,
                    &output,
                    &config,
                    Some(&cancel),
                    Some(&mut on_progress),
                );

                match res {
                    Ok(summary) => {
                        send_event(
                            evt_tx,
                            ctx,
                            WorkerEvent::BatchFileFinished {
                                index,
                                result: Ok(summary),
                                cancelled: false,
                            },
                        );
                    }
                    Err(ReefShaderError::Cancelled) => {
                        batch_cancelled = true;
                        send_event(
                            evt_tx,
                            ctx,
                            WorkerEvent::BatchFileFinished {
                                index,
                                result: Err("Cancelled".to_string()),
                                cancelled: true,
                            },
                        );
                        break;
                    }
                    Err(err) => {
                        send_event(
                            evt_tx,
                            ctx,
                            WorkerEvent::BatchFileFinished {
                                index,
                                result: Err(err.to_string()),
                                cancelled: false,
                            },
                        );
                    }
                }
            }
            send_event(
                evt_tx,
                ctx,
                WorkerEvent::BatchFinished {
                    cancelled: batch_cancelled,
                },
            );
        }
        WorkerCommand::CheckDiveMatches { paths, config } => {
            let Some(log_dir) = config.dive_log_dir.as_deref() else {
                let results = paths
                    .into_iter()
                    .map(|p| (p, DiveMatchStatus::NotConfigured))
                    .collect();
                send_event(evt_tx, ctx, WorkerEvent::DiveMatchesChecked { results });
                return;
            };

            let needs_load = dive_log_cache
                .as_ref()
                .is_none_or(|(cached_dir, _)| cached_dir != log_dir);
            if needs_load {
                match DiveLog::load_dir(log_dir) {
                    Ok(log) => {
                        *dive_log_cache = Some((log_dir.to_path_buf(), log));
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        let results = paths
                            .into_iter()
                            .map(|p| (p, DiveMatchStatus::NotFound(msg.clone())))
                            .collect();
                        send_event(evt_tx, ctx, WorkerEvent::DiveMatchesChecked { results });
                        return;
                    }
                }
            }

            let log = &dive_log_cache.as_ref().unwrap().1;
            let mut results = Vec::with_capacity(paths.len());
            for path in paths {
                let ct_res = if let Some(cached) = creation_time_cache.get(&path) {
                    Ok(cached.clone())
                } else {
                    match probe_creation_time(&path) {
                        Ok(ct) => {
                            creation_time_cache.insert(path.clone(), ct.clone());
                            Ok(ct)
                        }
                        Err(err) => Err(err),
                    }
                };

                let status = match ct_res {
                    Ok(ct) => match check_dive_match_with_log(&path, ct.as_deref(), &config, log) {
                        Ok(summary) => DiveMatchStatus::Found {
                            dive_number: summary.dive_number,
                            site_name: summary.site_name,
                            start_time: summary.start_time,
                        },
                        Err(err) => DiveMatchStatus::NotFound(err.to_string()),
                    },
                    Err(err) => DiveMatchStatus::NotFound(err.to_string()),
                };
                results.push((path, status));
            }
            send_event(evt_tx, ctx, WorkerEvent::DiveMatchesChecked { results });
        }
        WorkerCommand::SyncSubsurfaceCloud { email, password } => {
            match sync_subsurface_cloud(&email, &password) {
                Ok(sync_result) => {
                    *dive_log_cache = None;
                    if let Some(sess) = session.as_mut() {
                        sess.invalidate_dive_log_cache();
                    }
                    send_event(
                        evt_tx,
                        ctx,
                        WorkerEvent::SubsurfaceSynced {
                            result: Ok(sync_result),
                        },
                    );
                }
                Err(err) => {
                    send_event(
                        evt_tx,
                        ctx,
                        WorkerEvent::SubsurfaceSynced {
                            result: Err(err.to_string()),
                        },
                    );
                }
            }
        }
        WorkerCommand::Shutdown => {}
    }
}
