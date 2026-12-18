use std::collections::BTreeSet;

use crate::error::{DiveError, Result};
use crate::model::{Dive, DiveComputer, DiveLog, DiveSite, TelemetrySnapshot};
use crate::time::NaiveDateTime;

/// Result of matching a video timestamp against a dive in a `DiveLog`.
#[derive(Debug, Clone, Copy)]
pub struct DiveMatch<'a> {
    pub dive: &'a Dive,
    pub site: Option<&'a DiveSite>,
    /// Elapsed seconds from the dive's start time to the matched timestamp.
    pub elapsed_s: f64,
}

impl DiveLog {
    /// Look up the dive site metadata for a dive, if it has a `divesite_id`.
    pub fn site_for<'a>(&'a self, dive: &Dive) -> Option<&'a DiveSite> {
        dive.divesite_id
            .as_deref()
            .and_then(|id| self.sites.get(id))
    }

    /// Match a UTC timestamp (e.g. from video `creation_time`) against the logbook.
    ///
    /// - `dive_tz_offset_secs`: timezone offset to convert `video_utc` into the timezone
    ///   used by Subsurface's stored timestamps (e.g. `0` if your dive computer stores UTC
    ///   like the Shearwater Teric, or `36000` for `+10:00` if your dive log stores local time).
    /// - `clock_offset_secs`: fine clock-drift adjustment added after timezone conversion.
    pub fn find_dive_at(
        &self,
        video_utc: NaiveDateTime,
        video_frac_s: f64,
        dive_tz_offset_secs: i64,
        clock_offset_secs: f64,
    ) -> Result<DiveMatch<'_>> {
        let target_secs =
            video_utc.to_unix_secs() as f64 + video_frac_s + dive_tz_offset_secs as f64 + clock_offset_secs;
        let target_dt = NaiveDateTime::from_unix_secs(target_secs.round() as i64);

        let mut nearest: Option<(&Dive, f64)> = None;

        for dive in &self.dives {
            let start = dive.start_time.to_unix_secs() as f64;
            let last_sample_s = dive
                .computers
                .first()
                .and_then(|c| c.samples.last())
                .map(|s| s.time_s)
                .unwrap_or(0);
            let effective_duration = f64::from(dive.duration_s.max(last_sample_s));
            let end = start + effective_duration;

            if target_secs >= start && target_secs <= end {
                return Ok(DiveMatch {
                    dive,
                    site: self.site_for(dive),
                    elapsed_s: target_secs - start,
                });
            }

            let signed_diff = start - target_secs;
            if nearest
                .as_ref()
                .is_none_or(|(_, best_diff)| signed_diff.abs() < best_diff.abs())
            {
                nearest = Some((dive, signed_diff));
            }
        }

        let nearest_summary = match nearest {
            Some((dive, diff_s)) => {
                let num = dive
                    .number
                    .map(|n| format!("#{n} "))
                    .unwrap_or_default();
                format!(
                    "{}{} (duration {}s, delta {:+.0}s)",
                    num, dive.start_time, dive.duration_s, diff_s
                )
            }
            None => "none (logbook is empty)".to_string(),
        };

        Err(DiveError::NoMatchingDive {
            target: target_dt,
            nearest_summary,
        })
    }

    /// Convenience wrapper that parses an RFC 3339 timestamp string (such as MP4 `creation_time`).
    pub fn find_dive_at_rfc3339(
        &self,
        creation_time: &str,
        dive_tz_offset_secs: i64,
        clock_offset_secs: f64,
    ) -> Result<DiveMatch<'_>> {
        let (utc, frac) = NaiveDateTime::parse_rfc3339_utc(creation_time)?;
        self.find_dive_at(utc, frac, dive_tz_offset_secs, clock_offset_secs)
    }
}

impl Dive {
    /// Look up telemetry at `elapsed_s` using the most recent recorded values
    /// from the primary dive computer (`computers[0]`).
    pub fn telemetry_at(&self, elapsed_s: f64) -> Result<TelemetrySnapshot> {
        self.telemetry_at_computer(0, elapsed_s)
    }

    /// Look up telemetry at `elapsed_s` using the most recent recorded values
    /// from a specific dive computer index.
    pub fn telemetry_at_computer(
        &self,
        computer_idx: usize,
        elapsed_s: f64,
    ) -> Result<TelemetrySnapshot> {
        let dc = self
            .computers
            .get(computer_idx)
            .ok_or(DiveError::NoDiveComputer {
                dive_start: self.start_time,
            })?;
        snapshot_computer(self, dc, elapsed_s)
    }
}

fn snapshot_computer(
    dive: &Dive,
    dc: &DiveComputer,
    elapsed_s: f64,
) -> Result<TelemetrySnapshot> {
    if dc.samples.is_empty() {
        return Err(DiveError::NoSamples {
            dive_start: dive.start_time,
        });
    }

    let samples = &dc.samples;
    let idx = latest_sample_index(samples, elapsed_s);
    let s = &samples[idx];

    let ndl_s = if s.in_deco == Some(true) {
        Some(0)
    } else {
        s.ndl_s
    };

    let (active_cylinder, active_gas_o2_pct, active_gas_he_pct) =
        resolve_active_gas(dive, dc, elapsed_s);

    let tank_pressures_bar = latest_pressures(samples, idx);

    Ok(TelemetrySnapshot {
        elapsed_s,
        depth_m: s.depth_m,
        temp_c: s.temp_c,
        active_cylinder,
        active_gas_o2_pct,
        active_gas_he_pct,
        tank_pressures_bar,
        ndl_s,
        tts_s: s.tts_s,
        rbt_s: s.rbt_s,
        cns_pct: s.cns_pct,
        in_deco: s.in_deco,
        stop_depth_m: s.stop_depth_m,
        stop_time_s: s.stop_time_s,
    })
}

/// Return the index of the latest sample with `time_s <= elapsed_s` (or `0` if before the first sample).
fn latest_sample_index(samples: &[crate::model::DiveSample], elapsed_s: f64) -> usize {
    let pos = samples.partition_point(|s| f64::from(s.time_s) <= elapsed_s);
    pos.saturating_sub(1)
}

fn resolve_active_gas(
    dive: &Dive,
    dc: &DiveComputer,
    elapsed_s: f64,
) -> (Option<usize>, Option<f32>, Option<f32>) {
    let mut latest_event = None;
    for ev in &dc.events {
        if ev.name == "gaschange" && f64::from(ev.time_s) <= elapsed_s {
            latest_event = Some(ev);
        }
    }

    if let Some(ev) = latest_event {
        let cyl = ev.cylinder.and_then(|idx| dive.cylinders.get(idx));
        let o2 = ev.o2_pct.or_else(|| cyl.and_then(|c| c.o2_pct));
        let he = ev.he_pct.or_else(|| cyl.and_then(|c| c.he_pct));
        (ev.cylinder, o2, he)
    } else if let Some(first_cyl) = dive.cylinders.first() {
        (Some(0), first_cyl.o2_pct, first_cyl.he_pct)
    } else {
        (None, None, None)
    }
}

/// Return the most recent recorded pressure at or before `up_to_idx` for each sensor.
fn latest_pressures(samples: &[crate::model::DiveSample], up_to_idx: usize) -> Vec<(usize, f32)> {
    let mut sensors = BTreeSet::new();
    for s in &samples[..=up_to_idx] {
        for &(sensor, _) in &s.pressures_bar {
            sensors.insert(sensor);
        }
    }

    let mut result = Vec::with_capacity(sensors.len());
    for sensor in sensors {
        if let Some(p) = samples[..=up_to_idx]
            .iter()
            .rev()
            .find_map(|s| s.pressures_bar.iter().find(|&&(id, _)| id == sensor).map(|&(_, p)| p))
        {
            result.push((sensor, p));
        }
    }
    result
}
