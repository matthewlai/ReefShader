use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::time::NaiveDateTime;

/// A parsed Subsurface dive log containing sites, trips, and chronologically sorted dives.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiveLog {
    pub version: u32,
    pub sites: HashMap<String, DiveSite>,
    pub trips: Vec<Trip>,
    pub dives: Vec<Dive>,
}

/// A dive site entry from `01-Divesites/Site-<id>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiveSite {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub notes: Option<String>,
    pub gps: Option<(f64, f64)>,
}

/// A dive trip entry from `00-Trip`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Trip {
    pub start_time: NaiveDateTime,
    pub location: String,
    pub notes: Option<String>,
}

/// A single dive with metadata, cylinders, weights, and one or more dive computer profiles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dive {
    pub number: Option<u32>,
    pub start_time: NaiveDateTime,
    pub duration_s: u32,
    pub divesite_id: Option<String>,
    pub trip_location: Option<String>,
    pub divemaster: Option<String>,
    pub buddy: Option<String>,
    pub suit: Option<String>,
    pub notes: Option<String>,
    pub tags: Vec<String>,
    pub cylinders: Vec<Cylinder>,
    pub weights: Vec<WeightSystem>,
    pub computers: Vec<DiveComputer>,
}

/// A gas cylinder configured on a dive.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Cylinder {
    pub description: Option<String>,
    pub volume_l: Option<f32>,
    pub work_pressure_bar: Option<f32>,
    pub start_pressure_bar: Option<f32>,
    pub end_pressure_bar: Option<f32>,
    pub o2_pct: Option<f32>,
    pub he_pct: Option<f32>,
    pub mod_depth_m: Option<f32>,
    pub cylinder_use: Option<String>,
}

/// A weight system entry on a dive.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WeightSystem {
    pub weight_kg: Option<f32>,
    pub description: Option<String>,
}

/// A dive computer profile recorded for a dive (`Divecomputer`, `Divecomputer-1`, ...).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiveComputer {
    pub model: String,
    pub device_id: Option<String>,
    pub dive_id: Option<String>,
    pub max_depth_m: Option<f32>,
    pub mean_depth_m: Option<f32>,
    pub water_temp_c: Option<f32>,
    pub air_temp_c: Option<f32>,
    pub surface_pressure_bar: Option<f32>,
    pub salinity_g_l: Option<f32>,
    pub extra: HashMap<String, String>,
    pub events: Vec<DiveEvent>,
    pub samples: Vec<DiveSample>,
}

/// A discrete event recorded during a dive (e.g. `gaschange`, `ascent`, `surface`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiveEvent {
    pub time_s: u32,
    pub event_type: Option<u32>,
    pub flags: Option<u32>,
    pub name: String,
    pub cylinder: Option<usize>,
    pub o2_pct: Option<f32>,
    pub he_pct: Option<f32>,
}

/// A single profile sample with Subsurface's delta-encoded sticky fields already expanded.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiveSample {
    pub time_s: u32,
    pub depth_m: f32,
    pub temp_c: Option<f32>,
    /// Tank pressures recorded on this sample as `(sensor_index, bar)`.
    /// Kept sparse per sample so interpolation can bridge brief AI transmitter dropouts.
    pub pressures_bar: Vec<(usize, f32)>,
    pub ndl_s: Option<u32>,
    pub tts_s: Option<u32>,
    pub rbt_s: Option<u32>,
    pub cns_pct: Option<u8>,
    pub in_deco: Option<bool>,
    pub stop_depth_m: Option<f32>,
    pub stop_time_s: Option<u32>,
}

/// Computer-agnostic telemetry snapshot at a specific moment in a dive (most recent recorded values).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub elapsed_s: f64,
    pub depth_m: f32,
    pub temp_c: Option<f32>,
    pub active_cylinder: Option<usize>,
    pub active_gas_o2_pct: Option<f32>,
    pub active_gas_he_pct: Option<f32>,
    pub tank_pressures_bar: Vec<(usize, f32)>,
    pub ndl_s: Option<u32>,
    pub tts_s: Option<u32>,
    pub rbt_s: Option<u32>,
    pub cns_pct: Option<u8>,
    pub in_deco: Option<bool>,
    pub stop_depth_m: Option<f32>,
    pub stop_time_s: Option<u32>,
}
