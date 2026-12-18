use std::collections::HashSet;
use std::path::PathBuf;

use reefshader_dive::{DiveError, DiveLog, NaiveDateTime};

fn subsurface_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test_files/subsurface_dives")
}

#[test]
fn load_full_subsurface_logbook() {
    let log = DiveLog::load_dir(&subsurface_dir()).expect("should parse all dives cleanly");

    assert_eq!(log.version, 3);
    assert_eq!(log.dives.len(), 131);
    assert_eq!(log.trips.len(), 9);
    assert_eq!(log.sites.len(), 95);

    // Dives must be sorted chronologically.
    for pair in log.dives.windows(2) {
        assert!(
            pair[0].start_time <= pair[1].start_time,
            "dives out of order: {} > {}",
            pair[0].start_time,
            pair[1].start_time
        );
    }

    // All three dive computer models present in the dataset should parse.
    let models: HashSet<&str> = log
        .dives
        .iter()
        .flat_map(|d| d.computers.iter().map(|c| c.model.as_str()))
        .collect();
    assert!(models.contains("Shearwater Teric"));
    assert!(models.contains("Suunto Vyper"));
    assert!(models.contains("Aqualung i770R"));

    // Verify GPS site parsing.
    let negril = log.sites.get("1dfa5381").expect("Negril site should exist");
    assert_eq!(negril.name, "Negril");
    let (lat, lon) = negril.gps.expect("Negril should have GPS coordinates");
    assert!((lat - 18.269066).abs() < 1e-5);
    assert!((lon - (-78.394309)).abs() < 1e-5);

    // Verify month-spanning trip directory timestamp (2026/07/31-Scallops/08-01-Sat-15=55=16).
    let dive_117 = log
        .dives
        .iter()
        .find(|d| d.number == Some(117))
        .expect("Dive 117 should exist");
    assert_eq!(
        dive_117.start_time,
        NaiveDateTime::new(2026, 8, 1, 15, 55, 16).unwrap()
    );
    assert_eq!(
        dive_117.trip_location.as_deref(),
        Some("Scallops, Portland")
    );

    // Verify multiline quoted notes parsing (Dive 63).
    let dive_63 = log
        .dives
        .iter()
        .find(|d| d.number == Some(63))
        .expect("Dive 63 should exist");
    let notes = dive_63.notes.as_deref().expect("Dive 63 should have notes");
    assert!(notes.contains("4.5kg 2+2+0.5"));
    assert!(notes.contains("10/2 oclock"));
}

#[test]
fn match_wobbegong_video_timestamp_and_interpolate() {
    let log = DiveLog::load_dir(&subsurface_dir()).unwrap();

    // Exact creation_time from test_files/wobbegong.mp4 (DJI Osmo Action 6, UTC).
    let matched = log
        .find_dive_at_rfc3339("2026-12-15T00:58:29.000000Z", 0, 0.0)
        .expect("wobbegong.mp4 creation_time should match Dive 127");

    assert_eq!(matched.dive.number, Some(127));
    assert_eq!(
        matched.dive.start_time,
        NaiveDateTime::new(2026, 12, 15, 0, 25, 26).unwrap()
    );
    // 00:58:29 - 00:25:26 = 33m03s = 1983s
    assert!((matched.elapsed_s - 1983.0).abs() < 1e-6);

    let snap = matched.dive.telemetry_at(matched.elapsed_s).unwrap();
    assert!(snap.depth_m > 0.0 && snap.depth_m <= 23.2);
    assert_eq!(snap.active_cylinder, Some(0));
    assert_eq!(snap.active_gas_o2_pct, Some(32.0));
    assert!(snap.temp_c.is_some());
    assert!(snap.ndl_s.is_some());
    assert!(snap.tts_s.is_some());
    assert!(!snap.tank_pressures_bar.is_empty());
}

#[test]
fn deco_dive_delta_expansion_and_gas_switch() {
    let log = DiveLog::load_dir(&subsurface_dir()).unwrap();

    // Scapa Flow deco dive with EAN32 backgas + EAN54 deco gas (2025-07-28 15:33:19).
    let deco_start = NaiveDateTime::new(2025, 7, 28, 15, 33, 19).unwrap();
    let dive = log
        .dives
        .iter()
        .find(|d| d.start_time == deco_start)
        .expect("Scapa Flow deco dive should exist");

    // At 25:00 (1500s): between 22:50 (stoptime=2:00) and 26:20 (stoptime=3:00).
    // in_deco=1 and stopdepth=6.0m were set at 20:30 and delta-omitted on later lines.
    let mid_deco = dive.telemetry_at(25.0 * 60.0).unwrap();
    assert_eq!(mid_deco.in_deco, Some(true));
    assert_eq!(mid_deco.stop_depth_m, Some(6.0));
    assert_eq!(mid_deco.stop_time_s, Some(120));
    assert_eq!(mid_deco.ndl_s, Some(0));
    assert_eq!(mid_deco.active_cylinder, Some(0));
    assert_eq!(mid_deco.active_gas_o2_pct, Some(32.0));

    // At 39:00 (2340s): after gaschange at 38:10 to cylinder 1 (EAN54), still in deco.
    let on_deco_gas = dive.telemetry_at(39.0 * 60.0).unwrap();
    assert_eq!(on_deco_gas.in_deco, Some(true));
    assert_eq!(on_deco_gas.stop_depth_m, Some(6.0));
    assert_eq!(on_deco_gas.active_cylinder, Some(1));
    assert_eq!(on_deco_gas.active_gas_o2_pct, Some(54.0));

    // At 43:00 (2580s): after deco cleared at 42:30 (in_deco=0 stopdepth=0.0m ndl=99:00).
    let cleared = dive.telemetry_at(43.0 * 60.0).unwrap();
    assert_eq!(cleared.in_deco, Some(false));
    assert_eq!(cleared.stop_depth_m, None);
    assert_eq!(cleared.stop_time_s, None);
    assert_eq!(cleared.ndl_s, Some(99 * 60));
}

#[test]
fn telemetry_uses_most_recent_values_without_interpolation() {
    let log = DiveLog::load_dir(&subsurface_dir()).unwrap();
    let dive_127 = log
        .dives
        .iter()
        .find(|d| d.number == Some(127))
        .expect("Dive 127 should exist");

    // Between 0:20 (3.4m, 23.0°C) and 0:30 (5.9m), 0:25 should hold 0:20's exact values.
    let mid = dive_127.telemetry_at(25.0).unwrap();
    assert!((mid.depth_m - 3.4).abs() < 1e-6);
    assert_eq!(mid.temp_c, Some(23.0));

    // In Dive 127: 15:20 has 140.791bar:0, 15:30 has no pressure, 15:40 has 139.55bar:0.
    // At 15:30, pressure holds the most recent reading from 15:20 (140.791 bar).
    let snap = dive_127.telemetry_at(15.0 * 60.0 + 30.0).unwrap();
    let p0 = snap
        .tank_pressures_bar
        .iter()
        .find(|&&(sensor, _)| sensor == 0)
        .map(|&(_, p)| p)
        .expect("sensor 0 pressure should hold most recent reading");
    assert!((p0 - 140.791).abs() < 1e-4, "got {p0}, expected 140.791");
}

#[test]
fn computer_agnostic_suunto_vyper_and_aqualung_i770r() {
    let log = DiveLog::load_dir(&subsurface_dir()).unwrap();

    // Suunto Vyper (no NDL, no AI pressure).
    let vyper_dive = log
        .dives
        .iter()
        .find(|d| d.computers.first().is_some_and(|c| c.model == "Suunto Vyper"))
        .expect("Suunto Vyper dive should exist");
    let snap = vyper_dive.telemetry_at(30.0).unwrap();
    assert!(snap.depth_m > 0.0);
    assert_eq!(snap.ndl_s, None);
    assert_eq!(snap.in_deco, None);
    assert!(snap.tank_pressures_bar.is_empty());

    // Aqualung i770R (bare `bar` pressure mapped to sensor 0, 2-second sampling).
    let aqualung_dive = log
        .dives
        .iter()
        .find(|d| {
            d.computers
                .first()
                .is_some_and(|c| c.model == "Aqualung i770R")
        })
        .expect("Aqualung i770R dive should exist");
    let snap = aqualung_dive.telemetry_at(15.0).unwrap();
    assert!(snap.depth_m > 0.0);
    assert!(snap.ndl_s.is_some());
    assert!(snap.tank_pressures_bar.iter().any(|&(s, _)| s == 0));
}

#[test]
fn unmatched_timestamp_fails_early_with_nearest_dive_diagnostic() {
    let log = DiveLog::load_dir(&subsurface_dir()).unwrap();

    // Same timestamp as wobbegong.mp4, but wrongly shifted by +10 hours.
    let err = log
        .find_dive_at_rfc3339("2026-12-15T00:58:29.000000Z", 10 * 3600, 0.0)
        .expect_err("wrong timezone offset should fail to match");

    match err {
        DiveError::NoMatchingDive { nearest_summary, .. } => {
            assert!(
                nearest_summary.contains("#127"),
                "expected nearest dive #127 in error, got: {nearest_summary}"
            );
        }
        other => panic!("expected NoMatchingDive, got: {other:?}"),
    }
}
