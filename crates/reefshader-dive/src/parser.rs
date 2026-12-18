use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::error::{DiveError, Result};
use crate::model::{
    Cylinder, Dive, DiveComputer, DiveEvent, DiveLog, DiveSample, DiveSite, Trip, WeightSystem,
};
use crate::time::{NaiveDateTime, parse_duration_secs};

/// Load a Subsurface Git-format dive log from a checked-out directory on disk.
pub fn load_subsurface_dir(root: &Path) -> Result<DiveLog> {
    let meta_path = root.join("00-Subsurface");
    if !meta_path.is_file() {
        return Err(DiveError::InvalidLayout {
            path: root.to_path_buf(),
            message: "missing required 00-Subsurface file".to_string(),
        });
    }
    let version = parse_root_metadata(&meta_path)?;

    let mut sites = HashMap::new();
    let sites_dir = root.join("01-Divesites");
    if sites_dir.is_dir() {
        for entry in read_dir_sorted(&sites_dir)? {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(id) = name.strip_prefix("Site-") {
                let site = parse_site_file(&path, id)?;
                sites.insert(site.id.clone(), site);
            }
        }
    }

    let mut trips = Vec::new();
    let mut dives = Vec::new();

    for year_entry in read_dir_sorted(root)? {
        let year_path = year_entry.path();
        if !year_path.is_dir() {
            continue;
        }
        let Some(year_name) = year_path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if year_name.len() != 4 || !year_name.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let year: i32 = year_name.parse().map_err(|_| DiveError::InvalidLayout {
            path: year_path.clone(),
            message: format!("invalid year directory '{year_name}'"),
        })?;

        for month_entry in read_dir_sorted(&year_path)? {
            let month_path = month_entry.path();
            if !month_path.is_dir() {
                continue;
            }
            let Some(month_name) = month_path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if month_name.len() != 2 || !month_name.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let month: u8 = month_name.parse().map_err(|_| DiveError::InvalidLayout {
                path: month_path.clone(),
                message: format!("invalid month directory '{month_name}'"),
            })?;

            for child_entry in read_dir_sorted(&month_path)? {
                let child_path = child_entry.path();
                if !child_path.is_dir() {
                    continue;
                }
                let trip_file = child_path.join("00-Trip");
                if trip_file.is_file() {
                    let trip = parse_trip_file(&trip_file)?;
                    let trip_loc = trip.location.clone();
                    trips.push(trip);

                    for dive_entry in read_dir_sorted(&child_path)? {
                        let dive_dir = dive_entry.path();
                        if !dive_dir.is_dir() {
                            continue;
                        }
                        let dive =
                            parse_dive_dir(&dive_dir, year, month, Some(trip_loc.clone()))?;
                        dives.push(dive);
                    }
                } else {
                    let dive = parse_dive_dir(&child_path, year, month, None)?;
                    dives.push(dive);
                }
            }
        }
    }

    dives.sort_by_key(|d| d.start_time);
    trips.sort_by_key(|t| t.start_time);

    Ok(DiveLog {
        version,
        sites,
        trips,
        dives,
    })
}

fn read_dir_sorted(dir: &Path) -> Result<Vec<fs::DirEntry>> {
    let mut entries: Vec<fs::DirEntry> = fs::read_dir(dir)
        .map_err(|source| DiveError::Io {
            path: dir.to_path_buf(),
            source,
        })?
        .collect::<std::io::Result<Vec<_>>>()
        .map_err(|source| DiveError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
    entries.sort_by_key(|e| e.file_name());
    Ok(entries)
}

fn read_to_string(path: &Path) -> Result<String> {
    fs::read_to_string(path).map_err(|source| DiveError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn parse_err(path: &Path, line: usize, message: impl Into<String>) -> DiveError {
    DiveError::Parse {
        path: path.to_path_buf(),
        line,
        message: message.into(),
    }
}

fn parse_root_metadata(path: &Path) -> Result<u32> {
    let content = read_to_string(path)?;
    let mut version: Option<u32> = None;
    for (line_no, line) in logical_lines(&content, path)? {
        let tokens = tokenize_line(&line, path, line_no)?;
        if tokens.first().map(String::as_str) == Some("version") {
            let v_str = tokens
                .get(1)
                .ok_or_else(|| parse_err(path, line_no, "missing version number"))?;
            let v: u32 = v_str
                .parse()
                .map_err(|_| parse_err(path, line_no, format!("invalid version '{v_str}'")))?;
            version = Some(v);
        }
    }
    version.ok_or_else(|| parse_err(path, 1, "missing 'version' line in 00-Subsurface"))
}

fn parse_site_file(path: &Path, id: &str) -> Result<DiveSite> {
    let content = read_to_string(path)?;
    let mut name: Option<String> = None;
    let mut description: Option<String> = None;
    let mut notes: Option<String> = None;
    let mut gps: Option<(f64, f64)> = None;

    for (line_no, line) in logical_lines(&content, path)? {
        let tokens = tokenize_line(&line, path, line_no)?;
        let Some(key) = tokens.first().map(String::as_str) else {
            continue;
        };
        match key {
            "name" => {
                name = Some(
                    tokens
                        .get(1)
                        .ok_or_else(|| parse_err(path, line_no, "missing site name"))?
                        .clone(),
                );
            }
            "description" => {
                let val = tokens
                    .get(1)
                    .ok_or_else(|| parse_err(path, line_no, "missing site description"))?;
                if !val.is_empty() {
                    description = Some(val.clone());
                }
            }
            "notes" => {
                let val = tokens
                    .get(1)
                    .ok_or_else(|| parse_err(path, line_no, "missing site notes"))?;
                if !val.is_empty() {
                    notes = Some(val.clone());
                }
            }
            "gps" => {
                if tokens.len() < 3 {
                    return Err(parse_err(path, line_no, "expected 'gps <lat> <lon>'"));
                }
                let lat: f64 = tokens[1]
                    .parse()
                    .map_err(|_| parse_err(path, line_no, format!("invalid gps lat '{}'", tokens[1])))?;
                let lon: f64 = tokens[2]
                    .parse()
                    .map_err(|_| parse_err(path, line_no, format!("invalid gps lon '{}'", tokens[2])))?;
                gps = Some((lat, lon));
            }
            _ => {}
        }
    }

    Ok(DiveSite {
        id: id.to_string(),
        name: name.ok_or_else(|| parse_err(path, 1, "missing 'name' in divesite file"))?,
        description,
        notes,
        gps,
    })
}

fn parse_trip_file(path: &Path) -> Result<Trip> {
    let content = read_to_string(path)?;
    let mut date_str: Option<String> = None;
    let mut time_str: Option<String> = None;
    let mut location: Option<String> = None;
    let mut notes: Option<String> = None;

    for (line_no, line) in logical_lines(&content, path)? {
        let tokens = tokenize_line(&line, path, line_no)?;
        let Some(key) = tokens.first().map(String::as_str) else {
            continue;
        };
        match key {
            "date" => {
                date_str = Some(
                    tokens
                        .get(1)
                        .ok_or_else(|| parse_err(path, line_no, "missing trip date"))?
                        .clone(),
                );
            }
            "time" => {
                time_str = Some(
                    tokens
                        .get(1)
                        .ok_or_else(|| parse_err(path, line_no, "missing trip time"))?
                        .clone(),
                );
            }
            "location" => {
                location = Some(
                    tokens
                        .get(1)
                        .ok_or_else(|| parse_err(path, line_no, "missing trip location"))?
                        .clone(),
                );
            }
            "notes" => {
                let val = tokens
                    .get(1)
                    .ok_or_else(|| parse_err(path, line_no, "missing trip notes"))?;
                if !val.is_empty() {
                    notes = Some(val.clone());
                }
            }
            _ => {}
        }
    }

    let date_s = date_str.ok_or_else(|| parse_err(path, 1, "missing 'date' in 00-Trip"))?;
    let time_s = time_str.ok_or_else(|| parse_err(path, 1, "missing 'time' in 00-Trip"))?;
    let start_time = parse_ymd_hms(&date_s, &time_s)
        .map_err(|msg| parse_err(path, 1, msg))?;

    Ok(Trip {
        start_time,
        location: location.ok_or_else(|| parse_err(path, 1, "missing 'location' in 00-Trip"))?,
        notes,
    })
}

fn parse_dive_dir(
    dir: &Path,
    parent_year: i32,
    parent_month: u8,
    trip_location: Option<String>,
) -> Result<Dive> {
    let dir_name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| DiveError::InvalidLayout {
            path: dir.to_path_buf(),
            message: "non-UTF8 dive directory name".to_string(),
        })?;
    let start_time = parse_dive_dir_timestamp(dir_name, parent_year, parent_month, dir)?;

    let mut dive_file: Option<(std::path::PathBuf, Option<u32>)> = None;
    let mut dc_files: Vec<(u32, std::path::PathBuf)> = Vec::new();

    for entry in read_dir_sorted(dir)? {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name == "Dive" {
            if dive_file.is_some() {
                return Err(DiveError::InvalidLayout {
                    path: dir.to_path_buf(),
                    message: "multiple Dive files in dive directory".to_string(),
                });
            }
            dive_file = Some((path, None));
        } else if let Some(num_str) = name.strip_prefix("Dive-") {
            let num: u32 = num_str.parse().map_err(|_| DiveError::InvalidLayout {
                path: path.clone(),
                message: format!("invalid dive number in filename '{name}'"),
            })?;
            if dive_file.is_some() {
                return Err(DiveError::InvalidLayout {
                    path: dir.to_path_buf(),
                    message: "multiple Dive files in dive directory".to_string(),
                });
            }
            dive_file = Some((path, Some(num)));
        } else if name == "Divecomputer" {
            dc_files.push((0, path));
        } else if let Some(idx_str) = name.strip_prefix("Divecomputer-") {
            let idx: u32 = idx_str.parse().map_err(|_| DiveError::InvalidLayout {
                path: path.clone(),
                message: format!("invalid Divecomputer index in filename '{name}'"),
            })?;
            dc_files.push((idx, path));
        }
    }

    let (dive_path, number) = dive_file.ok_or_else(|| DiveError::InvalidLayout {
        path: dir.to_path_buf(),
        message: "missing Dive file in dive directory".to_string(),
    })?;

    dc_files.sort_by_key(|(idx, _)| *idx);
    let mut computers = Vec::with_capacity(dc_files.len());
    for (_, dc_path) in dc_files {
        computers.push(parse_divecomputer_file(&dc_path)?);
    }

    let mut dive = parse_dive_file(&dive_path, number, start_time, trip_location)?;
    dive.computers = computers;
    Ok(dive)
}

/// Parse dive directory names like `15-Tue-00=25=26` or `08-01-Sat-15=55=16` (month-spanning trip).
fn parse_dive_dir_timestamp(
    name: &str,
    parent_year: i32,
    parent_month: u8,
    dir: &Path,
) -> Result<NaiveDateTime> {
    let parts: Vec<&str> = name.split('-').collect();
    let (year, month, day, time_part) = match parts.as_slice() {
        [day_s, _dow, time_s] => {
            let day: u8 = day_s.parse().map_err(|_| DiveError::InvalidLayout {
                path: dir.to_path_buf(),
                message: format!("invalid day in dive directory '{name}'"),
            })?;
            (parent_year, parent_month, day, *time_s)
        }
        [month_s, day_s, _dow, time_s] => {
            let month: u8 = month_s.parse().map_err(|_| DiveError::InvalidLayout {
                path: dir.to_path_buf(),
                message: format!("invalid month in dive directory '{name}'"),
            })?;
            let day: u8 = day_s.parse().map_err(|_| DiveError::InvalidLayout {
                path: dir.to_path_buf(),
                message: format!("invalid day in dive directory '{name}'"),
            })?;
            // Handle Dec -> Jan rollover for trips spanning New Year's.
            let year = if parent_month == 12 && month == 1 {
                parent_year + 1
            } else {
                parent_year
            };
            (year, month, day, *time_s)
        }
        _ => {
            return Err(DiveError::InvalidLayout {
                path: dir.to_path_buf(),
                message: format!("unrecognized dive directory name '{name}'"),
            });
        }
    };

    let tparts: Vec<&str> = time_part.split('=').collect();
    if tparts.len() != 3 {
        return Err(DiveError::InvalidLayout {
            path: dir.to_path_buf(),
            message: format!("invalid time component '{time_part}' in dive directory '{name}'"),
        });
    }
    let hour: u8 = tparts[0].parse().map_err(|_| DiveError::InvalidLayout {
        path: dir.to_path_buf(),
        message: format!("invalid hour in '{name}'"),
    })?;
    let minute: u8 = tparts[1].parse().map_err(|_| DiveError::InvalidLayout {
        path: dir.to_path_buf(),
        message: format!("invalid minute in '{name}'"),
    })?;
    let second: u8 = tparts[2].parse().map_err(|_| DiveError::InvalidLayout {
        path: dir.to_path_buf(),
        message: format!("invalid second in '{name}'"),
    })?;

    NaiveDateTime::new(year, month, day, hour, minute, second)
}

fn parse_dive_file(
    path: &Path,
    number: Option<u32>,
    start_time: NaiveDateTime,
    trip_location: Option<String>,
) -> Result<Dive> {
    let content = read_to_string(path)?;
    let mut duration_s: Option<u32> = None;
    let mut divesite_id: Option<String> = None;
    let mut divemaster: Option<String> = None;
    let mut buddy: Option<String> = None;
    let mut suit: Option<String> = None;
    let mut notes: Option<String> = None;
    let mut tags: Vec<String> = Vec::new();
    let mut cylinders: Vec<Cylinder> = Vec::new();
    let mut weights: Vec<WeightSystem> = Vec::new();

    for (line_no, line) in logical_lines(&content, path)? {
        let tokens = tokenize_line(&line, path, line_no)?;
        let Some(key) = tokens.first().map(String::as_str) else {
            continue;
        };
        match key {
            "duration" => {
                let dur_tok = tokens
                    .get(1)
                    .ok_or_else(|| parse_err(path, line_no, "missing duration value"))?;
                duration_s = Some(
                    parse_duration_secs(dur_tok).map_err(|msg| parse_err(path, line_no, msg))?,
                );
            }
            "divesiteid" => {
                divesite_id = Some(
                    tokens
                        .get(1)
                        .ok_or_else(|| parse_err(path, line_no, "missing divesiteid value"))?
                        .clone(),
                );
            }
            "divemaster" => {
                if let Some(v) = tokens.get(1).filter(|s| !s.is_empty()) {
                    divemaster = Some(v.clone());
                }
            }
            "buddy" => {
                if let Some(v) = tokens.get(1).filter(|s| !s.is_empty()) {
                    buddy = Some(v.clone());
                }
            }
            "suit" => {
                if let Some(v) = tokens.get(1).filter(|s| !s.is_empty()) {
                    suit = Some(v.clone());
                }
            }
            "notes" => {
                if let Some(v) = tokens.get(1).filter(|s| !s.is_empty()) {
                    notes = Some(v.clone());
                }
            }
            "tags" => {
                for tok in &tokens[1..] {
                    for part in tok.split(',') {
                        let cleaned = part.trim();
                        if !cleaned.is_empty() {
                            tags.push(cleaned.to_string());
                        }
                    }
                }
            }
            "cylinder" => {
                cylinders.push(parse_cylinder(&tokens[1..], path, line_no)?);
            }
            "weightsystem" => {
                weights.push(parse_weightsystem(&tokens[1..], path, line_no)?);
            }
            _ => {}
        }
    }

    Ok(Dive {
        number,
        start_time,
        duration_s: duration_s
            .ok_or_else(|| parse_err(path, 1, "missing required 'duration' field in Dive file"))?,
        divesite_id,
        trip_location,
        divemaster,
        buddy,
        suit,
        notes,
        tags,
        cylinders,
        weights,
        computers: Vec::new(),
    })
}

fn parse_cylinder(tokens: &[String], path: &Path, line_no: usize) -> Result<Cylinder> {
    let mut cyl = Cylinder::default();
    for tok in tokens {
        let (k, v) = tok
            .split_once('=')
            .ok_or_else(|| parse_err(path, line_no, format!("expected key=value in cylinder: '{tok}'")))?;
        match k {
            "vol" => cyl.volume_l = Some(parse_f32_unit(v, "l", path, line_no)?),
            "workpressure" => cyl.work_pressure_bar = Some(parse_f32_unit(v, "bar", path, line_no)?),
            "start" => cyl.start_pressure_bar = Some(parse_f32_unit(v, "bar", path, line_no)?),
            "end" => cyl.end_pressure_bar = Some(parse_f32_unit(v, "bar", path, line_no)?),
            "o2" => cyl.o2_pct = Some(parse_f32_unit(v, "%", path, line_no)?),
            "he" => cyl.he_pct = Some(parse_f32_unit(v, "%", path, line_no)?),
            "depth" => cyl.mod_depth_m = Some(parse_f32_unit(v, "m", path, line_no)?),
            "description" => {
                if !v.is_empty() {
                    cyl.description = Some(v.to_string());
                }
            }
            "use" => {
                if !v.is_empty() {
                    cyl.cylinder_use = Some(v.to_string());
                }
            }
            _ => {}
        }
    }
    Ok(cyl)
}

fn parse_weightsystem(tokens: &[String], path: &Path, line_no: usize) -> Result<WeightSystem> {
    let mut ws = WeightSystem::default();
    for tok in tokens {
        let (k, v) = tok.split_once('=').ok_or_else(|| {
            parse_err(
                path,
                line_no,
                format!("expected key=value in weightsystem: '{tok}'"),
            )
        })?;
        match k {
            "weight" => ws.weight_kg = Some(parse_f32_unit(v, "kg", path, line_no)?),
            "description" => {
                if !v.is_empty() {
                    ws.description = Some(v.to_string());
                }
            }
            _ => {}
        }
    }
    Ok(ws)
}

#[derive(Default)]
struct StickySampleState {
    temp_c: Option<f32>,
    ndl_s: Option<u32>,
    tts_s: Option<u32>,
    rbt_s: Option<u32>,
    cns_pct: Option<u8>,
    in_deco: Option<bool>,
    stop_depth_m: Option<f32>,
    stop_time_s: Option<u32>,
}

fn parse_divecomputer_file(path: &Path) -> Result<DiveComputer> {
    let content = read_to_string(path)?;
    let mut model: Option<String> = None;
    let mut device_id: Option<String> = None;
    let mut dive_id: Option<String> = None;
    let mut max_depth_m: Option<f32> = None;
    let mut mean_depth_m: Option<f32> = None;
    let mut water_temp_c: Option<f32> = None;
    let mut air_temp_c: Option<f32> = None;
    let mut surface_pressure_bar: Option<f32> = None;
    let mut salinity_g_l: Option<f32> = None;
    let mut extra: HashMap<String, String> = HashMap::new();
    let mut events: Vec<DiveEvent> = Vec::new();
    let mut samples: Vec<DiveSample> = Vec::new();
    let mut sticky = StickySampleState::default();

    for (line_no, raw_line) in logical_lines(&content, path)? {
        if raw_line.trim().is_empty() {
            continue;
        }
        // Sample lines in Subsurface's Git format are indented with leading spaces.
        if raw_line.starts_with(' ') || raw_line.starts_with('\t') {
            let sample = parse_sample_line(&raw_line, &mut sticky, path, line_no)?;
            samples.push(sample);
            continue;
        }

        let tokens = tokenize_line(&raw_line, path, line_no)?;
        let Some(key) = tokens.first().map(String::as_str) else {
            continue;
        };
        match key {
            "model" => {
                model = Some(
                    tokens
                        .get(1)
                        .ok_or_else(|| parse_err(path, line_no, "missing model value"))?
                        .clone(),
                );
            }
            "deviceid" => {
                device_id = Some(
                    tokens
                        .get(1)
                        .ok_or_else(|| parse_err(path, line_no, "missing deviceid value"))?
                        .clone(),
                );
            }
            "diveid" => {
                dive_id = Some(
                    tokens
                        .get(1)
                        .ok_or_else(|| parse_err(path, line_no, "missing diveid value"))?
                        .clone(),
                );
            }
            "maxdepth" => {
                let v = tokens
                    .get(1)
                    .ok_or_else(|| parse_err(path, line_no, "missing maxdepth value"))?;
                max_depth_m = Some(parse_f32_unit(v, "m", path, line_no)?);
            }
            "meandepth" => {
                let v = tokens
                    .get(1)
                    .ok_or_else(|| parse_err(path, line_no, "missing meandepth value"))?;
                mean_depth_m = Some(parse_f32_unit(v, "m", path, line_no)?);
            }
            "watertemp" => {
                let v = tokens
                    .get(1)
                    .ok_or_else(|| parse_err(path, line_no, "missing watertemp value"))?;
                water_temp_c = Some(parse_temp_c(v, path, line_no)?);
            }
            "airtemp" => {
                let v = tokens
                    .get(1)
                    .ok_or_else(|| parse_err(path, line_no, "missing airtemp value"))?;
                air_temp_c = Some(parse_temp_c(v, path, line_no)?);
            }
            "surfacepressure" => {
                let v = tokens
                    .get(1)
                    .ok_or_else(|| parse_err(path, line_no, "missing surfacepressure value"))?;
                surface_pressure_bar = Some(parse_f32_unit(v, "bar", path, line_no)?);
            }
            "salinity" => {
                let v = tokens
                    .get(1)
                    .ok_or_else(|| parse_err(path, line_no, "missing salinity value"))?;
                salinity_g_l = Some(parse_f32_unit(v, "g/l", path, line_no)?);
            }
            "keyvalue" => {
                if tokens.len() < 3 {
                    return Err(parse_err(path, line_no, "expected keyvalue \"k\" \"v\""));
                }
                extra.insert(tokens[1].clone(), tokens[2].clone());
            }
            "event" => {
                events.push(parse_event_line(&tokens[1..], path, line_no)?);
            }
            _ => {}
        }
    }

    Ok(DiveComputer {
        model: model
            .ok_or_else(|| parse_err(path, 1, "missing required 'model' in Divecomputer file"))?,
        device_id,
        dive_id,
        max_depth_m,
        mean_depth_m,
        water_temp_c,
        air_temp_c,
        surface_pressure_bar,
        salinity_g_l,
        extra,
        events,
        samples,
    })
}

fn parse_event_line(tokens: &[String], path: &Path, line_no: usize) -> Result<DiveEvent> {
    let time_tok = tokens
        .first()
        .ok_or_else(|| parse_err(path, line_no, "missing event timestamp"))?;
    let time_s = parse_duration_secs(time_tok).map_err(|msg| parse_err(path, line_no, msg))?;

    let mut event_type: Option<u32> = None;
    let mut flags: Option<u32> = None;
    let mut name: Option<String> = None;
    let mut cylinder: Option<usize> = None;
    let mut o2_pct: Option<f32> = None;
    let mut he_pct: Option<f32> = None;

    for tok in &tokens[1..] {
        let Some((k, v)) = tok.split_once('=') else {
            continue;
        };
        match k {
            "type" => {
                event_type = Some(
                    v.parse()
                        .map_err(|_| parse_err(path, line_no, format!("invalid event type '{v}'")))?,
                );
            }
            "flags" => {
                flags = Some(
                    v.parse()
                        .map_err(|_| parse_err(path, line_no, format!("invalid event flags '{v}'")))?,
                );
            }
            "name" => name = Some(v.to_string()),
            "cylinder" => {
                cylinder = Some(
                    v.parse()
                        .map_err(|_| parse_err(path, line_no, format!("invalid cylinder '{v}'")))?,
                );
            }
            "o2" => o2_pct = Some(parse_f32_unit(v, "%", path, line_no)?),
            "he" => he_pct = Some(parse_f32_unit(v, "%", path, line_no)?),
            _ => {}
        }
    }

    Ok(DiveEvent {
        time_s,
        event_type,
        flags,
        name: name.ok_or_else(|| parse_err(path, line_no, "missing event name"))?,
        cylinder,
        o2_pct,
        he_pct,
    })
}

fn parse_sample_line(
    raw_line: &str,
    sticky: &mut StickySampleState,
    path: &Path,
    line_no: usize,
) -> Result<DiveSample> {
    let parts: Vec<&str> = raw_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(parse_err(
            path,
            line_no,
            format!("sample line missing time or depth: '{raw_line}'"),
        ));
    }

    let time_s = parse_duration_secs(parts[0]).map_err(|msg| parse_err(path, line_no, msg))?;
    let mut depth_m: Option<f32> = None;
    let mut pressures_bar: Vec<(usize, f32)> = Vec::new();
    let mut ndl_updated = false;

    for &tok in &parts[1..] {
        if let Some((k, v)) = tok.split_once('=') {
            match k {
                "ndl" => {
                    sticky.ndl_s = Some(
                        parse_duration_secs(v).map_err(|msg| parse_err(path, line_no, msg))?,
                    );
                    ndl_updated = true;
                }
                "tts" => {
                    sticky.tts_s = Some(
                        parse_duration_secs(v).map_err(|msg| parse_err(path, line_no, msg))?,
                    );
                }
                "rbt" => {
                    sticky.rbt_s = Some(
                        parse_duration_secs(v).map_err(|msg| parse_err(path, line_no, msg))?,
                    );
                }
                "cns" => {
                    let s = v.strip_suffix('%').ok_or_else(|| {
                        parse_err(path, line_no, format!("expected '%' suffix in cns='{v}'"))
                    })?;
                    let cns: u8 = s
                        .parse()
                        .map_err(|_| parse_err(path, line_no, format!("invalid cns '{v}'")))?;
                    sticky.cns_pct = Some(cns);
                }
                "in_deco" => {
                    let in_deco = match v {
                        "0" => false,
                        "1" => true,
                        _ => {
                            return Err(parse_err(
                                path,
                                line_no,
                                format!("invalid in_deco value '{v}'"),
                            ));
                        }
                    };
                    sticky.in_deco = Some(in_deco);
                    if !in_deco {
                        sticky.stop_depth_m = None;
                        sticky.stop_time_s = None;
                    } else if !ndl_updated {
                        sticky.ndl_s = Some(0);
                    }
                }
                "stopdepth" => {
                    let d = parse_f32_unit(v, "m", path, line_no)?;
                    if d <= 0.0 {
                        sticky.stop_depth_m = None;
                    } else {
                        sticky.stop_depth_m = Some(d);
                    }
                }
                "stoptime" => {
                    let t = parse_duration_secs(v).map_err(|msg| parse_err(path, line_no, msg))?;
                    if t == 0 {
                        sticky.stop_time_s = None;
                    } else {
                        sticky.stop_time_s = Some(t);
                    }
                }
                _ => {}
            }
        } else if let Some(val_str) = tok.strip_suffix('m') {
            let d: f32 = val_str
                .parse()
                .map_err(|_| parse_err(path, line_no, format!("invalid depth '{tok}'")))?;
            depth_m = Some(d);
        } else if tok.ends_with("°C") || tok.ends_with('C') {
            sticky.temp_c = Some(parse_temp_c(tok, path, line_no)?);
        } else if let Some(bar_str) = tok.strip_suffix("bar") {
            let p: f32 = bar_str
                .parse()
                .map_err(|_| parse_err(path, line_no, format!("invalid pressure '{tok}'")))?;
            pressures_bar.push((0, p));
        } else if let Some((bar_part, sensor_str)) = tok.split_once("bar:") {
            let p: f32 = bar_part
                .parse()
                .map_err(|_| parse_err(path, line_no, format!("invalid pressure '{tok}'")))?;
            let sensor: usize = sensor_str
                .parse()
                .map_err(|_| parse_err(path, line_no, format!("invalid pressure sensor '{tok}'")))?;
            pressures_bar.push((sensor, p));
        } else {
            return Err(parse_err(
                path,
                line_no,
                format!("unrecognized sample token '{tok}'"),
            ));
        }
    }

    let depth_m =
        depth_m.ok_or_else(|| parse_err(path, line_no, "sample line missing depth value"))?;

    Ok(DiveSample {
        time_s,
        depth_m,
        temp_c: sticky.temp_c,
        pressures_bar,
        ndl_s: sticky.ndl_s,
        tts_s: sticky.tts_s,
        rbt_s: sticky.rbt_s,
        cns_pct: sticky.cns_pct,
        in_deco: sticky.in_deco,
        stop_depth_m: sticky.stop_depth_m,
        stop_time_s: sticky.stop_time_s,
    })
}

fn parse_f32_unit(val: &str, suffix: &str, path: &Path, line_no: usize) -> Result<f32> {
    let num_str = val.strip_suffix(suffix).ok_or_else(|| {
        parse_err(
            path,
            line_no,
            format!("expected '{suffix}' suffix in '{val}'"),
        )
    })?;
    num_str
        .parse()
        .map_err(|_| parse_err(path, line_no, format!("invalid float '{val}'")))
}

fn parse_temp_c(val: &str, path: &Path, line_no: usize) -> Result<f32> {
    let num_str = val
        .strip_suffix("°C")
        .or_else(|| val.strip_suffix('C'))
        .ok_or_else(|| parse_err(path, line_no, format!("expected '°C' suffix in '{val}'")))?;
    num_str
        .parse()
        .map_err(|_| parse_err(path, line_no, format!("invalid temperature '{val}'")))
}

fn parse_ymd_hms(date_s: &str, time_s: &str) -> std::result::Result<NaiveDateTime, String> {
    let d: Vec<&str> = date_s.split('-').collect();
    let t: Vec<&str> = time_s.split(':').collect();
    if d.len() != 3 || t.len() != 3 {
        return Err(format!("invalid date/time '{date_s}' '{time_s}'"));
    }
    let year: i32 = d[0].parse().map_err(|_| format!("invalid year '{}'", d[0]))?;
    let month: u8 = d[1].parse().map_err(|_| format!("invalid month '{}'", d[1]))?;
    let day: u8 = d[2].parse().map_err(|_| format!("invalid day '{}'", d[2]))?;
    let hour: u8 = t[0].parse().map_err(|_| format!("invalid hour '{}'", t[0]))?;
    let minute: u8 = t[1].parse().map_err(|_| format!("invalid minute '{}'", t[1]))?;
    let second: u8 = t[2].parse().map_err(|_| format!("invalid second '{}'", t[2]))?;
    NaiveDateTime::new(year, month, day, hour, minute, second).map_err(|e| e.to_string())
}

/// Split file contents into logical lines, joining physical lines that occur inside double quotes.
fn logical_lines(content: &str, path: &Path) -> Result<Vec<(usize, String)>> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut start_line = 1usize;
    let mut in_quotes = false;
    let mut escaped = false;

    for (idx, phys_line) in content.lines().enumerate() {
        let line_no = idx + 1;
        if current.is_empty() {
            start_line = line_no;
        } else {
            current.push('\n');
        }
        current.push_str(phys_line);

        for ch in phys_line.chars() {
            if escaped {
                escaped = false;
                continue;
            }
            if ch == '\\' && in_quotes {
                escaped = true;
            } else if ch == '"' {
                in_quotes = !in_quotes;
            }
        }

        if !in_quotes {
            out.push((start_line, std::mem::take(&mut current)));
        }
    }

    if in_quotes {
        return Err(parse_err(
            path,
            start_line,
            "unterminated quoted string",
        ));
    }
    if !current.is_empty() {
        out.push((start_line, current));
    }

    Ok(out)
}

/// Tokenize a single Subsurface logical line, unquoting `"..."` and `key="..."`.
fn tokenize_line(line: &str, path: &Path, line_no: usize) -> Result<Vec<String>> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut has_token = false;
    let mut in_quotes = false;
    let mut escaped = false;

    for ch in line.chars() {
        if in_quotes {
            if escaped {
                match ch {
                    'n' => cur.push('\n'),
                    't' => cur.push('\t'),
                    'r' => cur.push('\r'),
                    '"' => cur.push('"'),
                    '\\' => cur.push('\\'),
                    other => {
                        cur.push('\\');
                        cur.push(other);
                    }
                }
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_quotes = false;
            } else {
                cur.push(ch);
            }
        } else if ch == '"' {
            in_quotes = true;
            has_token = true;
        } else if ch.is_ascii_whitespace() {
            if has_token {
                tokens.push(std::mem::take(&mut cur));
                has_token = false;
            }
        } else {
            cur.push(ch);
            has_token = true;
        }
    }

    if in_quotes {
        return Err(parse_err(path, line_no, "unterminated quoted string"));
    }
    if has_token {
        tokens.push(cur);
    }
    Ok(tokens)
}
