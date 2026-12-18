use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{DiveError, Result};

/// A timezone-naive wall-clock date and time, matching Subsurface's storage model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NaiveDateTime {
    pub year: i32,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

impl NaiveDateTime {
    pub fn new(year: i32, month: u8, day: u8, hour: u8, minute: u8, second: u8) -> Result<Self> {
        if !(1..=12).contains(&month) {
            return Err(DiveError::InvalidTimestamp {
                input: format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}"),
                message: format!("month out of range: {month}"),
            });
        }
        let max_day = days_in_month(year, month);
        if !(1..=max_day).contains(&day) {
            return Err(DiveError::InvalidTimestamp {
                input: format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}"),
                message: format!("day out of range for {year:04}-{month:02}: {day}"),
            });
        }
        if hour > 23 || minute > 59 || second > 59 {
            return Err(DiveError::InvalidTimestamp {
                input: format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}"),
                message: "time component out of range".to_string(),
            });
        }
        Ok(Self {
            year,
            month,
            day,
            hour,
            minute,
            second,
        })
    }

    /// Convert to seconds since 1970-01-01T00:00:00 (treating this naive timestamp as UTC).
    pub fn to_unix_secs(self) -> i64 {
        let days = days_from_civil(self.year, self.month as u32, self.day as u32);
        days * 86_400
            + i64::from(self.hour) * 3_600
            + i64::from(self.minute) * 60
            + i64::from(self.second)
    }

    /// Construct from seconds since 1970-01-01T00:00:00.
    pub fn from_unix_secs(secs: i64) -> Self {
        let days = secs.div_euclid(86_400);
        let rem = secs.rem_euclid(86_400);
        let (year, month, day) = civil_from_days(days);
        let hour = (rem / 3_600) as u8;
        let minute = ((rem % 3_600) / 60) as u8;
        let second = (rem % 60) as u8;
        Self {
            year,
            month: month as u8,
            day: day as u8,
            hour,
            minute,
            second,
        }
    }

    /// Shift this timestamp by a signed number of seconds.
    pub fn shifted_secs(self, delta_secs: i64) -> Self {
        Self::from_unix_secs(self.to_unix_secs() + delta_secs)
    }

    /// Parse an RFC 3339 / ISO 8601 timestamp (e.g. MP4 `creation_time` like
    /// `2026-12-15T00:58:29.000000Z` or `2026-12-15T10:58:29+10:00`) and return it in UTC.
    /// Fractional seconds are also returned as seconds in `[0.0, 1.0)`.
    pub fn parse_rfc3339_utc(input: &str) -> Result<(Self, f64)> {
        let s = input.trim();
        let bytes = s.as_bytes();
        if bytes.len() < 19 || (bytes[10] != b'T' && bytes[10] != b't' && bytes[10] != b' ') {
            return Err(DiveError::InvalidTimestamp {
                input: input.to_string(),
                message: "expected YYYY-MM-DDTHH:MM:SS...".to_string(),
            });
        }
        let year = parse_i32(&s[0..4], input)?;
        if bytes[4] != b'-' || bytes[7] != b'-' || bytes[13] != b':' || bytes[16] != b':' {
            return Err(DiveError::InvalidTimestamp {
                input: input.to_string(),
                message: "invalid date/time separators".to_string(),
            });
        }
        let month = parse_u8(&s[5..7], input)?;
        let day = parse_u8(&s[8..10], input)?;
        let hour = parse_u8(&s[11..13], input)?;
        let minute = parse_u8(&s[14..16], input)?;
        let second = parse_u8(&s[17..19], input)?;
        let base = Self::new(year, month, day, hour, minute, second)?;

        let mut rest = &s[19..];
        let mut frac = 0.0f64;
        if let Some(after_dot) = rest.strip_prefix('.') {
            let digits_end = after_dot
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(after_dot.len());
            if digits_end == 0 {
                return Err(DiveError::InvalidTimestamp {
                    input: input.to_string(),
                    message: "expected digits after decimal point".to_string(),
                });
            }
            let frac_str = &after_dot[..digits_end];
            let frac_val: u64 = frac_str.parse().map_err(|_| DiveError::InvalidTimestamp {
                input: input.to_string(),
                message: "invalid fractional seconds".to_string(),
            })?;
            frac = (frac_val as f64) / 10f64.powi(digits_end as i32);
            rest = &after_dot[digits_end..];
        }

        let tz_offset_secs: i64 = if rest == "Z" || rest == "z" {
            0
        } else if rest.len() == 6 && (rest.starts_with('+') || rest.starts_with('-')) {
            let sign: i64 = if rest.starts_with('+') { 1 } else { -1 };
            if rest.as_bytes()[3] != b':' {
                return Err(DiveError::InvalidTimestamp {
                    input: input.to_string(),
                    message: "invalid timezone offset separator".to_string(),
                });
            }
            let tz_h = i64::from(parse_u8(&rest[1..3], input)?);
            let tz_m = i64::from(parse_u8(&rest[4..6], input)?);
            if tz_h > 23 || tz_m > 59 {
                return Err(DiveError::InvalidTimestamp {
                    input: input.to_string(),
                    message: "timezone offset out of range".to_string(),
                });
            }
            sign * (tz_h * 3_600 + tz_m * 60)
        } else {
            return Err(DiveError::InvalidTimestamp {
                input: input.to_string(),
                message: format!("missing or invalid timezone suffix '{rest}'"),
            });
        };

        // Convert from local+offset to UTC by subtracting the offset.
        Ok((base.shifted_secs(-tz_offset_secs), frac))
    }
}

impl fmt::Display for NaiveDateTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            self.year, self.month, self.day, self.hour, self.minute, self.second
        )
    }
}

/// Parse Subsurface duration strings like `48:00`, `48:00 min`, `0:10`, or `1:05:30`.
pub fn parse_duration_secs(input: &str) -> std::result::Result<u32, String> {
    let trimmed = input.trim().strip_suffix("min").unwrap_or(input).trim();
    let parts: Vec<&str> = trimmed.split(':').collect();
    match parts.as_slice() {
        [m, s] => {
            let mins: u32 = m
                .parse()
                .map_err(|_| format!("invalid minutes in duration '{input}'"))?;
            let secs: u32 = s
                .parse()
                .map_err(|_| format!("invalid seconds in duration '{input}'"))?;
            Ok(mins * 60 + secs)
        }
        [h, m, s] => {
            let hours: u32 = h
                .parse()
                .map_err(|_| format!("invalid hours in duration '{input}'"))?;
            let mins: u32 = m
                .parse()
                .map_err(|_| format!("invalid minutes in duration '{input}'"))?;
            let secs: u32 = s
                .parse()
                .map_err(|_| format!("invalid seconds in duration '{input}'"))?;
            Ok(hours * 3_600 + mins * 60 + secs)
        }
        _ => Err(format!("invalid duration format '{input}'")),
    }
}

fn parse_i32(slice: &str, full: &str) -> Result<i32> {
    slice.parse().map_err(|_| DiveError::InvalidTimestamp {
        input: full.to_string(),
        message: format!("invalid integer '{slice}'"),
    })
}

fn parse_u8(slice: &str, full: &str) -> Result<u8> {
    slice.parse().map_err(|_| DiveError::InvalidTimestamp {
        input: full.to_string(),
        message: format!("invalid integer '{slice}'"),
    })
}

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

// Howard Hinnant's civil calendar algorithms (public domain).
fn days_from_civil(y: i32, m: u32, d: u32) -> i64 {
    let y = i64::from(y) - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let m = u64::from(m);
    let d = u64::from(d);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + i64::from(m <= 2)) as i32;
    (year, m as u32, d as u32)
}
