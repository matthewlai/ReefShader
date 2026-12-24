use std::path::PathBuf;

use thiserror::Error;

use crate::time::NaiveDateTime;

#[derive(Debug, Error)]
pub enum DiveError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("Parse error in {path}:{line}: {message}")]
    Parse {
        path: PathBuf,
        line: usize,
        message: String,
    },

    #[error("Invalid timestamp '{input}': {message}")]
    InvalidTimestamp { input: String, message: String },

    #[error("Invalid Subsurface directory structure at {path}: {message}")]
    InvalidLayout { path: PathBuf, message: String },

    #[error("Dive {dive_start} has no dive computer profiles")]
    NoDiveComputer { dive_start: NaiveDateTime },

    #[error("Dive {dive_start} has no profile samples")]
    NoSamples { dive_start: NaiveDateTime },

    #[error(
        "No dive matched timestamp {target} (nearest dive: {nearest_summary})"
    )]
    NoMatchingDive {
        target: NaiveDateTime,
        nearest_summary: String,
    },

    #[error("Subsurface Cloud sync failed: {0}")]
    Cloud(String),
}

pub type Result<T> = std::result::Result<T, DiveError>;
