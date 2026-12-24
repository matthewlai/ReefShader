pub mod cloud;
pub mod error;
pub mod model;
pub mod parser;
pub mod query;
pub mod time;

use std::path::Path;

pub use cloud::{
    CloudSyncResult, SUBSURFACE_CLOUD_GIT_BASE_URL, cloud_cache_dir, existing_cloud_cache_dir,
    subsurface_cloud_url, sync_subsurface_cloud,
};
pub use error::{DiveError, Result};
pub use model::{
    Cylinder, Dive, DiveComputer, DiveEvent, DiveLog, DiveSample, DiveSite, TelemetrySnapshot,
    Trip, WeightSystem,
};
pub use query::DiveMatch;
pub use time::NaiveDateTime;

impl DiveLog {
    /// Load a Subsurface Git-format dive log from a directory on disk.
    pub fn load_dir(root: &Path) -> Result<Self> {
        parser::load_subsurface_dir(root)
    }
}
