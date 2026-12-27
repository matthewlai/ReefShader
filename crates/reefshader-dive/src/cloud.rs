use std::fs;
use std::path::{Path, PathBuf};

use directories::ProjectDirs;
use git2::build::CheckoutBuilder;
use git2::{CredentialType, FetchOptions, FetchPrune, RemoteCallbacks, RemoteRedirect, Repository};

use crate::error::{DiveError, Result};
use crate::model::DiveLog;

/// Base HTTPS endpoint for Subsurface Cloud Git repositories.
pub const SUBSURFACE_CLOUD_GIT_BASE_URL: &str = "https://cloud.subsurface-divelog.org/git";

/// Result of syncing a Subsurface Cloud dive log into the local cache.
#[derive(Debug, Clone)]
pub struct CloudSyncResult {
    pub repo_dir: PathBuf,
    pub dive_count: usize,
    pub branch: String,
}

fn validate_email(email: &str) -> Result<String> {
    let trimmed = email.trim();
    if trimmed.is_empty() || !trimmed.contains('@') {
        return Err(DiveError::Cloud(
            "A valid Subsurface Cloud email address is required".to_string(),
        ));
    }
    Ok(trimmed.to_string())
}

/// Build the Subsurface Cloud Git remote URL for `email`.
pub fn subsurface_cloud_url(email: &str) -> Result<String> {
    let email = validate_email(email)?;
    Ok(format!("{SUBSURFACE_CLOUD_GIT_BASE_URL}/{email}"))
}

/// Deterministic, filesystem-safe cache directory name for an account email.
fn account_cache_key(email: &str) -> String {
    let lower = email.trim().to_ascii_lowercase();
    // FNV-1a 64-bit hash for collision resistance across arbitrary email characters.
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in lower.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let sanitized: String = lower
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c
            } else {
                '_'
            }
        })
        .take(32)
        .collect();
    format!("{sanitized}_{hash:016x}")
}

/// Return the app-managed local cache directory for `email`'s Subsurface Cloud repository.
pub fn cloud_cache_dir(email: &str) -> Result<PathBuf> {
    let email = validate_email(email)?;
    let dirs = ProjectDirs::from("org", "ReefShader", "ReefShader").ok_or_else(|| {
        DiveError::Cloud("Could not determine OS application cache directory".to_string())
    })?;
    Ok(dirs
        .cache_dir()
        .join("subsurface")
        .join(account_cache_key(&email)))
}

/// Return the managed cache directory for `email` if it has already been cloned and contains a
/// Subsurface dive log (`00-Subsurface`), or `Ok(None)` if not yet cached.
pub fn existing_cloud_cache_dir(email: &str) -> Result<Option<PathBuf>> {
    let dir = cloud_cache_dir(email)?;
    if dir.join("00-Subsurface").is_file() {
        Ok(Some(dir))
    } else {
        Ok(None)
    }
}

/// Clone (if not yet cached) or pull (fetch + clean checkout) the user's Subsurface Cloud
/// repository into the app-managed cache directory, then verify that it parses as a valid
/// Subsurface dive log.
pub fn sync_subsurface_cloud(email: &str, password: &str) -> Result<CloudSyncResult> {
    let email = validate_email(email)?;
    if password.is_empty() {
        return Err(DiveError::Cloud(
            "Subsurface Cloud password is required".to_string(),
        ));
    }
    let url = subsurface_cloud_url(&email)?;
    let target_dir = cloud_cache_dir(&email)?;
    sync_git_repo(&url, &email, password, &target_dir)
}

/// Clone or fetch-and-checkout a Git repository at `url` into `target_dir` using HTTP Basic Auth
/// credentials `(email, password)` kept strictly in memory (never written to `.git/config`).
pub fn sync_git_repo(
    url: &str,
    email: &str,
    password: &str,
    target_dir: &Path,
) -> Result<CloudSyncResult> {
    let (repo, fresh_init) = open_or_init_repo(target_dir, url)?;

    let fetch_result = fetch_origin(&repo, email, password);
    if let Err(err) = fetch_result {
        if fresh_init {
            let _ = fs::remove_dir_all(target_dir);
        }
        return Err(err);
    }

    let (branch, target_oid) = resolve_remote_branch(&repo, email)?;
    repo.set_head_detached(target_oid)
        .map_err(|e| DiveError::Cloud(format!("failed to set HEAD to branch '{branch}': {e}")))?;

    let mut checkout = CheckoutBuilder::new();
    checkout.force().remove_untracked(true);
    repo.checkout_head(Some(&mut checkout))
        .map_err(|e| DiveError::Cloud(format!("failed to check out branch '{branch}': {e}")))?;

    let log = DiveLog::load_dir(target_dir)?;

    Ok(CloudSyncResult {
        repo_dir: target_dir.to_path_buf(),
        dive_count: log.dives.len(),
        branch,
    })
}

fn open_or_init_repo(target_dir: &Path, url: &str) -> Result<(Repository, bool)> {
    if target_dir.exists() {
        if let Ok(repo) = Repository::open(target_dir) {
            if repo.find_remote("origin").is_ok() {
                repo.remote_set_url("origin", url).map_err(|e| {
                    DiveError::Cloud(format!("failed to update remote 'origin' URL: {e}"))
                })?;
            } else {
                repo.remote("origin", url).map_err(|e| {
                    DiveError::Cloud(format!("failed to create remote 'origin': {e}"))
                })?;
            }
            return Ok((repo, false));
        }

        // Existing path is not a valid git repo (e.g. interrupted previous clone); clean it up.
        fs::remove_dir_all(target_dir).map_err(|source| DiveError::Io {
            path: target_dir.to_path_buf(),
            source,
        })?;
    }

    if let Some(parent) = target_dir.parent() {
        fs::create_dir_all(parent).map_err(|source| DiveError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    let repo = Repository::init(target_dir).map_err(|e| {
        DiveError::Cloud(format!(
            "failed to initialize local cache repository at {}: {e}",
            target_dir.display()
        ))
    })?;
    repo.remote("origin", url)
        .map_err(|e| DiveError::Cloud(format!("failed to configure remote 'origin': {e}")))?;

    Ok((repo, true))
}

fn fetch_origin(repo: &Repository, email: &str, password: &str) -> Result<()> {
    let mut remote = repo
        .find_remote("origin")
        .map_err(|e| DiveError::Cloud(format!("remote 'origin' not found: {e}")))?;

    let user = email.to_string();
    let pass = password.to_string();
    let mut cred_attempts = 0usize;

    let mut callbacks = RemoteCallbacks::new();
    callbacks.credentials(move |_url, _username_from_url, allowed_types| {
        if !allowed_types.contains(CredentialType::USER_PASS_PLAINTEXT) {
            return Err(git2::Error::from_str(
                "remote server requested an unsupported authentication method",
            ));
        }
        if cred_attempts >= 1 {
            return Err(git2::Error::from_str(
                "authentication failed: invalid Subsurface Cloud email or password",
            ));
        }
        cred_attempts += 1;
        git2::Cred::userpass_plaintext(&user, &pass)
    });

    let mut fetch_opts = FetchOptions::new();
    fetch_opts.remote_callbacks(callbacks);
    fetch_opts.follow_redirects(RemoteRedirect::All);
    fetch_opts.prune(FetchPrune::On);

    remote
        .fetch(
            &["+refs/heads/*:refs/remotes/origin/*"],
            Some(&mut fetch_opts),
            None,
        )
        .map_err(|e| DiveError::Cloud(format!("git fetch failed: {e}")))?;

    Ok(())
}

fn resolve_remote_branch(repo: &Repository, email: &str) -> Result<(String, git2::Oid)> {
    // 1. Subsurface Cloud stores the user's log on a branch named after their email address.
    let exact_ref = format!("refs/remotes/origin/{email}");
    if let Ok(reference) = repo.find_reference(&exact_ref) {
        if let Some(oid) = reference.target() {
            return Ok((email.to_string(), oid));
        }
    }

    // 2. Collect all fetched remote branches (excluding symbolic HEAD).
    let mut branches: Vec<(String, git2::Oid)> = Vec::new();
    let refs = repo
        .references_glob("refs/remotes/origin/*")
        .map_err(|e| DiveError::Cloud(format!("failed to list remote branches: {e}")))?;
    for reference in refs {
        let reference = reference
            .map_err(|e| DiveError::Cloud(format!("failed to read remote branch ref: {e}")))?;
        let Some(name) = reference.name() else {
            continue;
        };
        let Some(short) = name.strip_prefix("refs/remotes/origin/") else {
            continue;
        };
        if short == "HEAD" {
            continue;
        }
        if let Some(oid) = reference.target() {
            branches.push((short.to_string(), oid));
        }
    }

    // Case-insensitive match on email branch name.
    let email_lower = email.to_ascii_lowercase();
    if let Some((name, oid)) = branches
        .iter()
        .find(|(name, _)| name.to_ascii_lowercase() == email_lower)
    {
        return Ok((name.clone(), *oid));
    }

    // 3. Remote HEAD symref if present.
    if let Ok(head_ref) = repo.find_reference("refs/remotes/origin/HEAD") {
        if let Ok(resolved) = head_ref.resolve() {
            if let Some(oid) = resolved.target() {
                let short = resolved
                    .name()
                    .and_then(|n| n.strip_prefix("refs/remotes/origin/"))
                    .unwrap_or("HEAD")
                    .to_string();
                return Ok((short, oid));
            }
        }
    }

    // 4. Unambiguous single remote branch.
    if branches.len() == 1 {
        return Ok(branches.remove(0));
    }

    let names: Vec<&str> = branches.iter().map(|(n, _)| n.as_str()).collect();
    Err(DiveError::Cloud(format!(
        "could not determine dive log branch for '{email}' (available remote branches: [{}])",
        names.join(", ")
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("reefshader_{prefix}_{nanos}"))
    }

    fn commit_tree_to_bare_repo(
        bare: &Repository,
        branch: &str,
        files: &[(&str, &str)],
        parent: Option<git2::Oid>,
    ) -> git2::Oid {
        let mut index = git2::Index::new().unwrap();
        for &(rel_path, content) in files {
            let blob_oid = bare.blob(content.as_bytes()).unwrap();
            let entry = git2::IndexEntry {
                ctime: git2::IndexTime::new(0, 0),
                mtime: git2::IndexTime::new(0, 0),
                dev: 0,
                ino: 0,
                mode: 0o100644,
                uid: 0,
                gid: 0,
                file_size: content.len() as u32,
                id: blob_oid,
                flags: 0,
                flags_extended: 0,
                path: rel_path.as_bytes().to_vec(),
            };
            index.add(&entry).unwrap();
        }
        let tree_oid = index.write_tree_to(bare).unwrap();
        let tree = bare.find_tree(tree_oid).unwrap();
        let sig = git2::Signature::now("Test", "test@example.com").unwrap();
        let refname = format!("refs/heads/{branch}");
        let parents: Vec<git2::Commit<'_>> = parent
            .into_iter()
            .map(|oid| bare.find_commit(oid).unwrap())
            .collect();
        let parent_refs: Vec<&git2::Commit<'_>> = parents.iter().collect();
        bare.commit(Some(&refname), &sig, &sig, "sync test", &tree, &parent_refs)
            .unwrap()
    }

    #[test]
    fn cloud_url_and_cache_dir_are_deterministic() {
        assert_eq!(
            subsurface_cloud_url(" diver@example.com ").unwrap(),
            "https://cloud.subsurface-divelog.org/git/diver@example.com"
        );
        assert!(subsurface_cloud_url("").is_err());
        assert!(subsurface_cloud_url("not-an-email").is_err());

        let dir_a = cloud_cache_dir("Diver@Example.com").unwrap();
        let dir_b = cloud_cache_dir("diver@example.com").unwrap();
        let dir_c = cloud_cache_dir("other@example.com").unwrap();
        assert_eq!(dir_a, dir_b);
        assert_ne!(dir_a, dir_c);
    }

    #[test]
    fn sync_git_repo_clones_and_updates_email_branch() {
        let root = unique_temp_dir("cloud_sync");
        let remote_dir = root.join("remote.git");
        let cache_dir = root.join("cache");
        fs::create_dir_all(&root).unwrap();

        let bare = Repository::init_bare(&remote_dir).unwrap();
        let email = "diver@example.com";

        let dive1 = "duration 30:00 min\n";
        let dc1 = "model \"Test Computer\"\n0:00 0.0\n10:00 12.5\n30:00 0.0\n";
        let c1 = commit_tree_to_bare_repo(
            &bare,
            email,
            &[
                ("00-Subsurface", "version 3\n"),
                ("2026/05/01-Fri-10=00=00/Dive-1", dive1),
                ("2026/05/01-Fri-10=00=00/Divecomputer-1", dc1),
            ],
            None,
        );

        let url = remote_dir
            .to_str()
            .expect("temp remote path should be valid UTF-8");

        // First sync: clones into cache_dir
        let res1 = sync_git_repo(url, email, "secret", &cache_dir).unwrap();
        assert_eq!(res1.repo_dir, cache_dir);
        assert_eq!(res1.branch, email);
        assert_eq!(res1.dive_count, 1);

        // Add a second dive commit to the remote bare repo
        let dive2 = "duration 40:00 min\n";
        let dc2 = "model \"Test Computer\"\n0:00 0.0\n20:00 18.0\n40:00 0.0\n";
        commit_tree_to_bare_repo(
            &bare,
            email,
            &[
                ("00-Subsurface", "version 3\n"),
                ("2026/05/01-Fri-10=00=00/Dive-1", dive1),
                ("2026/05/01-Fri-10=00=00/Divecomputer-1", dc1),
                ("2026/05/01-Fri-14=00=00/Dive-2", dive2),
                ("2026/05/01-Fri-14=00=00/Divecomputer-2", dc2),
            ],
            Some(c1),
        );

        // Second sync: fetches & updates existing cache_dir
        let res2 = sync_git_repo(url, email, "secret", &cache_dir).unwrap();
        assert_eq!(res2.dive_count, 2);
        assert_eq!(res2.branch, email);

        let _ = fs::remove_dir_all(&root);
    }
}
