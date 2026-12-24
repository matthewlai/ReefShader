const KEYCHAIN_SERVICE: &str = "org.reefshader.subsurface-cloud";

fn normalized_account(email: &str) -> String {
    email.trim().to_ascii_lowercase()
}

/// Load the Subsurface Cloud password for `email` from the OS keychain.
/// Returns `Ok(None)` when no entry exists yet, and `Err` on keychain errors.
pub fn load_subsurface_password(email: &str) -> Result<Option<String>, String> {
    let account = normalized_account(email);
    if account.is_empty() {
        return Ok(None);
    }
    let entry = keyring::Entry::new(KEYCHAIN_SERVICE, &account)
        .map_err(|e| format!("OS keychain unavailable: {e}"))?;
    match entry.get_password() {
        Ok(password) => Ok(Some(password)),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(err) => Err(format!("Failed to read password from OS keychain: {err}")),
    }
}

/// Store the Subsurface Cloud password for `email` in the OS keychain.
pub fn save_subsurface_password(email: &str, password: &str) -> Result<(), String> {
    let account = normalized_account(email);
    if account.is_empty() {
        return Err("Cannot save password for an empty email address".to_string());
    }
    let entry = keyring::Entry::new(KEYCHAIN_SERVICE, &account)
        .map_err(|e| format!("OS keychain unavailable: {e}"))?;
    entry
        .set_password(password)
        .map_err(|e| format!("Failed to save password to OS keychain: {e}"))
}
