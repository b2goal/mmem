use std::env;
use std::path::{Path, PathBuf};

pub fn runtime_home(explicit: Option<&Path>) -> PathBuf {
    if let Some(path) = explicit {
        return path.to_path_buf();
    }
    if let Ok(path) = env::var("MMEM_HOME") {
        if !path.trim().is_empty() {
            return PathBuf::from(path);
        }
    }

    #[cfg(windows)]
    {
        if let Ok(path) = env::var("LOCALAPPDATA") {
            return PathBuf::from(path).join("mmem");
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(path) = env::var("HOME") {
            return PathBuf::from(path).join("Library/Application Support/mmem");
        }
    }

    if let Ok(path) = env::var("XDG_DATA_HOME") {
        if !path.trim().is_empty() {
            return PathBuf::from(path).join("mmem");
        }
    }
    if let Ok(path) = env::var("HOME") {
        return PathBuf::from(path).join(".local/share/mmem");
    }
    PathBuf::from(".mmem-runtime")
}

pub fn run_dir(home: &Path) -> PathBuf {
    home.join("run")
}

pub fn locator_path(home: &Path) -> PathBuf {
    run_dir(home).join("endpoint.json")
}

pub fn lock_path(home: &Path) -> PathBuf {
    run_dir(home).join("host.lock")
}

