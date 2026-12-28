// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Route profiles: files of `KEY=VALUE` lines below `profiles/`, the port's own
//! below `rust/profiles/`
//! (`resolve_profile_file`, `validate_profile_keys_for_launcher`,
//! `read_profile_value`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::keys;

/// Profiles that were renamed; scripts still use the old names.
const RENAMED: [(&str, &str); 3] = [
    (
        "2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-2x500K-text-image",
        "2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-2x524K-text-image",
    ),
    (
        "2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x250K-text-image",
        "2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image",
    ),
    (
        "2xT10/qwen4-35b-a3b/int4/dflash2-fp8kv-1x426K-text-image",
        "2xT10/qwen4-35b-a3b/int4/dflash2-fp8kv-1x420K-text-image",
    ),
];

/// The file of `PROFILE` below one of `dirs`, with or without `.env`.
pub fn resolve(dirs: &[PathBuf], name: &str) -> Result<PathBuf, String> {
    let bare = name.strip_suffix(".env").unwrap_or(name);
    let renamed = RENAMED.iter().find(|(old, _)| *old == bare);
    let candidates = [
        Some(name.to_owned()),
        Some(format!("{bare}.env")),
        renamed.map(|(_, new)| format!("{new}.env")),
    ];
    let candidates: Vec<String> = candidates.into_iter().flatten().collect();
    let mut files = dirs
        .iter()
        .flat_map(|dir| candidates.iter().map(move |name| dir.join(name)));
    files
        .find(|file| file.is_file())
        .ok_or_else(|| format!("Profile not found: {name} (below {})", shown(dirs)))
}

/// Directories in a message.
pub fn shown(dirs: &[PathBuf]) -> String {
    let dirs: Vec<String> = dirs.iter().map(|dir| dir.display().to_string()).collect();
    dirs.join(" or ")
}

/// The settings of a profile. A line that is no setting is refused; the
/// reference means to do that, but its check never fires and the line is
/// left out.
pub fn read(file: &Path) -> Result<BTreeMap<&'static str, String>, String> {
    let shown = file.display();
    let text = std::fs::read_to_string(file).map_err(|e| format!("profile {shown}: {e}"))?;
    let mut settings = BTreeMap::new();
    for (number, line) in text.lines().enumerate() {
        let number = number + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let is_name = |name: &str| {
            !name.is_empty()
                && !name.starts_with(|c: char| c.is_ascii_digit())
                && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        };
        let (name, value) = line
            .split_once('=')
            .filter(|(name, _)| is_name(name))
            .ok_or_else(|| format!("profile {shown}, line {number}: not KEY=VALUE: {trimmed}"))?;
        let key = keys::find(name)
            .filter(|key| key.profile)
            .ok_or_else(|| format!("profile {shown}: {name} is not allowed in a route profile"))?;
        if settings.insert(key.name, unquote(value)).is_some() {
            return Err(format!("profile {shown}: {name} is there twice"));
        }
    }
    Ok(settings)
}

/// `read_profile_value`: blanks around the value go, then one quote at each
/// end, first `'`, then `"`.
fn unquote(value: &str) -> String {
    let mut value = value.trim_matches([' ', '\t']);
    for quote in ['\'', '"'] {
        value = value.strip_prefix(quote).unwrap_or(value);
        value = value.strip_suffix(quote).unwrap_or(value);
    }
    value.to_owned()
}
