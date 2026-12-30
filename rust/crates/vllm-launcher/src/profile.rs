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

/// Profiles of the port's routes that were renamed, in the order of the
/// releases; scripts still use the old names. Since v0.3.8 the reference sorts
/// its profiles by model and no longer by cards
/// (`translate_legacy_profile_relative`).
const RENAMED: [(&str, &str); 9] = [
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
    (
        "2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image",
        "qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image",
    ),
    (
        "2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-2x524K-text-image",
        "qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-2x524K-text-image",
    ),
    (
        "2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-3x300K-text-image",
        "qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-3x300K-text-image",
    ),
    (
        "2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image",
        "qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-4x262K-text-image",
    ),
    (
        "2xT10/qwen4-35b-a3b/int4/dflash2-fp8kv-1x420K-text-image",
        "qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image",
    ),
    (
        "2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image",
        "qwen4-35b-a3b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image",
    ),
];

/// This name of a profile and the later ones, without `.env`.
fn names(name: &str) -> impl Iterator<Item = &str> {
    let bare = name.strip_suffix(".env").unwrap_or(name);
    std::iter::successors(Some(bare), |name| {
        let renamed = RENAMED.iter().find(|(old, _)| old == name);
        renamed.map(|(_, new)| *new)
    })
}

/// The name a profile has today, without `.env`.
pub fn today(name: &str) -> &str {
    names(name).last().unwrap_or(name)
}

/// The file of `PROFILE` below one of `dirs`, with or without `.env`. They may
/// be those of an older release.
pub fn resolve(dirs: &[PathBuf], name: &str) -> Result<PathBuf, String> {
    let later = names(name).map(|name| format!("{name}.env"));
    let candidates: Vec<String> = std::iter::once(name.to_owned()).chain(later).collect();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routes::ROUTES;

    #[test]
    fn old_names_lead_to_the_profiles_of_today() {
        let dirs = [PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../profiles")];
        for (old, _) in RENAMED {
            let new = today(old);
            let of_today = format!("{new}.env");
            let file = dirs[0].join(&of_today);
            for name in [old, &format!("{old}.env"), new, &of_today] {
                assert_eq!(today(name), new);
                assert_eq!(resolve(&dirs, name).as_ref(), Ok(&file));
            }
            assert!(ROUTES.iter().any(|r| r.profile == of_today), "{new}");
        }
    }
}
