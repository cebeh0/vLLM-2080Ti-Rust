// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! From the settings to the container (`docker_runtime_options`,
//! `docker_server_options`).

use std::collections::BTreeMap;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};

use crate::docker::LABEL;
use crate::settings::Settings;

/// The port's runtime image, built by `rust/image/build.sh`.
pub const IMAGE: &str = concat!("rustport:", env!("CARGO_PKG_VERSION"));

/// The container's name: a port belongs to one server.
pub fn name(port: u16) -> String {
    format!("rustport-{port}")
}

/// The user and the group the launcher runs as.
pub fn user() -> Result<String, String> {
    let own = std::fs::metadata("/proc/self").map_err(|e| format!("/proc/self: {e}"))?;
    Ok(format!("{}:{}", own.uid(), own.gid()))
}

/// The arguments of `docker create`. Of the variables handed on they have
/// only the names, because one of them is the API key.
pub fn create_args(
    settings: &Settings,
    image: &str,
    user: &str,
    log: &Path,
) -> Result<Vec<String>, String> {
    let mut args: Vec<String> = Vec::new();
    let mut give = |option: &str, value: String| args.extend([option.to_owned(), value]);
    let indices: Vec<String> = settings.cards.iter().map(|c| c.index.to_string()).collect();
    let uuids: Vec<&str> = settings.cards.iter().map(|c| c.uuid.as_str()).collect();

    give("--name", name(settings.port));
    let labels = [
        (LABEL, env!("CARGO_PKG_VERSION").to_owned()),
        ("rustport.port", settings.port.to_string()),
        (
            "rustport.scope",
            if settings.lan { "lan" } else { "local" }.into(),
        ),
        ("rustport.profile", settings.profile.clone()),
        ("rustport.mode", settings.mode.into()),
        ("rustport.served-name", settings.served_name.clone()),
        ("rustport.cards", indices.join(",")),
        ("rustport.log", log.display().to_string()),
    ];
    for (label, value) in labels {
        give("--label", format!("{label}={value}"));
    }
    give("--network", "host".into());
    // The ranks share memory of the cards and, through NCCL, of the host.
    give("--ipc", "host".into());
    give("--user", user.into());
    // Docker reads the value as CSV.
    give("--gpus", format!("\"device={}\"", uuids.join(",")));
    give("--env", "CUDA_DEVICE_ORDER=PCI_BUS_ID".into());
    give(
        "--env",
        format!("CUDA_VISIBLE_DEVICES={}", in_the_container(settings)),
    );
    for (name, _) in &settings.environment {
        give("--env", (*name).into());
    }
    let mut mounts = mounts(&settings.model_dir)?;
    if let Some(draft) = &settings.draft {
        mounts.extend(self::mounts(&draft.model_dir)?);
    }
    if let Some(file) = &settings.kv_scales {
        let real = file.canonicalize();
        let real = real.map_err(|e| format!("{}: {e}", file.display()))?;
        mounts.insert(file.clone(), real);
    }
    for (target, source) in mounts {
        let field = |name: &str, path: &Path| {
            let path = path.to_string_lossy().replace('"', "\"\"");
            format!("\"{name}={path}\"")
        };
        let mount = [
            "type=bind".to_owned(),
            field("source", &source),
            field("target", &target),
            "readonly".into(),
        ];
        give("--mount", mount.join(","));
    }
    // The server needs no rights beyond those of its user and writes nothing
    // but the socket between the ranks.
    give("--cap-drop", "ALL".into());
    give("--security-opt", "no-new-privileges".into());
    give("--tmpfs", "/tmp:mode=1777".into());
    // The log is in a file of its own; Docker's copy must not fill the disk.
    give("--log-driver", "json-file".into());
    give("--log-opt", "max-size=20m".into());
    give("--log-opt", "max-file=2".into());
    args.extend(["--read-only", "--init", image].map(str::to_owned));
    args.extend(settings.server_args());
    Ok(args)
}

/// The cards in the order of the ranks, as the container counts them: it has
/// only these, on the PCI bus in the same order as nvidia-smi has them.
fn in_the_container(settings: &Settings) -> String {
    let position = |index: u32| settings.cards.iter().filter(|c| c.index < index).count();
    let positions = settings.cards.iter().map(|c| position(c.index).to_string());
    positions.collect::<Vec<_>>().join(",")
}

/// What to mount for a directory with a model, target to source: itself,
/// and, if files in it are links to elsewhere (as in the cache of
/// `huggingface_hub`), the directories they lead to.
fn mounts(dir: &Path) -> Result<BTreeMap<PathBuf, PathBuf>, String> {
    let err = |path: &Path, e: std::io::Error| format!("{}: {e}", path.display());
    let real = |path: &Path| path.canonicalize().map_err(|e| err(path, e));
    let mut mounts = BTreeMap::from([(dir.to_owned(), real(dir)?)]);
    for entry in std::fs::read_dir(dir).map_err(|e| err(dir, e))? {
        let path = entry.map_err(|e| err(dir, e))?.path();
        let Ok(link) = std::fs::read_link(&path) else {
            continue;
        };
        let target = without_dots(&dir.join(link));
        let Some(parent) = target.parent().filter(|parent| !parent.starts_with(dir)) else {
            continue;
        };
        // A link to nowhere is none of the files the server opens.
        if target.exists() {
            mounts.insert(parent.to_owned(), real(parent)?);
        }
    }
    Ok(mounts)
}

/// `/a/b/../c` as `/a/c`.
fn without_dots(path: &Path) -> PathBuf {
    let mut plain = PathBuf::new();
    for part in path.components() {
        match part {
            Component::ParentDir => drop(plain.pop()),
            Component::CurDir => {}
            part => plain.push(part),
        }
    }
    plain
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn links_to_elsewhere_are_mounted() {
        let top = std::env::temp_dir().join(format!("rustport-mounts-{}", std::process::id()));
        let model = top.join("snapshots/1");
        std::fs::create_dir_all(&model).unwrap();
        std::fs::create_dir_all(top.join("blobs")).unwrap();
        std::fs::write(top.join("blobs/a"), "a").unwrap();
        std::fs::write(model.join("plain"), "b").unwrap();
        symlink("../../blobs/a", model.join("linked")).unwrap();
        symlink("plain", model.join("inside")).unwrap();
        symlink("/nowhere/at/all", model.join("broken")).unwrap();
        let found = mounts(&model).unwrap();
        let real = top.canonicalize().unwrap();
        std::fs::remove_dir_all(&top).unwrap();
        let wanted = [
            (model.clone(), real.join("snapshots/1")),
            (top.join("blobs"), real.join("blobs")),
        ];
        assert_eq!(found, BTreeMap::from(wanted));
        assert!(mounts(&model).is_err());
    }
}
