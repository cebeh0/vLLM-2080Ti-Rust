// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The `docker` program, and the containers the launcher made: they carry
//! its labels, so nothing about them has to be kept elsewhere.

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use serde_json::Value;

/// On every container of the launcher, with its version.
pub const LABEL: &str = "rustport.launcher";

/// Seconds the server has to end before it is killed, as in the reference.
const PATIENCE: &str = "10";

#[derive(Debug, Clone)]
pub struct Docker {
    pub program: PathBuf,
}

impl Default for Docker {
    fn default() -> Self {
        Self {
            program: "docker".into(),
        }
    }
}

/// A container of the launcher.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Service {
    pub id: String,
    pub name: String,
    /// `created`, `running`, `exited` and so on.
    pub status: String,
    pub exit_code: i64,
    pub started_at: String,
    /// `rustport.port` and so on, without `rustport.`.
    pub labels: BTreeMap<String, String>,
}

impl Service {
    pub fn is_running(&self) -> bool {
        self.status == "running"
    }

    pub fn label(&self, name: &str) -> &str {
        self.labels.get(name).map_or("", String::as_str)
    }

    pub fn port(&self) -> Option<u16> {
        self.label("port").parse().ok()
    }

    fn of(container: &Value) -> Option<Self> {
        let text = |value: &Value| value.as_str().map(str::to_owned);
        let state = &container["State"];
        let labels = container["Config"]["Labels"].as_object()?;
        let labels = labels.iter().filter_map(|(name, value)| {
            let name = name.strip_prefix("rustport.")?;
            Some((name.to_owned(), text(value)?))
        });
        Some(Self {
            id: text(&container["Id"])?,
            name: text(&container["Name"])?.trim_start_matches('/').to_owned(),
            status: text(&state["Status"])?,
            exit_code: state["ExitCode"].as_i64()?,
            started_at: text(&state["StartedAt"])?,
            labels: labels.collect(),
        })
    }
}

impl Docker {
    /// Runs docker in a process group of its own, so that Ctrl-C reaches the
    /// launcher only, which then cleans up.
    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(&self.program);
        command.args(args).stdin(Stdio::null()).process_group(0);
        command
    }

    fn finish(&self, mut command: Command) -> Result<String, String> {
        let done = command
            .output()
            .map_err(|e| format!("{}: {e}", self.program.display()))?;
        if done.status.success() {
            Ok(String::from_utf8_lossy(&done.stdout).trim().to_owned())
        } else {
            let said = String::from_utf8_lossy(&done.stderr).trim().to_owned();
            Err(if said.is_empty() {
                format!("{}: {}", self.program.display(), done.status)
            } else {
                said
            })
        }
    }

    fn ask(&self, args: &[&str]) -> Result<String, String> {
        self.finish(self.command(args))
    }

    pub fn check_image(&self, image: &str) -> Result<(), String> {
        let found = self.ask(&["image", "inspect", "--format", "{{.Id}}", image]);
        found.map(drop).map_err(|e| {
            if e.to_lowercase().contains("no such image") {
                format!("the image {image} is not there: rust/image/build.sh builds it")
            } else {
                e
            }
        })
    }

    /// `docker create`; the values of `environment` go to docker by name.
    /// Returns the container's id.
    pub fn create(
        &self,
        args: &[String],
        environment: &[(&'static str, String)],
    ) -> Result<String, String> {
        let mut command = self.command(&["create"]);
        command.args(args);
        command.envs(environment.iter().map(|(name, value)| (name, value)));
        let said = self.finish(command)?;
        // Warnings go before it.
        let id = said.lines().last().unwrap_or_default().to_owned();
        if id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()) {
            Ok(id)
        } else {
            Err(format!("docker create: {said:?} instead of an id"))
        }
    }

    pub fn start(&self, id: &str) -> Result<(), String> {
        self.ask(&["start", id]).map(drop)
    }

    /// Starts a process that writes what the container says to `file`. It
    /// goes on after the launcher, until the container ends.
    pub fn follow(&self, id: &str, file: File) -> Result<(), String> {
        let failed = |e: std::io::Error| format!("{}: {e}", self.program.display());
        let copy = file.try_clone().map_err(failed)?;
        let mut command = self.command(&["logs", "--follow", id]);
        command.stdout(file).stderr(copy);
        command.spawn().map(drop).map_err(failed)
    }

    /// The last line the container has said.
    pub fn last_line(&self, id: &str) -> Result<String, String> {
        let done = self.command(&["logs", "--tail", "1", id]).output();
        let done = done.map_err(|e| format!("{}: {e}", self.program.display()))?;
        let said = [done.stdout, done.stderr].concat();
        Ok(String::from_utf8_lossy(&said).trim_end().to_owned())
    }

    /// The containers of the launcher, whether they run or not.
    pub fn services(&self) -> Result<Vec<Service>, String> {
        let filter = format!("label={LABEL}");
        let ids = self.ask(&["ps", "--all", "--quiet", "--no-trunc", "--filter", &filter])?;
        let ids: Vec<&str> = ids.lines().collect();
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        self.inspect(&ids)
    }

    pub fn service(&self, id: &str) -> Result<Service, String> {
        let mut found = self.inspect(&[id])?;
        found.pop().ok_or_else(|| format!("no container {id}"))
    }

    fn inspect(&self, ids: &[&str]) -> Result<Vec<Service>, String> {
        let args = [&["container", "inspect"], ids].concat();
        let said = self.ask(&args)?;
        let list: Value = serde_json::from_str(&said).map_err(|e| format!("docker: {e}"))?;
        let list = list.as_array().map(Vec::as_slice).unwrap_or_default();
        let services: Option<Vec<Service>> = list.iter().map(Service::of).collect();
        services.ok_or_else(|| "docker container inspect: not as expected".into())
    }

    pub fn stop(&self, id: &str) -> Result<(), String> {
        self.ask(&["stop", "--time", PATIENCE, id]).map(drop)
    }

    pub fn remove(&self, id: &str) -> Result<(), String> {
        self.ask(&["rm", "--force", id]).map(drop)
    }
}
