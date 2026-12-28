// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The draft model's module outputs against the dumps of a tape run with
//! `"draft": true` (`parity/tape_multi.py`).

use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;

use vllm_loader::SafetensorsFile;
use vllm_sys::Tensor;

use crate::common;

/// The buffers `draft.inputs` reports, by the names the tape gave them.
const INPUTS: [&str; 11] = [
    "input_ids",
    "positions",
    "is_padding",
    "query_start_loc",
    "seq_lens",
    "query_slot_mapping",
    "context_positions",
    "context_slot_mapping",
    "sample_indices",
    "sample_pos",
    "sample_idx_mapping",
];

/// The comparison of the draft's modules with a step's dumps.
#[derive(Debug, Default)]
pub struct DraftDumps {
    what: String,
    files: Vec<(String, PathBuf)>,
    /// How often each module ran so far in the step.
    seen: HashMap<String, usize>,
    compared: BTreeSet<PathBuf>,
    pub problems: Vec<String>,
}

impl DraftDumps {
    pub fn begin(&mut self, what: String, dumps: common::StepDumps) {
        self.what = what;
        self.files = dumps
            .files
            .into_iter()
            .filter(|(_, m, _)| m.starts_with("draft."))
            .map(|(_, m, p)| (m, p))
            .collect();
        self.seen.clear();
        self.compared.clear();
    }

    pub fn has(&self, module: &str) -> bool {
        self.files.iter().any(|(m, _)| m == module)
    }

    /// The dumps of every run of `module` in the step, at least one.
    pub fn all(&self, module: &str) -> Vec<SafetensorsFile> {
        let runs = self.files.iter().filter(|(m, _)| m == module);
        let files: Vec<_> = runs
            .map(|(_, path)| SafetensorsFile::open(path).unwrap())
            .collect();
        assert!(!files.is_empty(), "{}: no dump of {module}", self.what);
        files
    }

    /// The dump of the first run of `module` in the step.
    pub fn file(&self, module: &str) -> SafetensorsFile {
        self.all(module).swap_remove(0)
    }

    pub fn observe(&mut self, module: &str, outputs: &[&Tensor]) {
        // All layers share the rotary embedding: the tape has it as the
        // first layer's, once per layer.
        let module = match module.strip_suffix(".self_attn.rotary_emb") {
            Some(_) => "draft.layers.0.self_attn.rotary_emb",
            None => module,
        };
        let run = self.seen.entry(module.to_owned()).or_default();
        *run += 1;
        let path = self
            .files
            .iter()
            .filter(|(m, _)| m == module)
            .nth(*run - 1)
            .map(|(_, p)| p.clone());
        let what = format!("{} {module}", self.what);
        let Some(path) = path else {
            self.problems.push(format!("{what}: no dump of run {run}"));
            return;
        };
        let file = SafetensorsFile::open(&path).unwrap();
        self.compared.insert(path);
        let keys: Vec<String> = match module {
            "draft.inputs" => INPUTS.iter().map(|k| format!("out.{k}")).collect(),
            "draft.walk" => vec!["out.draft_tokens".into(), "out.scores".into()],
            _ => (0..outputs.len()).map(|i| format!("out.{i}")).collect(),
        };
        let dumped: BTreeSet<&str> = file
            .tensors()
            .keys()
            .map(String::as_str)
            .filter(|k| k.starts_with("out."))
            .collect();
        if keys.len() != outputs.len() || dumped != keys.iter().map(String::as_str).collect() {
            self.problems.push(format!(
                "{what}: {} outputs, the tape dumped {dumped:?}",
                outputs.len()
            ));
            return;
        }
        for (key, t) in keys.iter().zip(outputs) {
            let what = format!("{what} {key}");
            self.problems
                .extend(common::compare_with_dump(&what, t, &file, key));
        }
    }

    /// How many dumps the step compared; every one but those of `skipped`
    /// must be among them.
    pub fn end(&mut self, skipped: &[&str]) -> usize {
        for (module, path) in &self.files {
            if !self.compared.contains(path) && !skipped.contains(&module.as_str()) {
                self.problems
                    .push(format!("{}: {module} did not run", self.what));
            }
        }
        self.compared.len()
    }
}
