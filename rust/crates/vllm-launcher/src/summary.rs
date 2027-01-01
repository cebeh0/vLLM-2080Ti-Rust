// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What `--print-config` shows (`print_review`). Lines the reference has,
//! too, have its names and its wording.

use std::fmt::Write as _;
use std::path::Path;

use crate::checkpoint::Family;
use crate::settings::Settings;

fn last(path: &Path) -> String {
    let name = path.file_name().unwrap_or(path.as_os_str());
    name.to_string_lossy().into_owned()
}

/// A command line a POSIX shell reads back as the same words.
pub fn quoted(words: &[String]) -> String {
    let quote = |word: &String| {
        let plain = |c: char| c.is_ascii_alphanumeric() || "-_./:=,@%+".contains(c);
        if !word.is_empty() && word.chars().all(plain) {
            word.clone()
        } else {
            format!("'{}'", word.replace('\'', r"'\''"))
        }
    };
    words.iter().map(quote).collect::<Vec<_>>().join(" ")
}

impl Settings {
    pub fn summary(&self) -> String {
        let route = self.route;
        let or = |text: &str, default: &str| match text {
            "" => default.to_owned(),
            _ => text.to_owned(),
        };
        let devices: Vec<String> = self
            .cards
            .iter()
            .map(|card| card.index.to_string())
            .collect();
        let devices = devices.join(",");
        let drafts = self.draft.as_ref();
        let thinking = serde_json::from_str::<serde_json::Value>(&self.chat_template_kwargs);
        let thinking = match thinking.map(|kwargs| kwargs["enable_thinking"].as_bool()) {
            Err(_) => "template default",
            Ok(Some(true)) => "thinking on",
            Ok(Some(false)) => "thinking off",
            Ok(None) => "custom kwargs",
        };
        let family = route.family;
        let parser = |on: bool| if on { family.parser() } else { "off" };
        let on = |on: bool, yes: &str, no: &str| if on { yes } else { no }.to_owned();
        // The names only: one of them is the API key.
        let variables: Vec<&str> = self.environment.iter().map(|(name, _)| *name).collect();
        let lines = [
            ("Profile", or(&self.profile, "none")),
            ("Route", route.name.into()),
            ("Model directory", self.model_dir.display().to_string()),
            (
                "Draft model",
                drafts.map_or("not selected".into(), |d| d.model_dir.display().to_string()),
            ),
            ("Served name", self.served_name.clone()),
            ("vLLM --quantization", route.quantization.into()),
            ("GPU devices", devices.clone()),
            ("Parallel layout", "TP2 x PP1".into()),
            ("TP/PP rank layout", format!("TP0=[{devices}]")),
            ("KV precision", route.kv_cache_dtype.into()),
            (
                "KV scales",
                (self.kv_scales.as_deref()).map_or("none".into(), |file| last(file).to_string()),
            ),
            ("KV page layout", family.kv_page_layout().into()),
            (
                "Prefix cache",
                on(route.prefix_caching, "enabled", "disabled"),
            ),
            ("PLE placement", self.placement().to_owned()),
            (
                "Mamba cache mode",
                on(route.prefix_caching, "align", "auto"),
            ),
            ("Context tokens", route.max_model_len.to_string()),
            ("GPU util", self.gpu_util.clone()),
            ("Max batched tokens", route.max_batched_tokens.to_string()),
            ("Max sequences", route.max_num_seqs.to_string()),
            (
                "Prefill threshold",
                or(&self.long_prefill_token_threshold, "auto"),
            ),
            (
                "Prefill interval",
                format!(
                    "{} scheduler steps",
                    or(&self.prefill_schedule_interval, "1")
                ),
            ),
            (
                "Spec decode",
                drafts.map_or("disabled".into(), |d| {
                    format!("dflash2/7 ({})", last(&d.model_dir))
                }),
            ),
            (
                "Spec metrics",
                drafts.map_or("none".into(), |d| or(&d.metrics, "none")),
            ),
            ("Message type", "text+image".into()),
            (
                "Images per prompt",
                or(&self.media_limits, "server default"),
            ),
            (
                "Reasoning default",
                format!("{thinking} / parser={}", parser(self.reasoning_parser)),
            ),
            (
                "Tool calling",
                format!(
                    "{} / parser={}",
                    on(self.auto_tool_choice, "auto", "off"),
                    parser(self.tool_parser)
                ),
            ),
            ("Prompt details", on(self.prompt_tokens_details, "1", "0")),
            ("Mode", self.mode.into()),
            ("Port", self.port.to_string()),
            ("Scope", on(self.lan, "lan", "local")),
            (
                "API CORS origins",
                or(&self.allowed_origins, "vLLM default"),
            ),
            ("Status page", on(self.dashboard, "/dashboard", "disabled")),
            ("New GPU kernels", or(&self.new_kernels, "all")),
            ("Sums in FP16", on(self.fp16_sums, "1", "0")),
            ("Variables handed on", or(&variables.join(", "), "none")),
        ];
        let mut text = String::from("Launch summary:\n");
        let of_the_other = match family {
            Family::Qwen4 => &["Sums in FP16"][..],
            Family::Muse => &["PLE placement", "Mamba cache mode"],
        };
        let shown = |name: &str| !of_the_other.contains(&name);
        for (name, value) in lines.into_iter().filter(|(name, _)| shown(name)) {
            let _ = writeln!(text, "  {:<21} {value}", format!("{name}:"));
        }
        for note in &self.notes {
            let _ = writeln!(text, "  Note: {note}.");
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::quoted;

    #[test]
    fn words_stay_words() {
        let words = ["--a", "b c", "", r#"{"d":1}"#, "it's"].map(str::to_owned);
        assert_eq!(quoted(&words), r#"--a 'b c' '' '{"d":1}' 'it'\''s'"#);
    }
}
