// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The status page: the sensors of the cards and the machine and the numbers
//! of the engine. Not in the reference.
//!
//! The page asks for [`DATA_PATH`] once a second and keeps the history
//! itself. The sensors are read for these requests only, so a server whose
//! page is not open does nothing for it. Counts go out as they are, like in
//! `/metrics`: the page makes rates of them, and several pages do not get in
//! each other's way. There is no text of a request or an answer in the data.

use std::fmt;
use std::fs;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use serde::Serialize;
use tokio::task::spawn_blocking;
use vllm_sys::nvml::{throttle, Card, Nvml};

use crate::error::Failure;
use crate::json;
use crate::service::Service;

pub(crate) const PAGE_PATH: &str = "/dashboard";
pub(crate) const DATA_PATH: &str = "/dashboard/data";
pub(crate) const PAGE: &str = include_str!("dashboard.html");

/// Several pages share a reading that is not older than this.
const FRESH: Duration = Duration::from_millis(500);

/// What the page shows of the server's settings.
#[derive(Debug, Clone)]
pub struct DashboardConfig {
    pub route: String,
    pub mode: String,
    /// The cards of the ranks as NVML counts them.
    pub cards: Vec<i32>,
}

#[derive(Debug)]
pub(crate) struct Dashboard {
    config: DashboardConfig,
    begin: Instant,
    sensors: Arc<Mutex<Sensors>>,
}

#[derive(Default)]
struct Sensors {
    nvml: Option<Nvml>,
    last: Option<(Instant, Arc<Reading>)>,
}

impl fmt::Debug for Sensors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sensors").finish_non_exhaustive()
    }
}

#[derive(Debug, Serialize)]
struct Reading {
    cards: Vec<CardData>,
    /// Why there are no cards.
    cards_error: Option<String>,
    machine: Machine,
}

#[derive(Debug, Serialize)]
struct CardData {
    index: i32,
    name: String,
    /// Degrees Celsius.
    temperature: Option<u64>,
    slowdown_temperature: Option<u64>,
    /// Percent.
    fan: Option<u64>,
    power_watts: Option<f64>,
    power_limit_watts: Option<f64>,
    clock_mhz: Option<u64>,
    max_clock_mhz: Option<u64>,
    memory_clock_mhz: Option<u64>,
    /// Percent.
    load: Option<u64>,
    memory_used_bytes: Option<u64>,
    memory_total_bytes: Option<u64>,
    /// What holds the clocks down.
    throttled_by: Vec<&'static str>,
}

/// Of the whole machine, also in a container.
#[derive(Debug, Default, PartialEq, Serialize)]
struct Machine {
    cpu_threads: usize,
    /// Time of all threads since the machine's start, in the kernel's ticks.
    cpu_busy_ticks: u64,
    cpu_ticks: u64,
    /// Degrees Celsius.
    cpu_temperature: Option<f64>,
    memory_total_bytes: Option<u64>,
    memory_available_bytes: Option<u64>,
}

#[derive(Debug, Serialize)]
struct Data<'a> {
    /// Seconds since the server was ready.
    uptime: f64,
    /// Whether the engine can still answer.
    alive: bool,
    version: &'static str,
    model: &'a str,
    route: &'a str,
    mode: &'a str,
    max_model_len: usize,
    engine: Engine,
    #[serde(flatten)]
    reading: &'a Reading,
}

#[derive(Debug, Serialize)]
struct Engine {
    running: usize,
    waiting: usize,
    /// From 0 to 1.
    kv_cache_usage: f64,
    /// Seconds spent in steps. A rate over this time is the speed of the
    /// engine while it works.
    busy_seconds: f64,
    /// Those of them in steps that brought a prompt forward.
    prefill_seconds: f64,
    /// Without those from the prefix cache.
    prefill_tokens: usize,
    generation_tokens: usize,
    prefix_cache_queries: usize,
    prefix_cache_hits: usize,
    preemptions: usize,
    /// Zero without a draft model.
    draft_tokens: usize,
    accepted_draft_tokens: usize,
}

impl Dashboard {
    pub fn new(config: DashboardConfig) -> Self {
        Self {
            config,
            begin: Instant::now(),
            sensors: Arc::default(),
        }
    }
}

/// The answer to [`DATA_PATH`].
pub(crate) async fn data(service: &Service) -> Result<String, Failure> {
    let failure = || Failure::Internal("Internal server error".into());
    let dashboard = service.dashboard.as_ref().ok_or_else(failure)?;
    let sensors = Arc::clone(&dashboard.sensors);
    let cards = dashboard.config.cards.clone();
    // A reading takes some 10 ms per card.
    let reading = spawn_blocking(move || {
        let mut sensors = sensors.lock().unwrap_or_else(PoisonError::into_inner);
        sensors.read(&cards)
    });
    let reading = reading.await.map_err(|_| failure())?;
    let (engine, generation_tokens) = service.frontend.metrics.engine();
    let totals = engine.totals;
    Ok(json::stream(&Data {
        uptime: dashboard.begin.elapsed().as_secs_f64(),
        alive: service.frontend.is_alive(),
        version: env!("CARGO_PKG_VERSION"),
        model: service.model_name(),
        route: &dashboard.config.route,
        mode: &dashboard.config.mode,
        max_model_len: service.max_model_len(),
        engine: Engine {
            running: engine.running,
            waiting: engine.waiting,
            kv_cache_usage: engine.kv_cache_usage,
            busy_seconds: engine.busy.all.as_secs_f64(),
            prefill_seconds: engine.busy.prefill.as_secs_f64(),
            prefill_tokens: totals.prefill_tokens,
            generation_tokens,
            prefix_cache_queries: totals.prefix_cache_queries,
            prefix_cache_hits: totals.prefix_cache_hits,
            preemptions: totals.preemptions,
            draft_tokens: totals.drafts.num_draft_tokens,
            accepted_draft_tokens: totals.drafts.num_accepted_tokens,
        },
        reading: &reading,
    }))
}

impl Sensors {
    fn read(&mut self, cards: &[i32]) -> Arc<Reading> {
        if let Some((_, last)) = self.last.as_ref().filter(|(at, _)| at.elapsed() < FRESH) {
            return Arc::clone(last);
        }
        let (cards, cards_error) = match self.cards(cards) {
            Ok(cards) => (cards, None),
            Err(e) => {
                // The next reading begins anew.
                self.nvml = None;
                (Vec::new(), Some(e.to_string()))
            }
        };
        let reading = Arc::new(Reading {
            cards,
            cards_error,
            machine: Machine::read(),
        });
        self.last = Some((Instant::now(), Arc::clone(&reading)));
        reading
    }

    fn cards(&mut self, cards: &[i32]) -> vllm_sys::Result<Vec<CardData>> {
        let nvml = match &mut self.nvml {
            Some(nvml) => nvml,
            none => none.insert(Nvml::open()?),
        };
        let read = |&index: &i32| Ok(CardData::new(index, nvml.card(index)?));
        cards.iter().map(read).collect()
    }
}

impl CardData {
    fn new(index: i32, card: Card) -> Self {
        let watts = |milliwatts: u64| milliwatts as f64 / 1000.0;
        Self {
            index,
            name: card.name,
            temperature: card.temperature,
            slowdown_temperature: card.slowdown_temperature,
            fan: card.fan,
            power_watts: card.power_milliwatts.map(watts),
            power_limit_watts: card.power_limit_milliwatts.map(watts),
            clock_mhz: card.clock,
            max_clock_mhz: card.max_clock,
            memory_clock_mhz: card.memory_clock,
            load: card.load,
            memory_used_bytes: card.memory_used_bytes,
            memory_total_bytes: card.memory_total_bytes,
            throttled_by: throttled_by(card.throttle_reasons.unwrap_or(0)),
        }
    }
}

/// The names of the reasons. An idle card and clocks somebody has set are
/// none.
fn throttled_by(reasons: u64) -> Vec<&'static str> {
    [
        (throttle::POWER_CAP, "power limit"),
        (throttle::SW_THERMAL | throttle::HW_THERMAL, "temperature"),
        (throttle::HW_POWER_BRAKE, "power supply"),
        // It comes with one of the two hardware reasons, or alone.
        (throttle::HW_SLOWDOWN, "hardware"),
    ]
    .into_iter()
    .filter(|(bits, _)| reasons & bits != 0)
    .map(|(_, name)| name)
    .collect()
}

impl Machine {
    fn read() -> Self {
        let file = |path: &str| fs::read_to_string(path).unwrap_or_default();
        let mut machine = Self::parse(&file("/proc/stat"), &file("/proc/meminfo"));
        machine.cpu_temperature = cpu_temperature();
        machine
    }

    fn parse(stat: &str, meminfo: &str) -> Self {
        let mut machine = Self::default();
        for line in stat.lines() {
            let mut words = line.split_ascii_whitespace();
            match words.next() {
                Some("cpu") => {
                    // user, nice, system, idle, iowait, irq, softirq, steal;
                    // the rest is in user already.
                    let ticks: Vec<u64> = words.take(8).map_while(|w| w.parse().ok()).collect();
                    let idle: u64 = ticks.iter().skip(3).take(2).sum();
                    machine.cpu_ticks = ticks.iter().sum();
                    machine.cpu_busy_ticks = machine.cpu_ticks - idle;
                }
                Some(name) if name.starts_with("cpu") => machine.cpu_threads += 1,
                _ => {}
            }
        }
        let bytes = |name: &str| {
            let mut lines = meminfo.lines();
            let value = lines.find_map(|line| line.strip_prefix(name)?.strip_prefix(':'))?;
            let kib: u64 = value.trim().strip_suffix(" kB")?.parse().ok()?;
            kib.checked_mul(1024)
        };
        machine.memory_total_bytes = bytes("MemTotal");
        machine.memory_available_bytes = bytes("MemAvailable");
        machine
    }
}

/// From the sensor of the CPU's own driver.
fn cpu_temperature() -> Option<f64> {
    let sensors = fs::read_dir("/sys/class/hwmon").ok()?;
    let mut sensors = sensors.filter_map(|entry| Some(entry.ok()?.path()));
    let cpu = sensors.find(|sensor| {
        fs::read_to_string(sensor.join("name"))
            .is_ok_and(|name| matches!(name.trim(), "k10temp" | "coretemp" | "zenpower"))
    })?;
    let millidegrees = fs::read_to_string(cpu.join("temp1_input")).ok()?;
    let millidegrees: f64 = millidegrees.trim().parse().ok()?;
    Some(millidegrees / 1000.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_machine_from_proc() {
        let stat = "cpu  100 5 20 1000 50 0 3 2 40 0\ncpu0 1 0 0 0 0 0 0 0 0 0\n\
                    cpu1 1 0 0 0 0 0 0 0 0 0\nintr 5 1\nctxt 7\n";
        let meminfo = "MemTotal:       65750000 kB\nMemFree:  1 kB\nMemAvailable:   60000000 kB\n";
        let want = Machine {
            cpu_threads: 2,
            cpu_busy_ticks: 130,
            cpu_ticks: 1180,
            cpu_temperature: None,
            memory_total_bytes: Some(65_750_000 * 1024),
            memory_available_bytes: Some(60_000_000 * 1024),
        };
        assert_eq!(Machine::parse(stat, meminfo), want);
        assert_eq!(
            Machine::parse("", "MemTotal: many kB\n"),
            Machine::default()
        );
    }

    #[test]
    fn reasons_have_names() {
        let idle = throttle::GPU_IDLE | throttle::CLOCKS_SETTING | throttle::SYNC_BOOST;
        assert!(throttled_by(idle | throttle::DISPLAY_CLOCK).is_empty());
        assert_eq!(throttled_by(throttle::POWER_CAP), ["power limit"]);
        assert_eq!(
            throttled_by(throttle::HW_SLOWDOWN | throttle::HW_THERMAL | throttle::SW_THERMAL),
            ["temperature", "hardware"]
        );
        assert_eq!(throttled_by(throttle::HW_POWER_BRAKE), ["power supply"]);
    }

    /// The page may load nothing: neither from the server nor from elsewhere.
    #[test]
    fn the_page_has_everything_in_itself() {
        // The name of a kind of element, and parts of the page itself.
        let page = PAGE.replace("http://www.w3.org/2000/svg", "");
        let page = page.replace("url(#", "");
        for word in [
            "src=",
            "href",
            "@import",
            "url(",
            "http:",
            "https:",
            "innerHTML",
        ] {
            assert!(!page.contains(word), "{word}");
        }
        // Next to the page, wherever a proxy puts the two.
        let data = DATA_PATH.strip_prefix('/').unwrap();
        assert!(PAGE.contains(&format!("fetch(\"{data}\"")));
    }
}
