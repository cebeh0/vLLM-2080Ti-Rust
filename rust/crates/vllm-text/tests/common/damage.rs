// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Damaged input for everything that reads what somebody else has written.
//!
//! A test makes cases out of random numbers, and looks for panics, endless
//! loops and answers that cannot be right. What the answer has to be, the
//! goldens say; here nobody asks the reference. A case depends on the seed
//! and its number only, so that it can be made again:
//!
//! - `RUSTPORT_DAMAGE_SECONDS`: go on for so long instead of the few cases
//!   of a normal run
//! - `RUSTPORT_DAMAGE_SEED`: other cases (default 1)
//! - `RUSTPORT_DAMAGE_CASE`: only this one, which is printed
//! - `RUSTPORT_DAMAGE_THREADS`: default all cores
#![allow(dead_code)]

use std::any::Any;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt::Debug;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, Once};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value as Json};

/// A case that takes longer ends the test run: it may never end.
const HANGS: Duration = Duration::from_secs(60);

/// SplitMix64.
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64, number: u64) -> Self {
        let mut random = Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ number);
        random.next();
        random
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Less than `n`, which is not 0.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn percent(&mut self, share: usize) -> bool {
        self.below(100) < share
    }

    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }

    /// Mostly small, now and then up to `most`.
    pub fn size(&mut self, most: usize) -> usize {
        let most = most.max(1);
        let limit = *self.pick(&[2, 5, 20, 100, most]);
        self.below(limit.min(most) + 1)
    }
}

/// A file with a few places changed. `others` lend parts of theirs.
pub fn bytes(random: &mut Random, input: &[u8], others: &[Vec<u8>]) -> Vec<u8> {
    let mut data = input.to_vec();
    for _ in 0..1 + random.size(12) {
        if data.is_empty() {
            return data;
        }
        // Most of what decides is at the start.
        let end = match random.below(3) {
            0 => data.len().min(64),
            1 => data.len().min(1024),
            _ => data.len(),
        };
        let at = random.below(end);
        let len = random.size(data.len() - at).min(data.len() - at);
        match random.below(11) {
            0 => data[at] ^= 1 << random.below(8),
            1 => data[at] = random.next() as u8,
            2 => data[at] = *random.pick(&[0, 1, 0x7f, 0x80, 0xfe, 0xff]),
            3 => data[at] = data[at].wrapping_add(1),
            4 => {
                let number = *random.pick(&[
                    0,
                    1,
                    2,
                    0x7f,
                    0xff,
                    0x100,
                    0x7fff,
                    0x8000,
                    0xffff,
                    0x1_0000,
                    0x7fff_ffff,
                    0x8000_0000,
                    0xffff_ffff,
                    0xffff_fffe,
                ]);
                let number: u32 = number;
                let wide = random.percent(50);
                let new = match (wide, random.percent(50)) {
                    (true, true) => number.to_be_bytes().to_vec(),
                    (true, false) => number.to_le_bytes().to_vec(),
                    (false, true) => (number as u16).to_be_bytes().to_vec(),
                    (false, false) => (number as u16).to_le_bytes().to_vec(),
                };
                for (old, new) in data[at..].iter_mut().zip(new) {
                    *old = new;
                }
            }
            5 => drop(data.drain(at..at + len)),
            6 => {
                let part = data[at..at + len].to_vec();
                let to = random.below(data.len() + 1);
                data.splice(to..to, part);
            }
            7 => {
                let new: Vec<u8> = (0..len.min(300)).map(|_| random.next() as u8).collect();
                let over = if random.percent(50) { new.len() } else { 0 };
                data.splice(at..at + over, new);
            }
            8 => data.truncate(at),
            9 if !others.is_empty() => {
                let other = random.pick(others);
                if !other.is_empty() {
                    let from = random.below(other.len());
                    let part = &other[from..other.len().min(from + len)];
                    let over = if random.percent(50) { part.len() } else { 0 };
                    data.splice(at..at + over.min(data.len() - at), part.iter().copied());
                }
            }
            _ => data[at..at + len].fill(*random.pick(&[0, 0xff, b' ', b'0'])),
        }
    }
    data
}

/// Text that is no longer what somebody meant. `pieces` are what the reader
/// of the text looks for.
pub fn text(random: &mut Random, input: &str, pieces: &[&str]) -> String {
    let mut chars: Vec<char> = input.chars().collect();
    for _ in 0..1 + random.size(12) {
        let at = random.below(chars.len() + 1);
        let len = random.size(chars.len() - at).min(chars.len() - at);
        match random.below(7) {
            0 | 1 if !pieces.is_empty() => {
                let over = if random.percent(30) { len } else { 0 };
                let piece = random.pick(pieces).chars().collect::<Vec<_>>();
                chars.splice(at..at + over, piece);
            }
            2 => drop(chars.drain(at..at + len)),
            3 => {
                let part = chars[at..at + len].to_vec();
                let to = random.below(chars.len() + 1);
                chars.splice(to..to, part);
            }
            4 => chars.truncate(at),
            _ => {
                let new: Vec<char> = (0..1 + random.size(8)).map(|_| char(random)).collect();
                chars.splice(at..at, new);
            }
        }
    }
    chars.into_iter().collect()
}

pub fn char(random: &mut Random) -> char {
    const ODD: [char; 30] = [
        '\0',
        '\n',
        '\r',
        '\t',
        ' ',
        '"',
        '\'',
        '\\',
        '/',
        '<',
        '>',
        '{',
        '}',
        '[',
        ']',
        ',',
        ':',
        '=',
        '|',
        '%',
        '\u{85}',
        '\u{a0}',
        '\u{300}',
        '\u{200d}',
        '\u{2028}',
        '\u{feff}',
        '\u{fffd}',
        '\u{ffff}',
        '\u{1f600}',
        '\u{10ffff}',
    ];
    match random.below(4) {
        0 => *random.pick(&ODD),
        1 => char::from(b' ' + random.below(95) as u8),
        2 => char::from_u32(random.below(0x3000) as u32).unwrap_or('x'),
        _ => char::from_u32(random.below(0x11_0000) as u32).unwrap_or('x'),
    }
}

/// Changes a few places of a JSON value. `others` lend parts of theirs.
pub fn json(random: &mut Random, value: &mut Json, others: &[Json]) {
    for _ in 0..1 + random.size(6) {
        let place = place(random, value);
        match random.below(8) {
            0 => *place = odd(random),
            1 if !others.is_empty() => {
                let mut other = random.pick(others).clone();
                *place = self::place(random, &mut other).take();
            }
            2 => *place = json!([place.take()]),
            3 => *place = json!({"type": place.take()}),
            _ => match place {
                Json::Object(map) if !map.is_empty() => {
                    let key = map.keys().nth(random.below(map.len())).unwrap().clone();
                    match random.below(4) {
                        0 => drop(map.remove(&key)),
                        1 => {
                            let value = map.remove(&key).unwrap();
                            map.insert(text(random, &key, &[]), value);
                        }
                        2 if !others.is_empty() => {
                            let other = random.pick(others);
                            if let Some(other) = other.as_object().filter(|o| !o.is_empty()) {
                                let (key, value) =
                                    other.iter().nth(random.below(other.len())).unwrap();
                                map.insert(key.clone(), value.clone());
                            }
                        }
                        _ => drop(map.insert(key, odd(random))),
                    }
                }
                Json::Array(list) if !list.is_empty() => {
                    let at = random.below(list.len());
                    match random.below(3) {
                        0 => drop(list.remove(at)),
                        1 => list.insert(at, list[at].clone()),
                        _ => list[at] = odd(random),
                    }
                }
                Json::String(own) => *own = text(random, own, &["null", "{}", "\u{0}", "1e999"]),
                Json::Number(_) => *place = number(random),
                _ => *place = odd(random),
            },
        }
    }
}

/// Any value within `value`, itself included.
fn place<'a>(random: &mut Random, value: &'a mut Json) -> &'a mut Json {
    let count = match value {
        Json::Object(map) => map.len(),
        Json::Array(list) => list.len(),
        _ => 0,
    };
    if count == 0 || random.percent(15) {
        return value;
    }
    let at = random.below(count);
    let inner = match value {
        Json::Object(map) => map.values_mut().nth(at),
        value => value.get_mut(at),
    };
    place(random, inner.unwrap())
}

fn number(random: &mut Random) -> Json {
    match random.below(4) {
        0 => json!(random.pick(&[0, 1, -1, 2, -2, 8, 20, 21, 255, 65536, i64::MAX, i64::MIN])),
        1 => json!(random.pick(&[0.0, -0.0, 0.5, 1.0, 1e-9, -1.5, 2.0, 1e300, 5e-324])),
        2 => json!(random.pick(&[u64::MAX, 1 << 63, 1 << 32, 1 << 31, 262_144, 248_320])),
        _ => json!(random.next() as i32),
    }
}

/// A value that few expect.
pub fn odd(random: &mut Random) -> Json {
    match random.below(12) {
        0 => Json::Null,
        1 => json!(random.percent(50)),
        2 | 3 => number(random),
        4 => json!(""),
        5 => json!([]),
        6 => json!({}),
        7 => json!([null]),
        8 => {
            let depth = random.size(200);
            (0..depth).fold(json!(1), |inner, _| json!([inner]))
        }
        9 => {
            let count = random.size(3000);
            json!(vec![0; count])
        }
        10 => {
            let count = random.size(20_000);
            json!(char(random).to_string().repeat(count))
        }
        _ => json!((0..random.size(40))
            .map(|_| char(random))
            .collect::<String>()),
    }
}

thread_local! {
    /// The message of a panic, if the thread plays a case.
    static PANIC: RefCell<Option<Option<String>>> = const { RefCell::new(None) };
}

/// Panics of cases are kept for the report instead of printed.
fn keep_panics() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let print = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let text = || {
                let place = info.location().map(ToString::to_string);
                format!(
                    "panic at {}: {}",
                    place.unwrap_or_default(),
                    words(info.payload())
                )
            };
            let kept = PANIC.try_with(|kept| match &mut *kept.borrow_mut() {
                Some(kept) => {
                    *kept = Some(text());
                    true
                }
                None => false,
            });
            if kept != Ok(true) {
                print(info);
            }
        }));
    });
}

fn words(payload: &(dyn Any + Send)) -> String {
    let text = payload.downcast_ref::<String>().cloned();
    let text = text.or_else(|| payload.downcast_ref::<&str>().map(|&text| text.to_owned()));
    text.unwrap_or_default()
}

/// How often something went wrong, and the first case it did so with.
struct Failure {
    count: u64,
    number: u64,
    input: String,
}

fn setting(name: &str) -> Option<u64> {
    let text = std::env::var(name).ok()?;
    Some(
        text.parse()
            .unwrap_or_else(|e| panic!("{name}={text}: {e}")),
    )
}

/// Makes cases and checks them on all cores: `cases` of them, or as many as
/// fit into `RUSTPORT_DAMAGE_SECONDS`. `check` returns what is wrong, or a
/// word for the count of what the cases were.
pub fn run<I: Debug>(
    name: &str,
    cases: u64,
    make: impl Fn(&mut Random) -> I + Sync,
    check: impl Fn(&I) -> Result<&'static str, String> + Sync,
) {
    keep_panics();
    let seed = setting("RUSTPORT_DAMAGE_SEED").unwrap_or(1);
    let only = setting("RUSTPORT_DAMAGE_CASE");
    let time = setting("RUSTPORT_DAMAGE_SECONDS").map(Duration::from_secs);
    let threads = match (only, setting("RUSTPORT_DAMAGE_THREADS")) {
        (Some(_), _) => 1,
        (None, Some(threads)) => threads as usize,
        (None, None) => thread::available_parallelism().map_or(1, usize::from),
    };
    let start = Instant::now();
    let (next, over) = (AtomicU64::new(only.unwrap_or(0)), AtomicBool::new(false));
    let failures: Mutex<BTreeMap<String, Failure>> = Mutex::default();
    let kinds: Mutex<BTreeMap<&'static str, u64>> = Mutex::default();
    let longest = Mutex::new((Duration::ZERO, 0));
    // Number of the case of each thread, and when it started.
    let running: Vec<Mutex<Option<(u64, Instant)>>> =
        (0..threads).map(|_| Mutex::default()).collect();
    thread::scope(|scope| {
        let workers: Vec<_> = running
            .iter()
            .map(|own| {
                let (next, failures, kinds, longest) = (&next, &failures, &kinds, &longest);
                let (make, check) = (&make, &check);
                scope.spawn(move || loop {
                    let number = next.fetch_add(1, Ordering::Relaxed);
                    let more = match (only, time) {
                        (Some(only), _) => number == only,
                        (None, Some(time)) => start.elapsed() < time,
                        (None, None) => number < cases,
                    };
                    if !more {
                        return;
                    }
                    let input = make(&mut Random::new(seed, number));
                    if only.is_some() {
                        println!("{input:?}");
                    }
                    let began = Instant::now();
                    *own.lock().unwrap() = Some((number, began));
                    PANIC.set(Some(None));
                    let result = catch_unwind(AssertUnwindSafe(|| check(&input)));
                    let panic = PANIC.take().flatten();
                    *own.lock().unwrap() = None;
                    let took = began.elapsed();
                    {
                        let mut longest = longest.lock().unwrap();
                        *longest = (*longest).max((took, number));
                    }
                    let wrong = match result {
                        Ok(Ok(kind)) => {
                            *kinds.lock().unwrap().entry(kind).or_default() += 1;
                            continue;
                        }
                        Ok(Err(wrong)) => wrong,
                        Err(_) => panic.unwrap_or_else(|| "panic".into()),
                    };
                    let mut failures = failures.lock().unwrap();
                    let failure = failures.entry(wrong).or_insert_with(|| Failure {
                        count: 0,
                        number,
                        input: shortened(&format!("{input:?}")),
                    });
                    failure.count += 1;
                })
            })
            .collect();
        let (running, over, make) = (&running, &over, &make);
        scope.spawn(move || {
            while !over.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(50));
                for own in running {
                    let own = *own.lock().unwrap();
                    if let Some((number, _)) = own.filter(|(_, began)| began.elapsed() > HANGS) {
                        let input = make(&mut Random::new(seed, number));
                        let input = shortened(&format!("{input:?}"));
                        eprintln!("{name}: case {number} of seed {seed} does not end\n  {input}");
                        std::process::abort();
                    }
                }
            }
        });
        let ended: Vec<_> = workers
            .into_iter()
            .map(thread::ScopedJoinHandle::join)
            .collect();
        over.store(true, Ordering::Relaxed);
        for result in ended {
            result.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        }
    });
    let (failures, kinds) = (failures.into_inner().unwrap(), kinds.into_inner().unwrap());
    let (took, slowest) = longest.into_inner().unwrap();
    let count = kinds
        .values()
        .chain(failures.values().map(|f| &f.count))
        .sum::<u64>();
    println!(
        "{name}: {count} cases of seed {seed} in {:.1} s, {kinds:?}; the longest took {} ms (case \
         {slowest})",
        start.elapsed().as_secs_f64(),
        took.as_millis()
    );
    let list: Vec<String> = failures
        .iter()
        .take(25)
        .map(|(wrong, failure)| {
            let Failure {
                count,
                number,
                input,
            } = failure;
            format!("{count} times, first case {number}: {wrong}\n  {input}")
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{name}: {} different failures\n{}",
        failures.len(),
        list.join("\n")
    );
}

fn shortened(text: &str) -> String {
    let limit = if setting("RUSTPORT_DAMAGE_CASE").is_some() {
        usize::MAX
    } else {
        600
    };
    match text.char_indices().nth(limit) {
        Some((end, _)) => format!("{}... ({} bytes)", &text[..end], text.len()),
        None => text.to_owned(),
    }
}
