// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! One process per TP rank, as the reference's worker processes, and the host
//! exchange between them that takes the place of the reference's gloo CPU
//! group.
//!
//! [`run_ranks`] starts a group. The calling process is rank 0. It starts
//! every other rank by running its own executable again with the given
//! arguments. In those processes the same call to `run_ranks` runs the rank's
//! work and then ends the process. The ranks meet over a Unix socket in the
//! temporary directory, and [`ProcessGroup`] exchanges host bytes through
//! rank 0.
//!
//! One thread per rank in a single process is not safe here. The ranks share
//! the CUDA driver's locks. A rank whose all-reduce waits for the other GPU can
//! hold such a lock while it loads a module, so the other rank never starts
//! its half of the all-reduce (`docs/rust-port/FINDINGS-PHASE2.md`, section 7).
//!
//! Waiting is blocking, never spinning: unlike the reference's shared-memory
//! broadcast, an idle rank uses no CPU.

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::{self, Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use crate::ffi;

/// Set in a rank process: its rank, the group size and the socket of rank 0.
const ENV_RANK: &str = "RUSTPORT_TP_RANK";
const ENV_WORLD_SIZE: &str = "RUSTPORT_TP_WORLD_SIZE";
const ENV_RENDEZVOUS: &str = "RUSTPORT_TP_RENDEZVOUS";

/// How long rank 0 waits for the other ranks to join.
const JOIN_TIMEOUT: Duration = Duration::from_secs(120);
/// How long rank 0 waits, after its own work, for the other ranks to end.
const EXIT_TIMEOUT: Duration = Duration::from_secs(300);
/// How long rank 0 may go on after another rank failed. A collective that
/// waits for the failed rank on the GPU never returns, so after this rank 0
/// stops the whole process.
const FAILED_RANK_GRACE: Duration = Duration::from_secs(30);
const POLL: Duration = Duration::from_millis(20);
/// No exchange here comes near this; a larger length means a broken stream.
const MAX_FRAME_BYTES: u64 = 1 << 32;

/// The host side of one TP group with a process per rank.
///
/// Every exchange must be called by all ranks the same number of times and in
/// the same order. A rank that never arrives blocks the others, as a missing
/// worker blocks the reference.
pub struct ProcessGroup {
    rank: usize,
    world_size: usize,
    /// Rank 0: the link to rank `r` at index `r - 1`. Other ranks: the link
    /// to rank 0.
    links: Vec<UnixStream>,
    /// Set by the first [`ProcessGroup::report_failure`].
    failed: AtomicBool,
}

impl ProcessGroup {
    fn single() -> Self {
        Self {
            rank: 0,
            world_size: 1,
            links: Vec::new(),
            failed: AtomicBool::new(false),
        }
    }

    /// A second handle on the same links, for the host collectives of a
    /// simulated TP group. Exchanges on either handle count as exchanges of
    /// the group: all ranks must still call them in the same order.
    #[cfg(feature = "sim-tp")]
    pub(crate) fn try_clone(&self) -> Result<Self> {
        let links = self
            .links
            .iter()
            .map(UnixStream::try_clone)
            .collect::<io::Result<Vec<_>>>()
            .map_err(|e| Error::new(format!("cloning the rank links: {e}")))?;
        Ok(Self {
            rank: self.rank,
            world_size: self.world_size,
            links,
            failed: AtomicBool::new(false),
        })
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    /// Reports that this rank's work failed, with its error unless a panic
    /// has printed its message. A rank other than 0 ends its process here,
    /// with the status [`run_ranks`] documents.
    ///
    /// Call it before anything the failed work used is released. The other
    /// ranks may wait for this one in a collective; releasing a communicator
    /// waits for them in turn, so the error would never be seen and the group
    /// would stand still. Rank 0 returns from here: it ends the other ranks
    /// when its work returns. Only the first failure is reported.
    pub fn report_failure(&self, error: Option<&Error>) {
        if self.world_size == 1 || self.failed.swap(true, Ordering::Relaxed) {
            return;
        }
        if let Some(e) = error {
            log_line(format_args!("rank {}: {e}", self.rank));
        }
        if self.rank != 0 {
            end_process(if error.is_some() { 1 } else { 101 });
        }
    }

    /// `dist.all_gather_object`: every rank passes its bytes and receives the
    /// bytes of all ranks in rank order.
    pub fn all_gather(&self, data: &[u8]) -> Result<Vec<Vec<u8>>> {
        if self.world_size == 1 {
            return Ok(vec![data.to_vec()]);
        }
        if self.rank == 0 {
            let mut all = Vec::with_capacity(self.world_size);
            all.push(data.to_vec());
            for (i, link) in self.links.iter().enumerate() {
                all.push(recv(link).map_err(|e| link_error(i + 1, &e))?);
            }
            for (i, link) in self.links.iter().enumerate() {
                for item in &all {
                    send(link, item).map_err(|e| link_error(i + 1, &e))?;
                }
            }
            Ok(all)
        } else {
            let link = &self.links[0];
            send(link, data).map_err(|e| link_error(0, &e))?;
            (0..self.world_size)
                .map(|_| recv(link).map_err(|e| link_error(0, &e)))
                .collect()
        }
    }

    /// [`ProcessGroup::all_gather`] of one `u64` per rank.
    pub fn all_gather_u64(&self, value: u64) -> Result<Vec<u64>> {
        self.all_gather(&value.to_le_bytes())?
            .into_iter()
            .map(|bytes| {
                let bytes: [u8; 8] = bytes
                    .try_into()
                    .map_err(|_| Error::new("a rank sent a value that is not a u64"))?;
                Ok(u64::from_le_bytes(bytes))
            })
            .collect()
    }

    /// `dist.broadcast` from `src`: every rank receives the bytes that rank
    /// `src` passes. The other ranks' `data` is ignored.
    ///
    /// From rank 0 the bytes go straight down the links, so rank 0 never
    /// waits for another rank to arrive: the engine hands each step's plan
    /// to the other ranks this way, which block in their read until it
    /// comes. From another rank the bytes travel through rank 0.
    pub fn broadcast(&self, src: usize, data: &[u8]) -> Result<Vec<u8>> {
        if src >= self.world_size {
            return Err(Error::new(format!(
                "rank {src} is outside a group of {}",
                self.world_size
            )));
        }
        if src == 0 {
            if self.rank == 0 {
                for (i, link) in self.links.iter().enumerate() {
                    send(link, data).map_err(|e| link_error(i + 1, &e))?;
                }
                return Ok(data.to_vec());
            }
            return recv(&self.links[0]).map_err(|e| link_error(0, &e));
        }
        let mine = if self.rank == src { data } else { &[] };
        let mut all = self.all_gather(mine)?;
        Ok(all.swap_remove(src))
    }

    /// [`ProcessGroup::all_gather`] of a list of strings per rank, for
    /// example the problems a test found on each rank.
    pub fn all_gather_strings(&self, items: &[String]) -> Result<Vec<Vec<String>>> {
        let mut bytes = Vec::new();
        for item in items {
            bytes.extend_from_slice(&(item.len() as u64).to_le_bytes());
            bytes.extend_from_slice(item.as_bytes());
        }
        self.all_gather(&bytes)?
            .iter()
            .map(|bytes| decode_strings(bytes))
            .collect()
    }
}

fn decode_strings(mut bytes: &[u8]) -> Result<Vec<String>> {
    let broken = || Error::new("a rank sent a broken list of strings");
    let mut items = Vec::new();
    while !bytes.is_empty() {
        let (len, rest) = bytes.split_first_chunk::<8>().ok_or_else(broken)?;
        let len = usize::try_from(u64::from_le_bytes(*len)).map_err(|_| broken())?;
        if rest.len() < len {
            return Err(broken());
        }
        let (item, rest) = rest.split_at(len);
        items.push(String::from_utf8(item.to_vec()).map_err(|_| broken())?);
        bytes = rest;
    }
    Ok(items)
}

impl fmt::Debug for ProcessGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProcessGroup")
            .field("rank", &self.rank)
            .field("world_size", &self.world_size)
            .finish_non_exhaustive()
    }
}

/// Ends this process without its exit handlers: they may wait for the GPU, and
/// the GPU for another rank.
fn end_process(status: i32) -> ! {
    let _ = io::stdout().flush();
    // SAFETY: a plain value argument; the call does not return.
    unsafe { ffi::vs_exit_now(status) }
}

fn link_error(peer: usize, e: &io::Error) -> Error {
    let detail = if e.kind() == io::ErrorKind::UnexpectedEof {
        "the process has ended".to_owned()
    } else {
        e.to_string()
    };
    Error::new(format!("TP group link to rank {peer}: {detail}"))
}

fn send(link: &UnixStream, data: &[u8]) -> io::Result<()> {
    let mut link = link;
    link.write_all(&(data.len() as u64).to_le_bytes())?;
    link.write_all(data)
}

fn recv(link: &UnixStream) -> io::Result<Vec<u8>> {
    let mut link = link;
    let mut len = [0u8; 8];
    link.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    let len = usize::try_from(len)
        .ok()
        .filter(|_| len <= MAX_FRAME_BYTES)
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, format!("frame of {len} bytes"))
        })?;
    let mut data = vec![0u8; len];
    link.read_exact(&mut data)?;
    Ok(data)
}

/// Writes `line` to stderr in one piece. The ranks are processes that share
/// one stderr, and `eprintln!` writes every part of its message on its own:
/// the messages of two ranks that fail together would run into each other.
pub fn log_line(line: impl fmt::Display) {
    let line = format!("{line}\n");
    eprint!("{line}");
}

/// The arguments that make a libtest binary run only the test `name`, for
/// [`run_ranks`] in a test. `name` is the test's path, e.g. `my_test` in an
/// integration test or `group::tests::my_test` in a unit test.
pub fn test_args(name: &str) -> Vec<OsString> {
    [
        name,
        "--exact",
        "--nocapture",
        "--test-threads=1",
        "--quiet",
    ]
    .into_iter()
    .map(OsString::from)
    .collect()
}

/// Runs `work` once per rank of a group of `world_size`, each rank in its
/// own process, and returns rank 0's result.
///
/// The calling process becomes rank 0. Every other rank runs this executable
/// again with `rank_args`, which must lead it to the same call: the program's
/// own arguments for a program, [`test_args`] for a test. In such a rank
/// process `run_ranks` does not return. It runs `work` and ends the process
/// with status 0, or 1 if `work` fails, or 101 if it panics.
///
/// Rank 0 waits for the other ranks to end before it returns. If its own work
/// fails or panics, it ends them first: they may wait for it in a collective.
/// If another rank fails while rank 0 still works, rank 0 has
/// [`FAILED_RANK_GRACE`] to finish; after that the process aborts, because a
/// collective that waits for the failed rank would never return.
pub fn run_ranks<T>(
    world_size: usize,
    rank_args: &[OsString],
    work: impl FnOnce(&ProcessGroup) -> Result<T>,
) -> Result<T> {
    if world_size == 0 {
        return Err(Error::new("a TP group needs at least one rank"));
    }
    if let Some(rank) = std::env::var_os(ENV_RANK) {
        run_as_rank(world_size, &rank, work)
    }
    if world_size == 1 {
        return work(&ProcessGroup::single());
    }
    run_as_rank_0(world_size, rank_args, work)
}

// --- Ranks 1.. ---------------------------------------------------------------

fn run_as_rank<T>(
    world_size: usize,
    rank: &OsStr,
    work: impl FnOnce(&ProcessGroup) -> Result<T>,
) -> ! {
    let group = match join_rank_0(world_size, rank) {
        Err(e) => {
            log_line(format_args!("TP rank process: {e}"));
            process::exit(1)
        }
        Ok(group) => group,
    };
    stop_with_rank_0(group.rank);
    match panic::catch_unwind(AssertUnwindSafe(|| work(&group))) {
        Ok(Ok(_)) => {
            let _ = io::stdout().flush();
            process::exit(0)
        }
        Ok(Err(e)) => {
            log_line(format_args!("rank {}: {e}", group.rank));
            end_process(1)
        }
        // The panic hook has printed the message.
        Err(_) => end_process(101),
    }
}

fn join_rank_0(world_size: usize, rank: &OsStr) -> Result<ProcessGroup> {
    let number = |name: &str, value: &OsStr| -> Result<usize> {
        value
            .to_str()
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| Error::new(format!("{name}={value:?} is not a number")))
    };
    let rank = number(ENV_RANK, rank)?;
    let env_world_size = number(
        ENV_WORLD_SIZE,
        &std::env::var_os(ENV_WORLD_SIZE).unwrap_or_default(),
    )?;
    if env_world_size != world_size || rank == 0 || rank >= world_size {
        return Err(Error::new(format!(
            "rank {rank} of a group of {env_world_size} started for a group of {world_size}"
        )));
    }
    let path = std::env::var_os(ENV_RENDEZVOUS)
        .ok_or_else(|| Error::new(format!("{ENV_RENDEZVOUS} is not set")))?;
    let link = UnixStream::connect(&path)
        .map_err(|e| Error::new(format!("rank {rank}: joining rank 0 at {path:?}: {e}")))?;
    send(&link, &(rank as u64).to_le_bytes()).map_err(|e| link_error(0, &e))?;
    Ok(ProcessGroup {
        rank,
        world_size,
        links: vec![link],
        failed: AtomicBool::new(false),
    })
}

/// Ends this rank's process when rank 0's process ends: rank 0 holds the
/// write end of this process's stdin, so reading it returns end-of-file then.
/// The rank may be waiting on the GPU for rank 0, so it aborts rather than
/// exits.
fn stop_with_rank_0(rank: usize) {
    thread::spawn(move || {
        let mut buf = [0u8; 64];
        loop {
            match io::stdin().read(&mut buf) {
                Ok(0) => break,
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        log_line(format_args!(
            "rank {rank}: the process of rank 0 has ended; stopping"
        ));
        process::abort();
    });
}

// --- Rank 0 ------------------------------------------------------------------

fn run_as_rank_0<T>(
    world_size: usize,
    rank_args: &[OsString],
    work: impl FnOnce(&ProcessGroup) -> Result<T>,
) -> Result<T> {
    let path = rendezvous_path();
    // A socket file of an earlier process with the same id would make bind fail.
    let _ = fs::remove_file(&path);
    let listener = UnixListener::bind(&path)
        .map_err(|e| Error::new(format!("TP group socket {}: {e}", path.display())))?;
    let ranks = RankProcesses::start(world_size, rank_args, &path);
    let links = ranks.and_then(|ranks| Ok((accept_ranks(&listener, world_size, &ranks)?, ranks)));
    drop(listener);
    let _ = fs::remove_file(&path);
    let (links, ranks) = links?;

    let group = ProcessGroup {
        rank: 0,
        world_size,
        links,
        failed: AtomicBool::new(false),
    };
    let watcher = Watcher::start(Arc::clone(&ranks.children));
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| work(&group)));
    watcher.stop();
    match outcome {
        Ok(Ok(value)) => {
            ranks.wait(EXIT_TIMEOUT)?;
            Ok(value)
        }
        // Dropping `ranks` ends the other ranks.
        Ok(Err(e)) => Err(e),
        Err(payload) => {
            drop(ranks);
            panic::resume_unwind(payload)
        }
    }
}

fn rendezvous_path() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("rustport-tp-{}-{n}.sock", process::id()))
}

fn lock(children: &Mutex<Vec<Child>>) -> MutexGuard<'_, Vec<Child>> {
    // A Child is whole even if another thread panicked while holding it.
    children.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The processes of ranks 1.., started by rank 0. Dropping it kills the ones
/// still running.
struct RankProcesses {
    /// Rank `r` at index `r - 1`; shared with the [`Watcher`].
    children: Arc<Mutex<Vec<Child>>>,
    /// The write ends of the ranks' stdin (see [`stop_with_rank_0`]). They
    /// close when this value drops, after the ranks have ended.
    _stdins: Vec<ChildStdin>,
}

impl RankProcesses {
    fn start(world_size: usize, rank_args: &[OsString], path: &Path) -> Result<Self> {
        let exe = std::env::current_exe()
            .map_err(|e| Error::new(format!("the executable to start TP ranks: {e}")))?;
        let mut this = Self {
            children: Arc::new(Mutex::new(Vec::new())),
            _stdins: Vec::new(),
        };
        for rank in 1..world_size {
            let mut child = Command::new(&exe)
                .args(rank_args)
                .env(ENV_RANK, rank.to_string())
                .env(ENV_WORLD_SIZE, world_size.to_string())
                .env(ENV_RENDEZVOUS, path)
                .stdin(Stdio::piped())
                .spawn()
                .map_err(|e| Error::new(format!("starting TP rank {rank}: {e}")))?;
            let stdin = child.stdin.take();
            lock(&this.children).push(child);
            this._stdins.push(
                stdin.ok_or_else(|| Error::new(format!("TP rank {rank} has no stdin pipe")))?,
            );
        }
        Ok(this)
    }

    /// The status of rank `rank`'s process if it has ended.
    fn ended(child: &mut Child, rank: usize) -> Result<Option<process::ExitStatus>> {
        child
            .try_wait()
            .map_err(|e| Error::new(format!("TP rank {rank}: {e}")))
    }

    /// Waits until every rank has ended; fails if one failed or if they take
    /// longer than `timeout`.
    fn wait(&self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            let mut failed = Vec::new();
            let mut running = 0;
            for (i, child) in lock(&self.children).iter_mut().enumerate() {
                match Self::ended(child, i + 1)? {
                    None => running += 1,
                    Some(status) if !status.success() => {
                        failed.push(format!("rank {} ended with {status}", i + 1));
                    }
                    Some(_) => {}
                }
            }
            if !failed.is_empty() {
                return Err(Error::new(failed.join("; ")));
            }
            if running == 0 {
                return Ok(());
            }
            if Instant::now() > deadline {
                return Err(Error::new(format!(
                    "{running} TP rank(s) still running {timeout:?} after rank 0 finished"
                )));
            }
            thread::sleep(POLL);
        }
    }
}

impl Drop for RankProcesses {
    fn drop(&mut self) {
        for child in lock(&self.children).iter_mut() {
            if let Ok(None) = child.try_wait() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

/// Accepts the other ranks in any order.
fn accept_ranks(
    listener: &UnixListener,
    world_size: usize,
    ranks: &RankProcesses,
) -> Result<Vec<UnixStream>> {
    let io_error = |e: io::Error| Error::new(format!("TP group socket: {e}"));
    listener.set_nonblocking(true).map_err(io_error)?;
    let deadline = Instant::now() + JOIN_TIMEOUT;
    let mut links: Vec<Option<UnixStream>> = (1..world_size).map(|_| None).collect();
    let mut joined = 0;
    while joined < links.len() {
        match listener.accept() {
            Ok((link, _)) => {
                link.set_nonblocking(false).map_err(io_error)?;
                let bytes = recv(&link).map_err(io_error)?;
                let rank = <[u8; 8]>::try_from(bytes.as_slice())
                    .ok()
                    .and_then(|b| usize::try_from(u64::from_le_bytes(b)).ok())
                    .filter(|&r| (1..world_size).contains(&r))
                    .ok_or_else(|| Error::new("a process joined the TP group with a bad rank"))?;
                let slot = &mut links[rank - 1];
                if slot.is_some() {
                    return Err(Error::new(format!("rank {rank} joined the TP group twice")));
                }
                *slot = Some(link);
                joined += 1;
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                for (i, child) in lock(&ranks.children).iter_mut().enumerate() {
                    if let Some(status) = RankProcesses::ended(child, i + 1)? {
                        return Err(Error::new(format!(
                            "TP rank {} ended with {status} before it joined; it must reach \
                             the same run_ranks call (check its arguments)",
                            i + 1
                        )));
                    }
                }
                if Instant::now() > deadline {
                    return Err(Error::new(format!(
                        "the TP ranks did not join within {JOIN_TIMEOUT:?}"
                    )));
                }
                thread::sleep(POLL);
            }
            Err(e) => return Err(io_error(e)),
        }
    }
    links
        .into_iter()
        .map(|link| link.ok_or_else(|| Error::new("a TP rank did not join")))
        .collect()
}

/// Watches the other ranks while rank 0 works (see [`run_ranks`]).
struct Watcher {
    stop: Arc<AtomicBool>,
    thread: JoinHandle<()>,
}

impl Watcher {
    fn start(children: Arc<Mutex<Vec<Child>>>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let thread = thread::spawn(move || {
            let mut failed_at: Option<Instant> = None;
            while !flag.load(Ordering::Acquire) {
                match failed_at {
                    None => {
                        for (i, child) in lock(&children).iter_mut().enumerate() {
                            if let Ok(Some(status)) = child.try_wait() {
                                if !status.success() {
                                    log_line(format_args!("rank {} ended with {status}", i + 1));
                                    failed_at = Some(Instant::now());
                                }
                            }
                        }
                    }
                    Some(at) if at.elapsed() > FAILED_RANK_GRACE => {
                        log_line(format_args!(
                            "rank 0 is still running {FAILED_RANK_GRACE:?} after another \
                             rank failed and may wait for it in a collective; stopping"
                        ));
                        process::abort();
                    }
                    Some(_) => {}
                }
                thread::sleep(POLL);
            }
        });
        Self { stop, thread }
    }

    fn stop(self) {
        self.stop.store(true, Ordering::Release);
        let _ = self.thread.join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_round_trip() {
        let items = vec![String::new(), "a\nb".to_owned(), "ü".to_owned()];
        let mut bytes = Vec::new();
        for item in &items {
            bytes.extend_from_slice(&(item.len() as u64).to_le_bytes());
            bytes.extend_from_slice(item.as_bytes());
        }
        assert_eq!(decode_strings(&bytes).unwrap(), items);
        assert!(decode_strings(&bytes[..bytes.len() - 1]).is_err());
    }

    #[test]
    fn process_group_gathers_and_broadcasts_in_rank_order() {
        let name = "group::tests::process_group_gathers_and_broadcasts_in_rank_order";
        let seen = run_ranks(3, &test_args(name), |group| {
            let rank = group.rank();
            let gathered = group.all_gather_u64(10 + rank as u64)?;
            let sent = group.broadcast(2, &[rank as u8; 4])?;
            // Broadcasts from rank 0 queue up in the links: rank 0 sends
            // all three before any other rank reads.
            let plans = (0..3u8)
                .map(|n| group.broadcast(0, &[n, rank as u8]))
                .collect::<Result<Vec<_>>>()?;
            let lines = group.all_gather_strings(&[format!("rank {rank}")])?;
            let ok = gathered == [10, 11, 12]
                && sent == [2, 2, 2, 2]
                && plans == [[0, 0], [1, 0], [2, 0]]
                && lines == [["rank 0"], ["rank 1"], ["rank 2"]];
            // Rank 0 learns whether every rank saw the right values.
            let all_ok = group.all_gather(&[u8::from(ok)])?;
            Ok((group.world_size(), all_ok))
        })
        .unwrap();
        assert_eq!(seen, (3, vec![vec![1], vec![1], vec![1]]));
    }

    #[test]
    fn a_single_rank_needs_no_process() {
        let value = run_ranks(1, &[], |group| {
            assert_eq!((group.rank(), group.world_size()), (0, 1));
            group.all_gather(b"x")
        })
        .unwrap();
        assert_eq!(value, [b"x".to_vec()]);
    }
}
