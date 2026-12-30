// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The OpenAI-compatible server of a route, the port's `vllm serve`. One
//! process per rank, as in the other programs of the port: rank 0 has the
//! engine and the HTTP server, the others run the steps it plans.
//!
//! `/health` answers once the model is loaded. SIGTERM and SIGINT end the
//! server.

use std::ffi::OsString;
use std::process::ExitCode;

use sha2::{Digest, Sha256};
use tokio::net::TcpSocket;
use tokio::runtime::Builder;
use tokio::signal::unix::{signal, SignalKind};
use vllm_core::{Scheduler, SpecDecoding};
use vllm_loader::Checkpoint;
use vllm_media::processor::Processor;
use vllm_model::ngram::NgramRows;
use vllm_model::ModelFamily;
use vllm_model::{ModelConfig, TpRank};
use vllm_runner::engine::{
    engine_channels, kv_cache_config, scheduler_config, serve_plans, EngineCore, RankExecutor,
};
use vllm_runner::images::ImageSettings;
use vllm_runner::kv_cache::{KvLayout, KvPlan};
use vllm_runner::rank::{aot_block_count, DraftSetup, KvBlockCount, KvSizing, RankSetup};
use vllm_runner::runner::Runner;
use vllm_server::args::{KvMemory, ServerArgs, USAGE};
use vllm_server::{
    image_processor, run, DashboardConfig, Frontend, MediaConfig, ServerConfig, Service, VERSION,
};
use vllm_sys::dist::{log_line, physical_device_id, run_ranks, ProcessGroup};
use vllm_sys::library::{load_reference_libraries, reference_dir};
use vllm_sys::{cuda, Error, Result};
use vllm_text::ChatFormat;

/// `system_fingerprint`: the reference's form, with a hash of what the port
/// is configured with. Not the reference's hash, which covers settings the
/// port does not have.
fn system_fingerprint(args: &ServerArgs) -> Result<String> {
    let path = args.files.model_dir.join("config.json");
    let config =
        std::fs::read(&path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
    let settings = format!(
        "{:?} {:?} {} {:?}",
        args.route, args.kv_memory, args.long_prefill_token_threshold, args.draft
    );
    let hash = Sha256::new()
        .chain_update(config)
        .chain_update(settings)
        .finalize();
    let hash: String = hash[..4].iter().map(|byte| format!("{byte:02x}")).collect();
    let ranks = match args.devices.len() {
        1 => String::new(),
        ranks => format!("-tp{ranks}"),
    };
    Ok(format!("vllm-{VERSION}{ranks}-{hash}"))
}

/// SIGTERM or SIGINT.
async fn stop_signal() {
    let signals = signal(SignalKind::terminate())
        .and_then(|terminate| Ok((terminate, signal(SignalKind::interrupt())?)));
    match signals {
        Ok((mut terminate, mut interrupt)) => {
            tokio::select! {
                _ = terminate.recv() => {}
                _ = interrupt.recv() => {}
            }
        }
        Err(e) => {
            log_line(format_args!("no signal can stop the server: {e}"));
            std::future::pending().await
        }
    }
}

/// Ctrl-C reaches every rank's process. The ranks other than 0 end when
/// rank 0 tells them to, or with its process.
fn leave_signals_to_rank_0() -> std::io::Result<()> {
    let runtime = Builder::new_current_thread().enable_io().build()?;
    let _context = runtime.enter();
    // Once taken, a signal never gets its default effect back.
    for kind in [SignalKind::interrupt(), SignalKind::terminate()] {
        drop(signal(kind)?);
    }
    Ok(())
}

/// What rank 0 needs besides the engine, made before the model is loaded: a
/// wrong setting shows at once.
struct Front {
    socket: TcpSocket,
    media: MediaConfig,
}

impl Front {
    fn new(args: &ServerArgs, processor: Processor) -> Result<Self> {
        let socket = run::bind(&args.host, args.port);
        Ok(Self {
            media: MediaConfig {
                limits: args.limit_mm_per_prompt,
                processor,
                loading: args.media_loading.clone(),
                allowed_domains: args.allowed_media_domains.clone(),
                // Known with the scheduler's settings.
                encoder_cache_size: 0,
            },
            socket: socket.map_err(|e| Error::new(format!("port {}: {e}", args.port)))?,
        })
    }
}

fn dashboard_config(args: &ServerArgs) -> DashboardConfig {
    let route = &args.route;
    DashboardConfig {
        route: route.name.to_owned(),
        mode: route.mode().name().to_owned(),
        // The page does without a card it cannot name.
        cards: (args.devices.iter())
            .filter_map(|&device| physical_device_id(device).ok())
            .collect(),
    }
}

/// Rank 0: the engine over all ranks' runners, and the server.
fn serve(
    args: &ServerArgs,
    setup: &RankSetup<'_>,
    runner: &mut Runner<'_, '_, '_>,
    layout: &KvLayout,
    sizing: &KvSizing,
    mut front: Front,
) -> Result<()> {
    let route = &args.route;
    let blocks = match sizing.plan {
        KvPlan::Shared { num_blocks } => {
            // `_check_enough_kv_cache_memory`; one block stands for none.
            let needed = layout.blocks_per_request() + 1;
            if num_blocks < needed {
                return Err(Error::new(format!(
                    "a request of {} tokens needs {needed} blocks of {} bytes, the KV cache has \
                     {num_blocks}: give it more memory (--gpu-memory-utilization or \
                     --kv-cache-memory-bytes)",
                    route.max_model_len, layout.page_bytes
                )));
            }
            format!("{num_blocks} blocks of {} bytes", layout.page_bytes)
        }
        // Sized for full sequences, and checked against the memory.
        KvPlan::Compact { .. } => {
            let pools = layout.pools(sizing.plan)?;
            let counts: Vec<usize> = pools.iter().map(|p| p.blocks).collect();
            let bytes = KvLayout::pool_bytes(&pools)?;
            format!("{counts:?} blocks per KV-cache group in {bytes} bytes")
        }
    };
    let (kv, manager) = kv_cache_config(layout, sizing.plan)?;
    if !args.allow_tight_kv {
        layout
            .check_concurrency(sizing.plan)
            .map_err(|e| Error::new(format!("{e} (--allow-tight-kv starts anyway)")))?;
    }
    let spec = (args.draft.as_ref()).map(|d| SpecDecoding::dflash(d.num_tokens, d.metrics));
    let drafts = match &spec {
        None => "no drafts".to_owned(),
        Some(spec) => format!("{} drafts per step", spec.num_tokens),
    };
    let settings = scheduler_config(
        route,
        args.long_prefill_token_threshold,
        setup.images.as_ref(),
        spec,
    )?;
    let images = match &setup.images {
        None => "no images".to_owned(),
        Some(images) => format!(
            "up to {} images of up to {} tokens per request",
            images.per_prompt, images.largest_tokens
        ),
    };
    let table = match (route.family, route.ngram_rows) {
        (ModelFamily::Muse, _) => "",
        (ModelFamily::Qwen4, NgramRows::File) => ", N-gram table read from the file",
        (ModelFamily::Qwen4, NgramRows::Memory) => ", N-gram table in RAM",
    };
    front.media.encoder_cache_size = settings.encoder_cache_size;
    println!(
        "route {} in mode {}: {} requests of up to {} tokens, {blocks} per rank for {} tokens, \
         prefix caching {}, {drafts}, {images}{table}",
        route.name,
        route.mode().name(),
        route.max_num_seqs,
        route.max_model_len,
        layout.capacity_tokens(sizing.plan)?,
        if route.prefix_caching { "on" } else { "off" },
    );
    let max_model_len = manager.max_model_len;
    let scheduler =
        Scheduler::new(settings, kv, &manager).map_err(|e| Error::new(e.to_string()))?;
    let sampling = setup.route_sampling()?;
    let chat_format =
        ChatFormat::of_checkpoint(&args.files.model_dir).map_err(|e| Error::new(e.to_string()))?;
    let has_parser = args.parsers.reasoning || args.parsers.tools;
    if has_parser && args.parsers.format != chat_format {
        let what = "--reasoning-parser and --tool-call-parser do not belong to this model";
        return Err(Error::new(what));
    }
    let config = ServerConfig {
        chat_format,
        served_model_names: args.served_model_names.clone(),
        model: args.model.clone(),
        system_fingerprint: system_fingerprint(args)?,
        parsers: args.parsers,
        default_chat_template_kwargs: args.default_chat_template_kwargs.clone(),
        enable_prompt_tokens_details: args.enable_prompt_tokens_details,
        speculative_decoding: args.draft.is_some(),
        log_stats: !args.disable_log_stats,
        allowed_origins: args.allowed_origins.clone(),
        api_keys: args.api_keys.clone(),
        media: front.media,
        dashboard: args.dashboard.then(|| dashboard_config(args)),
    };
    let executor = RankExecutor::new(runner, setup.group)?;
    let mut engine = EngineCore::new(scheduler, executor, max_model_len);
    let (client, inbox, events) = engine_channels();
    let tokenizer = sampling.tokenizer().clone();
    let name = &args.served_model_names[0];
    let frontend = Frontend::new(tokenizer, client, max_model_len, name);
    let service = Service::new(config, sampling, frontend);
    let stop = stop_signal();
    run::run(&mut engine, inbox, events, service, front.socket, stop)?;
    engine.into_executor().shutdown()
}

/// One rank's part.
fn run_group(args: &ServerArgs, group: &ProcessGroup) -> Result<()> {
    let processor = image_processor(&args.files.model_dir, &args.mm_processor_kwargs);
    let processor = processor.map_err(Error::new)?;
    let images = ImageSettings::new(
        args.limit_mm_per_prompt.image,
        &processor,
        !args.skip_mm_profiling,
    )?;
    let front = if group.rank() == 0 {
        Some(Front::new(args, processor)?)
    } else {
        leave_signals_to_rank_0().map_err(|e| Error::new(format!("signals: {e}")))?;
        None
    };
    load_reference_libraries(&reference_dir())?;
    // More blocks and more room than the reference has without them on
    // 2 x 2080 Ti (docs/rust-port/FINDINGS-PHASE5.md, section 23).
    let expandable = cuda::default_to_expandable_segments()?;
    if group.rank() == 0 {
        let state = if expandable { "on" } else { "off" };
        println!("expandable segments {state}");
    }
    let ckpt = Checkpoint::open(&args.files.model_dir)?;
    let config = ModelConfig::from_checkpoint(&args.files.model_dir)?;
    let draft = (args.draft.as_ref())
        .map(|draft| {
            let num_tokens = i64::try_from(draft.num_tokens)
                .map_err(|_| Error::new("too many speculative tokens"))?;
            DraftSetup::open(&draft.model_dir, num_tokens)
        })
        .transpose()?;
    let mut setup = RankSetup {
        files: &args.files,
        ckpt: &ckpt,
        config: &config,
        group,
        devices: &args.devices,
        route: args.route,
        images,
        draft: draft.as_ref(),
    };
    let tp = TpRank::new(group.rank(), group.world_size())?;
    let layout = KvLayout::new(&config, tp, &setup.kv_settings(tp)?)?;
    let blocks = match (args.kv_memory, args.route.kv_plan) {
        (KvMemory::Utilization(gpu_memory_utilization), _) => KvBlockCount::Measured {
            gpu_memory_utilization,
        },
        (KvMemory::Bytes(bytes), KvPlan::Shared { .. }) => {
            let blocks = bytes / layout.page_bytes.unsigned_abs();
            let blocks = usize::try_from(blocks)
                .map_err(|_| Error::new(format!("a KV cache of {bytes} bytes")))?;
            KvBlockCount::Fixed(aot_block_count(blocks))
        }
        (KvMemory::Bytes(bytes), KvPlan::Compact { .. }) => {
            let budget = i64::try_from(bytes).unwrap_or(i64::MAX);
            setup.route.kv_plan = layout.compact_plan(budget)?;
            KvBlockCount::Route
        }
    };
    setup.with_sized_runner(blocks, |runner, sizing| match front {
        Some(front) => serve(args, &setup, runner, &layout, sizing, front),
        None => serve_plans(group, runner),
    })
}

fn main() -> ExitCode {
    let given: Vec<String> = std::env::args().skip(1).collect();
    if given.iter().any(|arg| arg == "-h" || arg == "--help") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let rank_args: Vec<OsString> = given.iter().map(OsString::from).collect();
    let args = match ServerArgs::parse(given, |name| std::env::var(name).ok()) {
        Ok(args) => args,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = args.check_kernels() {
        log_line(e);
        return ExitCode::FAILURE;
    }
    match run_ranks(args.devices.len(), &rank_args, |group| {
        run_group(&args, group)
    }) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            log_line(e);
            ExitCode::FAILURE
        }
    }
}
