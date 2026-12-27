// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The QSA indexer with DCP2 in mode `safe` (Phase 4, building block 5) against
//! the reference on synthetic data in the shapes of a TP4/DCP2 rank
//! (`kernels-aot/golden/qsa_indexer_dcp.py`, golden run `qsa-indexer-dcp`;
//! its Triton variants built by `kernels-aot/golden/triton.sh`).
//!
//! Four rank processes run on two GPUs with the simulated TP4 communicator
//! (rank `r` on GPU `r % 2`). Every rank checks:
//!
//! - the size of the compressed cache: [`QsaDims::compressed_rows`] against
//!   the reference spec's `num_states` and page bytes, with DCP 1 and 2;
//! - the compressed slots ([`compressed_slot`]) against
//!   `_build_qsa_metadata_kernel`, and the store of the step's compressed
//!   keys into the pages, bit for bit;
//! - the scores of the decode and prefill kernels bit for bit, for the
//!   reference's row chunks and for the rank's TP4 share of the rows;
//! - the selection: `persistent_topk` orders its output differently from
//!   call to call and, on ties at the threshold (scores of exactly zero),
//!   picks different blocks (FINDINGS-PHASE2), also in the reference itself.
//!   So the selections of the port and of the reference must each be a
//!   valid top-k of the same scores; where the scores leave no choice they
//!   are the same set;
//! - the expansion to token indices bit for bit on the reference's
//!   selection, and on the port's selection as sets where the blocks agree;
//!   the counts in all rows.
//!
//! The long prefill (1 024 rows at a context of 16 384) is the case TP4
//! splits over its ranks; the reference scored all rows with a TP group of
//! one, which is what the ranks gather.

mod common;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use common::{compare_golden, golden_bytes, golden_shape, golden_tensor, seen_of};
use serde_json::Value as Json;
use vllm_model::qsa::{
    compressed_slot, decode_logits, expand_block_indices, prefill_logits, prefill_shard,
    select_paged_decode, select_paged_prefill, store_rows, IndexerKeys, PrefillRows, QsaDims,
};
use vllm_model::{ops, Runtime, TextConfig, TpRank};
use vllm_sys::dist::{run_ranks, test_args, ProcessGroup, TpCommunicator};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

const WORLD: usize = 4;
const DCP: i64 = 2;
const DEVICES: [i32; WORLD] = [0, 1, 0, 1];
const RUN: &str = "qsa-indexer-dcp";

fn int(v: &Json) -> i64 {
    v.as_i64().unwrap()
}

fn i32s(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn i64s(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Compares prefill scores row by row on the columns the kernel writes.
/// `_qsa_mqa_paged_prefill_kernel` stores only `columns < visible` into a
/// workspace that is never cleared (`new_empty`, in the port `empty`), so
/// the rest holds what lay there before; `persistent_topk` reads only the
/// visible columns. `ours` holds rows `first_row..` of the case, `golden`
/// the reference's rows from `golden_row`.
fn compare_visible(
    what: &str,
    ours: &[f32],
    golden: &[f32],
    width: i64,
    golden_row: i64,
    first_row: i64,
    visible: &[i32],
) -> Option<String> {
    let w = width as usize;
    let mut differing = 0;
    let mut first = None;
    for (r, row) in ours.chunks_exact(w).enumerate() {
        let case_row = first_row as usize + r;
        let g = (golden_row as usize + r) * w;
        let v = (visible[case_row] as usize).min(w);
        for c in 0..v {
            if row[c].to_bits() != golden[g + c].to_bits() {
                differing += 1;
                first.get_or_insert((case_row, c));
            }
        }
    }
    (differing > 0).then(|| format!("{what}: {differing} visible scores differ, first {first:?}"))
}

/// The chosen columns of a selection row (`persistent_topk` pads with -1).
fn chosen(row: &[i32]) -> BTreeSet<i32> {
    row.iter().copied().filter(|&c| c >= 0).collect()
}

/// Whether `row` is a top-`k` of the first `visible` scores: all of them
/// when they are at most `k`, else `k` distinct columns, none scoring less
/// than a column left out. `Ok(true)` when a left-out column ties with the
/// lowest chosen one (the scores leave a choice).
fn check_topk(scores: &[f32], visible: usize, row: &[i32], k: usize) -> Result<bool, String> {
    let set = chosen(row);
    let picked = row.iter().filter(|&&c| c >= 0).count();
    if picked != set.len() {
        return Err(format!("repeated columns in {picked} picks"));
    }
    if let Some(&c) = set.iter().find(|&&c| c as usize >= visible) {
        return Err(format!("column {c} beyond {visible} visible"));
    }
    if set.len() != visible.min(k) {
        return Err(format!("{} columns of {visible} visible, k {k}", set.len()));
    }
    if visible <= k {
        return Ok(false);
    }
    let low = set
        .iter()
        .map(|&c| scores[c as usize])
        .fold(f32::INFINITY, f32::min);
    let high_out = (0..visible)
        .filter(|c| !set.contains(&(*c as i32)))
        .map(|c| scores[c])
        .fold(f32::NEG_INFINITY, f32::max);
    if high_out > low {
        return Err(format!("left out a score {high_out} above a chosen {low}"));
    }
    Ok(high_out == low)
}

/// Per case: rows checked, rows where the scores leave a choice, rows where
/// the port chose other blocks than the reference.
#[derive(Default)]
struct Tally {
    rows: usize,
    ties: usize,
    other_blocks: usize,
}

fn run_rank(group: &ProcessGroup, manifest: &Json, dir: &Path) -> (Vec<String>, Vec<String>) {
    let rank = group.rank();
    let device_index = DEVICES[rank];
    let device = Device::Cuda(device_index);
    cuda::set_device(device_index).unwrap();
    let rt = Runtime::new(
        device_index,
        &common::qsa_indexer_dcp_aot_dir().join("triton"),
    )
    .unwrap();
    let comm = TpCommunicator::new_simulated(group, &DEVICES).unwrap();
    let config = TextConfig::from_checkpoint(&common::model_dir()).unwrap();
    let dims = QsaDims::new(&config, TpRank::new(rank, WORLD).unwrap()).unwrap();
    let mut problems = Vec::new();
    let mut notes = Vec::new();

    // The cache size: the spec's num_states and page bytes, DCP 1 and 2.
    assert_eq!(
        (
            dims.index_heads,
            dims.index_head_dim,
            dims.token_topk,
            dims.compress_ratio
        ),
        (
            int(&manifest["index_heads"]),
            int(&manifest["index_head_dim"]),
            int(&manifest["token_topk"]),
            int(&manifest["compress_ratio"])
        )
    );
    assert_eq!(
        dims.max_logits_bytes,
        int(&manifest["max_logits_mb"]) * 1024 * 1024,
        "the TP4 logits budget"
    );
    let block_size = int(&manifest["block_size"]);
    for dcp in [1, DCP] {
        let spec = &manifest["compressed_specs"][dcp.to_string()];
        let rows = dims.compressed_rows(block_size, dcp);
        let bytes = rows * dims.compressed_row_bytes();
        if (rows, bytes) != (int(&spec["num_states"]), int(&spec["page_size_bytes"])) {
            problems.push(format!(
                "DCP {dcp}: {rows} compressed rows of {bytes} bytes per block, reference {spec}"
            ));
        }
    }
    let storage_rows = dims.compressed_rows(block_size, DCP);
    let k = dims.block_topk() as usize;

    for case in manifest["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let t = &case["tensors"];
        let get = |key: &str| golden_tensor(dir, &t[key], device);
        let compare = |what: &str, actual: &Tensor, key: &Json| {
            compare_golden(&format!("{name}: {what}"), &seen_of(actual), dir, key)
        };

        // The compressed slots of the step's tokens, from the table rows.
        let table = i32s(&golden_bytes(dir, &t["block_table"]));
        let width = golden_shape(&t["block_table"])[1] as usize;
        let mut slots = Vec::new();
        for (i, request) in case["requests"].as_array().unwrap().iter().enumerate() {
            let (computed, query_len) = (int(&request[0]), int(&request[1]));
            let row = &table[i * width..(i + 1) * width];
            for p in computed..computed + query_len {
                slots.push(compressed_slot(row, p, storage_rows, dims.compress_ratio));
            }
        }
        let n = slots.len() as i64;
        if slots != i64s(&golden_bytes(dir, &t["slot_mapping"])) {
            problems.push(format!("{name}: compressed slots differ"));
        }

        // The store of the step's compressed keys.
        let pages = get("pages_before");
        let slot_tensor = Tensor::from_slice(&slots, &[n], device).unwrap();
        store_rows(&rt, &pages, &slot_tensor, &get("compressed_rows")).unwrap();
        problems.extend(compare("pages after the store", &pages, &t["pages_after"]));

        let (q, page_table, visible) = (get("q"), get("block_table"), get("visible_blocks"));
        let keys = IndexerKeys {
            q: &q,
            k_cache: &pages,
            page_table: &page_table,
            visible_blocks: &visible,
        };
        let query_start_loc = get("query_start_loc");
        let rows = PrefillRows {
            query_start_loc: &query_start_loc,
            max_query_len: int(&case["max_query_len"]),
            max_seq_len: int(&case["max_seq_len"]),
            tiles: None,
        };
        let decode = case["decode"].as_bool().unwrap();

        // The scores, per row chunk of the reference; the golden scores of
        // every row for the selection check.
        let visible_rows = i32s(&golden_bytes(dir, &t["visible_blocks"]));
        let mut scores: Vec<(i64, i64, Vec<f32>)> = Vec::new();
        for (c, call) in case["topk_calls"].as_array().unwrap().iter().enumerate() {
            let start = int(&call["start"]);
            let shape = golden_shape(&call["logits"]);
            let golden = f32s(&golden_bytes(dir, &call["logits"]));
            let what = format!("{name}: logits of top-k call {c}");
            if decode {
                let logits = decode_logits(&rt, &dims, &keys, 1).unwrap();
                problems.extend(compare_golden(
                    &what,
                    &seen_of(&logits),
                    dir,
                    &call["logits"],
                ));
            } else {
                let logits = ops::empty(&shape, DType::F32, device).unwrap();
                prefill_logits(&rt, &dims, &keys, &rows, start, &logits).unwrap();
                let ours = f32s(&logits.to_bytes().unwrap());
                problems.extend(compare_visible(
                    &what,
                    &ours,
                    &golden,
                    shape[1],
                    0,
                    start,
                    &visible_rows,
                ));
            }
            scores.push((start, shape[1], golden));
        }
        // The rank's TP4 share of the rows, where TP4 splits them.
        let (shard_start, shard_end, sharded) =
            prefill_shard(&dims, n, rows.max_seq_len, rank, WORLD);
        if name == "prefill_long" {
            assert!(sharded, "{name}: TP4 must split the rows");
        }
        if sharded {
            let (start, width, golden) = &scores[0];
            let logits =
                ops::empty(&[shard_end - shard_start, *width], DType::F32, device).unwrap();
            prefill_logits(&rt, &dims, &keys, &rows, shard_start, &logits).unwrap();
            let ours = f32s(&logits.to_bytes().unwrap());
            problems.extend(compare_visible(
                &format!("{name}: logits of the rank's rows {shard_start}..{shard_end}"),
                &ours,
                golden,
                *width,
                shard_start - start,
                shard_start,
                &visible_rows,
            ));
        }

        // The selection, with the TP4 split and gather where it applies.
        let block_indices = ops::empty(&[n, k as i64], DType::I32, device).unwrap();
        if decode {
            select_paged_decode(&rt, &dims, &keys, 1, &block_indices).unwrap();
        } else {
            select_paged_prefill(&rt, &comm, &dims, &keys, &rows, &block_indices).unwrap();
        }
        cuda::synchronize(device_index).unwrap();
        let ours = i32s(&block_indices.to_bytes().unwrap());
        let theirs = i32s(&golden_bytes(dir, &t["block_indices"]));
        let mut tally = Tally::default();
        let mut same_blocks = vec![false; n as usize];
        for row in 0..n as usize {
            let (start, width, golden) = scores
                .iter()
                .find(|(s, w, g)| {
                    let rows_in_call = g.len() as i64 / w;
                    (*s..*s + rows_in_call).contains(&(row as i64))
                })
                .unwrap_or_else(|| panic!("{name}: no scores for row {row}"));
            let local = (row as i64 - start) as usize;
            let w = *width as usize;
            let row_scores = &golden[local * w..(local + 1) * w];
            let v = visible_rows[row] as usize;
            let (ours_row, theirs_row) = (
                &ours[row * k..(row + 1) * k],
                &theirs[row * k..(row + 1) * k],
            );
            match check_topk(row_scores, v, theirs_row, k) {
                Ok(_) => {}
                Err(e) => problems.push(format!("{name}: reference row {row}: {e}")),
            }
            match check_topk(row_scores, v, ours_row, k) {
                Ok(tie) => tally.ties += usize::from(tie),
                Err(e) => problems.push(format!("{name}: row {row}: {e}")),
            }
            same_blocks[row] = chosen(ours_row) == chosen(theirs_row);
            tally.other_blocks += usize::from(!same_blocks[row]);
            tally.rows += 1;
        }

        // The expansion: bitwise on the reference's selection; on ours as
        // sets where the blocks agree, the counts everywhere.
        let positions = get("logical_positions");
        let golden_blocks = get("block_indices");
        let out_width = dims.selection_width() + 1;
        let expanded = ops::empty(&[n, out_width], DType::I32, device).unwrap();
        expand_block_indices(&rt, &dims, &golden_blocks, &positions, &visible, &expanded).unwrap();
        problems.extend(compare(
            "expansion of the reference's blocks",
            &expanded,
            &t["expanded"],
        ));
        expand_block_indices(&rt, &dims, &block_indices, &positions, &visible, &expanded).unwrap();
        let ours = i32s(&expanded.to_bytes().unwrap());
        let theirs = i32s(&golden_bytes(dir, &t["expanded"]));
        let w = out_width as usize;
        for row in 0..n as usize {
            let (a, b) = (
                &ours[row * w..(row + 1) * w],
                &theirs[row * w..(row + 1) * w],
            );
            if a[w - 1] != b[w - 1] {
                problems.push(format!(
                    "{name}: row {row}: count {} != {}",
                    a[w - 1],
                    b[w - 1]
                ));
            } else if same_blocks[row] && chosen(&a[..w - 1]) != chosen(&b[..w - 1]) {
                problems.push(format!("{name}: row {row}: other token indices"));
            }
        }
        if tally.other_blocks > tally.ties {
            problems.push(format!(
                "{name}: {} rows with other blocks, only {} with a tie",
                tally.other_blocks, tally.ties
            ));
        }
        notes.push(format!(
            "{name}: {} rows, {} with a tie at the threshold, {} with other blocks than the \
             reference; reference repeat: same order {}, same sets {}",
            tally.rows,
            tally.ties,
            tally.other_blocks,
            case["repeat_same_order"],
            case["repeat_same_sets"]
        ));
    }
    let tag = |v: Vec<String>| -> Vec<String> {
        v.into_iter().map(|p| format!("rank {rank}: {p}")).collect()
    };
    (tag(problems), tag(notes))
}

#[test]
fn qsa_indexer_with_dcp_matches_the_reference() {
    let name = "qsa_indexer_with_dcp_matches_the_reference";
    let dir: PathBuf = common::golden_run_dir(RUN);
    let manifest: Json =
        serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(int(&manifest["dcp_size"]), DCP);
    let (problems, notes) = run_ranks(WORLD, &test_args(name), |group| {
        assert!(cuda::device_count()? >= 2, "needs two GPUs");
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let (problems, notes) = run_rank(group, &manifest, &dir);
        Ok((
            group.all_gather_strings(&problems)?,
            group.all_gather_strings(&notes)?,
        ))
    })
    .unwrap();
    for note in notes.into_iter().flatten() {
        eprintln!("{note}");
    }
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
