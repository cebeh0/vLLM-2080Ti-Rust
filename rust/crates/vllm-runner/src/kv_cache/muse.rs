// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Muse Glimmer's KV cache: fp8 keys and values, three of four layers over a
//! sliding window, with or without a DFlash2 draft model.
//!
//! - Block size: 64 tokens, vLLM's default. There are no states to align it
//!   with.
//! - Groups without a draft model: every layer has the same page, so
//!   `_get_kv_cache_groups_uniform_page_size` splits the window layers into
//!   as many groups of the size of the full ones as they need, layers taken
//!   in turns.
//! - Groups with one: `_get_packed_kv_cache_groups`, in which the fork splits
//!   the layers with a window by their page (`kv_cache_planning.py` of
//!   `v0.3.8`, "muse_glimmer"). The window groups, target and draft, hold as
//!   many layers as fit beside the full group, which stays whole.

use vllm_model::muse::attention::{AttentionDims, AttentionPages};
use vllm_model::muse::{MuseConfig, MuseLayerCache, MuseLayerType};
use vllm_model::pages::Pages;
use vllm_model::qsa::KvCacheDtype;
use vllm_model::runtime::cdiv;
use vllm_model::TpRank;
use vllm_sys::{Error, Result};

use super::{
    AttentionPart, GroupRole, KvLayout, KvPlacement, KvSettings, TargetKv, DEFAULT_BLOCK_SIZE,
};

/// What Muse Glimmer's layers keep in the KV cache.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseKv {
    pub dims: AttentionDims,
    pub sliding_window: i64,
    pub layers: Vec<KvPlacement>,
}

/// The layers of one kind and page.
struct Bucket {
    role: GroupRole,
    page_bytes: i64,
    /// Among the target's or the draft's.
    layers: Vec<usize>,
}

/// The layout of TP rank `tp` for a route's `settings`, which
/// [`KvLayout::new`] has checked.
pub(super) fn layout(config: &MuseConfig, tp: TpRank, settings: &KvSettings) -> Result<KvLayout> {
    let KvSettings {
        max_model_len,
        kv_dtype,
        dcp_size,
        prefix_caching,
        max_num_seqs,
        max_in_flight_tokens,
        spec,
    } = *settings;
    if kv_dtype != KvCacheDtype::Fp8 || dcp_size != 1 {
        return Err(Error::new(format!(
            "Muse Glimmer with {kv_dtype:?} KV and DCP {dcp_size}: its route has fp8 KV and no DCP"
        )));
    }
    let world = i64::try_from(tp.world).map_err(|_| Error::new("TP size"))?;
    let block_size = DEFAULT_BLOCK_SIZE;
    let dims = AttentionDims {
        heads: config.num_attention_heads / world,
        kv_heads: config.num_key_value_heads / world,
        head_dim: config.head_dim,
        page_size: block_size,
    };
    let of_kind = |kind: MuseLayerType| -> Vec<usize> {
        (0..config.layer_types.len())
            .filter(|&l| config.layer_types[l] == kind)
            .collect()
    };
    let target = |role, kind| Bucket {
        role,
        page_bytes: dims.page_bytes(),
        layers: of_kind(kind),
    };
    let window = target(GroupRole::Window, MuseLayerType::Sliding);
    let full = target(GroupRole::Full, MuseLayerType::Full);
    if config.layer_types.first() != Some(&MuseLayerType::Sliding) || full.layers.is_empty() {
        return Err(Error::new(
            "a Muse Glimmer that does not begin with a window layer or has no full one",
        ));
    }

    // The number of groups of each bucket.
    let buckets = match &spec {
        None => {
            let (most, least) = (window.layers.len(), full.layers.len());
            // Below 1.5 times the layers the reference pads the smaller kind.
            if 2 * most < 3 * least {
                return Err(Error::new(format!(
                    "{most} window layers for {least} full ones"
                )));
            }
            let groups = cdiv(most as i64, least as i64);
            vec![(window, groups), (full, 1)]
        }
        Some(spec) => {
            let draft = Bucket {
                role: GroupRole::Draft,
                page_bytes: block_size * spec.draft.row_bytes(),
                layers: (0..spec.draft.num_layers).collect(),
            };
            if spec.draft.sliding_window != config.sliding_window
                || draft.page_bytes == window.page_bytes
            {
                // Other buckets than the recorded ones.
                return Err(Error::new(format!("a draft with the KV {:?}", spec.draft)));
            }
            let whole = full.layers.len() as i64 * full.page_bytes;
            let block = whole.max(window.page_bytes).max(draft.page_bytes);
            let groups = |b: &Bucket| cdiv(b.layers.len() as i64, (block / b.page_bytes).max(1));
            let (of_window, of_draft) = (groups(&window), groups(&draft));
            vec![(window, of_window), (draft, of_draft), (full, 1)]
        }
    };

    let nowhere = KvPlacement {
        group: 0,
        offset: 0,
    };
    let mut layers = vec![nowhere; config.layer_types.len()];
    let mut draft_layers = vec![nowhere; spec.map_or(0, |s| s.draft.num_layers)];
    let (mut roles, mut group_bytes) = (Vec::new(), Vec::new());
    for (bucket, groups) in &buckets {
        let groups = usize::try_from(*groups).map_err(|_| Error::new("KV groups"))?;
        for first in 0..groups {
            let mut offset = 0;
            for &layer in bucket.layers.iter().skip(first).step_by(groups) {
                let place = KvPlacement {
                    group: roles.len(),
                    offset,
                };
                match bucket.role {
                    GroupRole::Draft => draft_layers[layer] = place,
                    _ => layers[layer] = place,
                }
                offset += bucket.page_bytes;
            }
            roles.push(bucket.role);
            group_bytes.push(offset);
        }
    }
    Ok(KvLayout {
        max_model_len,
        prefix_caching,
        max_num_seqs,
        max_in_flight_tokens,
        spec,
        block_size,
        dcp_size: 1,
        dcp_rank: 0,
        page_bytes: group_bytes.iter().copied().max().unwrap_or(0),
        group_bytes,
        groups: roles,
        draft_layers,
        target: TargetKv::Muse(MuseKv {
            dims,
            sliding_window: config.sliding_window,
            layers,
        }),
    })
}

impl MuseKv {
    /// The KV groups of the layers, in their order.
    pub fn groups(&self) -> Vec<usize> {
        let mut groups: Vec<usize> = self.layers.iter().map(|layer| layer.group).collect();
        groups.sort_unstable();
        groups.dedup();
        groups
    }

    /// The attention layers' parts of a block.
    pub(super) fn attention_parts(&self) -> Vec<AttentionPart> {
        let bytes = self.dims.page_bytes();
        (self.layers.iter())
            .map(|layer| AttentionPart {
                group: layer.group,
                offset: layer.offset,
                bytes,
            })
            .collect()
    }

    /// The layers' views of `pages`, the pool of each group. They count the
    /// groups as [`MuseKv::groups`] does.
    pub(super) fn caches(&self, pages: &[Pages<'_>]) -> Result<Vec<MuseLayerCache>> {
        let groups = self.groups();
        (self.layers.iter())
            .map(|layer| {
                Ok(MuseLayerCache {
                    pages: AttentionPages::in_pages(&pages[layer.group], layer.offset, &self.dims)?,
                    group: groups.partition_point(|&g| g < layer.group),
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use vllm_model::ModelConfig;

    use super::*;
    use crate::kv_cache::{DraftKv, KvPlan, SpecKv};
    use crate::route::MUSE;

    /// The checkpoint's layers and heads are the defaults.
    fn layout(spec: Option<SpecKv>) -> KvLayout {
        let json = json!({
            "max_position_embeddings": 1_048_576,
            "rope_parameters": {"rope_theta": 500_000.0, "rope_type": "default"},
        });
        let config = ModelConfig::Muse(Box::new(MuseConfig::from_json(&json).unwrap()));
        let settings = KvSettings {
            spec,
            ..MUSE.kv_settings()
        };
        KvLayout::new(&config, TpRank::new(0, 2).unwrap(), &settings).unwrap()
    }

    /// The draft model's five layers with 4 of 8 KV heads per rank.
    const DRAFT: DraftKv = DraftKv {
        num_layers: 5,
        num_kv_heads: 4,
        head_dim: 128,
        sliding_window: 2048,
    };

    const LAYER: i64 = 16_384;
    const BLOCK: i64 = 13 * LAYER;

    /// Run `p8-b5-tape` of the reference: 47 900 blocks, "GPU KV cache size:
    /// 3,012,101 tokens", no blocks to zero.
    #[test]
    fn the_layout_without_drafts_is_the_references() {
        let layout = layout(None);
        use GroupRole::{Full, Window};
        assert_eq!(layout.groups, [Window, Window, Window, Full]);
        assert_eq!((layout.block_size, layout.page_bytes), (64, BLOCK));
        assert_eq!(layout.group_bytes, [BLOCK; 4]);
        let kv = layout.muse().unwrap();
        assert_eq!(kv.groups(), [0, 1, 2, 3]);
        assert_eq!(kv.layers.len(), 52);
        for (l, place) in kv.layers.iter().enumerate() {
            let expected = KvPlacement {
                group: l % 4,
                offset: (l / 4) as i64 * LAYER,
            };
            assert_eq!(*place, expected, "layer {l}");
        }
        let blocks: Vec<usize> = (0..4).map(|g| layout.max_blocks_per_request(g)).collect();
        assert_eq!(blocks, [97, 97, 97, 16_384]);
        assert_eq!(layout.capacity_tokens(MUSE.kv_plan).unwrap(), 3_012_101);
        assert!(!layout.zeroes_new_blocks());
        assert!(!layout.has_aligned_states());
        assert!(layout.qwen4().is_err());
    }

    /// Run `p8-b1-first` of the reference: 41 124 blocks, "GPU KV cache size:
    /// 2,512,916 tokens", new blocks of all nine groups zeroed.
    #[test]
    fn the_layout_with_drafts_is_the_references() {
        let layout = layout(Some(SpecKv {
            num_tokens: 7,
            draft: DRAFT,
        }));
        use GroupRole::{Draft, Full, Window};
        let roles = [
            Window, Window, Window, Draft, Draft, Draft, Draft, Draft, Full,
        ];
        assert_eq!(layout.groups, roles);
        assert_eq!(layout.page_bytes, BLOCK);
        assert_eq!(layout.group_bytes[3..8], [131_072; 5]);
        for (l, place) in layout.draft_layers.iter().enumerate() {
            assert_eq!((place.group, place.offset), (3 + l, 0), "draft layer {l}");
        }
        let kv = layout.muse().unwrap();
        assert_eq!(kv.groups(), [0, 1, 2, 8]);
        assert_eq!((kv.layers[3].group, kv.layers[7].offset), (8, LAYER));
        assert_eq!(layout.blocks_per_request(), 16_384 + 8 * 97);
        let plan = KvPlan::Shared { num_blocks: 41_124 };
        assert_eq!(layout.capacity_tokens(plan).unwrap(), 2_512_916);
        let bytes = KvLayout::pool_bytes(&layout.pools(plan).unwrap()).unwrap();
        assert_eq!(bytes, 8_759_083_008);
        // The draft's page lies over the first eight layers' pages.
        assert!(layout.zeroes_new_blocks());
        let segments = layout.zero_segments().unwrap();
        assert_eq!(segments.len(), 13);
        assert_eq!(segments[0], (0, 131_072 / 4));
        assert_eq!(segments[12], (12 * LAYER, LAYER / 4));
    }

    #[test]
    fn other_settings_are_refused() {
        let json = json!({"rope_parameters": {"rope_theta": 500_000.0}});
        let config = MuseConfig::from_json(&json).unwrap();
        let config = ModelConfig::Muse(Box::new(config));
        let new =
            |settings: KvSettings| KvLayout::new(&config, TpRank::new(0, 2).unwrap(), &settings);
        let route = MUSE.kv_settings();
        assert!(new(route).is_ok());
        assert!(new(KvSettings {
            dcp_size: 2,
            ..route
        })
        .is_err());
        let nvfp4 = KvCacheDtype::Nvfp4;
        assert!(new(KvSettings {
            kv_dtype: nvfp4,
            ..route
        })
        .is_err());
        let draft = DraftKv {
            sliding_window: 1024,
            ..DRAFT
        };
        let spec = Some(SpecKv {
            num_tokens: 7,
            draft,
        });
        assert!(new(KvSettings { spec, ..route }).is_err());
    }
}
