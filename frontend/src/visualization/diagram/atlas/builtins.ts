/**
 * Built-in plugins. Each rule here used to be an `if` inside the layer builder; as plugins they can be
 * read, tested and overridden one at a time. Import this module once (buildAtlas.ts does) before
 * building an atlas.
 */
import { MASK, fmtNum } from './core'
import type { LayerCfg } from './layerConfig'
import {
  registerArchPlugin,
  registerFfn,
  registerMixer,
  registerProjector,
  registerTopology,
  registerVision,
} from './plugins'
import { buildProjector, buildVisionInput, buildVisionOutput } from './sections'
import { buildSoftmaxAttention } from './parts/attention'
import { buildDelta } from './parts/delta'
import { buildTokenMixer } from './parts/tokenMixer'
import { buildDenseFfn } from './parts/mlp'
import { buildMoeFfn } from './parts/moe'
import { parallelTopology, sequentialTopology } from './topologies'

/* ---------------------------------------------- arch plugins: config -> layer config refinements */

// VLMs whose image tokens attend to each other bidirectionally (prefix mask), e.g. Gemma 3, PaliGemma.
registerArchPlugin({
  id: 'vlm-prefix-mask',
  matches: spec => spec.modality === 'vlm' && Boolean(spec.fusion?.image_token_bidirectional),
  textLayer: cfg => ({ ...cfg, mask: MASK.prefix, maskParam: Math.max(1, cfg.prefixLen || Math.floor(cfg.T / 2)) }),
})

// Sliding-window attention: every layer (Mistral) or only the layers marked sliding (Gemma 2/3, ...).
registerArchPlugin({
  id: 'sliding-window',
  matches: spec => Boolean(spec.attention?.sliding_window),
  textLayer: (cfg, spec, layer) => {
    const lt = spec.layer_types?.[layer]
    if (lt && lt !== 'sliding_attention') return { ...cfg, slidingWindow: null, layerType: lt }
    const win = spec.attention!.sliding_window!
    if (cfg.mask === MASK.prefix) return { ...cfg, slidingWindow: win, layerType: lt ?? 'sliding_attention' }
    return { ...cfg, mask: MASK.sliding, maskParam: win, slidingWindow: win, layerType: lt ?? 'sliding_attention' }
  },
})

// Multi-head latent attention (DeepSeek V2/V3): the per-head query/key width is nope + rope dims.
registerArchPlugin({
  id: 'mla',
  matches: spec => spec.attention?.kind === 'MLA' && Boolean(spec.attention.mla),
  textLayer: (cfg, spec) => {
    const m = spec.attention!.mla!
    return { ...cfg, mla: true, dh: m.qk_nope_head_dim + m.qk_rope_head_dim }
  },
})

// Parallel attention + MLP from one normalized input (Falcon, GPT-J, GPT-NeoX/Pythia, Phi-1/2, Cohere).
registerArchPlugin({
  id: 'parallel-block',
  matches: spec => spec.norm_mode === 'parallel',
  textLayer: cfg => ({ ...cfg, topology: 'parallel' }),
})

// Qwen2.5-VL style vision encoders: windowed attention except in the listed full-attention layers.
registerArchPlugin({
  id: 'windowed-vision-attention',
  matches: spec => spec.vision?.attention?.attention_mode === 'windowed_plus_full',
  visionLayer: (cfg, spec, layer) => {
    const va = spec.vision!.attention!
    if ((va.fullatt_block_indexes ?? []).includes(layer)) return cfg
    const ws = va.window_size ?? 0
    const ps = spec.vision!.patch_size ?? 0
    const windowTokens = ws > 0 && ps > 0 ? Math.round((ws / ps) ** 2) : 0
    return windowTokens > 0 ? { ...cfg, mask: MASK.windowed, maskParam: windowTokens } : cfg
  },
})

/* -------------------------------------------------------------------- mixers (token mixing) */

registerMixer({
  id: 'token-mixer',
  matches: () => true,
  label: () => 'token mixer',
  build: buildTokenMixer,
})

registerMixer({
  id: 'softmax-attention',
  matches: cfg => cfg.hasAttention,
  label: cfg => `self-attention, ${cfg.nh} heads`,
  build: buildSoftmaxAttention,
})

registerMixer({
  id: 'gated-delta',
  matches: cfg => Boolean(cfg.delta),
  label: () => 'Gated DeltaNet',
  build: buildDelta,
})

/* ---------------------------------------------------------------------------- FFNs (per token) */

registerFfn({
  id: 'dense-mlp',
  matches: () => true,
  label: (cfg: LayerCfg) => (cfg.gated ? `${cfg.actName} gated MLP` : `${cfg.actName} MLP`),
  describe: cfg => ({
    title: cfg.gated ? `Gated MLP (${cfg.actName})` : `MLP (${cfg.actName})`,
    subtitle: `${fmtNum(cfg.H)} -> ${fmtNum(cfg.I)} -> ${fmtNum(cfg.H)}, applied to every token independently`,
  }),
  build: buildDenseFfn,
})

registerFfn({
  id: 'mixture-of-experts',
  matches: cfg => Boolean(cfg.moe),
  label: cfg => `MoE ${cfg.moe!.k}/${cfg.moe!.E} experts`,
  describe: cfg => ({
    title: `Mixture of Experts (${cfg.moe!.k} of ${cfg.moe!.E} experts per token)`,
    subtitle: `router picks experts per token; expert width ${fmtNum(cfg.moe!.I)}`,
  }),
  build: buildMoeFfn,
})

/* ------------------------------------------------------------------------- block topologies */

registerTopology(sequentialTopology)
registerTopology(parallelTopology)

// ---- Built-in Vision & Projector plugins (default registered first so model-specific overrides win) ----

registerVision({
  id: 'default-vision',
  matches: () => true,
  buildInput: buildVisionInput,
  buildOutput: buildVisionOutput,
})

registerProjector({
  id: 'default-projector',
  matches: () => true,
  build: buildProjector,
})

registerProjector({
  id: 'gemma3-avg-pool-projector',
  matches: spec => spec.projector?.kind === 'gemma3_avg_pool_proj',
  build: buildProjector,
})
