import { deltaAt, isLayerMoe, type ArchSpec } from '../../engine/spec'
import type { FlowStage, VisionPatchGrid } from '../../engine/semantic/flowSimulation'
import type { AtlasRole } from './scene3dModels'

export interface StageNarration {
  chapter: string
  headline: string
  body: string[]
  legend: Array<{ role: AtlasRole; text: string }>
  analogy?: string
}

interface NarrationCtx {
  spec: ArchSpec
  tokens: string[]
  grid: VisionPatchGrid | null
  layer: number
  visionLayer: number
  /** Full decoder sequence length (VLMs include image tokens). */
  seqLen?: number
}

function keyword(tokens: string[]): string {
  const best = [...tokens].map(t => t.trim()).filter(Boolean).sort((a, b) => b.length - a.length)[0]
  return best ? `"${best}"` : 'an earlier token'
}

const n = (v: number | null | undefined) => (typeof v === 'number' && Number.isFinite(v) ? v.toLocaleString('en-US') : '?')

/**
 * Plain-English, model-specific explanation for one walkthrough stage. Numbers come from the parsed
 * config only; nothing here invents weights or probabilities.
 */
export function narrateStage(stage: FlowStage, ctx: NarrationCtx): StageNarration {
  const { spec } = ctx
  const H = spec.hidden_size
  const T = Math.max(1, ctx.tokens.length)
  const S = Math.max(T, ctx.seqLen ?? T)
  const imgTok = S - T
  const attn = spec.attention ?? null
  const nh = attn?.num_heads ?? 0
  const nkv = attn?.num_kv_heads ?? nh
  const dh = attn?.head_dim ?? (nh ? Math.floor(H / nh) : 0)
  const I = spec.intermediate_size
  const V = spec.vocab_size
  const L = spec.num_layers
  const v = spec.vision
  const Hv = v?.hidden_size ?? 0
  const vh = v?.attention?.num_heads ?? 0
  const grid = ctx.grid
  const Np = grid ? grid.numPatches + (grid.hasCls ? 1 : 0) + (grid.numRegisters || 0) : v?.num_patches ?? 0
  const quoted = ctx.tokens.map(t => `"${t}"`).join(' ')
  const layerChapter = `Layer ${ctx.layer} of ${L}`
  const vLayerChapter = `Vision layer ${ctx.visionLayer} of ${v?.num_layers ?? '?'}`

  if (stage.id === 'ngram_table' || stage.id === 'ple_update') {
    return { chapter: layerChapter, headline: stage.title, body: [stage.subtitle, stage.id === 'ngram_table'
      ? 'Each order hashes recent token IDs into separate prime-sized buckets. The retrieved rows are concatenated. Shards partition one logical table.'
      : 'Each normalized residual stream scores a projected key. A signed square root and sigmoid turn that score into a gate for the shared value. A dilated convolution adds local context before the stream mixer.'], legend: [] }
  }
  if (spec.delta?.streams && ['norm_1', 'norm_2'].includes(stage.id)) {
    return { chapter: layerChapter, headline: stage.title, body: [
      `This branch mixes ${spec.delta.streams} residual streams. Its output is gated back into the streams. The diagram groups them into one path.`,
    ], legend: [] }
  }
  if (deltaAt(spec, ctx.layer) && (stage.id === 'attention' || stage.id.startsWith('delta_') || stage.id === 'o_proj')) {
    return { chapter: layerChapter, headline: stage.title, body: [stage.subtitle,
      'A short causal convolution mixes recent tokens. Each value head updates a fixed-size memory and reads it with the current query. This layer skips rotary embeddings and softmax.'],
      legend: [{ role: 'agg', text: 'Recurrent state shared across token positions.' }] }
  }
  if (stage.id === 'attention' && spec.delta?.indexBudget) {
    return { chapter: layerChapter, headline: 'Indexed grouped-query attention', body: [
      `The indexer selects past context with a token budget of ${n(spec.delta.indexBudget)}. The diagram illustrates causal eligibility. Actual selections depend on the input and weights.`,
    ], legend: [] }
  }

  switch (stage.id) {
    case 'input_tokens':
      return {
        chapter: 'Input',
        headline: 'Text is split into tokens',
        body: [
          `The prompt is cut into ${T} pieces: ${quoted}. Models never see letters directly; they see a sequence of these tokens.`,
          'From here on, every tensor in the 3D view has one column per token, so you can follow each word down the model.',
        ],
        legend: [{ role: 'io', text: 'The tile row at the top: one tile per token, with its vocabulary ID underneath.' }],
      }
    case 'tokenizer':
      return {
        chapter: 'Input',
        headline: 'Each token becomes an integer',
        body: [
          `The tokenizer looks every piece up in a fixed vocabulary of ${n(V)} entries and replaces it with that entry's index.`,
          'These IDs are the only integers in the whole model. Everything after this is floating-point math.',
        ],
        legend: [{ role: 'io', text: 'The thin "Token IDs" strip: one cell per token.' }],
      }
    case 'embed_tokens':
      return {
        chapter: 'Embedding',
        headline: `Look up a ${n(H)}-number vector for every token`,
        body: [
          `The embedding table W_E has one learned row of ${n(H)} numbers for each of the ${n(V)} vocabulary entries. For each token, the model simply copies the row at its ID.`,
          imgTok > 0
            ? `Result: a ${S} x ${n(H)} matrix: ${imgTok} columns are image tokens from the projector, ${T} are text tokens. This is the start of the residual stream, the "conveyor belt" every later layer reads from and adds to.`
            : `Result: a ${T} x ${n(H)} matrix, one column per token. This is the start of the residual stream, the main "conveyor belt" that every later layer reads from and adds to.`,
          spec.rope_layers?.includes(false)
            ? 'Only some layers rotate queries and keys. NoPE layers skip this rotation.'
            : spec.positional === 'rope'
            ? 'Position is not added here; this model encodes position later by rotating queries and keys (RoPE).'
            : spec.positional === 'learned'
              ? 'A learned position vector is added to each column so the model knows the token order.'
              : 'Position information is handled inside attention.',
        ],
        legend: [
          { role: 'weight', text: 'Blue W_E: the big learned lookup table (highlighted column = the row being copied).' },
          { role: 'act', text: 'Green X0: the embeddings, filling in one token column at a time.' },
        ],
        analogy: 'Like a dictionary where every word maps to a long list of numbers describing its meaning.',
      }
    case 'image_input':
      return {
        chapter: 'Vision input',
        headline: 'The image is cut into patches',
        body: [
          grid
            ? `A ${grid.imageWidth} x ${grid.imageHeight} image is divided into a ${grid.rows} x ${grid.cols} grid of ${grid.patchSize}px squares: ${n(grid.numPatches)} patches.`
            : 'The image is divided into a grid of small square patches.',
          'Each patch will be treated exactly like a word token: it becomes one column in every vision tensor below.',
        ],
        legend: [{ role: 'vision', text: 'The picture at the top with its patch grid drawn on it.' }],
      }
    case 'patch_embed':
      return {
        chapter: 'Vision input',
        headline: `Each patch becomes a ${n(Hv)}-number vector`,
        body: [
          `The pixels of each patch are flattened and multiplied by the learned patch-embedding matrix W_P, producing ${n(Hv)} features per patch.`,
          `Stacking all patches gives a ${n(Np)} x ${n(Hv)} matrix: the vision residual stream.`,
        ],
        legend: [
          { role: 'weight', text: 'Blue W_P: the learned patch projection.' },
          { role: 'act', text: 'Green patch embeddings, computed patch by patch.' },
        ],
      }
    case 'cls_pos_embed':
      return {
        chapter: 'Vision input',
        headline: 'Add position (and summary) tokens',
        body: [
          'Patches carry no notion of where they came from, so a position signal is added to each one.',
          grid?.hasCls ? 'A learned [CLS] token is prepended; after the encoder it summarizes the whole image.' : 'This model has no [CLS] token; image features are read from all patches.',
        ],
        legend: [{ role: 'act', text: 'The patch-embedding matrix being updated in place.' }],
      }
    case 'vision_pre_norm':
    case 'vision_norm_1':
    case 'norm_1':
    case 'vision_norm_2':
    case 'norm_2': {
      const isVision = stage.id.startsWith('vision')
      if (!isVision && spec.norm_mode === 'post') {
        return {
          chapter: layerChapter,
          headline: stage.id === 'norm_1' ? 'Normalize the attention output' : 'Normalize the MLP output',
          body: ['Rescale each token vector before adding this branch back to the residual stream. The skip connection carries the original input unchanged.'],
          legend: [{ role: 'agg', text: 'Amber block showing the normalized branch output.' }],
        }
      }
      const which = stage.id.endsWith('2') ? 'MLP' : 'attention'
      return {
        chapter: isVision ? vLayerChapter : layerChapter,
        headline: `Normalize before ${which}`,
        body: [
          `Each token column is rescaled to a standard size (${(isVision ? v?.norm_type : spec.norm_type) === 'layernorm' ? 'subtract the mean, divide by the standard deviation' : 'divide by its root-mean-square'}) and multiplied by a learned gain.`,
          'This keeps the numbers in a healthy range no matter how much earlier layers have added to the stream. It works on each token independently.',
        ],
        legend: [
          { role: 'agg', text: 'Thin amber strip: the per-token statistics.' },
          { role: 'act', text: 'Green normalized copy, branching off the residual stream to the left.' },
        ],
      }
    }
    case 'attention':
    case 'vision_attention':
      return {
        chapter: stage.id.startsWith('vision') ? vLayerChapter : layerChapter,
        headline: 'Self-attention: tokens talk to each other',
        body: [
          `This is the only place where information moves between tokens. The layer runs ${stage.id.startsWith('vision') ? vh : nh} attention heads in parallel; each head can learn a different kind of relationship.`,
          stage.id.startsWith('vision')
            ? 'In the vision encoder every patch may look at every other patch (no causal mask).'
            : 'In a language model each token may only look at itself and earlier tokens, so it cannot peek at the answer.',
        ],
        legend: [
          { role: 'weight', text: 'Blue W_Q / W_K / W_V per head, stacked in depth.' },
          { role: 'act', text: 'Green Q, K, V vectors and attention outputs.' },
          { role: 'agg', text: 'Amber softmax matrices: who looks at whom.' },
        ],
        analogy: 'Like each word asking a question to the earlier words and blending the answers it gets back.',
      }
    case 'qkv_proj':
    case 'vision_qkv_proj': {
      const isV = stage.id.startsWith('vision')
      const heads = isV ? vh : nh
      const kv = isV ? (v?.attention?.num_kv_heads ?? vh) : nkv
      const d = isV ? (v?.attention?.head_dim ?? 0) : dh
      return {
        chapter: isV ? vLayerChapter : layerChapter,
        headline: 'Make queries, keys and values',
        body: [
          `Three learned matrices turn each token into a Query ("what am I looking for?"), a Key ("what do I contain?") and a Value ("what will I share?"), each ${d} numbers per head.`,
          'Each output number is a dot product: one row of the weight matrix times one token column. Watch the highlighted row and column meet at the glowing cell.',
          kv < heads ? `Grouped-query attention: ${heads} query heads share only ${kv} key/value heads, which shrinks the KV cache ${Math.round(heads / Math.max(1, kv))}x.` : `Every one of the ${heads} heads has its own keys and values.`,
        ],
        legend: [
          { role: 'weight', text: 'Blue weight matrix: highlighted row = output feature being computed.' },
          { role: 'act', text: 'Green input (right) and Q/K/V outputs (middle), filling column by column.' },
        ],
      }
    }
    case 'qk_norm':
    case 'vision_qk_norm':
      return {
        chapter: stage.id.startsWith('vision') ? vLayerChapter : layerChapter,
        headline: 'Normalize queries and keys',
        body: [stage.id === 'qk_norm' && spec.attention.qk_norm_per_head === false
          ? 'RMSNorm rescales each entire query and key projection before it is split into heads.'
          : 'Each head normalizes its queries and keys before computing attention scores.'],
        legend: [{ role: 'act', text: 'The Q and K blocks being rescaled.' }],
      }
    case 'rope':
    case 'vision_rope_2d':
      return {
        chapter: stage.id.startsWith('vision') ? vLayerChapter : layerChapter,
        headline: stage.id.startsWith('vision') ? 'Rotate by 2D patch position' : 'Rotate by token position (RoPE)',
        body: [
          'Pairs of numbers in each query and key are rotated by an angle that depends on position. After rotation, the dot product between two tokens depends on how far apart they are.',
          stage.id.startsWith('vision') ? 'For images the rotation uses both the row and the column of the patch.' : `Rotation speeds are set by theta = ${n(spec.rope_theta ?? 10000)}.`,
        ],
        legend: [{ role: 'act', text: 'Q and K updated in place, token by token.' }],
      }
    case 'attn_scores_softmax':
    case 'vision_attn_scores_softmax': {
      const isV = stage.id.startsWith('vision')
      const m = stage.attentionMatrix?.mask
      return {
        chapter: isV ? vLayerChapter : layerChapter,
        headline: 'Score every pair of tokens, then softmax',
        body: [
          `For each query token (a row) the model takes the dot product with every key token (a column) and divides by sqrt(${isV ? v?.attention?.head_dim ?? '' : dh}). Big score = "this token is relevant to me".`,
          m === 'prefix_bidirectional'
            ? `Image prefix tokens attend to all image tokens bidirectionally; text tokens use causal masking${spec.attention?.sliding_window && spec.layer_types?.[ctx.layer] === 'sliding_attention' ? ` with a local window of ${n(spec.attention.sliding_window)} tokens` : ''}.`
            : m === 'causal' || m === 'sliding_window'
              ? 'The hatched upper triangle is the causal mask: future tokens get a score of minus infinity, so they receive exactly zero attention.'
              : m === 'windowed'
                ? 'Hatched cells lie outside the local window and are ignored.'
                : 'There is no mask here: every token can attend to every other token.',
          'Softmax then turns each row into probabilities that add up to 1.',
        ],
        legend: [
          { role: 'act', text: 'Green T x T score matrix (rows = queries, columns = keys).' },
          { role: 'agg', text: 'Amber softmax matrix to its left: the attention pattern.' },
        ],
      }
    }
    case 'attn_context':
    case 'vision_attn_context':
      return {
        chapter: stage.id.startsWith('vision') ? vLayerChapter : layerChapter,
        headline: 'Blend the values',
        body: [
          'Each token builds its output as a weighted average of the value vectors of the tokens it attends to, using its row of the softmax matrix as the weights.',
          `This is how information from an earlier word such as ${keyword(ctx.tokens)} can flow into the last position, the one that must predict the next word.`,
        ],
        legend: [
          { role: 'agg', text: 'Highlighted softmax row = weights for the current token.' },
          { role: 'act', text: 'Green "Attn @ V" output filling in.' },
        ],
      }
    case 'o_proj':
    case 'vision_o_proj':
      return {
        chapter: stage.id.startsWith('vision') ? vLayerChapter : layerChapter,
        headline: 'Merge the heads',
        body: [
          `The outputs of all heads are concatenated (${stage.id.startsWith('vision') ? vh : nh} x ${stage.id.startsWith('vision') ? v?.attention?.head_dim ?? '' : dh} numbers per token) and multiplied by W_O, bringing them back to ${n(stage.id.startsWith('vision') ? Hv : H)} numbers per token.`,
        ],
        legend: [
          { role: 'weight', text: 'Blue W_O output projection.' },
          { role: 'act', text: 'Green attention output, next to the residual stream.' },
        ],
      }
    case 'residual_1':
    case 'vision_residual_1':
    case 'residual_2':
    case 'vision_residual_2':
      return {
        chapter: stage.id.startsWith('vision') ? vLayerChapter : layerChapter,
        headline: 'Add back onto the residual stream',
        body: [
          `The ${stage.id.endsWith('1') ? 'attention' : 'MLP'} output is added element by element to the residual stream (x = x + f(x)). Nothing is overwritten; each sub-layer only adds a correction.`,
          'This skip connection is what lets very deep stacks of layers train well: the original signal always has a direct path down.',
        ],
        legend: [{ role: 'act', text: 'The center column (the residual stream) receiving the arrow from the left.' }],
      }
    case 'post_attn_norm':
    case 'post_ffn_norm':
      return {
        chapter: layerChapter,
        headline: 'Extra normalization',
        body: ['This model also normalizes the sub-layer output before adding it back to the stream ("sandwich" norm).'],
        legend: [{ role: 'act', text: 'The sub-layer output being rescaled.' }],
      }
    case 'vision_layerscale_1':
    case 'vision_layerscale_2':
      return {
        chapter: vLayerChapter,
        headline: 'Scale the update (LayerScale)',
        body: ['A learned per-channel factor scales the sub-layer output before it is added to the stream, which stabilizes deep vision encoders.'],
        legend: [{ role: 'act', text: 'The sub-layer output being scaled.' }],
      }
    case 'ffn_or_moe':
    case 'vision_mlp':
      return {
        chapter: stage.id.startsWith('vision') ? vLayerChapter : layerChapter,
        headline: spec.moe && !stage.id.startsWith('vision') ? 'Mixture of Experts' : 'The MLP: think about each token',
        body: [
          spec.moe && !stage.id.startsWith('vision')
            ? `Instead of one big MLP, this layer has ${spec.moe.num_experts} expert MLPs. A small router picks the best ${spec.moe.experts_per_tok} for each token, so only a fraction of the weights run.`
            : `Each token is processed on its own: expanded from ${n(stage.id.startsWith('vision') ? Hv : H)} to ${n(stage.id.startsWith('vision') ? v?.intermediate_size : I)} numbers, passed through a non-linearity, and compressed back.`,
          'No information moves between tokens here. Research suggests MLP layers store much of the model\'s factual knowledge.',
        ],
        legend: [
          { role: 'weight', text: 'Wide blue matrices: the up and down projections.' },
          { role: 'act', text: 'Wide green blocks: the hidden activations (tokens are rows here).' },
        ],
      }
    case 'ffn_gate_up':
    case 'vision_ffn_gate_up':
    case 'ffn_fc1':
    case 'vision_ffn_fc1':
      return {
        chapter: stage.id.startsWith('vision') ? vLayerChapter : layerChapter,
        headline: 'Expand into a wide hidden layer',
        body: [
          `Every token vector is multiplied by ${stage.id.includes('gate') ? 'two matrices (gate and up)' : 'the first MLP matrix'}, going from ${n(stage.id.startsWith('vision') ? Hv : H)} to ${n(stage.id.startsWith('vision') ? v?.intermediate_size : I)} numbers. More room lets the model represent more combinations of features.`,
        ],
        legend: [
          { role: 'weight', text: 'Blue weight: highlighted column = hidden unit being computed.' },
          { role: 'act', text: 'Green hidden activations filling row by row (one row per token).' },
        ],
      }
    case 'ffn_activation':
      return {
        chapter: layerChapter,
        headline: 'Apply the non-linearity',
        body: [
          spec.is_gated_mlp !== false
            ? `The gate branch goes through ${spec.activation.toUpperCase()} and is multiplied element-wise with the up branch. This lets each hidden unit decide how much of itself to pass through.`
            : `${spec.activation.toUpperCase()} is applied to every hidden value. Without a non-linearity, stacking layers would collapse into one big linear map.`,
        ],
        legend: [{ role: 'act', text: 'The activated hidden block.' }],
      }
    case 'ffn_down':
    case 'vision_ffn_down':
    case 'ffn_fc2':
    case 'vision_ffn_fc2':
      return {
        chapter: stage.id.startsWith('vision') ? vLayerChapter : layerChapter,
        headline: 'Compress back to the stream width',
        body: [`The wide hidden vector is multiplied by the down projection, back to ${n(stage.id.startsWith('vision') ? Hv : H)} numbers per token, ready to be added to the residual stream.`],
        legend: [
          { role: 'weight', text: 'Blue down-projection matrix.' },
          { role: 'act', text: 'Green MLP output next to the residual stream.' },
        ],
      }
    case 'moe_router':
      return {
        chapter: layerChapter,
        headline: 'The router picks experts',
        body: [
          `A small matrix scores all ${n(spec.moe?.num_experts)} experts for each token; the top ${n(spec.moe?.experts_per_tok)} win and their scores become mixing weights.`,
        ],
        legend: [
          { role: 'weight', text: 'Router weight matrix.' },
          { role: 'agg', text: 'Expert scores, one row per token.' },
        ],
      }
    case 'moe_experts':
      return {
        chapter: layerChapter,
        headline: 'Only the chosen experts run',
        body: [
          `Bright experts were selected for this token; faded ones are skipped. Their outputs are combined using the router weights. This is why MoE models have many parameters but only ${n(spec.active_params)} active per token.`,
        ],
        legend: [{ role: 'weight', text: 'Expert stack: active experts bright, idle experts faded.' }],
      }
    case 'vision_global_encoder':
      return {
        chapter: 'Vision encoder',
        headline: 'The remaining vision layers',
        body: [`The same block repeats ${n(v?.num_layers)} times. The thin slabs in the tower are the other layers, each with its own weights.`],
        legend: [{ role: 'weight', text: 'Stacked slabs: one per layer.' }],
      }
    case 'vision_post_norm':
      return {
        chapter: 'Vision output',
        headline: 'Final vision normalization',
        body: ['After the last encoder layer every patch vector is normalized one final time.'],
        legend: [{ role: 'act', text: 'Normalized patch features.' }],
      }
    case 'vision_head':
      return {
        chapter: 'Vision output',
        headline: v?.head_type === 'classifier' ? 'Classify the image' : 'Produce the image embedding',
        body: [
          v?.head_type === 'classifier'
            ? `The [CLS] vector is multiplied by a classifier matrix, giving one score for each of ${n(v?.num_labels ?? 1000)} classes.`
            : 'Pooled patch features are projected to the final image embedding.',
        ],
        legend: [
          { role: 'weight', text: 'Classifier / head weights.' },
          { role: 'agg', text: 'Class scores.' },
        ],
      }
    case 'projector_merger':
    case 'proj_spatial_merge':
    case 'proj_pixel_unshuffle':
    case 'proj_avg_pool':
    case 'proj_mlp':
    case 'proj_linear':
      return {
        chapter: 'Projector',
        headline: 'Translate image features into "word" space',
        body: [
          spec.projector?.kind === 'gemma3_avg_pool_proj'
            ? `2D average pooling (${spec.projector.spatial_merge_size} x ${spec.projector.spatial_merge_size} window) downsamples ${n(Np)} patches down to ${n(grid?.mergedTokens)} image tokens, followed by mm_soft_emb_norm.`
            : spec.projector && spec.projector.spatial_merge_size > 1
              ? `Neighboring ${spec.projector.spatial_merge_size} x ${spec.projector.spatial_merge_size} patches are merged into one token, cutting ${n(Np)} patches down to ${n(grid?.mergedTokens)} image tokens.`
              : 'The vision features are selected for the language model.',
          `A small learned network then maps them to ${n(spec.projector?.out_dim ?? H)} numbers each, the same width as the text embeddings, so the language model can read them like words.`,
        ],
        legend: [
          { role: 'adapter', text: 'Pink projector tensors between the two towers.' },
          { role: 'weight', text: 'Blue projector weights.' },
        ],
      }
    case 'mm_fusion':
    case 'cross_attention':
      return {
        chapter: 'Fusion',
        headline: stage.id === 'cross_attention' ? 'Text attends to the image' : 'Image tokens join the sentence',
        body: [
          stage.id === 'cross_attention'
            ? 'Selected decoder layers get extra cross-attention: text queries look up keys and values computed from the image.'
            : `The ${n(grid?.mergedTokens)} image tokens are inserted where the <image> placeholder sits, and from now on the language model treats them like any other tokens.`,
        ],
        legend: [{ role: 'adapter', text: 'Pink arrow from the projector into the text column.' }],
      }
    case 'layer_stack_before':
    case 'layer_stack_after':
    case 'vision_layer_stack_before':
    case 'vision_layer_stack_after': {
      const isVision = stage.id.startsWith('vision')
      const [from, to] = stage.layerRange ?? [0, 0]
      const count = to - from + 1
      const word = isVision ? 'vision layer' : 'layer'
      const opened = isVision ? ctx.visionLayer : ctx.layer
      const facts: string[] = []
      if (!isVision) {
        const types = spec.layer_types ?? []
        if (types.length) {
          let sliding = 0
          let full = 0
          for (let l = from; l <= to; l++) {
            if (types[l] === 'sliding_attention') sliding += 1
            else if (types[l]) full += 1
          }
          if (sliding && full) facts.push(`In this range, ${sliding} layers use sliding-window attention (window ${n(spec.attention?.sliding_window)}) and ${full} use full attention, following the config's layer_types.`)
        }
        if (spec.moe) {
          let moeCount = 0
          for (let l = from; l <= to; l++) if (isLayerMoe(spec, l)) moeCount += 1
          if (moeCount && moeCount < count) facts.push(`${moeCount} of these ${count} layers use the Mixture-of-Experts MLP; the rest use a dense MLP.`)
          else if (moeCount === count) facts.push(`Every one of them routes each token to ${spec.moe.experts_per_tok} of ${spec.moe.num_experts} experts.`)
        }
      } else {
        const fullIdx = v?.attention?.fullatt_block_indexes ?? []
        if (v?.attention?.attention_mode === 'windowed_plus_full' && fullIdx.length) {
          const inRange = fullIdx.filter(i => i >= from && i <= to)
          if (inRange.length) facts.push(`Layers ${inRange.join(', ')} use full attention over the whole image; the others attend inside local windows.`)
        }
      }
      return {
        chapter: isVision ? `Vision layers ${from}-${to}` : `Layers ${from}-${to}`,
        headline:
          stage.id.endsWith('before')
            ? `First, ${count} ${word}${count === 1 ? '' : 's'} before the one we opened`
            : `Repeat for the remaining ${count} ${word}${count === 1 ? '' : 's'}`,
        body: [
          `The residual stream connects these layers to ${word} ${opened}. Each layer uses its own weights.`,
          ...facts,
          'Watch the residual stream pass down the stack one layer at a time. Early layers tend to handle local patterns; later layers build more abstract features.',
        ],
        legend: [
          { role: 'act', text: 'Green residual stream filling layer by layer.' },
          { role: 'weight', text: 'Each layer\u2019s attention and MLP weights (condensed).' },
        ],
        analogy: 'Like an assembly line of identical stations: each station refines the same product a little more, using its own tools.',
      }
    }
    case 'final_norm':
      return {
        chapter: 'Output',
        headline: `After all ${L} layers: final normalization`,
        body: ['The residual stream has passed through every layer. It is normalized one last time before being turned into predictions.'],
        legend: [{ role: 'act', text: 'Final normalized stream.' }],
      }
    case 'lm_head':
      return {
        chapter: 'Output',
        headline: 'Score every word in the vocabulary',
        body: [
          `Each final token vector is compared (dot product) with all ${n(V)} vocabulary vectors. The result is one score ("logit") per possible next token.`,
          spec.tied_embeddings ? 'This model reuses the embedding table for this step (tied weights).' : 'This model has a separate un-embedding matrix.',
        ],
        legend: [
          { role: 'weight', text: 'Huge blue LM-head matrix (one column per vocabulary entry).' },
          { role: 'act', text: 'Green logits (tokens are rows).' },
        ],
      }
    case 'output_logits':
      return {
        chapter: 'Output',
        headline: 'Pick the next token',
        body: [
          'Softmax turns the last row of logits into probabilities. The most likely token is appended to the prompt, and the whole forward pass runs again to produce the next one.',
          'Probabilities shown here are illustrative because no weights are loaded in the browser.',
        ],
        legend: [
          { role: 'agg', text: 'Amber probability matrix.' },
          { role: 'io', text: 'Prediction card with the top candidates.' },
        ],
      }
    default:
      return {
        chapter: stage.role === 'vision' ? 'Vision' : 'Forward pass',
        headline: stage.title,
        body: [stage.subtitle],
        legend: [],
      }
  }
}
