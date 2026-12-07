import type { AtlasBlock } from '../core'
import { fmtNum } from '../core'
import type { LayerCtx, MixerResult } from './context'

/** Fallback for layers without softmax attention (state-space / recurrent / conv token mixers). */
export function buildTokenMixer(ctx: LayerCtx, ln1: AtlasBlock, top: number): MixerResult {
  const { b, H, sk, stream, p, fH, vecR, layer } = ctx
  const y = top
  let bandBottom = ln1.y - ln1.dy / 2
  const vouts: AtlasBlock[] = []
  const mixer = b.mk({
    id: `${p}mixer`,
    name: 'Token mixer',
    desc: 'This layer mixes information across tokens without softmax attention (e.g. a state-space / recurrent block).',
    role: 'weight',
    right: vecR,
    w: fH,
    top: y,
    h: fH,
    cells: [H, H, 1],
    shape: `[${fmtNum(H)}, ${fmtNum(H)}]`,
    stream,
    layer,
  })
  vouts.push(mixer)
  b.flow(sk('attention'), 'focus', [], [mixer.id])
  bandBottom = Math.min(bandBottom, mixer.y - mixer.dy / 2)
  return { outputs: vouts, bottom: bandBottom }
}
