import type { DeltaSpec } from '../spec'

// The tree, walkthrough and atlas share these IDs and dimensions.
export function deltaSteps(d: DeltaSpec, hidden: number) {
  const value = d.valueHeads * d.valueDim
  const qkv = 2 * d.keyHeads * d.keyDim + value
  return [
    { id: 'delta_qkv', title: 'Fused QKV projection', subtitle: `${hidden} → ${qkv} channels`,
      formula: 'QKV = X · W_qkv', weights: /in_proj_qkv/, width: qkv },
    { id: 'delta_conv', title: 'Causal depthwise convolution', subtitle: `Kernel ${d.kernel} · ${qkv} channels`,
      formula: 'Q, K, V = split(SiLU(Conv1d(QKV)))', weights: /conv1d/, width: qkv },
    { id: 'delta_state', title: 'Gated delta update', subtitle: `${d.valueHeads} states · ${d.keyDim} × ${d.valueDim} each`,
      formula: 'S_t = gated_delta(S_prev, K_t, V_t, decay, update)', weights: /in_proj_[ab]|A_log|dt_bias/, width: value },
    { id: 'delta_gate', title: 'Gated normalization', subtitle: `${d.valueHeads} value heads × ${d.valueDim}`,
      formula: 'Y = gated_RMSNorm(Q_t · S_t, Z_t)', weights: /in_proj_z|norm/, width: value },
    { id: 'o_proj', title: 'Output projection', subtitle: `${value} → ${hidden} channels`,
      formula: 'O = Y · W_out', weights: /out_proj/, width: hidden },
  ]
}
