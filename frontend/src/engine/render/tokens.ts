export const CANVAS = '#ffffff'
export const OUTER_GRAY = '#d5d5d5'
export const MID_GRAY = '#929292'
export const ATTN_DARK = '#5e5e5e'
export const INK = '#000000'
export const PILL = '#ffffff'
export const INSET_GRAY = '#cccccc'

export const ACCENTS: Record<string, string> = {
  black: '#000000',
  coral: '#ff664f',
  green: '#1e9e63',
  violet: '#8b5cf6',
  amber: '#e8961e',
  teal: '#0f9b9b',
}
const ACCENT_ORDER = Object.values(ACCENTS)

const FAMILY_ACCENT: Record<string, string> = {
  gpt_oss: '#000000',
  deepseek_v3: ACCENTS.coral,
  llama: '#000000',
  mllama: ACCENTS.amber,
  gpt2: '#000000',
  qwen3: ACCENTS.violet,
  qwen3_moe: ACCENTS.violet,
  qwen2_5_vl: ACCENTS.violet,
  qwen2_vl: ACCENTS.violet,
  qwen3_vl: ACCENTS.violet,
  gemma3: ACCENTS.teal,
  gemma3_text: ACCENTS.teal,
  siglip: ACCENTS.teal,
  vit: '#2563eb',
  dinov2: ACCENTS.green,
  clip: '#4f46e5',
  pixtral: ACCENTS.amber,
  mistral3: ACCENTS.amber,
  mistral: ACCENTS.amber,
  llava: ACCENTS.coral,
  internvl: ACCENTS.green,
}

export function accentFor(modelType: string): string {
  const mt = (modelType || '').toLowerCase()
  for (const [fam, col] of Object.entries(FAMILY_ACCENT)) {
    if (mt.includes(fam)) return col
  }
  let sum = 0
  for (let i = 0; i < mt.length; i++) sum += mt.charCodeAt(i)
  return ACCENT_ORDER[sum % ACCENT_ORDER.length]
}

export function blockTint(accent: string): string {
  const a = accent.replace('#', '').toLowerCase()
  if (a === '000000' || a === '0f172a' || a === '1e293b') {
    return '#f1f5f9'
  }
  const ch = [0, 2, 4].map(i => Math.round(parseInt(a.slice(i, i + 2), 16) * 0.67 + 255 * 0.33))
  return '#' + ch.map(c => c.toString(16).padStart(2, '0')).join('')
}

export function pillTint(accent: string, weight: number, fallback = '#f1f5f9'): string {
  const a = accent.replace('#', '').toLowerCase()
  if (!/^[0-9a-f]{6}$/.test(a) || a === '000000' || a === '0f172a' || a === '1e293b') {
    return fallback
  }
  const ch = [0, 2, 4].map(i => Math.round(parseInt(a.slice(i, i + 2), 16) * weight + 255 * (1 - weight)))
  return '#' + ch.map(c => c.toString(16).padStart(2, '0')).join('')
}

export function accentOnDark(accent: string): string {
  const a = accent.replace('#', '').toLowerCase()
  if (a === '000000' || a === '0f172a' || a === '1e293b') {
    return '#ffffff'
  }
  const ch = [0, 2, 4].map(i => Math.round(parseInt(a.slice(i, i + 2), 16) * 0.55 + 255 * 0.45))
  return '#' + ch.map(c => c.toString(16).padStart(2, '0')).join('')
}

export const FONT = 'Arial, "Helvetica Neue", "Liberation Sans", "DejaVu Sans", sans-serif'
export const MONO = '"Courier New", "Liberation Mono", "DejaVu Sans Mono", monospace'

export const ANIM_CSS = '@keyframes llmviz-studio-in { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }'

export function scopeId(accent: string): string {
  return `llmviz-studio-${accent.replace('#', '')}`
}

function rules(accent: string): string {
  return `
  text { font-family: ${FONT}; fill: ${INK}; }
  .mono { font-family: ${MONO}; }
  .accent { fill: ${accent}; }
  .white { fill: #ffffff; }
  .surface { fill: ${CANVAS}; }
  .pill { fill: ${PILL}; stroke: ${INK}; stroke-width: 2.5; }
  .pill-norm { fill: #f1f5f9; stroke: #64748b; stroke-width: 2; }
  .pill-act { fill: ${pillTint(accent, 0.1, '#eef2ff')}; stroke: ${pillTint(accent, 0.58, '#64748b')}; stroke-width: 2; }
  .pill-attn-core { fill: #f0f9ff; stroke: #0e7490; stroke-width: 2; }
  .pill-rope { fill: #f8fafc; stroke: #475569; stroke-width: 2; }
  .pill-adapter { fill: #f5f3ff; stroke: #7c3aed; stroke-width: 2; }
  .pill-router { fill: ${pillTint(accent, 0.1, '#eff6ff')}; stroke: ${accent}; stroke-width: 2; }
  .brace { stroke: ${INK}; stroke-width: 2.6; fill: none; stroke-linecap: round; }
  .outer { fill: ${OUTER_GRAY}; stroke: ${INK}; stroke-width: 2.5; }
  .blockc { fill: ${blockTint(accent)}; stroke: ${INK}; stroke-width: 2.5; }
  .attnbox { fill: ${ATTN_DARK}; stroke: ${INK}; stroke-width: 2.5; }
  .inset { fill: ${INSET_GRAY}; stroke: ${INK}; stroke-width: 3; stroke-dasharray: 2 7; stroke-linecap: round; }
  .inset-accent { fill: ${CANVAS}; stroke: ${accent}; stroke-width: 3.5; stroke-dasharray: 2 8; stroke-linecap: round; }
  .moepill { fill: ${INSET_GRAY}; stroke: ${INK}; stroke-width: 2.5; }
  .router { fill: ${ATTN_DARK}; stroke: ${accent}; stroke-width: 3; }
  .visionbox { fill: #312e81; stroke: ${INK}; stroke-width: 2.5; }
  .projectorbox { fill: #f3e8ff; stroke: #7c3aed; stroke-width: 2.5; }
  .fusionbox { fill: #ecfdf5; stroke: #059669; stroke-width: 2.5; }
  .crossattnbox { fill: #0f766e; stroke: ${INK}; stroke-width: 2.5; }
  .visionouter { fill: #f8fafc; stroke: #64748b; stroke-width: 2.5; }
  .visionblockc { fill: #eef2ff; stroke: #4f46e5; stroke-width: 2.5; }
  .tagdark { fill: ${INK}; }
  .tagaccent { fill: ${accent}; }
  .flow { stroke: ${INK}; stroke-width: 2.5; fill: none; }
  .flow-dashed { stroke: ${accent}; stroke-width: 2.5; stroke-dasharray: 6 5; fill: none; }
  .flowhead { fill: ${INK}; }
  .flowhead-accent { fill: ${accent}; }
  .leader { stroke: ${INK}; stroke-width: 3; stroke-dasharray: 2 7; fill: none; stroke-linecap: round; }
  .leader-accent { stroke: ${accent}; stroke-width: 4; stroke-dasharray: 2 8; fill: none; stroke-linecap: round; }
  .plusc { fill: ${PILL}; stroke: ${INK}; stroke-width: 2.5; }
  .accent-dark { fill: ${accentOnDark(accent)}; }
`
}

export function stylesheet(accent: string): string {
  const sc = `#${scopeId(accent)}`
  const css = rules(accent)
  return css
    .split('\n')
    .map(line => {
      const trimmed = line.trim()
      if (trimmed && trimmed.includes('{') && !trimmed.startsWith('}') && !trimmed.startsWith('stroke') && !trimmed.startsWith('fill')) {
        return `  ${sc} ${trimmed}`
      }
      return line
    })
    .join('\n')
}
