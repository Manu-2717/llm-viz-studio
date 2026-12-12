import * as THREE from 'three'
import type { FlowPrediction } from '../../engine/semantic/flowSimulation'
import { ATLAS_COLORS, STUDIO_BG, type AtlasArrow, type AtlasBlock } from './atlas/core'

/* ------------------------------------------------------------------------------------------------
 * Tensor Atlas rendering: three.js materials, labels and meshes for the layout built in ./atlas.
 *
 * The layout itself (which tensors exist, where they sit and how each tour step animates) lives in
 * ./atlas and is assembled from plugins; see ./atlas/README.md to add an architecture.
 * ---------------------------------------------------------------------------------------------- */

export * from './atlas/core'
export { buildModelAtlas } from './atlas/buildAtlas'
export {
  listPlugins,
  registerArchPlugin,
  registerFfn,
  registerMixer,
  registerProjector,
  registerTopology,
  registerVision,
  type ArchPlugin,
  type FfnPlugin,
  type MixerPlugin,
  type ProjectorPlugin,
  type TopologyPlugin,
  type VisionPlugin,
} from './atlas/plugins'
export {
  registerFlowAnimator,
  resolveFlowAnimator,
  type AnimatorBlockHandle,
  type FlowAnimatorContext,
  type FlowAnimatorPlugin,
  type FlowAnimatorResult,
} from './atlas/animators'

/** Tracks every GPU resource of one scene build so a rebuild / unmount disposes cleanly. */
export class ResourceRegistry {
  private geometries = new Set<THREE.BufferGeometry>()
  private materials = new Set<THREE.Material>()
  private textures = new Set<THREE.Texture>()

  trackGeo<T extends THREE.BufferGeometry>(geo: T): T {
    this.geometries.add(geo)
    return geo
  }

  trackMat<T extends THREE.Material>(mat: T): T {
    this.materials.add(mat)
    return mat
  }

  trackTex<T extends THREE.Texture>(tex: T): T {
    this.textures.add(tex)
    return tex
  }

  disposeAll(): void {
    for (const g of this.geometries) g.dispose()
    for (const m of this.materials) m.dispose()
    for (const t of this.textures) t.dispose()
    this.geometries.clear()
    this.materials.clear()
    this.textures.clear()
  }
}

/* ------------------------------------------------------------------------------------------------
 * Tensor shader
 * ---------------------------------------------------------------------------------------------- */

const VERT = /* glsl */ `
out vec2 vUv;
out vec3 vNormal;
void main() {
  vUv = uv;
  vNormal = normal;
  gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0);
}
`

const FRAG = /* glsl */ `
precision highp float;
in vec2 vUv;
in vec3 vNormal;
out vec4 fragColor;

uniform vec3 uColor;
uniform vec3 uDark;
uniform vec3 uPos;
uniform vec3 uNeg;
uniform vec3 uBg;
uniform vec3 uCells;
uniform float uSeed;
uniform float uHighlight;
uniform float uDim;
uniform float uFill;
uniform float uFillAxis;
uniform float uMask;
uniform float uMaskParam;
uniform vec4 uBandA;
uniform vec4 uBandB;
uniform vec3 uFocusCell;
uniform float uDetail;
uniform float uGhost;
uniform float uOpacity;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float lineAt(float coord, float cellsPerPx, float period) {
  float d = abs(fract(coord / period + 0.5) - 0.5) * period / max(cellsPerPx, 1e-5);
  return 1.0 - smoothstep(0.35, 1.15, d);
}

float bandMask(vec4 band, vec2 uv, vec2 cells, vec2 fw) {
  if (band.w <= 0.001) return 0.0;
  bool col = band.x < 0.5;
  float coord = col ? uv.x : 1.0 - uv.y;
  float n = col ? cells.x : cells.y;
  float cpp = col ? fw.x : fw.y;
  float target = floor(clamp(band.y, 0.0, 0.9999) * n) + 0.5;
  float d = abs(coord * n - target);
  float halfW = max(0.5, 1.6 * cpp);
  return (1.0 - smoothstep(halfW, halfW + cpp, d)) * band.w;
}

void main() {
  vec3 an = abs(vNormal);
  bool front = an.z > 0.5;
  bool topFace = an.y > 0.5;
  vec2 cells = topFace ? uCells.xz : (an.x > 0.5 ? uCells.zy : uCells.xy);
  cells = max(cells, vec2(1.0));
  vec2 cc = vUv * cells;
  vec2 fw = max(fwidth(cc), vec2(1e-5));
  float pxMin = 1.0 / max(fw.x, fw.y);

  // A broad key light separates the top, face and spine even below cell resolution.
  float key = clamp(0.22 + 0.55 * vUv.y + 0.23 * (1.0 - vUv.x), 0.0, 1.0);
  vec3 col = mix(uDark, uColor, key);
  if (topFace && vNormal.y > 0.0) col = mix(uColor, vec3(1.0), 0.36);
  else if (!front) col *= 0.54;
  else col += 0.085 * pow(key, 4.0);

  ivec2 ci = ivec2(floor(cc));
  if (((ci.x + ci.y) & 1) == 0) col *= mix(1.0, 0.95, smoothstep(3.0, 9.0, pxMin));

  // Per-cell signed value (illustrative).
  float val = hash12(vec2(ci) + vec2(uSeed * 17.0, uSeed * 5.3)) * 2.0 - 1.0;
  val = sign(val) * pow(abs(val), 1.4);

  // Each cell carries its own value: subtle light/dark shading once cells are a few pixels wide,
  // so tensors read as grids of numbers instead of flat slabs.
  float cellVis = smoothstep(2.5, 7.0, pxMin);
  col *= 1.0 + val * 0.13 * cellVis;

  // Raised-cell bevel: light top-left edge, dark bottom-right edge.
  vec2 fc = fract(cc);
  float bev = smoothstep(6.0, 14.0, pxMin);
  float edgeL = 1.0 - smoothstep(0.0, 0.12, fc.x);
  float edgeT = 1.0 - smoothstep(0.0, 0.12, 1.0 - fc.y);
  float edgeR = 1.0 - smoothstep(0.0, 0.12, 1.0 - fc.x);
  float edgeB = 1.0 - smoothstep(0.0, 0.12, fc.y);
  col *= 1.0 + bev * (0.09 * max(edgeL, edgeT) - 0.12 * max(edgeR, edgeB));
  vec2 f = fract(cc) - 0.5;
  float r = length(f);
  float aa = 0.8 / max(pxMin, 1.0);
  float dotMask = 1.0 - smoothstep(0.31 - aa, 0.31 + aa, r);
  float dotVis = uDetail * smoothstep(9.0, 20.0, pxMin);
  vec3 zeroC = mix(col, vec3(0.60, 0.63, 0.68), 0.45);
  vec3 valC = val >= 0.0 ? mix(zeroC, uPos, abs(val)) : mix(zeroC, uNeg, abs(val));
  col = mix(col, valC, dotMask * dotVis);

  // Attention masks (front face, exact per cell).
  if (uMask > 0.5 && front) {
    float qi = floor((1.0 - vUv.y) * cells.y);
    float kj = floor(vUv.x * cells.x);
    bool masked = false;
    if (uMask < 1.5) masked = kj > qi;
    else if (uMask < 2.5) masked = kj > qi || (qi - kj) >= uMaskParam;
    else if (uMask < 3.5) masked = floor(qi / max(uMaskParam, 1.0)) != floor(kj / max(uMaskParam, 1.0));
    else if (uMask < 4.5) masked = !(qi < uMaskParam && kj < uMaskParam) && kj > qi;
    if (masked) {
      float hatch = step(0.5, fract((vUv.x - vUv.y) * cells.x * 2.5));
      col = mix(vec3(0.89, 0.90, 0.93), vec3(0.80, 0.82, 0.86), hatch * smoothstep(4.0, 10.0, pxMin));
    }
  }

  // Progressive "being computed" fill: cells after the current front are not yet computed.
  if (uFill > -0.5 && (front || topFace)) {
    bool alongX = uFillAxis < 0.5;
    if (alongX || front) {
      float s = alongX ? vUv.x : 1.0 - vUv.y;
      float n = alongX ? cells.x : cells.y;
      float idx = floor(s * n);
      float cur = floor(clamp(uFill, 0.0, 0.9999) * n);
      if (idx > cur) col = mix(col, uBg * 0.96, 0.8);
      else if (idx == cur) col = mix(col, vec3(1.0, 0.97, 0.80), 0.42);
      else if (idx >= cur - 2.0) col = mix(col, vec3(1.0, 0.93, 0.62), 0.22 * (3.0 - (cur - idx)) / 3.0);
    }
  }

  // Dependency bands (the row / column feeding the current output cell).
  if (front) {
    float bA = bandMask(uBandA, vUv, cells, fw);
    float bB = bandMask(uBandB, vUv, cells, fw);
    float bm = max(bA, bB);
    col = mix(col, vec3(1.0, 0.84, 0.30), bm * 0.62);
  }

  // Grid hierarchy: 1 / 16 / 256 cells (256 lines in orange), each level fading in by pixel density.
  float vis1 = smoothstep(5.0, 11.0, pxMin);
  float g1 = max(lineAt(cc.x, fw.x, 1.0), lineAt(cc.y, fw.y, 1.0)) * vis1;
  float g16x = lineAt(cc.x, fw.x, 16.0) * step(16.5, cells.x) * smoothstep(2.5, 9.0, 16.0 / fw.x);
  float g16y = lineAt(cc.y, fw.y, 16.0) * step(16.5, cells.y) * smoothstep(2.5, 9.0, 16.0 / fw.y);
  float g256x = lineAt(cc.x, fw.x, 256.0) * step(256.5, cells.x) * smoothstep(2.0, 6.0, 256.0 / fw.x);
  float g256y = lineAt(cc.y, fw.y, 256.0) * step(256.5, cells.y) * smoothstep(2.0, 6.0, 256.0 / fw.y);
  col = mix(col, vec3(1.0), g1 * 0.24);
  col = mix(col, vec3(1.0), max(g16x, g16y) * 0.36);
  col = mix(col, vec3(1.0, 0.36, 0.06), max(g256x, g256y) * mix(0.16, 0.85, smoothstep(10.0, 32.0, 256.0 * pxMin)));

  // Focused output cell.
  if (uFocusCell.z > 0.0 && front) {
    vec2 tc = floor(clamp(vec2(uFocusCell.x, uFocusCell.y), 0.0, 0.9999) * cells) + 0.5;
    vec2 p = vec2(vUv.x, 1.0 - vUv.y) * cells;
    vec2 d = abs(p - tc);
    vec2 hw = max(vec2(0.5), 2.2 * fw);
    float m = (1.0 - smoothstep(hw.x, hw.x + fw.x, d.x)) * (1.0 - smoothstep(hw.y, hw.y + fw.y, d.y));
    float ring = m * (1.0 - (1.0 - smoothstep(hw.x * 0.55, hw.x * 0.55 + fw.x, d.x)) * (1.0 - smoothstep(hw.y * 0.55, hw.y * 0.55 + fw.y, d.y)));
    col = mix(col, vec3(1.0, 0.95, 0.70), m * uFocusCell.z);
    col = mix(col, vec3(0.85, 0.25, 0.02), ring * uFocusCell.z);
  }

  // Face border hairline.
  vec2 e = min(vUv, 1.0 - vUv) / max(fwidth(vUv), vec2(1e-5));
  vec3 rimCol = mix(uDark * 0.5, vec3(0.95, 0.42, 0.04), uHighlight);
  float bevel = 1.0 - smoothstep(0.0, 1.6, min(e.x, e.y));
  float lit = step(0.5, vUv.y) * step(e.y, e.x);
  col = mix(col, mix(rimCol, vec3(1.0), lit * (1.0 - uHighlight)), bevel * (0.4 + 0.6 * uHighlight));

  col = mix(col, col * 1.08 + vec3(0.05, 0.04, 0.0), uHighlight * 0.55);

  if (uGhost > 0.5) col = mix(col, uBg, 0.62);
  col = mix(col, uBg, clamp(uDim, 0.0, 0.85));

  fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), uOpacity);
}
`

export function createTensorMaterial(reg: ResourceRegistry, blk: AtlasBlock, detail: number): THREE.ShaderMaterial {
  const style = ATLAS_COLORS[blk.role]
  const mat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: VERT,
    fragmentShader: FRAG,
    transparent: false,
    uniforms: {
      uColor: { value: new THREE.Color(style.base) },
      uDark: { value: new THREE.Color(style.dark) },
      uPos: { value: new THREE.Color(style.pos) },
      uNeg: { value: new THREE.Color(style.neg) },
      uBg: { value: new THREE.Color(STUDIO_BG) },
      uCells: { value: new THREE.Vector3(blk.cx, blk.cy, blk.cz) },
      uSeed: { value: blk.seed },
      uHighlight: { value: 0 },
      uDim: { value: 0 },
      uFill: { value: -1 },
      uFillAxis: { value: blk.tokenAxis === 'y' ? 1 : 0 },
      uMask: { value: blk.mask ?? 0 },
      uMaskParam: { value: blk.maskParam ?? 0 },
      uBandA: { value: new THREE.Vector4(0, 0, 0, 0) },
      uBandB: { value: new THREE.Vector4(0, 0, 0, 0) },
      uFocusCell: { value: new THREE.Vector3(0, 0, 0) },
      uDetail: { value: detail },
      uGhost: { value: blk.ghost ? 1 : 0 },
      uOpacity: { value: 1 },
    },
  })
  return reg.trackMat(mat)
}

/* ------------------------------------------------------------------------------------------------
 * Text, arrows and special renders
 * ---------------------------------------------------------------------------------------------- */

const SANS = 'Inter, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
const MONO = 'ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace'

function makeCanvas(w: number, h: number): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null
  const c = document.createElement('canvas')
  c.width = Math.max(2, Math.ceil(w))
  c.height = Math.max(2, Math.ceil(h))
  return c
}

function finishTexture(reg: ResourceRegistry, canvas: HTMLCanvasElement): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.anisotropy = 8
  tex.generateMipmaps = true
  tex.minFilter = THREE.LinearMipmapLinearFilter
  tex.magFilter = THREE.LinearFilter
  return reg.trackTex(tex)
}

export interface TextPlaneOpts {
  height: number
  color?: string
  bg?: string | null
  border?: string | null
  weight?: number
  mono?: boolean
  align?: 'left' | 'center' | 'right'
}

/** A crisp canvas-rendered text label lying in the XY plane (faces +Z). */
export function createTextPlane(reg: ResourceRegistry, text: string, o: TextPlaneOpts): THREE.Mesh | null {
  const fontPx = 72
  const probe = makeCanvas(8, 8)
  const pctx = probe?.getContext('2d')
  if (!probe || !pctx) return null
  const font = `${o.weight ?? 600} ${fontPx}px ${o.mono ? MONO : SANS}`
  pctx.font = font
  const tw = Math.ceil(pctx.measureText(text).width)
  const padX = o.bg ? fontPx * 0.42 : fontPx * 0.08
  const cw = tw + padX * 2
  const ch = Math.round(fontPx * (o.bg ? 1.5 : 1.28))
  const canvas = makeCanvas(cw, ch)
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null
  if (o.bg) {
    ctx.fillStyle = o.bg
    ctx.beginPath()
    ctx.roundRect(2, 2, canvas.width - 4, canvas.height - 4, fontPx * 0.26)
    ctx.fill()
    if (o.border) {
      ctx.strokeStyle = o.border
      ctx.lineWidth = 4
      ctx.stroke()
    }
  }
  ctx.font = font
  ctx.fillStyle = o.color ?? '#0f172a'
  ctx.textBaseline = 'middle'
  ctx.textAlign = 'left'
  ctx.fillText(text, padX, canvas.height / 2 + fontPx * 0.04)
  const tex = finishTexture(reg, canvas)
  const w = o.height * (canvas.width / canvas.height)
  const geo = reg.trackGeo(new THREE.PlaneGeometry(w, o.height))
  if (o.align === 'left' || o.align === undefined) geo.translate(w / 2, 0, 0)
  else if (o.align === 'right') geo.translate(-w / 2, 0, 0)
  const mat = reg.trackMat(
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, toneMapped: false }),
  )
  const mesh = new THREE.Mesh(geo, mat)
  mesh.userData.worldH = o.height
  mesh.userData.worldW = w
  mesh.renderOrder = 5
  return mesh
}

/** Name + shape tag (centered) placed above a tensor: [ name ] [1,024 x 128] */
export function createTagPlane(reg: ResourceRegistry, name: string, shape: string, bg: string, height: number): THREE.Mesh | null {
  const fontPx = 72
  const probe = makeCanvas(8, 8)?.getContext('2d')
  if (!probe) return null
  const nameFont = `700 ${fontPx}px ${SANS}`
  const shapeFont = `650 ${Math.round(fontPx * 0.78)}px ${MONO}`
  probe.font = nameFont
  const nw = Math.ceil(probe.measureText(name).width)
  probe.font = shapeFont
  const sw = shape ? Math.ceil(probe.measureText(shape).width) : 0
  const pad = fontPx * 0.42
  const gap = shape ? fontPx * 0.35 : 0
  const pillW = nw + pad * 2
  const cw = pillW + gap + (shape ? sw + pad * 1.4 : 0)
  const ch = Math.round(fontPx * 1.5)
  const canvas = makeCanvas(cw, ch)
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null
  ctx.fillStyle = bg
  ctx.beginPath()
  ctx.roundRect(2, 2, pillW - 4, ch - 4, fontPx * 0.26)
  ctx.fill()
  ctx.font = nameFont
  ctx.fillStyle = '#ffffff'
  ctx.textBaseline = 'middle'
  ctx.fillText(name, pad, ch / 2 + fontPx * 0.04)
  if (shape) {
    ctx.fillStyle = 'rgba(255,255,255,0.94)'
    ctx.beginPath()
    ctx.roundRect(pillW + gap - 2, 6, sw + pad * 1.4, ch - 12, fontPx * 0.22)
    ctx.fill()
    ctx.strokeStyle = bg
    ctx.lineWidth = 4
    ctx.stroke()
    ctx.font = shapeFont
    ctx.fillStyle = '#1e293b'
    ctx.fillText(shape, pillW + gap + pad * 0.7 - 2, ch / 2 + fontPx * 0.04)
  }
  const tex = finishTexture(reg, canvas)
  const w = height * (canvas.width / canvas.height)
  const geo = reg.trackGeo(new THREE.PlaneGeometry(w, height))
  const mat = reg.trackMat(new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, toneMapped: false }))
  const mesh = new THREE.Mesh(geo, mat)
  mesh.userData.worldH = height
  mesh.renderOrder = 5
  return mesh
}

/** Chunky translucent flow arrow lying in the XY plane (bbycroft style). */
export function createArrowMesh(reg: ResourceRegistry, a: AtlasArrow): THREE.Mesh {
  const dx = a.to[0] - a.from[0]
  const dy = a.to[1] - a.from[1]
  const len = Math.max(0.6, Math.hypot(dx, dy))
  const w = a.width
  const headLen = Math.min(len * 0.55, w * 1.5)
  const shaft = len - headLen
  const shape = new THREE.Shape()
  shape.moveTo(0, -w * 0.28)
  shape.lineTo(shaft, -w * 0.28)
  shape.lineTo(shaft, -w * 0.75)
  shape.lineTo(len, 0)
  shape.lineTo(shaft, w * 0.75)
  shape.lineTo(shaft, w * 0.28)
  shape.lineTo(0, w * 0.28)
  shape.closePath()
  const geo = reg.trackGeo(new THREE.ShapeGeometry(shape))
  const mat = reg.trackMat(
    new THREE.MeshBasicMaterial({ color: a.color, transparent: true, opacity: 0.42, depthWrite: false, side: THREE.DoubleSide, toneMapped: false }),
  )
  const mesh = new THREE.Mesh(geo, mat)
  mesh.position.set(a.from[0], a.from[1], a.z)
  mesh.rotation.z = Math.atan2(dy, dx)
  mesh.renderOrder = 3
  return mesh
}

export function createTokenRowTexture(reg: ResourceRegistry, tokens: Array<{ text: string; tokenId: number }>): THREE.Texture | null {
  const cellW = 220
  const n = Math.max(1, tokens.length)
  const canvas = makeCanvas(cellW * n, 264)
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  tokens.forEach((t, i) => {
    const x = i * cellW
    ctx.fillStyle = i % 2 === 0 ? '#f8fafc' : '#eef2f7'
    ctx.fillRect(x, 0, cellW, canvas.height)
    ctx.strokeStyle = '#94a3b8'
    ctx.lineWidth = 3
    ctx.strokeRect(x + 1.5, 1.5, cellW - 3, canvas.height - 3)
    const label = t.text.replace(/\s/g, '\u00b7') || '\u2205'
    let size = 96
    ctx.font = `700 ${size}px ${SANS}`
    while (ctx.measureText(label).width > cellW - 24 && size > 30) {
      size -= 6
      ctx.font = `700 ${size}px ${SANS}`
    }
    ctx.fillStyle = '#0f172a'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(label, x + cellW / 2, 100)
    ctx.font = `600 44px ${MONO}`
    ctx.fillStyle = '#0369a1'
    ctx.fillText(String(t.tokenId), x + cellW / 2, 205)
  })
  return finishTexture(reg, canvas)
}

export function createPredictionsTexture(reg: ResourceRegistry, preds: FlowPrediction[], title: string): THREE.Texture | null {
  const list = preds.slice(0, 5)
  const rows = Math.max(1, list.length)
  const canvas = makeCanvas(1000, 150 + rows * 104)
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null
  ctx.fillStyle = '#ffffff'
  ctx.beginPath()
  ctx.roundRect(3, 3, canvas.width - 6, canvas.height - 6, 28)
  ctx.fill()
  ctx.strokeStyle = '#334155'
  ctx.lineWidth = 5
  ctx.stroke()
  ctx.fillStyle = '#0f172a'
  ctx.font = `750 56px ${SANS}`
  ctx.textBaseline = 'middle'
  ctx.fillText(title, 40, 72)
  const maxP = Math.max(0.01, ...list.map(p => p.prob))
  list.forEach((p, i) => {
    const y = 150 + i * 104
    ctx.fillStyle = i === 0 ? '#dcfce7' : '#f1f5f9'
    ctx.fillRect(320, y + 12, 600 * (p.prob / maxP), 66)
    ctx.fillStyle = i === 0 ? '#15803d' : '#334155'
    ctx.font = `700 52px ${SANS}`
    ctx.fillText(p.label.length > 10 ? `${p.label.slice(0, 9)}..` : p.label, 40, y + 46)
    ctx.font = `650 44px ${MONO}`
    ctx.fillStyle = '#0f172a'
    ctx.fillText(`${(p.prob * 100).toFixed(1)}%`, 336, y + 46)
  })
  ctx.font = `500 30px ${SANS}`
  ctx.fillStyle = '#94a3b8'
  ctx.fillText('illustrative values', 40, canvas.height - 26)
  return finishTexture(reg, canvas)
}

export function createImageTexture(reg: ResourceRegistry, rows: number, cols: number): THREE.Texture | null {
  const S = 768
  const canvas = makeCanvas(S, S)
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null
  const sky = ctx.createLinearGradient(0, 0, 0, S)
  sky.addColorStop(0, '#7dd3fc')
  sky.addColorStop(0.55, '#e0f2fe')
  sky.addColorStop(1, '#fef3c7')
  ctx.fillStyle = sky
  ctx.fillRect(0, 0, S, S)
  ctx.fillStyle = '#fbbf24'
  ctx.beginPath()
  ctx.arc(S * 0.72, S * 0.24, S * 0.09, 0, Math.PI * 2)
  ctx.fill()
  const hill = (color: string, pts: Array<[number, number]>) => {
    ctx.fillStyle = color
    ctx.beginPath()
    ctx.moveTo(0, S)
    for (const [x, y] of pts) ctx.lineTo(x * S, y * S)
    ctx.lineTo(S, S)
    ctx.closePath()
    ctx.fill()
  }
  hill('#64748b', [[0, 0.62], [0.22, 0.4], [0.38, 0.55], [0.55, 0.33], [0.78, 0.58], [1, 0.48]])
  hill('#16a34a', [[0, 0.78], [0.3, 0.68], [0.6, 0.76], [1, 0.66]])
  hill('#15803d', [[0, 0.9], [0.4, 0.84], [0.75, 0.9], [1, 0.86]])
  const r = Math.max(1, rows)
  const c = Math.max(1, cols)
  const step = Math.max(1, Math.ceil(Math.max(r, c) / 32))
  ctx.strokeStyle = 'rgba(15, 23, 42, 0.55)'
  ctx.lineWidth = 2
  ctx.beginPath()
  for (let i = 0; i <= r; i += step) {
    ctx.moveTo(0, (i / r) * S)
    ctx.lineTo(S, (i / r) * S)
  }
  for (let j = 0; j <= c; j += step) {
    ctx.moveTo((j / c) * S, 0)
    ctx.lineTo((j / c) * S, S)
  }
  ctx.stroke()
  ctx.strokeStyle = '#7c3aed'
  ctx.lineWidth = 8
  ctx.strokeRect(4, 4, S - 8, S - 8)
  return finishTexture(reg, canvas)
}

/** World-space dimension bracket (|---- label ----|) along the top edge (x) or left edge (y). */
export function createDimCallout(reg: ResourceRegistry, blk: AtlasBlock, axis: 'x' | 'y', text: string, color: string): THREE.Group | null {
  const g = new THREE.Group()
  const z = blk.z + blk.dz / 2 + 0.05
  const label = createTextPlane(reg, text, { height: 0.95, color, bg: 'rgba(255,255,255,0.92)', weight: 700, mono: true, align: 'center' })
  if (!label) return null
  const pts: THREE.Vector3[] = []
  const tick = 0.45
  if (axis === 'x') {
    const y = blk.y + blk.dy / 2 + 0.95
    const x0 = blk.x - blk.dx / 2
    const x1 = blk.x + blk.dx / 2
    pts.push(new THREE.Vector3(x0, y, z), new THREE.Vector3(x1, y, z))
    pts.push(new THREE.Vector3(x0, y - tick, z), new THREE.Vector3(x0, y + tick, z))
    pts.push(new THREE.Vector3(x1, y - tick, z), new THREE.Vector3(x1, y + tick, z))
    label.position.set(blk.x, y, z + 0.02)
  } else {
    const x = blk.x - blk.dx / 2 - 0.95
    const y0 = blk.y - blk.dy / 2
    const y1 = blk.y + blk.dy / 2
    pts.push(new THREE.Vector3(x, y0, z), new THREE.Vector3(x, y1, z))
    pts.push(new THREE.Vector3(x - tick, y0, z), new THREE.Vector3(x + tick, y0, z))
    pts.push(new THREE.Vector3(x - tick, y1, z), new THREE.Vector3(x + tick, y1, z))
    label.position.set(x, blk.y, z + 0.02)
    label.rotation.z = Math.PI / 2
  }
  const geo = reg.trackGeo(new THREE.BufferGeometry().setFromPoints(pts))
  const mat = reg.trackMat(new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95, depthWrite: false }))
  const lines = new THREE.LineSegments(geo, mat)
  lines.renderOrder = 6
  label.renderOrder = 7
  g.add(lines, label)
  return g
}

/** Point on the front face of a block for normalized (u, vTop) coordinates. */
export function frontPoint(blk: AtlasBlock, u: number, vTop: number, out: THREE.Vector3): THREE.Vector3 {
  return out.set(blk.x - blk.dx / 2 + u * blk.dx, blk.y + blk.dy / 2 - vTop * blk.dy, blk.z + blk.dz / 2 + 0.04)
}
