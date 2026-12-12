import { deltaAt, usesRope } from '../spec'
import { renderTensorScene, type DiagramCamera } from './tensorScene'
import { SVG, escapeHtml, fmtParams } from '../render/svg'
import { accentFor, scopeId, stylesheet, pillTint } from '../render/tokens'
import { textWidth } from '../render/widths'
import type { ArchSpec } from '../spec'
import type { DiagramLayout, LayoutedNode, WorkspaceState } from './types'

function attnLines(s: ArchSpec, n: LayoutedNode): [string, string][][] {
  if (n.kind === 'attention' && deltaAt(s, n.layerIndex ?? 0)) {
    return [[['Gated DeltaNet', 'white']], [['Linear attention', 'accent-dark']]]
  }
  if (n.kind === 'vision_attention' || n.is_causal === false) {
    if (n.kind === 'cross_attention') {
      return [[['Cross-Attention', 'white']], [['(Q_text · K,V_visᵀ)', 'accent-dark']]]
    }
    const mode = s.vision?.attention.attention_mode
    if (mode === 'windowed_plus_full') {
      const isFull = s.vision?.attention.fullatt_block_indexes?.includes(n.layerIndex ?? 0)
      return isFull
        ? [[['Bidirectional ', 'white'], ['Full', 'accent-dark']], [['self-attention', 'white']]]
        : [[['Bidirectional ', 'white'], ['Windowed', 'accent-dark']], [['self-attention', 'white']]]
    }
    if (mode === 'block_diagonal') {
      return [[['Bidirectional ', 'white'], ['Block-Diag', 'accent-dark']], [['self-attention', 'white']]]
    }
    return [[['Bidirectional', 'white']], [['Self-Attention', 'accent-dark']]]
  }

  if (s.delta?.indexBudget) return [[['Indexed GQA', 'white']], [[`Budget ${s.delta.indexBudget}`, 'accent-dark']]]
  const k = s.attention.kind
  const layerType = s.layer_types?.[n.layerIndex ?? 0]
  const isSliding = Boolean(
    s.attention?.sliding_window && (!s.layer_types || layerType === 'sliding_attention')
  )
  if (s.modality === 'vlm' && s.fusion?.image_token_bidirectional) {
    if (isSliding) {
      return [[['Prefix-Bidir + ', 'accent-dark'], [`Sliding W=${s.attention.sliding_window}`, 'white']], [[`${k} attention`, 'white']]]
    }
    return [[['Prefix-Bidir + ', 'accent-dark'], [s.layer_types ? 'Full Causal' : 'Causal', 'white']], [[`${k} attention`, 'white']]]
  }
  if (isSliding) {
    return [[['Sliding ', 'accent-dark'], [`W=${s.attention.sliding_window}`, 'white']], [[`${k} causal attention`, 'white']]]
  }
  if (k === 'MLA') {
    return [[['Multi-head ', 'white'], ['Latent', 'accent-dark']], [['Attention', 'white']]]
  }
  if (k === 'GQA') {
    return [[['Masked ', 'white'], ['grouped-query', 'accent-dark']], [['attention', 'white']]]
  }
  if (k === 'MQA') {
    return [[['Masked ', 'white'], ['multi-query', 'accent-dark']], [['attention', 'white']]]
  }
  return [[['Masked multi-head', 'white']], [['attention', 'white']]]
}

function displayName(name: string): string {
  const words = name.trim().split(/[-_ ]+/)
  const out: string[] = []
  for (const w of words) {
    if (/^\d+(\.\d+)?[bm]$/i.test(w)) {
      out.push(`(${w.toUpperCase()})`)
    } else if (/^vit$/i.test(w)) {
      out.push('ViT')
    } else if (/^(gpt|gpt2|oss|glm|lfm|moe|ai|xl|vl|clip)$/i.test(w)) {
      out.push(w.toUpperCase())
    } else if (w === w.toLowerCase()) {
      out.push(w.charAt(0).toUpperCase() + w.slice(1))
    } else {
      out.push(w)
    }
  }
  return out.join(' ')
}

function fitFontSize(text: string, maxWidth: number, idealSize: number, bold = false): number {
  const w = textWidth(text, 1, bold)
  if (w <= 0) return idealSize
  return Math.min(idealSize, maxWidth / w)
}

export interface RenderOptions {
  interactive?: boolean
  camera?: DiagramCamera
  viewportScale?: number
  selectedNodeId?: string | null
  focusedNodeId?: string | null
}

/**
 * Render dynamic DiagramLayout into publication-grade vector SVG
 */
export function renderSemanticDiagram(
  layout: DiagramLayout,
  spec: ArchSpec,
  state: WorkspaceState,
  options: RenderOptions = {}
): string {
  const accent = accentFor(spec.model_type)
  const isInteractive = options.interactive ?? true
  const selectedId = options.selectedNodeId || state.selectedNodeId
  if (options.camera) {
    return renderTensorScene(layout, options.camera, selectedId, options.viewportScale ?? 1, spec, state)
  }

  const g = new SVG()
  const primaryCx = layout.repeatedBlockContainer
    ? layout.repeatedBlockContainer.x + layout.repeatedBlockContainer.w / 2
    : layout.visionRepeatedBlockContainer
      ? layout.visionRepeatedBlockContainer.x + layout.visionRepeatedBlockContainer.w / 2
      : 470

  // Focus Mode Title or Model Title
  if (state.focusedNodeId) {
    const focusNode = layout.rootNodes[0]
    const title = focusNode?.label ?? displayName(spec.name)
    const titleSize = fitFontSize(title, layout.width - 80, 36, true)
    g.text(450, 60, title, titleSize, 'accent', 'middle', 800)
    g.text(450, 92, `Isolated Component View · ${spec.name}`, 16, '', 'middle', 500)
  } else {
    const title = displayName(spec.name.slice(spec.name.lastIndexOf('/') + 1) || spec.name)
    const titleSize = fitFontSize(title, Math.max(520, primaryCx * 1.6), 44, true)
    g.text(primaryCx, 54, title, titleSize, 'accent', 'middle', 800)
  }

  // Draw Vision Containers (if present)
  if (layout.visionOuterContainer) {
    const voc = layout.visionOuterContainer
    g.rect(voc.x, voc.y, voc.w, voc.h, 36, 'visionouter')
  }
  if (layout.visionRepeatedBlockContainer) {
    const vrbc = layout.visionRepeatedBlockContainer
    g.rect(vrbc.x, vrbc.y, vrbc.w, vrbc.h, 28, 'visionblockc')
    const vLabel = vrbc.label || `${vrbc.numLayers} × Vision Blocks (Bidirectional)`
    const vSize = fitFontSize(vLabel, vrbc.w - 32, 15, true)
    g.text(vrbc.x + 16, vrbc.y + 26, vLabel, vSize, 'accent', 'start', 700)
    if (vrbc.numLayers > 1) {
      const braceBot = vrbc.y + vrbc.h - 16
      const braceTop = Math.max(vrbc.y + 44, braceBot - 92)
      g.curlyBrace(vrbc.x - 16, braceTop, braceBot, 13)
      g.text(vrbc.x - 22, (braceTop + braceBot) / 2 + 7, `${vrbc.numLayers} ×`, 18, 'accent', 'end', 800)
    }
  }

  // Draw LLM / Decoder Containers (if present)
  if (layout.outerContainer) {
    const oc = layout.outerContainer
    g.rect(oc.x, oc.y, oc.w, oc.h, 40, 'outer')
  }
  if (layout.repeatedBlockContainer) {
    const rbc = layout.repeatedBlockContainer
    g.rect(rbc.x, rbc.y, rbc.w, rbc.h, 34, 'blockc')
    // A selected hybrid layer can contain a unique operation such as the Qwen 4 table.
    const lbl = spec.delta ? `Text layer ${state.selectedLayer} · ${rbc.numLayers} layers total` : rbc.label || `${rbc.numLayers} × Decoder blocks`
    const lblSize = fitFontSize(lbl, rbc.w - 36, 16, true)
    g.text(rbc.x + 18, rbc.y + 30, lbl, lblSize, 'accent', 'start', 700)
    if (rbc.numLayers > 1 && !spec.delta) {
      const braceBot = rbc.y + rbc.h - 18
      const braceTop = Math.max(rbc.y + 48, braceBot - 104)
      g.curlyBrace(rbc.x - 18, braceTop, braceBot, 14)
      g.text(rbc.x - 24, (braceTop + braceBot) / 2 + 8, `${rbc.numLayers} ×`, 21, 'accent', 'end', 800)
    }
  }

  function nodeAttrs(n: LayoutedNode): string {
    if (!isInteractive) return ''
    const isSelected = selectedId === n.id
    return `data-node-id="${escapeHtml(n.id)}" data-expandable="${n.is_expandable}" data-expanded="${n.isExpanded}" role="button" tabindex="0" aria-label="${escapeHtml(n.label)}" aria-pressed="${isSelected}" ${n.is_expandable ? `aria-expanded="${n.isExpanded}"` : ''} class="interactive-node node-kind-${n.kind} ${isSelected ? 'node-selected' : ''}"`
  }

  // Render Residual Rails with smooth rounded corners
  for (const rail of layout.residualRails) {
    const cr = Math.min(12, Math.abs(rail.startY - rail.endY) * 0.25, Math.abs(rail.railX - rail.startCx) * 0.25)
    g.path(
      `M ${rail.startCx} ${rail.startY} L ${rail.railX - cr} ${rail.startY} Q ${rail.railX} ${rail.startY} ${rail.railX} ${rail.startY - cr} L ${rail.railX} ${rail.endY + cr} Q ${rail.railX} ${rail.endY} ${rail.railX - cr} ${rail.endY}`
    )
    g.arrow(rail.railX - cr, rail.endY, rail.endCx, rail.endY)
  }

  // Render Nodes
  for (const n of layout.rootNodes) {
    const isFocusGroup = Boolean(state.focusedNodeId && n.children?.length)
    g.raw(isFocusGroup ? '<g>' : `<g ${nodeAttrs(n)}>`)
    renderNode(g, n, spec, state, nodeAttrs, isInteractive)
    g.raw('</g>')
  }

  // Render Side Magnified Insets
  if (layout.magnifiedInsets && layout.magnifiedInsets.length > 0) {
    const fusionNode = layout.rootNodes.find(n => n.kind === 'mm_fusion')
    const rightTowerClearY =
      layout.rootNodes.filter(n => n.cx > 600).reduce((m, n) => Math.max(m, n.bottomY), 1080) + 26
    let vlmLeftIdx = 0

    for (const inset of layout.magnifiedInsets) {
      const srcMidY = (inset.sourceTopY + inset.sourceBottomY) / 2
      const insetMidY = inset.y + inset.height / 2
      const isVlmLeftTower = spec.modality === 'vlm' && inset.sourceX < 600

      if (isVlmLeftTower) {
        const idx = vlmLeftIdx++
        const corridorY = rightTowerClearY + idx * 14
        const rightLaneX = inset.x - 16 - idx * 10
        const cr = 10

        const isProjector = inset.id === 'projector_magnified_inset' || (fusionNode ? srcMidY < fusionNode.bottomY : false)
        if (isProjector) {
          const srcNode = layout.rootNodes.find(
            n => Math.abs(n.rightX - inset.sourceX) < 4 && srcMidY >= n.y && srcMidY <= n.bottomY
          )
          const exitX = srcNode ? srcNode.leftX : inset.sourceX
          const leftMarginX = Math.max(18, (layout.visionOuterContainer?.x ?? 85) - 56 - idx * 8)
          const signY = insetMidY < corridorY ? -1 : 1
          g.raw(
            `<path d="M ${exitX} ${srcMidY} L ${leftMarginX + cr} ${srcMidY} Q ${leftMarginX} ${srcMidY} ${leftMarginX} ${srcMidY + cr} L ${leftMarginX} ${corridorY - cr} Q ${leftMarginX} ${corridorY} ${leftMarginX + cr} ${corridorY} L ${rightLaneX - cr} ${corridorY} Q ${rightLaneX} ${corridorY} ${rightLaneX} ${corridorY + signY * cr} L ${rightLaneX} ${insetMidY - signY * cr} Q ${rightLaneX} ${insetMidY} ${rightLaneX + cr} ${insetMidY} L ${inset.x} ${insetMidY}" class="leader" fill="none" stroke-dasharray="6 5" />`
          )
          g.raw(`<circle cx="${exitX}" cy="${srcMidY}" r="3.5" fill="#64748b" />`)
        } else {
          const gutterX = 445 + idx * 18
          const signY = insetMidY < corridorY ? -1 : 1
          g.raw(
            `<path d="M ${inset.sourceX} ${srcMidY} L ${gutterX - cr} ${srcMidY} Q ${gutterX} ${srcMidY} ${gutterX} ${srcMidY + cr} L ${gutterX} ${corridorY - cr} Q ${gutterX} ${corridorY} ${gutterX + cr} ${corridorY} L ${rightLaneX - cr} ${corridorY} Q ${rightLaneX} ${corridorY} ${rightLaneX} ${corridorY + signY * cr} L ${rightLaneX} ${insetMidY - signY * cr} Q ${rightLaneX} ${insetMidY} ${rightLaneX + cr} ${insetMidY} L ${inset.x} ${insetMidY}" class="leader" fill="none" stroke-dasharray="6 5" />`
          )
          g.raw(`<circle cx="${inset.sourceX}" cy="${srcMidY}" r="3.5" fill="#64748b" />`)
        }
        g.raw(`<circle cx="${inset.x}" cy="${insetMidY}" r="3.5" fill="${accent}" />`)
      } else {
        g.raw(
          `<polygon points="${inset.sourceX},${inset.sourceTopY} ${inset.x},${inset.y} ${inset.x},${inset.y + inset.height} ${inset.sourceX},${inset.sourceBottomY}" fill="rgba(15,23,42,0.022)" stroke="none" />`
        )
        g.leader(inset.sourceX, inset.sourceTopY, inset.x, inset.y)
        g.leader(inset.sourceX, inset.sourceBottomY, inset.x, inset.y + inset.height)
      }

      g.rect(inset.x, inset.y, inset.width, inset.height, 22, 'inset-accent')
      const insetTitleSize = fitFontSize(inset.title, inset.width - 36, 16, true)
      g.text(inset.x + inset.width / 2, inset.y + 26, inset.title, insetTitleSize, 'accent', 'middle', 700)

      for (const ch of inset.children) {
        renderChildPill(g, ch, nodeAttrs)
      }

      drawDetailEdges(inset.edges)
    }
  }

  if (state.focusedNodeId) drawDetailEdges(layout.internalEdges ?? [])

  function drawDetailEdges(edges: NonNullable<DiagramLayout['internalEdges']>, isSpine = false) {
    for (const edge of edges) {
      const cls = edge.style === 'dashed' ? 'flow-dashed' : 'flow'
      const headSize = isSpine ? 14 : 8
      if (Math.abs(edge.fromX - edge.toX) < 8) {
        g.arrow(edge.fromX, edge.fromY, edge.toX, edge.toY, cls, headSize)
      } else if (Math.abs(edge.fromY - edge.toY) < 12) {
        g.arrow(edge.fromX, edge.fromY, edge.toX, edge.toY, cls, headSize)
      } else {
        const dx = Math.abs(edge.toX - edge.fromX)
        const dy = Math.abs(edge.toY - edge.fromY)
        const signX = edge.toX > edge.fromX ? 1 : -1
        const signY = edge.toY > edge.fromY ? 1 : -1
        if (dy > headSize + 8) {
          const horizY = edge.toY > edge.fromY
            ? Math.min(edge.toY - headSize - 4, (edge.fromY + edge.toY) / 2)
            : Math.max(edge.toY + headSize + 4, (edge.fromY + edge.toY) / 2)
          const seg1 = Math.abs(horizY - edge.fromY)
          const seg2 = Math.abs(edge.toY - horizY) - headSize
          const r = Math.min(8, dx * 0.4, seg1 * 0.85, Math.max(0, seg2 * 0.85))
          if (r >= 2) {
            const p = `M ${edge.fromX} ${edge.fromY} L ${edge.fromX} ${horizY - signY * r} Q ${edge.fromX} ${horizY} ${edge.fromX + signX * r} ${horizY} L ${edge.toX - signX * r} ${horizY} Q ${edge.toX} ${horizY} ${edge.toX} ${horizY + signY * r} L ${edge.toX} ${edge.toY - signY * headSize}`
            g.path(p, cls)
            g.arrow(edge.toX, edge.toY - signY * headSize, edge.toX, edge.toY, cls, headSize)
          } else {
            const midY = (edge.fromY + edge.toY) / 2
            g.path(`M ${edge.fromX} ${edge.fromY} C ${edge.fromX} ${midY}, ${edge.toX} ${midY}, ${edge.toX} ${edge.toY - signY * headSize}`, cls)
            g.arrow(edge.toX, edge.toY - signY * headSize, edge.toX, edge.toY, cls, headSize)
          }
        } else {
          const midY = (edge.fromY + edge.toY) / 2
          g.path(`M ${edge.fromX} ${edge.fromY} C ${edge.fromX} ${midY}, ${edge.toX} ${midY}, ${edge.toX} ${edge.toY - signY * headSize}`, cls)
          g.arrow(edge.toX, edge.toY - signY * headSize, edge.toX, edge.toY, cls, headSize)
        }
      }

      if (edge.label) {
        const isHoriz = Math.abs(edge.fromY - edge.toY) < 12
        const midX = (edge.fromX + edge.toX) / 2 + (isHoriz ? 0 : edge.fromX !== edge.toX ? 10 : 12)
        const midY = (edge.fromY + edge.toY) / 2 + (isHoriz ? -10 : 4)
        const anchor = isHoriz ? 'middle' : 'start'
        g.raw(
          `<text x="${midX}" y="${midY}" text-anchor="${anchor}" class="mono" font-size="11" font-weight="600" stroke="var(--bg-surface, #ffffff)" stroke-width="5" paint-order="stroke" stroke-linejoin="round">${escapeHtml(edge.label)}</text>`
        )
      }
    }
  }

  // Spine & Cross-Tower Edges
  const nodeMap = layout.allNodes
  const L = state.selectedLayer || 0
  const head = nodeMap.get('lm_head')
  const visHead = nodeMap.get('vision_head')
  const ffn = nodeMap.get(`layer_${L}_ffn`) || nodeMap.get(`layer_${L}_moe`)
  const attn = nodeMap.get(`layer_${L}_attention`) || nodeMap.get(`layer_${L}_cross_attention`)
  const tok = nodeMap.get('tokens_io')
  const img = nodeMap.get('image_input')

  if (!state.focusedNodeId) {
    if (layout.spineEdges && layout.spineEdges.length > 0) {
      drawDetailEdges(layout.spineEdges, true)
    }

    // Top Output Arrow
    if (head) {
      g.arrow(head.cx, head.y, head.cx, Math.max(108, head.y - 96))
      g.text(head.cx, Math.max(94, head.y - 112), 'Output logits', 22, 'mono', 'middle')
    } else if (visHead) {
      g.arrow(visHead.cx, visHead.y, visHead.cx, Math.max(108, visHead.y - 72))
      const outLbl =
        visHead.badge === 'CLASSIFIER'
          ? 'Class logits'
          : visHead.badge === 'PROJECTION'
            ? 'Visual embedding'
            : 'Vision features'
      g.text(visHead.cx, Math.max(94, visHead.y - 86), outLbl, 20, 'mono', 'middle')
    }

    // Bottom Input Arrows
    if (tok) {
      g.arrow(tok.cx, tok.bottomY + 56, tok.cx, tok.bottomY + 4)
      const tokInputLabel = spec.modality === 'vlm' ? 'Text prompt' : 'Sample input text'
      g.text(tok.cx, tok.bottomY + 86, tokInputLabel, 21, 'mono', 'middle')
    }
    if (img) {
      g.arrow(img.cx, img.bottomY + 52, img.cx, img.bottomY + 4)
      g.text(img.cx, img.bottomY + 82, 'Input image [B, C, H, W]', 17, 'mono', 'middle')
    }

    // Left-side RoPE pill for pure LLM
    if (spec.modality === 'llm' && usesRope(spec, L) && attn) {
      const ropeCx = 145
      const ropeY = attn.y + attn.height / 2 - 26
      g.rect(ropeCx - 105, ropeY, 210, 52, 14, 'pill')
      g.text(ropeCx, ropeY + 34, 'RoPE', 22, '', 'middle')
      g.arrow(ropeCx + 105, ropeY + 26, attn.leftX - 2, ropeY + 26)
    }

    // Right-side MoE Overview Inset (only when active layer IS MoE, collapsed, and not Focus Mode)
    if (ffn && ffn.kind === 'moe' && !ffn.isExpanded) {
      drawMoeInset(g, spec, ffn.rightX, ffn.y + ffn.height / 2)
    }
  }

  // Callouts & Dotted Leaders (anchor from right edge when callout sits left of its target)
  for (const c of layout.callouts) {
    let maxW = 0
    for (let i = 0; i < c.lines.length; i++) {
      g.richText(c.x, c.y + i * 30, c.lines[i], 21, 'start')
      const lineStr = c.lines[i].map(([t]) => t).join('')
      maxW = Math.max(maxW, textWidth(lineStr, 21, true))
    }
    const isLeftSide = c.targetX > c.x + 80
    const startX = isLeftSide ? c.x + Math.min(maxW + 8, 175) : c.x - 10
    const startY = isLeftSide ? c.y - 8 : c.y + 10
    g.leader(startX, startY, c.targetX, c.targetY)
  }

  const id = scopeId(accent)
  const css = stylesheet(accent) + (isInteractive ? workspaceStyles(id, accent) : '')
  return g.document(layout.width, layout.height, css, id, isInteractive)
}

/**
 * Render individual semantic node according to its kind and expansion state
 */
function renderNode(
  g: SVG,
  n: LayoutedNode,
  spec: ArchSpec,
  state: WorkspaceState,
  nodeAttrs: (n: LayoutedNode) => string,
  isInteractive: boolean
): void {
  // 1. Attention / Vision Attention / Cross-Attention
  if (n.kind === 'attention' || n.kind === 'vision_attention' || n.kind === 'cross_attention') {
    if (state.focusedNodeId && n.children && n.children.length > 0) {
      g.rect(n.x, n.y, n.width, n.height, 20, 'inset-accent')
      g.text(n.cx, n.y + 26, `▲ ${n.label} (Expanded)`, 16, 'accent', 'middle', 700)
      for (const ch of n.children) {
        renderChildPill(g, ch, nodeAttrs)
      }
      return
    }

    const boxCls =
      n.kind === 'vision_attention'
        ? 'visionbox'
        : n.kind === 'cross_attention'
          ? 'crossattnbox'
          : 'attnbox'
    g.rect(n.x, n.y, n.width, n.height, 16, boxCls)
    const al = attnLines(spec, n)
    const compact = n.width < 300 || n.height < 90
    const baseSize = compact ? 16 : (n.isExpanded ? 20 : 22)
    const startY = compact ? (n.isExpanded ? n.y + 44 : n.y + 34) : (n.isExpanded ? n.y + 48 : n.y + 40)
    const lineStep = compact ? 22 : (n.isExpanded ? 25 : 30)
    for (let i = 0; i < al.length; i++) {
      const fullLine = al[i].map(([t]) => t).join('')
      const sz = fitFontSize(fullLine, n.width - 28, baseSize, false)
      g.richText(n.cx, startY + i * lineStep, al[i], sz, 'middle', 400)
    }

    if (n.isExpanded) {
      const tagW = compact ? 68 : 90
      const tagX = n.rightX - tagW - 8
      g.rect(tagX, n.y + 6, tagW, 16, 4, 'pill')
      g.text(tagX + tagW / 2, n.y + 17, compact ? 'DETAIL ▶' : 'DETAIL VIEW ▶', 8.5, 'accent', 'middle', 700)
      if (isInteractive) {
        g.text(tagX - 10, n.y + 19, '−', 15, 'white', 'middle', 700)
      }
    } else if (n.is_expandable && isInteractive) {
      g.text(n.rightX - 18, n.y + 22, '+', 19, 'white', 'middle', 700)
    }
    return
  }

  // 2. FFN / MoE / Vision FFN
  if (n.kind === 'ffn' || n.kind === 'moe' || n.kind === 'vision_ffn') {
    if (state.focusedNodeId && n.children && n.children.length > 0) {
      g.rect(n.x, n.y, n.width, n.height, 20, 'inset-accent')
      const fTitle = n.kind === 'moe' ? 'Mixture-of-Experts' : n.kind === 'vision_ffn' ? n.label : 'Feed-Forward Network'
      g.text(n.cx, n.y + 26, `▲ ${fTitle} (Expanded)`, 16, 'accent', 'middle', 700)
      for (const ch of n.children) {
        renderChildPill(g, ch, nodeAttrs)
      }
      return
    }

    g.rect(n.x, n.y, n.width, n.height, 14, 'moepill')
    const fLabel = n.kind === 'moe' ? 'MoE' : n.kind === 'vision_ffn' ? n.label : 'Feed forward'

    if (n.isExpanded) {
      const tagW = n.width < 260 ? 64 : 92
      const tagX = n.rightX - tagW - 8
      const textLeft = n.leftX + 12
      const textRight = tagX - (isInteractive ? 20 : 8)
      const availW = Math.max(40, textRight - textLeft)
      const fSize = fitFontSize(fLabel, availW, 19, false)
      g.text((textLeft + textRight) / 2, n.y + n.height / 2 + fSize * 0.35, fLabel, fSize, '', 'middle')

      g.rect(tagX, n.y + (n.height - 18) / 2, tagW, 18, 5, 'pill')
      g.text(tagX + tagW / 2, n.y + n.height / 2 + 3, n.width < 260 ? 'DETAIL ▶' : 'DETAIL VIEW ▶', 9, 'accent', 'middle', 700)
      if (isInteractive) {
        g.text(tagX - 10, n.y + n.height / 2 + 5, '−', 16, 'black', 'middle', 700)
      }
    } else {
      const fSize = fitFontSize(fLabel, n.width - 36, 20, false)
      g.text(n.cx, n.y + n.height / 2 + 7, fLabel, fSize, '', 'middle')
      if (n.is_expandable && isInteractive) {
        g.text(n.rightX - 15, n.y + 19, '+', 16, 'accent', 'middle', 700)
      }
    }
    return
  }

  // 3. Residual Node (⊕)
  if (n.kind === 'residual_add_1' || n.kind === 'residual_add_2') {
    g.plusNode(n.cx, n.topY + 15)
    return
  }

  if (state.focusedNodeId && n.children?.length) {
    g.rect(n.x, n.y, n.width, n.height, 20, 'inset-accent')
    for (const child of n.children) {
      renderChildPill(g, child, nodeAttrs)
    }
    return
  }

  // 4. Projector / Fusion / Standard Pills
  const pillCls =
    n.kind === 'projector'
      ? 'projectorbox'
      : n.kind === 'mm_fusion'
        ? 'fusionbox'
        : 'pill'

  g.rect(n.x, n.y, n.width, n.height, 14, pillCls)
  const ideal = n.height < 42 ? 15 : 19
  const pillSub = n.sublabel || n.shape_str
  const showSub = Boolean(pillSub) && n.height >= 44 && !n.isExpanded && n.kind !== 'tokenized_text' && n.kind !== 'image_input'
  if (n.isExpanded) {
    const tagW = 64
    const tagX = n.rightX - tagW - 8
    const textLeft = n.leftX + 12
    const textRight = tagX - (isInteractive ? 20 : 8)
    const availW = Math.max(40, textRight - textLeft)
    const labelSize = fitFontSize(n.label, availW, ideal, false)
    g.text((textLeft + textRight) / 2, n.y + n.height / 2 + labelSize * 0.34, n.label, labelSize, '', 'middle', n.kind === 'mm_fusion' ? 600 : undefined)
    g.rect(tagX, n.y + (n.height - 18) / 2, tagW, 18, 5, 'pill')
    g.text(tagX + tagW / 2, n.y + n.height / 2 + 3, 'DETAIL ▶', 9, 'accent', 'middle', 700)
    if (isInteractive) {
      g.text(tagX - 10, n.y + n.height / 2 + 5, '−', 16, 'black', 'middle', 700)
    }
  } else if (showSub && pillSub) {
    const padX = n.is_expandable && isInteractive ? 28 : 20
    const availW = Math.max(60, n.width - padX)
    const labelSize = fitFontSize(n.label, availW, n.height < 48 ? 14.5 : 16, false)
    g.text(n.cx, n.y + n.height * 0.42, n.label, labelSize, '', 'middle', n.kind === 'mm_fusion' ? 600 : undefined)
    const subSize = fitFontSize(pillSub, availW, 10.5, false)
    if (subSize >= 7.5) {
      g.text(n.cx, n.y + n.height * 0.77, pillSub, Math.min(10.5, subSize), 'mono', 'middle', 500)
    }
    if (n.is_expandable && isInteractive) {
      g.text(n.rightX - 16, n.y + 18, '+', 14, 'accent', 'middle', 700)
    }
  } else {
    const labelSize = fitFontSize(n.label, n.width - 34, ideal, false)
    g.text(n.cx, n.y + n.height / 2 + labelSize * 0.34, n.label, labelSize, '', 'middle', n.kind === 'mm_fusion' ? 600 : undefined)
    if (n.is_expandable && isInteractive) {
      g.text(n.rightX - 16, n.y + 18, '+', 14, 'accent', 'middle', 700)
    }
  }
}

function childPillClass(kind: LayoutedNode['kind']): string {
  if (
    kind === 'norm_1' ||
    kind === 'norm_2' ||
    kind === 'post_attn_norm' ||
    kind === 'post_ffn_norm' ||
    kind === 'q_norm' ||
    kind === 'k_norm' ||
    kind === 'qk_norm' ||
    kind === 'mla_norm' ||
    kind === 'vision_norm_1' ||
    kind === 'vision_norm_2'
  ) {
    return 'pill-norm'
  }
  if (kind === 'act_op' || kind === 'hadamard_op') return 'pill-act'
  if (kind === 'attn_scores' || kind === 'softmax_op' || kind === 'softmax_bidir_op' || kind === 'attn_context') {
    return 'pill-attn-core'
  }
  if (kind === 'rope_op' || kind === 'mrope_op' || kind === 'rope_2d_op' || kind === 'decoupled_rope') return 'pill-rope'
  if (kind === 'spatial_merge' || kind === 'pixel_unshuffle' || kind === 'avg_pool_2d') return 'pill-adapter'
  if (kind === 'moe_router') return 'pill-router'
  return 'pill'
}

/**
 * Render child pills inside an expanded module with spacious layout and zero overlap
 */
function renderChildPill(
  g: SVG,
  ch: LayoutedNode,
  nodeAttrs: (n: LayoutedNode) => string
): void {
  g.raw(`<g ${nodeAttrs(ch)} id="${escapeHtml(ch.id)}">`)
  g.rect(ch.x, ch.y, ch.width, ch.height, 10, childPillClass(ch.kind))

  const badge = ch.badge
  const badgeW = badge ? Math.max(48, badge.length * 7 + 10) : 0
  const badgeH = 18
  const badgeX = ch.rightX - badgeW - 8
  const badgeY = ch.y + (ch.height - badgeH) / 2

  const textLeft = ch.leftX + 10
  const textRight = badge ? badgeX - 8 : ch.rightX - 10
  const textCenterX = (textLeft + textRight) / 2

  const displayLabel = ch.width < 220 ? ch.label.replace(/\s*\([a-z0-9_]+\)$/i, '') : ch.label
  const hasSub = Boolean(ch.sublabel || ch.shape_str)
  const maxLabelSize = (textRight - textLeft) / Math.max(0.1, textWidth(displayLabel, 1, true))

  if (hasSub) {
    const labelFontSize = ch.width < 220 ? 11.5 : 13.5
    const subFontSize = ch.width < 220 ? 10 : 11
    const labelY = ch.y + 18
    const subY = ch.y + 34

    const summary = ch.shape_str || ch.sublabel || ''
    const combined = ch.shape_str && ch.sublabel ? `${ch.shape_str} · ${ch.sublabel}` : summary
    const availSubW = textRight - textLeft
    const fitCombined = textWidth(combined, subFontSize, false) <= availSubW
    const visibleSub = fitCombined
      ? combined
      : textWidth(summary, subFontSize, false) <= availSubW
        ? summary
        : `${summary.slice(0, Math.max(8, Math.floor(availSubW / (subFontSize * 0.54))) - 1)}…`
    g.raw(`<title>${escapeHtml(`${ch.label} — ${combined}`)}</title>`)

    if (ch.width < 220) {
      g.text(textLeft, labelY, displayLabel, Math.min(labelFontSize, maxLabelSize), '', 'start', 600)
      g.text(textLeft, subY, visibleSub, subFontSize, 'mono', 'start', 400)
    } else {
      g.text(textCenterX, labelY, displayLabel, Math.min(labelFontSize, maxLabelSize), '', 'middle', 600)
      g.text(textCenterX, subY, visibleSub, subFontSize, 'mono', 'middle', 400)
    }
  } else {
    const labelY = ch.y + ch.height / 2 + 5
    const labelFontSize = ch.width < 220 ? 12 : 14
    if (ch.width < 220) {
      g.text(textLeft, labelY, displayLabel, Math.min(labelFontSize, maxLabelSize), '', 'start', 600)
    } else {
      g.text(textCenterX, labelY, displayLabel, Math.min(labelFontSize, maxLabelSize), '', 'middle', 600)
    }
  }

  if (badge) {
    g.rect(badgeX, badgeY, badgeW, badgeH, 4, 'pill')
    g.text(badgeX + badgeW / 2, badgeY + 13, badge, 9, 'accent', 'middle', 700)
  }

  g.raw(`</g>`)
}

/**
 * Draw MoE Inset on the right side of the tower in Preset 1 overview (Raschka layout)
 */
function drawMoeInset(g: SVG, s: ArchSpec, startX: number, startY: number): void {
  const moe = s.moe!
  const ix = Math.max(890, startX + 70)
  const iy = startY - 175
  const iw = 580
  const ih = 390

  g.rect(ix, iy, iw, ih, 24, 'inset-accent')
  g.leader(startX + 10, startY, ix, startY)

  g.text(ix + iw / 2, iy + 36, `MoE: ${moe.num_experts} Experts (Top-${moe.experts_per_tok})`, 21, 'accent', 'middle', 700)

  const sumCx = ix + iw / 2
  const sumY = iy + 78
  g.arrow(sumCx, sumY - 15, sumCx, iy + 46, 'flow', 10)
  g.plusNode(sumCx, sumY, 15)

  const expY = iy + 126
  const expW = 104
  const expH = 38
  const rY = iy + 226
  const rW = 220
  const rH = 42

  const numShow = Math.min(3, moe.num_experts)
  const slots = numShow >= 3 ? [0, 1, -1, moe.num_experts - 1] : Array.from({ length: numShow }, (_, i) => i)
  const slotW = 116
  const totalSlotsW = slots.length * slotW
  const slotStartX = sumCx - totalSlotsW / 2

  for (let idx = 0; idx < slots.length; idx++) {
    const sx = slotStartX + idx * slotW + slotW / 2
    const expIdx = slots[idx]
    if (expIdx === -1) {
      g.text(sx, expY + 24, '· · ·', 20, 'accent', 'middle', 700)
      continue
    }
    const ex = sx - expW / 2
    g.rect(ex, expY, expW, expH, 8, 'moepill')
    g.text(sx, expY + 24, `Expert ${expIdx + 1}`, 13.5, '', 'middle', 600)
    // Numbered expert index tag (1 .. N)
    const tagW = String(expIdx + 1).length > 2 ? 32 : 24
    g.rect(sx - tagW / 2, expY + expH - 7, tagW, 17, 4, idx === 0 ? 'tagdark' : 'tagaccent')
    g.text(sx, expY + expH + 5, `${expIdx + 1}`, 10.5, 'white', 'middle', 700)

    g.arrow(sx, expY, sumCx + (sx < sumCx ? -12 : sx > sumCx ? 12 : 0), sumY + 13, 'flow', 9)
    g.arrow(sumCx + (sx < sumCx ? -44 : sx > sumCx ? 44 : 0), rY, sx, expY + expH + 13, 'flow', 9)
  }

  g.rect(sumCx - rW / 2, rY, rW, rH, 12, 'router')
  g.text(sumCx, rY + 27, 'MoE Gating Router', 16.5, 'white', 'middle', 600)

  let metaY = rY + rH + 34
  if (moe.shared_experts && moe.shared_experts > 0) {
    const sW = 290
    const sH = 36
    g.rect(sumCx - sW / 2, metaY - 22, sW, sH, 10, 'pill')
    g.text(sumCx, metaY, `+ ${moe.shared_experts} Shared Expert (Always Active)`, 14, 'accent', 'middle', 600)
    metaY += 34
  }
  const activeStr = s.active_params ? fmtParams(s.active_params) : null
  const totalStr = s.total_params ? fmtParams(s.total_params) : null
  const savings =
    activeStr && totalStr
      ? `Active: ${activeStr} / ${totalStr} total · ${moe.experts_per_tok} routed${moe.shared_experts ? ` + ${moe.shared_experts} shared` : ''}`
      : `${moe.experts_per_tok} of ${moe.num_experts} experts active per token`
  g.text(sumCx, Math.min(iy + ih - 14, metaY + 10), savings, 13, 'mono', 'middle', 600)
}

function workspaceStyles(id: string, accent: string): string {
  const actFill = pillTint(accent, 0.09, '#eef2ff')
  const actStroke = pillTint(accent, 0.52, '#64748b')
  const routerFill = pillTint(accent, 0.09, '#eff6ff')
  return `
    #${id} .surface { fill: transparent; }
    #${id} .outer { fill: var(--bg-surface, #ffffff); stroke: var(--border-strong, #cbd5e1); stroke-width: 1.5; }
    #${id} .blockc { fill: var(--bg-surface-subtle, #eef2f7); stroke: var(--border-strong, #cbd5e1); stroke-width: 1.5; }
    #${id} .visionouter { fill: var(--bg-app, #f8fafc); stroke: light-dark(#c7d2fe, #20306f); stroke-width: 1.5; }
    #${id} .visionblockc { fill: light-dark(#eef2ff, #152147); stroke: light-dark(#a5b4fc, #202e6f); stroke-width: 1.5; }
    #${id} .pill, #${id} .plusc { stroke: #94a3b8; stroke-width: 1.5; }
    #${id} .pill-norm { fill: var(--bg-surface-subtle, #f1f5f9); stroke: #94a3b8; stroke-width: 1.5; }
    #${id} .pill-act { fill: light-dark(${actFill}, #1e293b); stroke: ${actStroke}; stroke-width: 1.5; }
    #${id} .pill-attn-core { fill: light-dark(#f0f9ff, #153347); stroke: #7dd3fc; stroke-width: 1.5; }
    #${id} .pill-rope { fill: var(--bg-app, #f8fafc); stroke: #94a3b8; stroke-width: 1.5; }
    #${id} .pill-adapter { fill: light-dark(#f5f3ff, #1d1547); stroke: light-dark(#c4b5fd, #30206f); stroke-width: 1.5; }
    #${id} .pill-router { fill: light-dark(${routerFill}, #1e293b); stroke: #60a5fa; stroke-width: 1.6; }
    #${id} .brace { stroke: var(--text-muted, #475569); stroke-width: 2.2; fill: none; stroke-linecap: round; }
    #${id} .attnbox { fill: #164e63; stroke: light-dark(#164e63, #90c9df); }
    #${id} .visionbox { fill: #312e81; stroke: light-dark(#312e81, #9896d9); }
    #${id} .crossattnbox { fill: #0f766e; stroke: light-dark(#0f766e, #90dfd9); }
    #${id} .projectorbox { fill: light-dark(#f5f3ff, #1d1547); stroke: #8b5cf6; stroke-width: 2; }
    #${id} .fusionbox { fill: light-dark(#ecfdf5, #15472f); stroke: light-dark(#10b981, #90dfc5); stroke-width: 2; }
    #${id} .moepill { fill: var(--border-subtle, #e2e8f0); stroke: #94a3b8; stroke-width: 1.5; }
    #${id} .router { fill: #164e63; stroke: light-dark(#164e63, #90c9df); }
    #${id} .inset, #${id} .inset-accent { fill: var(--bg-surface, #fff); stroke: #94a3b8; stroke-width: 1.5; stroke-dasharray: none; }
    #${id} .flow { stroke: var(--text-muted, #475569); pointer-events: none; }
    #${id} .flow-dashed { stroke: light-dark(#0f766e, #90dfd9); stroke-width: 2.5; stroke-dasharray: 6 5; fill: none; pointer-events: none; }
    #${id} .flowhead { fill: var(--text-muted, #475569); pointer-events: none; }
    #${id} .leader { stroke: var(--text-subtle, #64748b); stroke-width: 1.5; pointer-events: none; }
    #${id} .interactive-node { cursor: pointer; }
    #${id} .interactive-node:focus-visible { outline: none; }
    #${id} .interactive-node:is(:hover, :focus-visible, .node-selected) > :is(rect, circle) {
      stroke: light-dark(#0e7490, #90cedf); stroke-width: 4;
    }
  `
}
