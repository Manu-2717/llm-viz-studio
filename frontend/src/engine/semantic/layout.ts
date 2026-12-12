import { deltaAt, usesRope } from '../spec'
import type { ArchSpec } from '../spec'
import type {
  SemanticNode,
  WorkspaceState,
  DiagramLayout,
  LayoutedNode,
  DetailPreset,
  DataflowEdge,
  MagnifiedInset,
  DiagramStage,
} from './types'
import { fmtCount } from '../render/svg'

const TCX = 470
const OUTER_W = 640
const BLK_W = 510

export function isNodeExpanded(
  nodeId: string,
  nodeKind: string,
  preset: DetailPreset,
  expandedIds: Set<string>,
  collapsedIds: Set<string>,
  activeStage?: DiagramStage
): boolean {
  if (collapsedIds.has(nodeId)) return false
  if (expandedIds.has(nodeId)) return true

  if (preset === 1) return false

  if (preset === 2 || preset === 3) {
    if (activeStage === 'vision') {
      return nodeKind === 'vision_attention' || nodeKind === 'vision_ffn'
    }
    if (activeStage === 'projector') {
      return nodeKind === 'projector'
    }
    if (activeStage === 'text') {
      return (
        nodeKind === 'attention' ||
        nodeKind === 'cross_attention' ||
        nodeKind === 'ffn' ||
        nodeKind === 'moe'
      )
    }
    // activeStage === 'all' or undefined
    if (
      nodeKind === 'attention' ||
      nodeKind === 'cross_attention' ||
      nodeKind === 'ffn' ||
      nodeKind === 'moe' ||
      nodeKind === 'projector' ||
      nodeKind === 'vision_attention' ||
      nodeKind === 'vision_ffn'
    ) {
      return true
    }
    if (preset === 3) {
      return nodeKind === 'q_proj' || nodeKind === 'gate_proj' || nodeKind === 'moe_expert_group'
    }
  }
  return false
}

function vocabStr(n: number): string {
  return `${Math.round(n / 1000)}k`
}

function ctxStr(n: number): string {
  if (n >= 16384 && n % 1024 === 0) {
    return `${Math.floor(n / 1024)}k`
  }
  return n.toLocaleString()
}

function makeLayouted(
  node: SemanticNode,
  cx: number,
  y: number,
  w: number,
  h: number,
  isExpanded = false,
  children?: LayoutedNode[]
): LayoutedNode {
  const { children: _c, ...props } = node
  return {
    ...props,
    x: cx - w / 2,
    y,
    width: w,
    height: h,
    isExpanded,
    children,
    cx,
    topY: y,
    bottomY: y + h,
    leftX: cx - w / 2,
    rightX: cx + w / 2,
  }
}

function findDeepNode(root: SemanticNode, predicate: (n: SemanticNode) => boolean): SemanticNode | undefined {
  if (predicate(root)) return root
  if (root.children) {
    for (const ch of root.children) {
      const hit = findDeepNode(ch, predicate)
      if (hit) return hit
    }
  }
  return undefined
}

/**
 * Layout internal computational graph for Attention (MHA / GQA / MQA / MLA / Vision Bidir / Cross-Attn)
 */
function layoutAttentionInternals(
  attnNode: SemanticNode,
  spec: ArchSpec,
  cx: number,
  topY: number,
  preset: DetailPreset,
  expandedIds: Set<string>,
  allNodes: Map<string, LayoutedNode>,
  width = 700
): { height: number; width: number; children: LayoutedNode[]; edges: DataflowEdge[] } {
  const children = attnNode.children || []
  const layoutedChildren: LayoutedNode[] = []
  const edges: DataflowEdge[] = []
  const isDeep = preset === 3 || children.some(c => expandedIds.has(c.id))
  const isMLA =
    attnNode.kind === 'attention' &&
    spec.attention?.kind === 'MLA' &&
    children.some(c => c.kind === 'mla_latent')

  function addNode(node: SemanticNode, nCx: number, nY: number, nW: number, nH: number): LayoutedNode {
    const ln = makeLayouted(
      {
        ...node,
        is_expandable: node.is_expandable && preset < 3 && !isMLA,
      },
      nCx,
      nY,
      nW,
      nH,
      expandedIds.has(node.id)
    )
    layoutedChildren.push(ln)
    allNodes.set(ln.id, ln)
    return ln
  }

  // 1. DeepSeek MLA layout
  if (isMLA) {
    const qaNode = children.find(c => c.id.endsWith('_qa'))
    const qaNormNode = children.find(c => c.id.endsWith('_qa_norm'))
    const qbNode = children.find(c => c.id.endsWith('_qb'))
    const kvaNode = children.find(c => c.id.endsWith('_kva'))
    const kvaNormNode = children.find(c => c.id.endsWith('_kva_norm'))
    const kvbNode = children.find(c => c.id.endsWith('_kvb'))
    const decRopeNode = children.find(c => c.kind === 'decoupled_rope')
    const scoresNode = children.find(c => c.kind === 'attn_scores')
    const softmaxNode = children.find(c => c.kind === 'softmax_op')
    const ctxNode = children.find(c => c.kind === 'attn_context')
    const oNode = children.find(c => c.kind === 'o_proj')

    let curY = topY + 14
    const oLn = oNode ? addNode(oNode, cx, curY, 630, 44) : undefined
    if (oLn) curY += 44 + 18

    const ctxLn = isDeep && ctxNode ? addNode(ctxNode, cx, curY, 540, 38) : undefined
    if (ctxLn) curY += 38 + 18

    const softmaxLn = isDeep && softmaxNode ? addNode(softmaxNode, cx, curY, 480, 38) : undefined
    if (softmaxLn) curY += 38 + 18

    const scoresLn = isDeep && scoresNode ? addNode(scoresNode, cx, curY, 480, 38) : undefined
    if (scoresLn) curY += 38 + 18

    const ropeLn = decRopeNode ? addNode(decRopeNode, cx, curY, 460, 38) : undefined
    if (ropeLn) curY += 38 + 18

    let qbLn: LayoutedNode | undefined
    let kvbLn: LayoutedNode | undefined
    if (qbNode || kvbNode) {
      if (qbNode) qbLn = addNode(qbNode, cx - 160, curY, 305, 44)
      if (kvbNode) kvbLn = addNode(kvbNode, cx + 160, curY, 305, 44)
      curY += 44 + 18
    }

    let qaNormLn: LayoutedNode | undefined
    let kvaNormLn: LayoutedNode | undefined
    if (qaNormNode || kvaNormNode) {
      if (qaNormNode) qaNormLn = addNode(qaNormNode, cx - 160, curY, 305, 38)
      if (kvaNormNode) kvaNormLn = addNode(kvaNormNode, cx + 160, curY, 305, 38)
      curY += 38 + 18
    }

    let qaLn: LayoutedNode | undefined
    let kvaLn: LayoutedNode | undefined
    if (qaNode || kvaNode) {
      if (qaNode) qaLn = addNode(qaNode, cx - 160, curY, 305, 44)
      if (kvaNode) kvaLn = addNode(kvaNode, cx + 160, curY, 305, 44)
      curY += 44 + 14
    }

    const height = curY - topY + 12

    if (qaLn && qaNormLn) edges.push({ fromId: qaLn.id, toId: qaNormLn.id, fromX: qaLn.cx, fromY: qaLn.topY, toX: qaNormLn.cx, toY: qaNormLn.bottomY })
    if (qaNormLn && qbLn) edges.push({ fromId: qaNormLn.id, toId: qbLn.id, fromX: qaNormLn.cx, fromY: qaNormLn.topY, toX: qbLn.cx, toY: qbLn.bottomY })
    else if (qaLn && qbLn) edges.push({ fromId: qaLn.id, toId: qbLn.id, fromX: qaLn.cx, fromY: qaLn.topY, toX: qbLn.cx, toY: qbLn.bottomY })

    if (kvaLn && kvaNormLn) edges.push({ fromId: kvaLn.id, toId: kvaNormLn.id, fromX: kvaLn.cx, fromY: kvaLn.topY, toX: kvaNormLn.cx, toY: kvaNormLn.bottomY })
    if (kvaNormLn && kvbLn) edges.push({ fromId: kvaNormLn.id, toId: kvbLn.id, fromX: kvaNormLn.cx, fromY: kvaNormLn.topY, toX: kvbLn.cx, toY: kvbLn.bottomY })

    if (qbLn && ropeLn) edges.push({ fromId: qbLn.id, toId: ropeLn.id, fromX: qbLn.cx, fromY: qbLn.topY, toX: ropeLn.cx - 80, toY: ropeLn.bottomY })
    if (kvbLn && ropeLn) edges.push({ fromId: kvbLn.id, toId: ropeLn.id, fromX: kvbLn.cx, fromY: kvbLn.topY, toX: ropeLn.cx + 80, toY: ropeLn.bottomY })

    const topSource = ropeLn ?? qbLn ?? kvbLn
    if (scoresLn && softmaxLn && ctxLn && oLn) {
      if (ropeLn) edges.push({ fromId: ropeLn.id, toId: scoresLn.id, fromX: ropeLn.cx, fromY: ropeLn.topY, toX: scoresLn.cx, toY: scoresLn.bottomY })
      edges.push({ fromId: scoresLn.id, toId: softmaxLn.id, fromX: scoresLn.cx, fromY: scoresLn.topY, toX: softmaxLn.cx, toY: softmaxLn.bottomY })
      edges.push({ fromId: softmaxLn.id, toId: ctxLn.id, fromX: softmaxLn.cx, fromY: softmaxLn.topY, toX: ctxLn.cx, toY: ctxLn.bottomY })
      edges.push({ fromId: ctxLn.id, toId: oLn.id, fromX: ctxLn.cx, fromY: ctxLn.topY, toX: oLn.cx, toY: oLn.bottomY })
    } else if (topSource && oLn) {
      edges.push({ fromId: topSource.id, toId: oLn.id, fromX: topSource.cx, fromY: topSource.topY, toX: oLn.cx, toY: oLn.bottomY })
    }

    return { height, width, children: layoutedChildren, edges }
  }

  if (children[0]?.kind === 'attention_internals') {
    let next: LayoutedNode | undefined
    for (const node of [...children].reverse()) {
      const current = addNode(node, cx, topY + 16 + layoutedChildren.length * 68, Math.min(590, width - 32), 48)
      if (next) edges.push({ fromId: current.id, toId: next.id, fromX: cx, fromY: current.topY, toX: cx, toY: next.bottomY })
      next = current
    }
    return { height: children.length * 68 + 16, width, children: layoutedChildren, edges }
  }

  // 2. Standard / Fused QKV / Vision / Cross-Attention
  const qkvNode = children.find(c => c.kind === 'qkv_fused' || c.kind === 'vision_qkv_fused')
  const qNode = children.find(c => c.kind === 'q_proj')
  const kNode = children.find(c => c.kind === 'k_proj')
  const vNode = children.find(c => c.kind === 'v_proj')
  const oNode = children.find(c => c.kind === 'o_proj')
  const crossGateNode = children.find(c => c.kind === 'cross_gate')
  const ropeNode = children.find(c => c.kind === 'rope_op' || c.kind === 'mrope_op' || c.kind === 'rope_2d_op')
  const qkNormNode = children.find(c => c.kind === 'qk_norm')
  const scoresNode = children.find(c => c.kind === 'attn_scores')
  const softmaxNode = children.find(c => c.kind === 'softmax_op' || c.kind === 'softmax_bidir_op')
  const ctxNode = children.find(c => c.kind === 'attn_context')

  let curY = topY + 14
  const gateLn = crossGateNode ? addNode(crossGateNode, cx, curY, 420, 38) : undefined
  if (gateLn) curY += 38 + 18

  const oLn = oNode ? addNode(oNode, cx, curY, 630, 46) : undefined
  if (oLn) curY += 46 + (isDeep ? 22 : 36)

  const ctxLn = isDeep && ctxNode ? addNode(ctxNode, cx, curY, 540, 40) : undefined
  if (ctxLn) curY += 40 + 18

  const softmaxLn = isDeep && softmaxNode ? addNode(softmaxNode, cx - 105, curY, 420, 40) : undefined
  if (softmaxLn) curY += 40 + 18

  const scoresLn = isDeep && scoresNode ? addNode(scoresNode, cx - 105, curY, 420, 40) : undefined
  if (scoresLn) curY += 40 + 18

  // Both RoPE and QK-Norm render sequentially (RoPE above QK-Norm, because QK-Norm precedes RoPE!)
  const ropeLn = ropeNode ? addNode(ropeNode, cx - 105, curY, 415, 40) : undefined
  if (ropeLn) curY += 40 + (isDeep ? 22 : 30)

  const qkNormLn = qkNormNode ? addNode(qkNormNode, cx - 105, curY, 415, 40) : undefined
  if (qkNormLn) curY += 40 + (isDeep ? 22 : 32)

  let qLn: LayoutedNode | undefined
  let kLn: LayoutedNode | undefined
  let vLn: LayoutedNode | undefined
  let qkvLn: LayoutedNode | undefined

  if (qkvNode) {
    qkvLn = addNode(qkvNode, cx, curY, 630, 48)
  } else {
    qLn = qNode ? addNode(qNode, cx - 212, curY, 204, 48) : undefined
    kLn = kNode ? addNode(kNode, cx, curY, 204, 48) : undefined
    vLn = vNode ? addNode(vNode, cx + 212, curY, 204, 48) : undefined
  }

  const bottomEdge = qkvLn?.bottomY ?? qLn?.bottomY ?? curY + 48
  const height = bottomEdge - topY + 16

  // Edges from Q/K/V (or Fused QKV) up to QK-Norm -> RoPE -> Scores/O_proj
  const qkTarget = qkNormLn ?? ropeLn ?? scoresLn ?? oLn
  const vTarget = ctxLn ?? oLn

  if (qkvLn) {
    if (qkTarget) {
      edges.push({ fromId: qkvLn.id, toId: qkTarget.id, fromX: qkvLn.cx - 120, fromY: qkvLn.topY, toX: qkTarget.cx - 40, toY: qkTarget.bottomY, label: 'Q, K' })
    }
    if (vTarget) {
      edges.push({ fromId: qkvLn.id, toId: vTarget.id, fromX: qkvLn.cx + 212, fromY: qkvLn.topY, toX: vTarget.cx + 212, toY: vTarget.bottomY, label: 'V' })
    }
  } else {
    if (qLn && qkTarget) {
      edges.push({ fromId: qLn.id, toId: qkTarget.id, fromX: qLn.cx, fromY: qLn.topY, toX: qkTarget.cx - 80, toY: qkTarget.bottomY, label: 'Q' })
    }
    if (kLn && qkTarget) {
      edges.push({ fromId: kLn.id, toId: qkTarget.id, fromX: kLn.cx, fromY: kLn.topY, toX: qkTarget.cx + 80, toY: qkTarget.bottomY, label: 'K' })
    }
    if (vLn && vTarget) {
      edges.push({ fromId: vLn.id, toId: vTarget.id, fromX: vLn.cx, fromY: vLn.topY, toX: vTarget.cx + 212, toY: vTarget.bottomY, label: 'V' })
    }
  }

  if (qkNormLn && ropeLn) {
    edges.push({ fromId: qkNormLn.id, toId: ropeLn.id, fromX: qkNormLn.cx, fromY: qkNormLn.topY, toX: ropeLn.cx, toY: ropeLn.bottomY, label: 'Normalized Q, K' })
  }

  const postPosNode = ropeLn ?? qkNormLn
  if (isDeep && scoresLn && softmaxLn && ctxLn && oLn) {
    if (postPosNode) {
      edges.push({ fromId: postPosNode.id, toId: scoresLn.id, fromX: postPosNode.cx, fromY: postPosNode.topY, toX: scoresLn.cx, toY: scoresLn.bottomY })
    }
    edges.push({ fromId: scoresLn.id, toId: softmaxLn.id, fromX: scoresLn.cx, fromY: scoresLn.topY, toX: softmaxLn.cx, toY: softmaxLn.bottomY })
    edges.push({ fromId: softmaxLn.id, toId: ctxLn.id, fromX: softmaxLn.cx, fromY: softmaxLn.topY, toX: softmaxLn.cx, toY: ctxLn.bottomY })
    edges.push({ fromId: ctxLn.id, toId: oLn.id, fromX: ctxLn.cx, fromY: ctxLn.topY, toX: oLn.cx, toY: oLn.bottomY })
  } else if (postPosNode && oLn) {
    edges.push({ fromId: postPosNode.id, toId: oLn.id, fromX: postPosNode.cx, fromY: postPosNode.topY, toX: postPosNode.cx, toY: oLn.bottomY, label: 'Attn Matrix' })
  }

  if (oLn && gateLn) {
    edges.push({ fromId: oLn.id, toId: gateLn.id, fromX: oLn.cx, fromY: oLn.topY, toX: gateLn.cx, toY: gateLn.bottomY })
  }

  return { height, width, children: layoutedChildren, edges }
}

/**
 * Layout internal computational graph for FFN (MoE | Fused Gate-Up | SwiGLU | 2-Layer MLP)
 */
function layoutFfnInternals(
  ffnNode: SemanticNode,
  _spec: ArchSpec,
  cx: number,
  topY: number,
  preset: DetailPreset,
  expandedIds: Set<string>,
  allNodes: Map<string, LayoutedNode>,
  width = 700
): { height: number; width: number; children: LayoutedNode[]; edges: DataflowEdge[] } {
  const children = ffnNode.children || []
  const layoutedChildren: LayoutedNode[] = []
  const edges: DataflowEdge[] = []
  const isDeep = preset === 3 || children.some(c => expandedIds.has(c.id))
  const isMoeBlock = ffnNode.kind === 'moe'

  function addNode(node: SemanticNode, nCx: number, nY: number, nW: number, nH: number): LayoutedNode {
    const ln = makeLayouted(
      {
        ...node,
        is_expandable: node.is_expandable && preset < 3 && !isMoeBlock,
      },
      nCx,
      nY,
      nW,
      nH,
      expandedIds.has(node.id)
    )
    layoutedChildren.push(ln)
    allNodes.set(ln.id, ln)
    return ln
  }

  if (isMoeBlock) {
    const routerNode = children.find(c => c.kind === 'moe_router')
    const expNode = children.find(c => c.kind === 'moe_expert_group')
    const sharedNode = children.find(c => c.kind === 'moe_shared')

    let curY = topY + 14
    const expLn = expNode ? addNode(expNode, cx, curY, 630, 50) : undefined
    if (expLn) curY += 50 + 22
    const sharedLn = sharedNode ? addNode(sharedNode, cx, curY, 630, 44) : undefined
    if (sharedLn) curY += 44 + 22
    const routerLn = routerNode ? addNode(routerNode, cx, curY, 630, 44) : undefined
    if (routerLn) curY += 44 + 16
    const height = curY - topY + 14

    if (routerLn && expLn) {
      edges.push({
        fromId: routerLn.id,
        toId: expLn.id,
        fromX: routerLn.cx,
        fromY: routerLn.topY,
        toX: expLn.cx,
        toY: expLn.bottomY,
        label: 'Routing Probabilities',
      })
    }

    return { height, width, children: layoutedChildren, edges }
  }

  // Standard 2-Layer MLP (GPT-2, ViT, CLIP, SigLIP)
  const fc1Node = children.find(c => c.kind === 'fc1')
  const fc2Node = children.find(c => c.kind === 'fc2')
  const actNode = children.find(c => c.kind === 'act_op')

  if (fc1Node && fc2Node) {
    let curY = topY + 16
    const fc2Ln = addNode(fc2Node, cx, curY, 630, 48)
    curY += 48 + 24
    const actLn = isDeep && actNode ? addNode(actNode, cx, curY, 440, 40) : undefined
    if (actLn) curY += 40 + 24
    const fc1Ln = addNode(fc1Node, cx, curY, 630, 48)
    const height = fc1Ln.bottomY - topY + 16

    if (actLn) {
      edges.push({ fromId: fc1Ln.id, toId: actLn.id, fromX: fc1Ln.cx, fromY: fc1Ln.topY, toX: actLn.cx, toY: actLn.bottomY })
      edges.push({ fromId: actLn.id, toId: fc2Ln.id, fromX: actLn.cx, fromY: actLn.topY, toX: fc2Ln.cx, toY: fc2Ln.bottomY })
    } else {
      edges.push({ fromId: fc1Ln.id, toId: fc2Ln.id, fromX: fc1Ln.cx, fromY: fc1Ln.topY, toX: fc2Ln.cx, toY: fc2Ln.bottomY })
    }
    return { height, width, children: layoutedChildren, edges }
  }

  // Fused Gate-Up (Phi-3/4)
  const fusedGateUpNode = children.find(c => c.kind === 'gate_up_fused')
  const downNode = children.find(c => c.kind === 'down_proj')
  const hadamardNode = children.find(c => c.kind === 'hadamard_op')

  if (fusedGateUpNode) {
    let curY = topY + 16
    const downLn = downNode ? addNode(downNode, cx, curY, 630, 48) : undefined
    if (downLn) curY += 48 + 22
    const hadLn = isDeep && hadamardNode ? addNode(hadamardNode, cx, curY, 440, 40) : undefined
    if (hadLn) curY += 40 + 22
    const fusedLn = addNode(fusedGateUpNode, cx, curY, 630, 48)
    const height = fusedLn.bottomY - topY + 16

    if (hadLn && downLn) {
      edges.push({ fromId: fusedLn.id, toId: hadLn.id, fromX: fusedLn.cx, fromY: fusedLn.topY, toX: hadLn.cx, toY: hadLn.bottomY })
      edges.push({ fromId: hadLn.id, toId: downLn.id, fromX: hadLn.cx, fromY: hadLn.topY, toX: downLn.cx, toY: downLn.bottomY })
    } else if (downLn) {
      edges.push({ fromId: fusedLn.id, toId: downLn.id, fromX: fusedLn.cx, fromY: fusedLn.topY, toX: downLn.cx, toY: downLn.bottomY })
    }
    return { height, width, children: layoutedChildren, edges }
  }

  // Gated SwiGLU / GeGLU FFN
  const gateNode = children.find(c => c.kind === 'gate_proj')
  const upNode = children.find(c => c.kind === 'up_proj')

  if (!isDeep) {
    let curY = topY + 16
    const downLn = downNode ? addNode(downNode, cx, curY, 630, 48) : undefined
    if (downLn) curY += 48 + 44
    const gateLn = gateNode ? addNode(gateNode, cx - 160, curY, 305, 48) : undefined
    const upLn = upNode ? addNode(upNode, cx + 160, curY, 305, 48) : undefined
    const height = (gateLn?.bottomY || curY + 48) - topY + 16

    if (gateLn && downLn) {
      edges.push({ fromId: gateLn.id, toId: downLn.id, fromX: gateLn.cx, fromY: gateLn.topY, toX: downLn.cx - 100, toY: downLn.bottomY, label: 'Gate' })
    }
    if (upLn && downLn) {
      edges.push({ fromId: upLn.id, toId: downLn.id, fromX: upLn.cx, fromY: upLn.topY, toX: downLn.cx + 100, toY: downLn.bottomY, label: 'Up' })
    }
    return { height, width, children: layoutedChildren, edges }
  }

  let curY = topY + 16
  const downLn = downNode ? addNode(downNode, cx, curY, 630, 46) : undefined
  if (downLn) curY += 46 + 22
  const hadamardLn = hadamardNode ? addNode(hadamardNode, cx, curY, 340, 38) : undefined
  if (hadamardLn) curY += 38 + 20
  const actLn = actNode ? addNode(actNode, cx - 160, curY, 305, 40) : undefined
  const upLn = upNode ? addNode(upNode, cx + 160, curY, 305, 48) : undefined
  curY += 40 + 20
  const gateLn = gateNode ? addNode(gateNode, cx - 160, curY, 305, 48) : undefined
  const height = (gateLn?.bottomY || curY + 48) - topY + 16

  if (gateLn && actLn) edges.push({ fromId: gateLn.id, toId: actLn.id, fromX: gateLn.cx, fromY: gateLn.topY, toX: actLn.cx, toY: actLn.bottomY })
  if (actLn && hadamardLn) edges.push({ fromId: actLn.id, toId: hadamardLn.id, fromX: actLn.cx, fromY: actLn.topY, toX: hadamardLn.cx - 80, toY: hadamardLn.bottomY })
  if (upLn && hadamardLn) edges.push({ fromId: upLn.id, toId: hadamardLn.id, fromX: upLn.cx, fromY: upLn.topY, toX: hadamardLn.cx + 80, toY: hadamardLn.bottomY })
  if (hadamardLn && downLn) edges.push({ fromId: hadamardLn.id, toId: downLn.id, fromX: hadamardLn.cx, fromY: hadamardLn.topY, toX: downLn.cx, toY: downLn.bottomY })

  return { height, width, children: layoutedChildren, edges }
}

/**
 * Layout internal computational graph for Multimodal Projector / Merger
 */
function layoutProjectorInternals(
  projNode: SemanticNode,
  cx: number,
  topY: number,
  preset: DetailPreset,
  allNodes: Map<string, LayoutedNode>,
  width = 700
): { height: number; width: number; children: LayoutedNode[]; edges: DataflowEdge[] } {
  const rawChildren = projNode.children || []
  const filtered = preset === 3 ? rawChildren : rawChildren.filter(c => c.kind !== 'act_op')
  // Bottom-to-top in flow order (last child at top, first child at bottom)
  const ordered = filtered.slice().reverse()
  const layoutedChildren: LayoutedNode[] = []
  const edges: DataflowEdge[] = []

  let curY = topY + 16
  for (const ch of ordered) {
    const ln = makeLayouted(ch, cx, curY, 610, 44, false)
    layoutedChildren.push(ln)
    allNodes.set(ln.id, ln)
    curY += 44 + 20
  }

  for (let i = layoutedChildren.length - 1; i > 0; i--) {
    const from = layoutedChildren[i]
    const to = layoutedChildren[i - 1]
    edges.push({
      fromId: from.id,
      toId: to.id,
      fromX: from.cx,
      fromY: from.topY,
      toX: to.cx,
      toY: to.bottomY,
    })
  }

  const height = Math.max(90, curY - topY)
  return { height, width, children: layoutedChildren, edges }
}

/**
 * Shared helper: lay out a repeated transformer block's inner nodes bottom-to-top,
 * supporting Pre-LN, Post-LN, Sandwich 4-norm, Parallel, LayerScale, and Cross-Attention.
 */
function layoutBlockStack(opts: {
  childrenList: SemanticNode[]
  cx: number
  blkTop: number
  blkW: number
  normMode: ArchSpec['norm_mode']
  allNodes: Map<string, LayoutedNode>
  state: WorkspaceState
  isVisionBlock?: boolean
}): {
  blkBot: number
  layoutedChildren: LayoutedNode[]
  residualRails: DiagramLayout['residualRails']
  spineEdges: DataflowEdge[]
  attnLayouted?: LayoutedNode
  ffnLayouted?: LayoutedNode
} {
  const { childrenList, cx, blkTop, blkW, normMode, allNodes, state, isVisionBlock } = opts
  const { preset, expandedIds, collapsedIds, activeStage } = state
  const railX = cx + blkW / 2 - 42

  const byKind = (k: SemanticNode['kind']) => childrenList.find(c => c.kind === k)
  const norm1 = byKind(isVisionBlock ? 'vision_norm_1' : 'norm_1')
  const attn = childrenList.find(
    c => c.kind === 'attention' || c.kind === 'vision_attention' || c.kind === 'cross_attention'
  )
  const ls1 = childrenList.find(c => c.kind === 'vision_layerscale' && c.id.endsWith('_ls1'))
  const postAttnNorm = byKind('post_attn_norm')
  const res1 = byKind('residual_add_1')
  const norm2 = byKind(isVisionBlock ? 'vision_norm_2' : 'norm_2')
  const ffn = childrenList.find(
    c => c.kind === 'ffn' || c.kind === 'moe' || c.kind === 'vision_ffn'
  )
  const ls2 = childrenList.find(c => c.kind === 'vision_layerscale' && c.id.endsWith('_ls2'))
  const postFfnNorm = byKind('post_ffn_norm')
  const res2 = byKind('residual_add_2')

  // Order from TOP to BOTTOM inside the block container (opposite of forward flow)
  const orderedTopToBottom: SemanticNode[] = []
  if (normMode === 'sandwich') {
    if (res2) orderedTopToBottom.push(res2)
    if (postFfnNorm) orderedTopToBottom.push(postFfnNorm)
    if (ffn) orderedTopToBottom.push(ffn)
    if (norm2) orderedTopToBottom.push(norm2)
    if (res1) orderedTopToBottom.push(res1)
    if (postAttnNorm) orderedTopToBottom.push(postAttnNorm)
    if (attn) orderedTopToBottom.push(attn)
    if (norm1) orderedTopToBottom.push(norm1)
  } else if (normMode === 'post') {
    if (res2) orderedTopToBottom.push(res2)
    if (norm2) orderedTopToBottom.push(norm2)
    if (ffn) orderedTopToBottom.push(ffn)
    if (res1) orderedTopToBottom.push(res1)
    if (norm1) orderedTopToBottom.push(norm1)
    if (attn) orderedTopToBottom.push(attn)
  } else if (normMode === 'parallel') {
    if (res2) orderedTopToBottom.push(res2)
    if (ffn) orderedTopToBottom.push(ffn)
    if (attn) orderedTopToBottom.push(attn)
    if (norm1) orderedTopToBottom.push(norm1)
  } else {
    if (res2) orderedTopToBottom.push(res2)
    if (ls2) orderedTopToBottom.push(ls2)
    if (ffn) orderedTopToBottom.push(ffn)
    if (norm2) orderedTopToBottom.push(norm2)
    if (res1) orderedTopToBottom.push(res1)
    if (ls1) orderedTopToBottom.push(ls1)
    if (attn) orderedTopToBottom.push(attn)
    if (norm1) orderedTopToBottom.push(norm1)
  }

  const table = byKind('ngram_table')
  const update = byKind('ple_update')
  if (table && update) orderedTopToBottom.push(update, table)
  let y = blkTop + 34
  const layoutedChildren: LayoutedNode[] = []
  let attnLayouted: LayoutedNode | undefined
  let ffnLayouted: LayoutedNode | undefined
  let res1Layouted: LayoutedNode | undefined
  let res2Layouted: LayoutedNode | undefined

  const maxPillW = Math.min(310, blkW - 80)

  for (const node of orderedTopToBottom) {
    const isRes = node.kind === 'residual_add_1' || node.kind === 'residual_add_2'
    const isAttn = node.kind === 'attention' || node.kind === 'vision_attention' || node.kind === 'cross_attention'
    const isFfn = node.kind === 'ffn' || node.kind === 'moe' || node.kind === 'vision_ffn'
    const isLs = node.kind === 'vision_layerscale'
    const w = isRes ? 30 : isAttn ? maxPillW : isLs ? 190 : Math.min(250, blkW - 100)
    const h = isRes ? 30 : isAttn ? (blkW < 420 ? 86 : 96) : isLs ? 34 : 46

    const expanded = isNodeExpanded(node.id, node.kind, preset, expandedIds, collapsedIds, activeStage)
    // Keep the hashed lookup beside the main stream. Both feed the gated injection.
    const ln = node.kind === 'ngram_table'
      ? makeLayouted(node, cx - 112, y, 184, h, false)
      : makeLayouted(node, cx, y, w, h, expanded, isAttn || isFfn ? [] : undefined)
    layoutedChildren.push(ln)
    allNodes.set(ln.id, ln)

    if (isAttn) attnLayouted = ln
    if (isFfn) ffnLayouted = ln
    if (node.kind === 'residual_add_1') res1Layouted = ln
    if (node.kind === 'residual_add_2') res2Layouted = ln

    y += h + (isRes ? 28 : 26)
  }

  const blkBot = y + 4

  // Vertical spine edges (bottom -> top)
  const spineEdges: DataflowEdge[] = []
  for (let i = layoutedChildren.length - 1; i > 0; i--) {
    const from = layoutedChildren[i]
    const to = layoutedChildren[i - 1]
    spineEdges.push({
      fromId: from.id,
      toId: to.id,
      fromX: from.cx,
      fromY: from.topY,
      toX: from.kind === 'ngram_table' ? to.cx - 82 : to.cx,
      toY: to.bottomY + (to.kind.startsWith('residual_add') ? 2 : 3),
    })
  }

  // Residual bypass rails
  const residualRails: DiagramLayout['residualRails'] = []
  const lastNode = layoutedChildren[layoutedChildren.length - 1]
  if (lastNode && res1Layouted) {
    residualRails.push({
      startCx: cx,
      startY: (update ? allNodes.get(update.id)!.topY - 13 : lastNode.bottomY + 14),
      railX,
      endY: res1Layouted.topY + 15,
      endCx: cx + 17,
    })
  }
  if (res1Layouted && res2Layouted) {
    residualRails.push({
      startCx: cx,
      startY: res1Layouted.topY - 12,
      railX,
      endY: res2Layouted.topY + 15,
      endCx: cx + 17,
    })
  } else if (lastNode && res2Layouted && !res1Layouted) {
    residualRails.push({
      startCx: cx,
      startY: lastNode.bottomY + 14,
      railX,
      endY: res2Layouted.topY + 15,
      endCx: cx + 17,
    })
  }

  return { blkBot, layoutedChildren, residualRails, spineEdges, attnLayouted, ffnLayouted }
}

/**
 * Append a right-side MagnifiedInset stacked below any previous inset without overlap.
 */
function pushMagnifiedInset(opts: {
  insets: MagnifiedInset[]
  internalEdges: DataflowEdge[]
  allNodes: Map<string, LayoutedNode>
  spec: ArchSpec
  preset: DetailPreset
  expandedIds: Set<string>
  insetX: number
  insetW: number
  initialTopY: number
  sourceNode: LayoutedNode
  sourceSemantic: SemanticNode
  sourceRightX: number
  kind: MagnifiedInset['kind']
  id: string
  title: string
}): void {
  const {
    insets,
    internalEdges,
    allNodes,
    spec,
    preset,
    expandedIds,
    insetX,
    insetW,
    initialTopY,
    sourceNode,
    sourceSemantic,
    sourceRightX,
    kind,
    id,
    title,
  } = opts
  const prev = insets[insets.length - 1]
  const insetTopY = prev ? prev.y + prev.height + 32 : initialTopY
  const insetCx = insetX + insetW / 2

  let res: { height: number; width: number; children: LayoutedNode[]; edges: DataflowEdge[] }
  if (kind === 'attention' || kind === 'vision_attention' || kind === 'cross_attention') {
    res = layoutAttentionInternals(sourceSemantic, spec, insetCx, insetTopY + 36, preset, expandedIds, allNodes, insetW)
  } else if (kind === 'projector') {
    res = layoutProjectorInternals(sourceSemantic, insetCx, insetTopY + 36, preset, allNodes, insetW)
  } else {
    res = layoutFfnInternals(sourceSemantic, spec, insetCx, insetTopY + 36, preset, expandedIds, allNodes, insetW)
  }

  const insetH = res.height + 44
  insets.push({
    id,
    kind,
    title,
    sourceNodeId: sourceNode.id,
    sourceX: sourceRightX,
    sourceTopY: sourceNode.topY,
    sourceBottomY: sourceNode.bottomY,
    x: insetX,
    y: insetTopY,
    width: insetW,
    height: insetH,
    children: res.children,
    edges: res.edges,
  })
  internalEdges.push(...res.edges)
}

/**
 * Pure Vision Encoder Layout (Preset 1, 2, 3)
 */
function computePureVisionLayout(root: SemanticNode, spec: ArchSpec, state: WorkspaceState): DiagramLayout {
  const allNodes = new Map<string, LayoutedNode>()
  const v = spec.vision!
  const cx = TCX
  const blkW = BLK_W
  const outerW = OUTER_W
  const blkX = cx - blkW / 2
  const outerX = cx - outerW / 2

  const children = root.children || []
  const headNode = children.find(c => c.kind === 'vision_head')
  const postNormNode = children.find(c => c.kind === 'vision_post_norm')
  const visContainer = children.find(c => c.kind === 'vision_layers_container')
  const visBlock = visContainer?.children?.[0]
  const preNormNode = children.find(c => c.kind === 'vision_pre_norm')
  const posEmbedNode = children.find(c => c.kind === 'vision_pos_embed')
  const clsRegNode = children.find(c => c.kind === 'vision_cls_reg')
  const patchEmbedNode = children.find(c => c.kind === 'patch_embed')
  const imageInputNode = children.find(c => c.kind === 'image_input')

  const rootNodes: LayoutedNode[] = []
  const spineEdges: DataflowEdge[] = []
  let y = 200

  let headLn: LayoutedNode | undefined
  if (headNode) {
    headLn = makeLayouted(headNode, cx, y, 330, 52)
    rootNodes.push(headLn)
    allNodes.set(headLn.id, headLn)
    y += 52 + 34
  }

  let postNormLn: LayoutedNode | undefined
  if (postNormNode) {
    postNormLn = makeLayouted(postNormNode, cx, y, 270, 48)
    rootNodes.push(postNormLn)
    allNodes.set(postNormLn.id, postNormLn)
    y += 48 + 38
  }

  const blkTop = y
  const stackRes = layoutBlockStack({
    childrenList: visBlock?.children || [],
    cx,
    blkTop,
    blkW,
    normMode: 'pre',
    allNodes,
    state,
    isVisionBlock: true,
  })
  rootNodes.push(...stackRes.layoutedChildren)
  spineEdges.push(...stackRes.spineEdges)
  y = stackRes.blkBot + 38

  // Connect top of block to post-norm / head
  const blockTopNode = stackRes.layoutedChildren[0]
  if (blockTopNode && postNormLn) {
    spineEdges.push({ fromId: blockTopNode.id, toId: postNormLn.id, fromX: cx, fromY: blockTopNode.topY - 12, toX: cx, toY: postNormLn.bottomY + 3 })
  } else if (blockTopNode && headLn) {
    spineEdges.push({ fromId: blockTopNode.id, toId: headLn.id, fromX: cx, fromY: blockTopNode.topY - 12, toX: cx, toY: headLn.bottomY + 3 })
  }
  if (postNormLn && headLn) {
    spineEdges.push({ fromId: postNormLn.id, toId: headLn.id, fromX: cx, fromY: postNormLn.topY, toX: cx, toY: headLn.bottomY + 3 })
  }

  const lowerSpineNodes: LayoutedNode[] = []
  for (const n of [preNormNode, posEmbedNode, clsRegNode, patchEmbedNode]) {
    if (!n) continue
    const w = n.kind === 'patch_embed' ? 320 : 280
    const ln = makeLayouted(n, cx, y, w, 48)
    rootNodes.push(ln)
    lowerSpineNodes.push(ln)
    allNodes.set(ln.id, ln)
    y += 48 + 30
  }

  const outerTop = (headLn ? headLn.topY : postNormLn ? postNormLn.topY : blkTop) - 34
  const outerBot = y + 12

  // Image input outside bottom of outer container
  const imgY = outerBot + 42
  let imgLn: LayoutedNode | undefined
  if (imageInputNode) {
    imgLn = makeLayouted(imageInputNode, cx, imgY, 270, 50)
    rootNodes.push(imgLn)
    allNodes.set(imgLn.id, imgLn)
  }

  // Connect lower spine bottom-to-top
  const blockBotNode = stackRes.layoutedChildren[stackRes.layoutedChildren.length - 1]
  if (lowerSpineNodes.length > 0 && blockBotNode) {
    spineEdges.push({
      fromId: lowerSpineNodes[0].id,
      toId: blockBotNode.id,
      fromX: cx,
      fromY: lowerSpineNodes[0].topY,
      toX: cx,
      toY: blockBotNode.bottomY + 3,
    })
  }
  for (let i = 0; i < lowerSpineNodes.length - 1; i++) {
    spineEdges.push({
      fromId: lowerSpineNodes[i + 1].id,
      toId: lowerSpineNodes[i].id,
      fromX: cx,
      fromY: lowerSpineNodes[i + 1].topY,
      toX: cx,
      toY: lowerSpineNodes[i].bottomY + 3,
    })
  }
  if (imgLn && lowerSpineNodes.length > 0) {
    const bottomPatch = lowerSpineNodes[lowerSpineNodes.length - 1]
    spineEdges.push({ fromId: imgLn.id, toId: bottomPatch.id, fromX: cx, fromY: imgLn.topY, toX: cx, toY: bottomPatch.bottomY + 3 })
  }

  // Magnified Insets for Vision Attention & Vision FFN
  const magnifiedInsets: MagnifiedInset[] = []
  const internalEdges: DataflowEdge[] = []
  const insetX = 840
  const insetW = 700
  const visAttnSemantic = visBlock?.children?.find(c => c.kind === 'vision_attention')
  const visFfnSemantic = visBlock?.children?.find(c => c.kind === 'vision_ffn')

  if (stackRes.ffnLayouted?.isExpanded && visFfnSemantic) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: 220,
      sourceNode: stackRes.ffnLayouted,
      sourceSemantic: visFfnSemantic,
      sourceRightX: blkX + blkW,
      kind: 'vision_ffn',
      id: 'vision_ffn_inset',
      title: `▲ ${visFfnSemantic.label} (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  if (stackRes.attnLayouted?.isExpanded && visAttnSemantic) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: 500,
      sourceNode: stackRes.attnLayouted,
      sourceSemantic: visAttnSemantic,
      sourceRightX: blkX + blkW,
      kind: 'vision_attention',
      id: 'vision_attn_inset',
      title: `▲ ${visAttnSemantic.label} (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  const callouts: DiagramLayout['callouts'] = []
  const patchLn = lowerSpineNodes.find(n => n.kind === 'patch_embed')
  if (patchLn) {
    const pStr = v.patch_size ? `${v.patch_size}×${v.patch_size}` : 'conv'
    const tokLine = v.num_vision_tokens != null ? `${v.num_vision_tokens} tokens` : 'dynamic tokens'
    callouts.push({
      x: 18,
      y: patchLn.y + 18,
      lines: [
        [['Patch ', ''], [pStr, 'accent']],
        [[tokLine, 'accent'], [' · D_v=', ''], [String(v.hidden_size), 'accent']],
      ],
      targetX: patchLn.leftX,
      targetY: patchLn.y + 24,
    })
  }
  if (stackRes.attnLayouted) {
    const attnCalloutLines: [string, string][][] = [
      [[`${v.attention.num_heads} `, 'accent'], ['heads · Bidirectional', '']],
      [['All-to-all patch attention', 'accent']],
    ]
    if (v.attention.window_size) {
      attnCalloutLines.push([['Window ', ''], [`${v.attention.window_size}px`, 'accent']])
    }
    callouts.push({
      x: magnifiedInsets.length > 0 ? 18 : cx + 310,
      y: stackRes.attnLayouted.y + 28,
      lines: attnCalloutLines,
      targetX: magnifiedInsets.length > 0 ? blkX : stackRes.attnLayouted.rightX,
      targetY: stackRes.attnLayouted.y + 44,
    })
  }

  const hasMagnified = magnifiedInsets.length > 0
  const maxInsetBot = magnifiedInsets.reduce((m, mi) => Math.max(m, mi.y + mi.height), 0)
  const totalWidth = hasMagnified ? 1600 : 1080
  const totalHeight = Math.max(imgY + 150, maxInsetBot + 90)

  return {
    width: totalWidth,
    height: totalHeight,
    viewBox: `0 0 ${totalWidth} ${totalHeight}`,
    modality: 'vision',
    rootNodes,
    allNodes,
    residualRails: stackRes.residualRails,
    spineEdges,
    internalEdges,
    magnifiedInsets,
    callouts,
    visionOuterContainer: {
      x: outerX,
      y: outerTop,
      w: outerW,
      h: outerBot - outerTop,
      label: 'Vision Transformer Encoder',
    },
    visionRepeatedBlockContainer: {
      x: blkX,
      y: blkTop,
      w: blkW,
      h: stackRes.blkBot - blkTop,
      numLayers: v.num_layers,
      label: `${v.num_layers} × Vision Encoder blocks (Bidirectional)`,
    },
  }
}

/**
 * Multimodal VLM Layout (Token-Fusion Dual Towers & Cross-Attention Side Tower)
 */
function computeVlmLayout(root: SemanticNode, spec: ArchSpec, state: WorkspaceState): DiagramLayout {
  const allNodes = new Map<string, LayoutedNode>()
  const v = spec.vision!
  const fusion = spec.fusion!
  const isCrossAttn = fusion.strategy === 'cross_attention'
  const children = root.children || []

  const headNode = children.find(c => c.kind === 'lm_head')
  const finNormNode = children.find(c => c.kind === 'final_norm')
  const llmLayersContainer = children.find(c => c.kind === 'layers_container')
  const llmBlock = llmLayersContainer?.children?.[0]
  const mmFusionNode = children.find(c => c.kind === 'mm_fusion')
  const embNode = children.find(c => c.kind === 'embedding')
  const projNode = children.find(c => c.kind === 'projector')
  const visPostNormNode = children.find(c => c.kind === 'vision_post_norm')
  const visGlobalContainer = children.find(c => c.kind === 'vision_global_layers_container')
  const visContainer = children.find(c => c.kind === 'vision_layers_container')
  const visBlock = visContainer?.children?.[0]
  const visPreNormNode = children.find(c => c.kind === 'vision_pre_norm')
  const visPosNode = children.find(c => c.kind === 'vision_pos_embed')
  const visClsNode = children.find(c => c.kind === 'vision_cls_reg')
  const patchNode = children.find(c => c.kind === 'patch_embed')
  const imgInputNode = children.find(c => c.kind === 'image_input')

  const rootNodes: LayoutedNode[] = []
  const spineEdges: DataflowEdge[] = []
  const residualRails: DiagramLayout['residualRails'] = []
  const magnifiedInsets: MagnifiedInset[] = []
  const internalEdges: DataflowEdge[] = []

  const llmCx = isCrossAttn ? 740 : 520
  const blkW = 460
  const blkX = llmCx - blkW / 2

  // 1. Upper LLM Decoder Tower (LM Head -> Final Norm -> Decoder Block)
  let y = 210
  const headLn = headNode ? makeLayouted(headNode, llmCx, y, 300, 50) : undefined
  if (headLn) {
    rootNodes.push(headLn)
    allNodes.set(headLn.id, headLn)
    y += 50 + 30
  }

  const finLn = finNormNode ? makeLayouted(finNormNode, llmCx, y, 260, 46) : undefined
  if (finLn) {
    rootNodes.push(finLn)
    allNodes.set(finLn.id, finLn)
    y += 46 + 34
  }
  if (finLn && headLn) {
    spineEdges.push({ fromId: finLn.id, toId: headLn.id, fromX: llmCx, fromY: finLn.topY, toX: llmCx, toY: headLn.bottomY + 3 })
  }

  const llmBlkTop = y
  const llmStack = layoutBlockStack({
    childrenList: llmBlock?.children || [],
    cx: llmCx,
    blkTop: llmBlkTop,
    blkW,
    normMode: spec.norm_mode,
    allNodes,
    state,
    isVisionBlock: false,
  })
  rootNodes.push(...llmStack.layoutedChildren)
  spineEdges.push(...llmStack.spineEdges)
  residualRails.push(...llmStack.residualRails)

  const llmTopNode = llmStack.layoutedChildren[0]
  if (llmTopNode && finLn) {
    spineEdges.push({ fromId: llmTopNode.id, toId: finLn.id, fromX: llmCx, fromY: llmTopNode.topY - 12, toX: llmCx, toY: finLn.bottomY + 3 })
  }

  const llmBotNode = llmStack.layoutedChildren.find(n => n.kind === 'ple_update') ?? llmStack.layoutedChildren[llmStack.layoutedChildren.length - 1]
  y = llmStack.blkBot + 42

  // 2. Lower Vision + Text Towers
  let visOuterBox: DiagramLayout['visionOuterContainer']
  let visBlockBox: DiagramLayout['visionRepeatedBlockContainer']
  let projLn: LayoutedNode | undefined
  let visAttnLn: LayoutedNode | undefined
  let visFfnLn: LayoutedNode | undefined

  if (isCrossAttn) {
    // Cross-Attention VLM (Llama-3.2-Vision): Text Embed directly under LLM, Vision Side Tower on Left
    const embLn = embNode ? makeLayouted(embNode, llmCx, y, 320, 50) : undefined
    if (embLn) {
      rootNodes.push(embLn)
      allNodes.set(embLn.id, embLn)
      if (llmBotNode) {
        spineEdges.push({ fromId: embLn.id, toId: llmBotNode.id, fromX: llmCx, fromY: embLn.topY, toX: llmCx, toY: llmBotNode.bottomY + 3 })
      }
      y += 50 + 50
    }
    const tokLn = makeLayouted(
      { id: 'tokens_io', kind: 'tokenized_text', label: 'Text Tokens', sublabel: '[B, S_text]', is_expandable: false, default_detail_level: 1 },
      llmCx,
      y,
      240,
      46
    )
    rootNodes.push(tokLn)
    allNodes.set(tokLn.id, tokLn)
    if (embLn) {
      spineEdges.push({ fromId: tokLn.id, toId: embLn.id, fromX: llmCx, fromY: tokLn.topY, toX: llmCx, toY: embLn.bottomY + 3 })
    }

    // Left Vision Tower at visCx = 250 (clear left brace margin & separation from LLM tower)
    const visCx = 250
    const visBlkW = 290
    let vy = llmBlkTop + 10

    if (projNode) {
      const exp = isNodeExpanded(projNode.id, projNode.kind, state.preset, state.expandedIds, state.collapsedIds, state.activeStage)
      projLn = makeLayouted(projNode, visCx, vy, 270, 50, exp)
      rootNodes.push(projLn)
      allNodes.set(projLn.id, projLn)
      vy += 50 + 26
    }
    let vPostLn: LayoutedNode | undefined
    if (visPostNormNode) {
      vPostLn = makeLayouted(visPostNormNode, visCx, vy, 240, 42)
      rootNodes.push(vPostLn)
      allNodes.set(vPostLn.id, vPostLn)
      vy += 42 + 24
      if (projLn) spineEdges.push({ fromId: vPostLn.id, toId: projLn.id, fromX: visCx, fromY: vPostLn.topY, toX: visCx, toY: projLn.bottomY + 3 })
    }
    let vGlobLn: LayoutedNode | undefined
    if (visGlobalContainer) {
      vGlobLn = makeLayouted(visGlobalContainer, visCx, vy, 280, 48)
      rootNodes.push(vGlobLn)
      allNodes.set(vGlobLn.id, vGlobLn)
      vy += 48 + 26
      const target = vPostLn ?? projLn
      if (target) spineEdges.push({ fromId: vGlobLn.id, toId: target.id, fromX: visCx, fromY: vGlobLn.topY, toX: visCx, toY: target.bottomY + 3 })
    }

    const vBlkTop = vy
    const vStack = layoutBlockStack({
      childrenList: visBlock?.children || [],
      cx: visCx,
      blkTop: vBlkTop,
      blkW: visBlkW,
      normMode: 'pre',
      allNodes,
      state,
      isVisionBlock: true,
    })
    rootNodes.push(...vStack.layoutedChildren)
    spineEdges.push(...vStack.spineEdges)
    residualRails.push(...vStack.residualRails)
    visAttnLn = vStack.attnLayouted
    visFfnLn = vStack.ffnLayouted
    vy = vStack.blkBot + 24

    const vTopNode = vStack.layoutedChildren[0]
    const vAbove = vGlobLn ?? vPostLn ?? projLn
    if (vTopNode && vAbove) {
      spineEdges.push({ fromId: vTopNode.id, toId: vAbove.id, fromX: visCx, fromY: vTopNode.topY - 10, toX: visCx, toY: vAbove.bottomY + 3 })
    }

    let prevVisNode: LayoutedNode | undefined = vStack.layoutedChildren[vStack.layoutedChildren.length - 1]
    for (const vn of [visPosNode, visClsNode, patchNode, imgInputNode]) {
      if (!vn) continue
      const ln = makeLayouted(vn, visCx, vy, 260, 44)
      rootNodes.push(ln)
      allNodes.set(ln.id, ln)
      if (prevVisNode) {
        spineEdges.push({ fromId: ln.id, toId: prevVisNode.id, fromX: visCx, fromY: ln.topY, toX: visCx, toY: prevVisNode.bottomY + 3 })
      }
      prevVisNode = ln
      vy += 44 + 24
    }

    // Horizontal Cross-Attention Bus from Projector to LLM Cross-Attention / Attention block
    if (projLn && llmStack.attnLayouted) {
      spineEdges.push({
        fromId: projLn.id,
        toId: llmStack.attnLayouted.id,
        fromX: projLn.rightX,
        fromY: projLn.y + projLn.height / 2,
        toX: llmStack.attnLayouted.leftX - 4,
        toY: llmStack.attnLayouted.y + llmStack.attnLayouted.height / 2,
        label: 'K_vis, V_vis (Cross-Attn Bus)',
        style: 'dashed',
      })
    }

    visBlockBox = {
      x: visCx - visBlkW / 2,
      y: vBlkTop,
      w: visBlkW,
      h: vStack.blkBot - vBlkTop,
      numLayers: v.num_layers,
      numGlobalLayers: v.num_global_layers,
      label: `${v.num_layers} × Local Vision (${v.num_global_layers}× Global)`,
    }
    visOuterBox = {
      x: visCx - visBlkW / 2 - 18,
      y: (projLn?.topY ?? vBlkTop) - 18,
      w: visBlkW + 36,
      h: (prevVisNode?.bottomY ?? vStack.blkBot) - ((projLn?.topY ?? vBlkTop) - 18) + 18,
      label: 'Vision Tower',
    }
  } else {
    // Token-Concat VLM (Qwen2.5-VL, LLaVA, Gemma 3, PaliGemma, Pixtral, InternVL)
    const fusionLn = mmFusionNode ? makeLayouted(mmFusionNode, llmCx, y, 450, 52) : undefined
    if (fusionLn) {
      rootNodes.push(fusionLn)
      allNodes.set(fusionLn.id, fusionLn)
      if (llmBotNode) {
        spineEdges.push({ fromId: fusionLn.id, toId: llmBotNode.id, fromX: llmCx, fromY: fusionLn.topY, toX: llmCx, toY: llmBotNode.bottomY + 3 })
      }
      y += 52 + 48
    }

    const visCx = 255
    const txtCx = 785
    const visBlkW = 340

    // Right Branch: Text Embed + Text Tokens
    const embLn = embNode ? makeLayouted(embNode, txtCx, y, 280, 50) : undefined
    if (embLn) {
      rootNodes.push(embLn)
      allNodes.set(embLn.id, embLn)
      if (fusionLn) {
        spineEdges.push({
          fromId: embLn.id,
          toId: fusionLn.id,
          fromX: embLn.cx,
          fromY: embLn.topY,
          toX: fusionLn.cx + 70,
          toY: fusionLn.bottomY + 3,
          label: 'Text [B, S_t, D]',
        })
      }
    }
    const tokLn = makeLayouted(
      { id: 'tokens_io', kind: 'tokenized_text', label: 'Text Tokens', sublabel: '[B, S_text]', is_expandable: false, default_detail_level: 1 },
      txtCx,
      y + 84,
      230,
      46
    )
    rootNodes.push(tokLn)
    allNodes.set(tokLn.id, tokLn)
    if (embLn) {
      spineEdges.push({ fromId: tokLn.id, toId: embLn.id, fromX: txtCx, fromY: tokLn.topY, toX: txtCx, toY: embLn.bottomY + 3 })
    }

    // Left Branch: Projector -> Vision Post-Norm -> Vision Encoder Block -> Patchify -> Image Input
    let vy = y
    if (projNode) {
      const exp = isNodeExpanded(projNode.id, projNode.kind, state.preset, state.expandedIds, state.collapsedIds, state.activeStage)
      projLn = makeLayouted(projNode, visCx, vy, 300, 50, exp)
      rootNodes.push(projLn)
      allNodes.set(projLn.id, projLn)
      if (fusionLn) {
        spineEdges.push({
          fromId: projLn.id,
          toId: fusionLn.id,
          fromX: projLn.cx,
          fromY: projLn.topY,
          toX: fusionLn.cx - 70,
          toY: fusionLn.bottomY + 3,
          label: 'Visual [B, N_m, D]',
        })
      }
      vy += 50 + 30
    }

    let vPostLn: LayoutedNode | undefined
    if (visPostNormNode) {
      vPostLn = makeLayouted(visPostNormNode, visCx, vy, 250, 44)
      rootNodes.push(vPostLn)
      allNodes.set(vPostLn.id, vPostLn)
      const target = projLn ?? fusionLn
      if (target) spineEdges.push({ fromId: vPostLn.id, toId: target.id, fromX: visCx, fromY: vPostLn.topY, toX: target.cx, toY: target.bottomY + 3 })
      vy += 44 + 30
    }

    const vBlkTop = vy
    const vStack = layoutBlockStack({
      childrenList: visBlock?.children || [],
      cx: visCx,
      blkTop: vBlkTop,
      blkW: visBlkW,
      normMode: 'pre',
      allNodes,
      state,
      isVisionBlock: true,
    })
    rootNodes.push(...vStack.layoutedChildren)
    spineEdges.push(...vStack.spineEdges)
    residualRails.push(...vStack.residualRails)
    visAttnLn = vStack.attnLayouted
    visFfnLn = vStack.ffnLayouted
    vy = vStack.blkBot + 26

    const vTopNode = vStack.layoutedChildren[0]
    const vAbove = vPostLn ?? projLn ?? fusionLn
    if (vTopNode && vAbove) {
      spineEdges.push({ fromId: vTopNode.id, toId: vAbove.id, fromX: visCx, fromY: vTopNode.topY - 10, toX: vAbove.cx, toY: vAbove.bottomY + 3 })
    }

    let prevVisNode: LayoutedNode | undefined = vStack.layoutedChildren[vStack.layoutedChildren.length - 1]
    for (const vn of [visPreNormNode, visPosNode, visClsNode, patchNode, imgInputNode]) {
      if (!vn) continue
      const ln = makeLayouted(vn, visCx, vy, 270, 46)
      rootNodes.push(ln)
      allNodes.set(ln.id, ln)
      if (prevVisNode) {
        spineEdges.push({ fromId: ln.id, toId: prevVisNode.id, fromX: visCx, fromY: ln.topY, toX: visCx, toY: prevVisNode.bottomY + 3 })
      }
      prevVisNode = ln
      vy += 46 + 26
    }

    visBlockBox = {
      x: visCx - visBlkW / 2,
      y: vBlkTop,
      w: visBlkW,
      h: vStack.blkBot - vBlkTop,
      numLayers: v.num_layers,
      label: `${v.num_layers} × Vision Blocks (Bidir)`,
    }
    visOuterBox = {
      x: visCx - visBlkW / 2 - 20,
      y: vBlkTop - 20,
      w: visBlkW + 40,
      h: (prevVisNode?.bottomY ?? vStack.blkBot) - (vBlkTop - 20) + 18,
      label: 'Vision Encoder Tower',
    }
  }

  // 3. Stage-Aware Magnified Insets on the right (clear routing channel right of LLM tower)
  const insetX = isCrossAttn ? 1060 : 1040
  const insetW = 700
  const llmAttnSemantic = llmBlock?.children?.find(c => c.kind === 'attention' || c.kind === 'cross_attention')
  const llmFfnSemantic = llmBlock?.children?.find(c => c.kind === 'ffn' || c.kind === 'moe')
  const visAttnSemantic = visBlock?.children?.find(c => c.kind === 'vision_attention')
  const visFfnSemantic = visBlock?.children?.find(c => c.kind === 'vision_ffn')

  if (llmStack.ffnLayouted?.isExpanded && llmFfnSemantic) {
    const isM = llmFfnSemantic.kind === 'moe'
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: Math.max(160, llmStack.ffnLayouted.y - 30),
      sourceNode: llmStack.ffnLayouted,
      sourceSemantic: llmFfnSemantic,
      sourceRightX: blkX + blkW,
      kind: isM ? 'moe' : 'ffn',
      id: 'ffn_magnified_inset',
      title: `▲ ${isM ? 'Text MoE' : 'Text FFN'} (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  if (llmStack.attnLayouted?.isExpanded && llmAttnSemantic) {
    const isCross = llmAttnSemantic.kind === 'cross_attention'
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: Math.max(380, llmStack.attnLayouted.y - 24),
      sourceNode: llmStack.attnLayouted,
      sourceSemantic: llmAttnSemantic,
      sourceRightX: blkX + blkW,
      kind: isCross ? 'cross_attention' : 'attention',
      id: 'attn_magnified_inset',
      title: `▲ ${isCross ? 'Cross-Attention (Q_text · K_visᵀ)' : deltaAt(spec, state.selectedLayer) ? 'Gated DeltaNet' : 'Text Self-Attention'} (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  if (projLn?.isExpanded && projNode) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: Math.max(660, projLn.y - 24),
      sourceNode: projLn,
      sourceSemantic: projNode,
      sourceRightX: projLn.rightX,
      kind: 'projector',
      id: 'projector_magnified_inset',
      title: `▲ ${projNode.label} (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  if (visAttnLn?.isExpanded && visAttnSemantic) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: Math.max(880, visAttnLn.y - 24),
      sourceNode: visAttnLn,
      sourceSemantic: visAttnSemantic,
      sourceRightX: visAttnLn.rightX,
      kind: 'vision_attention',
      id: 'vision_attn_inset',
      title: `▲ ${visAttnSemantic.label} (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  if (visFfnLn?.isExpanded && visFfnSemantic) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: Math.max(1060, visFfnLn.y - 24),
      sourceNode: visFfnLn,
      sourceSemantic: visFfnSemantic,
      sourceRightX: visFfnLn.rightX,
      kind: 'vision_ffn',
      id: 'vision_ffn_inset',
      title: `▲ ${visFfnSemantic.label} (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  const maxRootBottom = rootNodes.reduce((m, n) => Math.max(m, n.bottomY), 0)
  const maxInsetBottom = magnifiedInsets.reduce((m, mi) => Math.max(m, mi.y + mi.height), 0)
  const hasMagnified = magnifiedInsets.length > 0
  const isMoeOverview = Boolean(llmStack.ffnLayouted?.kind === 'moe' && !llmStack.ffnLayouted.isExpanded)

  const totalWidth = hasMagnified ? (isCrossAttn ? 1810 : 1790) : isMoeOverview ? 1560 : 1100
  const totalHeight = Math.max(maxRootBottom + 155, maxInsetBottom + 90)

  const normTag =
    spec.norm_mode === 'sandwich'
      ? ' · 4-Norm Sandwich'
      : spec.norm_mode === 'post'
        ? ' · Post-Norm'
        : spec.norm_mode === 'parallel'
          ? ' · Parallel Residual'
          : ''
  const attnMixTag =
    spec.attention?.sliding_window && spec.layer_types
      ? ' · Hybrid Sliding/Full'
      : spec.attention?.sliding_window
        ? ` · W=${fmtCount(spec.attention.sliding_window)}`
        : ''
  const crossLabel = isCrossAttn
    ? ` (${fusion.cross_attention_layers.length} Cross-Attn layers)`
    : `${normTag}${attnMixTag}`

  const callouts: DiagramLayout['callouts'] = []
  if (!hasMagnified && !isMoeOverview) {
    if (spec.vocab_size && headLn) {
      callouts.push({
        x: llmCx + 190,
        y: 132,
        lines: [[['Vocabulary size of ', ''], [vocabStr(spec.vocab_size), 'accent']]],
        targetX: llmCx + 140,
        targetY: headLn.y + 25,
      })
    }
    const a = spec.attention
    const attnCallout: [string, string][][] = [
      [[`${a.num_heads} `, 'accent'], ['Q heads', ''], ...(a.kind === 'GQA' || a.kind === 'MQA' ? [[' / ', ''], [`${a.num_kv_heads} `, 'accent'], ['KV', '']] as [string, string][] : [])],
    ]
    if (a.sliding_window && (!spec.layer_types || spec.layer_types[state.selectedLayer] === 'sliding_attention')) {
      attnCallout.push([['sliding W=', ''], [fmtCount(a.sliding_window), 'accent'], ...(spec.layer_types ? [[' (hybrid)', '']] as [string, string][] : [])])
    }
    const delta = deltaAt(spec, state.selectedLayer)
    if (delta) attnCallout[0] = [[`${delta.keyHeads} K / ${delta.valueHeads} V heads`, 'accent']]
    if (llmStack.attnLayouted) {
      callouts.push({
        x: llmCx + blkW / 2 + 26,
        y: llmStack.attnLayouted.y + 28,
        lines: attnCallout,
        targetX: llmStack.attnLayouted.rightX,
        targetY: llmStack.attnLayouted.y + 44,
      })
    }
  }

  return {
    width: totalWidth,
    height: totalHeight,
    viewBox: `0 0 ${totalWidth} ${totalHeight}`,
    modality: 'vlm',
    rootNodes,
    allNodes,
    residualRails,
    spineEdges,
    internalEdges,
    magnifiedInsets,
    callouts,
    outerContainer: {
      x: llmCx - (blkW + 80) / 2,
      y: (finLn?.topY ?? llmBlkTop) - 24,
      w: blkW + 80,
      h: llmStack.blkBot - ((finLn?.topY ?? llmBlkTop) - 24) + 20,
    },
    repeatedBlockContainer: {
      x: blkX,
      y: llmBlkTop,
      w: blkW,
      h: llmStack.blkBot - llmBlkTop,
      numLayers: spec.num_layers,
      label: `${spec.num_layers} × LLM Decoder blocks${crossLabel}`,
    },
    visionOuterContainer: visOuterBox,
    visionRepeatedBlockContainer: visBlockBox,
  }
}

/**
 * Compute the dynamic layout of the architectural diagram across LLM, Vision, and VLM.
 */
export function computeDiagramLayout(
  root: SemanticNode,
  spec: ArchSpec,
  state: WorkspaceState
): DiagramLayout {
  const { preset, expandedIds, focusedNodeId, activeStage } = state

  // 1. Focus Mode
  if (focusedNodeId) {
    const focusTarget = findDeepNode(root, n => n.id === focusedNodeId)
    if (focusTarget) {
      return computeFocusLayout(focusTarget, spec, state)
    }
  }

  // 2. Pure Vision Encoder
  if (spec.modality === 'vision' && spec.vision) {
    return computePureVisionLayout(root, spec, state)
  }

  // 3. Multimodal VLM
  if (spec.modality === 'vlm' && spec.vision && spec.fusion) {
    return computeVlmLayout(root, spec, state)
  }

  // 4. Standard LLM Decoder (preserving exact Raschka coordinates)
  const allNodes = new Map<string, LayoutedNode>()
  const layerBlock = findDeepNode(root, n => n.kind === 'layer_block')
  const childrenList: SemanticNode[] = layerBlock?.children || []

  const cx = TCX
  const blkW = BLK_W
  const outerW = OUTER_W
  const blkX = cx - blkW / 2
  const outerX = cx - outerW / 2

  const headNode = root.children?.find(c => c.kind === 'lm_head')
  const headW = 310
  const headH = 52
  const layoutedHead = makeLayouted(
    headNode || { id: 'lm_head', kind: 'lm_head', label: 'Linear output layer', is_expandable: false, default_detail_level: 1 },
    cx,
    261,
    headW,
    headH,
    false
  )
  layoutedHead.is_expandable = false
  allNodes.set(layoutedHead.id, layoutedHead)

  const finNorm = root.children?.find(c => c.kind === 'final_norm')
  const finY = 261 + headH + 38
  const finW = 260
  const finH = 50
  const layoutedFinNorm = makeLayouted(
    finNorm || {
      id: 'final_norm',
      kind: 'final_norm',
      label: spec.norm_type === 'rmsnorm' ? 'Final RMSNorm' : 'Final LayerNorm',
      is_expandable: false,
      default_detail_level: 1,
    },
    cx,
    finY,
    finW,
    finH,
    false
  )
  allNodes.set(layoutedFinNorm.id, layoutedFinNorm)

  const blkTop = finY + finH + 42
  const blockStack = layoutBlockStack({
    childrenList,
    cx,
    blkTop,
    blkW,
    normMode: spec.norm_mode,
    allNodes,
    state,
    isVisionBlock: false,
  })
  const blkBot = blockStack.blkBot
  const blkH = blkBot - blkTop

  const internalEdges: DataflowEdge[] = []
  const magnifiedInsets: MagnifiedInset[] = []
  const insetX = 840
  const insetW = 700

  const ffnSemantic = childrenList.find(c => c.kind === 'ffn' || c.kind === 'moe')
  const attnSemantic = childrenList.find(c => c.kind === 'attention')

  if (blockStack.ffnLayouted?.isExpanded && ffnSemantic?.children) {
    const isMoeBlock = ffnSemantic.kind === 'moe'
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset,
      expandedIds,
      insetX,
      insetW,
      initialTopY: 240,
      sourceNode: blockStack.ffnLayouted,
      sourceSemantic: ffnSemantic,
      sourceRightX: blkX + blkW,
      kind: isMoeBlock ? 'moe' : 'ffn',
      id: 'ffn_magnified_inset',
      title: isMoeBlock
        ? `▲ Mixture-of-Experts (${preset === 3 ? 'Deep Operations' : 'Expanded'})`
        : `▲ ${spec.is_gated_mlp === false ? '2-Layer MLP' : 'SwiGLU Feed-Forward'} (${preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  if (blockStack.attnLayouted?.isExpanded && attnSemantic?.children) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset,
      expandedIds,
      insetX,
      insetW,
      initialTopY: 560,
      sourceNode: blockStack.attnLayouted,
      sourceSemantic: attnSemantic,
      sourceRightX: blkX + blkW,
      kind: 'attention',
      id: 'attn_magnified_inset',
      title: `▲ Self-Attention Mechanism (${preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  // Token Embedding (+ optional Learned Pos Embedding side-by-side)
  const embNode = root.children?.find(c => c.kind === 'embedding')
  const posEmbNode = root.children?.find(c => c.kind === 'pos_embedding')
  const embTop = blkBot + 52
  const embW = posEmbNode ? 250 : 340
  const embH = 52
  const embCx = posEmbNode ? cx - 140 : cx
  const layoutedEmb = makeLayouted(
    embNode || { id: 'embed_tokens', kind: 'embedding', label: 'Token embedding layer', is_expandable: false, default_detail_level: 1 },
    embCx,
    embTop,
    embW,
    embH,
    false
  )
  layoutedEmb.is_expandable = false
  allNodes.set(layoutedEmb.id, layoutedEmb)

  let layoutedPosEmb: LayoutedNode | undefined
  if (posEmbNode) {
    layoutedPosEmb = makeLayouted(posEmbNode, cx + 150, embTop, 250, embH, false)
    allNodes.set(layoutedPosEmb.id, layoutedPosEmb)
  }

  const outerTop = layoutedHead.topY - 34
  const outerBot = embTop + embH + 38
  const outerH = outerBot - outerTop

  const tokY = outerBot + 66
  const tokW = 250
  const tokH = 50
  const layoutedTok = makeLayouted(
    { id: 'tokens_io', kind: 'tokenized_text', label: 'Tokenized text', is_expandable: false, default_detail_level: 1 },
    cx,
    tokY,
    tokW,
    tokH,
    false
  )
  allNodes.set(layoutedTok.id, layoutedTok)

  const spineEdges: DataflowEdge[] = [
    { fromId: layoutedFinNorm.id, toId: layoutedHead.id, fromX: cx, fromY: layoutedFinNorm.topY, toX: cx, toY: layoutedHead.bottomY + 3 },
    ...blockStack.spineEdges,
  ]
  const topBlockNode = blockStack.layoutedChildren[0]
  const botBlockNode = blockStack.layoutedChildren.find(n => n.kind === 'ple_update') ?? blockStack.layoutedChildren[blockStack.layoutedChildren.length - 1]
  if (topBlockNode) {
    spineEdges.push({ fromId: topBlockNode.id, toId: layoutedFinNorm.id, fromX: cx, fromY: topBlockNode.topY - 12, toX: cx, toY: layoutedFinNorm.bottomY + 3 })
  }
  if (botBlockNode) {
    spineEdges.push({ fromId: layoutedEmb.id, toId: botBlockNode.id, fromX: layoutedEmb.cx, fromY: layoutedEmb.topY, toX: cx, toY: botBlockNode.bottomY + 3 })
    if (layoutedPosEmb) {
      spineEdges.push({ fromId: layoutedPosEmb.id, toId: botBlockNode.id, fromX: layoutedPosEmb.cx, fromY: layoutedPosEmb.topY, toX: cx + 20, toY: botBlockNode.bottomY + 3 })
    }
  }
  spineEdges.push({ fromId: layoutedTok.id, toId: layoutedEmb.id, fromX: cx, fromY: layoutedTok.topY, toX: layoutedEmb.cx, toY: layoutedEmb.bottomY + 4 })
  if (layoutedPosEmb) {
    spineEdges.push({ fromId: layoutedTok.id, toId: layoutedPosEmb.id, fromX: cx + 24, fromY: layoutedTok.topY, toX: layoutedPosEmb.cx, toY: layoutedPosEmb.bottomY + 4 })
  }

  const hasMagnified = magnifiedInsets.length > 0
  const isMoeOverview = Boolean(blockStack.ffnLayouted?.kind === 'moe' && !blockStack.ffnLayouted.isExpanded)
  const totalWidth = hasMagnified ? 1600 : isMoeOverview ? 1540 : 1100
  const maxInsetBottom = magnifiedInsets.reduce((m, mi) => Math.max(m, mi.y + mi.height), 0)
  const towerBottom = tokY + tokH + 145
  const totalHeight = hasMagnified ? Math.max(towerBottom + 120, maxInsetBottom + 90) : towerBottom

  // Callouts
  const callouts: DiagramLayout['callouts'] = []
  if (spec.vocab_size) {
    callouts.push({
      x: cx + 210,
      y: Math.max(128, layoutedHead.topY - 96),
      lines: [[['Vocabulary size of ', ''], [vocabStr(spec.vocab_size), 'accent']]],
      targetX: cx + 145,
      targetY: layoutedHead.y + 18,
    })
  }

  const a = spec.attention
  const headLines: [string, string][][] = [[[`${a.num_heads} `, 'accent'], ['heads', '']]]
  if (a.kind === 'GQA' || a.kind === 'MQA') {
    headLines.push([[`${a.num_kv_heads} `, 'accent'], ['KV groups', '']])
  }
  if (a.sliding_window && (!spec.layer_types || spec.layer_types[state.selectedLayer] === 'sliding_attention')) {
    headLines.push([['sliding window of ', ''], [fmtCount(a.sliding_window), 'accent'], [' tokens', '']])
  }
  if (a.qk_norm) {
    headLines.push([['QK-Norm on queries & keys', '']])
  }
  if (spec.positional === 'alibi') {
    headLines.push([['ALiBi positional bias', '']])
  }

  if (blockStack.attnLayouted) {
    if (hasMagnified) {
      const calloutH = headLines.length * 20
      callouts.push({
        x: 18,
        y: Math.max(blkTop + 28, blockStack.attnLayouted.y - calloutH - 16),
        lines: headLines,
        targetX: blockStack.attnLayouted.leftX,
        targetY: blockStack.attnLayouted.y + 18,
      })
    } else {
      callouts.push({
        x: cx + 335,
        y: embTop + 44,
        lines: headLines,
        targetX: cx + 152,
        targetY: blockStack.attnLayouted.bottomY - 8,
      })
    }
  }

  if (spec.context_length && blockStack.attnLayouted) {
    callouts.push({
      x: 18,
      y: blkBot + 72,
      lines: [
        [['Supported', '']],
        [['context length', '']],
        [['of ', ''], [ctxStr(spec.context_length), 'accent'], [' tokens', '']],
      ],
      targetX: usesRope(spec, state.selectedLayer) ? 58 : layoutedEmb.leftX,
      targetY: usesRope(spec, state.selectedLayer) ? blockStack.attnLayouted.y + blockStack.attnLayouted.height / 2 + 20 : embTop + 30,
    })
  }

  const rootNodes: LayoutedNode[] = [
    layoutedHead,
    layoutedFinNorm,
    ...blockStack.layoutedChildren,
    layoutedEmb,
  ]
  if (layoutedPosEmb) rootNodes.push(layoutedPosEmb)
  rootNodes.push(layoutedTok)

  // Suppress unused import warning on activeStage if unused
  void activeStage

  return {
    width: totalWidth,
    height: totalHeight,
    viewBox: `0 0 ${totalWidth} ${totalHeight}`,
    modality: 'llm',
    rootNodes,
    allNodes,
    residualRails: blockStack.residualRails,
    spineEdges,
    internalEdges,
    magnifiedInsets,
    callouts,
    outerContainer: {
      x: outerX,
      y: outerTop,
      w: outerW,
      h: outerH,
    },
    repeatedBlockContainer: {
      x: blkX,
      y: blkTop,
      w: blkW,
      h: blkH,
      numLayers: spec.num_layers,
      label: `${spec.num_layers} × Decoder blocks${
        spec.norm_mode === 'sandwich'
          ? ' · 4-Norm Sandwich'
          : spec.norm_mode === 'post'
            ? ' · Post-Norm'
            : spec.norm_mode === 'parallel'
              ? ' · Parallel'
              : ''
      }${spec.attention?.sliding_window && spec.layer_types ? ' · Hybrid Sliding/Full' : ''}`,
    },
  }
}

/**
 * Focus Mode layout: renders an isolated subsystem in deep detail
 */
function computeFocusLayout(
  focusNode: SemanticNode,
  spec: ArchSpec,
  state: WorkspaceState
): DiagramLayout {
  const allNodes = new Map<string, LayoutedNode>()
  const cx = 450
  const isAttn =
    focusNode.kind === 'attention' ||
    focusNode.kind === 'vision_attention' ||
    focusNode.kind === 'cross_attention'
  const isFfn =
    focusNode.kind === 'ffn' ||
    focusNode.kind === 'moe' ||
    focusNode.kind === 'vision_ffn'
  const isProj = focusNode.kind === 'projector'

  if (isAttn || isFfn || isProj) {
    const res = isAttn
      ? layoutAttentionInternals(focusNode, spec, cx, 140, 3, state.expandedIds, allNodes, 700)
      : isProj
        ? layoutProjectorInternals(focusNode, cx, 140, 3, allNodes, 700)
        : layoutFfnInternals(focusNode, spec, cx, 140, 3, state.expandedIds, allNodes, 700)

    const focusW = 700
    const focusH = res.height
    const rootLayouted = makeLayouted(focusNode, cx, 110, focusW, focusH + 30, true, res.children)
    allNodes.set(rootLayouted.id, rootLayouted)

    const totalWidth = 900
    const totalHeight = Math.max(650, 110 + focusH + 80)
    return {
      width: totalWidth,
      height: totalHeight,
      viewBox: `0 0 ${totalWidth} ${totalHeight}`,
      modality: spec.modality,
      rootNodes: [rootLayouted],
      allNodes,
      residualRails: [],
      internalEdges: res.edges,
      callouts: [],
    }
  }

  // Fallback vertical stack for other nodes
  let y = 140
  const children = focusNode.children || []
  const layoutedChildren: LayoutedNode[] = []
  for (const ch of children) {
    const lch = makeLayouted(ch, cx, y, 420, 52, false)
    layoutedChildren.push(lch)
    allNodes.set(lch.id, lch)
    y += 52 + 28
  }

  const focusW = 560
  const focusH = Math.max(120, y - 110)
  const rootLayouted = makeLayouted(focusNode, cx, 110, focusW, focusH, true, layoutedChildren)
  allNodes.set(rootLayouted.id, rootLayouted)

  const totalWidth = 900
  const totalHeight = Math.max(650, y + 100)

  return {
    width: totalWidth,
    height: totalHeight,
    viewBox: `0 0 ${totalWidth} ${totalHeight}`,
    modality: spec.modality,
    rootNodes: [rootLayouted],
    allNodes,
    residualRails: [],
    internalEdges: [],
    callouts: [],
  }
}
