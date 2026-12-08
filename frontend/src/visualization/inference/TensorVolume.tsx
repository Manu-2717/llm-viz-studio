import { useEffect, useState } from 'react'
import type { ChannelTensor } from '../../engine/inference/tinyRecall'

export interface TensorVolumeProps {
  tensor: ChannelTensor
  position: number
  formula?: string
  animated?: boolean
  onToggleAnimated?: (animated: boolean) => void
}

export default function TensorVolume({
  tensor,
  position,
  formula,
  animated,
  onToggleAnimated,
}: TensorVolumeProps) {
  const [hovered, setHovered] = useState<{ x: number; y: number; value: number } | null>(null)
  const [pinned, setPinned] = useState<{ x: number; y: number; value: number } | null>(null)
  const [internalAnimated, setInternalAnimated] = useState(true)
  const [waveIndex, setWaveIndex] = useState(0)
  const { values } = tensor

  const isAnimated = animated ?? internalAnimated
  const rows = values?.length ?? 0
  const columns = values?.[0]?.length ?? 0
  const totalCells = rows * columns

  useEffect(() => {
    setWaveIndex(0)
    setPinned(null)
  }, [tensor.name, rows, columns])

  useEffect(() => {
    if (!isAnimated || totalCells <= 1) return
    if (typeof requestAnimationFrame !== 'function') return

    let rafId = 0
    let lastTime = 0
    const stepIntervalMs = Math.max(90, Math.min(180, Math.round(2400 / totalCells)))

    const tick = (now: number) => {
      if (lastTime === 0) {
        lastTime = now
      } else if (now - lastTime >= stepIntervalMs) {
        lastTime = now
        setWaveIndex(prev => (prev + 1) % totalCells)
      }
      rafId = requestAnimationFrame(tick)
    }

    rafId = requestAnimationFrame(tick)
    return () => {
      if (typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(rafId)
      }
    }
  }, [isAnimated, totalCells])

  if (!values || rows === 0 || columns === 0) {
    return (
      <figure className="inference-volume">
        <div className="inference-volume-empty" role="status">
          No tensor entries available to plot.
        </div>
        {formula && <p className="inference-volume-formula">{formula}</p>}
      </figure>
    )
  }

  const handleToggleAnimated = () => {
    const next = !isAnimated
    if (onToggleAnimated) {
      onToggleAnimated(next)
    } else {
      setInternalAnimated(next)
    }
  }

  const safeWaveIndex = waveIndex % totalCells
  const activeRow = Math.floor(safeWaveIndex / columns)
  const activeCol = safeWaveIndex % columns
  const activeValue = values[activeRow][activeCol]
  const activeRowLabel = tensor.rowLabels?.[activeRow] ?? activeRow
  const activeColLabel = tensor.columnLabels?.[activeCol] ?? activeCol
  const activeValText = Number.isFinite(activeValue) ? activeValue.toFixed(3) : 'masked'

  const max = tensor.probability ? 1 : Math.max(1e-9, ...values.flat().filter(Number.isFinite).map(Math.abs))
  const cell = Math.min(30, 660 / (rows + columns))
  const amplitude = cell * 1.7
  const width = (rows + columns) * cell + 30
  const height = (rows + columns) * cell * 0.4 + amplitude * 2 + 40
  const project = (column: number, row: number, z: number) =>
    `${15 + (rows + column - row) * cell},${amplitude + 14 + (column + row) * cell * 0.4 - z}`

  const cells = values
    .flatMap((row, y) => row.map((value, x) => ({ x, y, value })))
    .sort((a, b) => a.x + a.y - (b.x + b.y))

  const activeInspect = hovered ?? pinned
  const hoveredRow = activeInspect ? (tensor.rowLabels?.[activeInspect.y] ?? activeInspect.y) : null
  const hoveredCol = activeInspect ? (tensor.columnLabels?.[activeInspect.x] ?? activeInspect.x) : null
  const hoveredVal = activeInspect
    ? Number.isFinite(activeInspect.value)
      ? activeInspect.value.toFixed(4)
      : '−∞ (masked)'
    : null
  const progressPct = totalCells > 1 ? Math.round(((safeWaveIndex + 1) / totalCells) * 100) : 100

  return (
    <figure className="inference-volume" onMouseLeave={() => setHovered(null)}>
      <div className="inference-volume-meta">
        <span className="inference-volume-readout" aria-live="polite">
          {activeInspect
            ? `${pinned && !hovered ? 'Pinned' : 'Cell'} [${hoveredRow}, ${hoveredCol}] = ${hoveredVal}`
            : `Computing slice [${activeRowLabel}, ${activeColLabel}] = ${activeValText} (${progressPct}%)`}
        </span>
        <div className="inference-volume-controls">
          <span
            className={`inference-wave-badge ${isAnimated ? 'is-live' : 'is-paused'}`}
            data-wave-row={activeRow}
            data-wave-col={activeCol}
          >
            <span className="inference-wave-dot" aria-hidden="true" />
            <span>
              {isAnimated ? 'Slice Wave' : 'Paused'} [{activeRowLabel}, {activeColLabel}] = {activeValText}
            </span>
          </span>
          <button
            type="button"
            className="inference-volume-toggle"
            aria-pressed={isAnimated}
            onClick={handleToggleAnimated}
          >
            {isAnimated ? 'Pause' : 'Animate'}
          </button>
          {pinned && (
            <button
              type="button"
              className="inference-volume-toggle"
              onClick={() => setPinned(null)}
            >
              Unpin
            </button>
          )}
          {formula && <code className="inference-volume-formula">{formula}</code>}
        </div>
      </div>
      <div
        style={{
          height: 3,
          borderRadius: 2,
          background: 'var(--border-subtle, #e2e8f0)',
          overflow: 'hidden',
          margin: '4px 0 6px',
        }}
        aria-hidden="true"
      >
        <div
          style={{
            width: `${progressPct}%`,
            height: '100%',
            background: isAnimated ? '#0284c7' : '#94a3b8',
            transition: 'width 90ms linear',
          }}
        />
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`${tensor.name} shown as a three-dimensional signed value plot`}
      >
        {cells.map(({ x, y, value }) => {
          const finite = Number.isFinite(value)
          const focusRow = activeInspect ? activeInspect.y : activeRow
          const focusCol = activeInspect ? activeInspect.x : activeCol
          const isWaveCell = x === focusCol && y === focusRow
          const isWaveAxis = !isWaveCell && (x === focusCol || y === focusRow)
          const zBase = finite ? (value / max) * amplitude : 0
          const z = (isAnimated || Boolean(activeInspect)) && isWaveCell && finite ? zBase * 1.16 : zBase
          const start = project(x, y, 0)
          const right = project(x + 0.86, y, 0)
          const bottom = project(x + 0.86, y + 0.86, 0)
          const left = project(x, y + 0.86, 0)
          const a = project(x, y, z)
          const b = project(x + 0.86, y, z)
          const c = project(x + 0.86, y + 0.86, z)
          const d = project(x, y + 0.86, z)
          const color =
            value < 0
              ? isWaveCell
                ? ['#fdba74', '#ea580c', '#9a3412']
                : isWaveAxis
                  ? ['#f4b58b', '#d97848', '#a34824']
                  : ['#e2a176', '#b56941', '#8c4528']
              : isWaveCell
                ? ['#67e8f9', '#0284c7', '#075985']
                : isWaveAxis
                  ? ['#75c6d1', '#2c90a1', '#186d7d']
                  : ['#65b6c2', '#318394', '#1c6271']
          const row = tensor.rowLabels?.[y] ?? y
          const column = tensor.columnLabels?.[x] ?? x
          const isHovered = activeInspect?.x === x && activeInspect?.y === y
          const baseFill = !finite
            ? isWaveCell
              ? '#e7d5b5'
              : isWaveAxis
                ? '#dde5e9'
                : '#d3d9de'
            : isWaveCell
              ? '#99f6e4'
              : isWaveAxis
                ? '#d2ece6'
                : y === position
                  ? '#b8e0d7'
                  : '#e8f0f3'
          const baseStroke = isHovered
            ? '#ea580c'
            : isWaveCell
              ? '#0284c7'
              : isWaveAxis
                ? '#438d84'
                : y === position
                  ? '#367d74'
                  : '#afc3ce'
          const baseTile = (
            <polygon
              points={`${start} ${right} ${bottom} ${left}`}
              fill={baseFill}
              fillOpacity={z < 0 ? 0.52 : 1}
              stroke={baseStroke}
              strokeWidth={isHovered || isWaveCell ? '1.8' : isWaveAxis ? '1.15' : '.8'}
            />
          )

          return (
            <g
              key={`${y}-${x}`}
              tabIndex={0}
              className={isWaveCell ? 'is-wave-cell' : isWaveAxis ? 'is-wave-axis' : undefined}
              data-wave-state={isWaveCell ? 'active' : isWaveAxis ? 'axis' : 'idle'}
              style={{ cursor: 'pointer' }}
              onMouseEnter={() => setHovered({ x, y, value })}
              onFocus={() => setHovered({ x, y, value })}
              onClick={() => setPinned(prev => (prev && prev.x === x && prev.y === y ? null : { x, y, value }))}
            >
              <title>{`Position ${row} · Column ${column} · ${finite ? String(value) : 'masked'}`}</title>
              {z > 0 ? (
                <>
                  {baseTile}
                  <polygon points={`${b} ${c} ${bottom} ${right}`} fill={color[2]} />
                  <polygon points={`${d} ${c} ${bottom} ${left}`} fill={color[1]} />
                  <polygon points={`${a} ${b} ${c} ${d}`} fill={color[0]} stroke={color[2]} strokeWidth=".6" />
                </>
              ) : z < 0 ? (
                <>
                  <polygon points={`${a} ${b} ${c} ${d}`} fill={color[0]} stroke={color[2]} strokeWidth=".6" />
                  <polygon points={`${right} ${bottom} ${c} ${b}`} fill={color[2]} />
                  <polygon points={`${left} ${bottom} ${c} ${d}`} fill={color[1]} />
                  {baseTile}
                </>
              ) : (
                baseTile
              )}
            </g>
          )
        })}
      </svg>
      <figcaption>
        <span>
          {rows} positions × {columns} columns
        </span>
        <span>Height shows magnitude · blue positive · orange negative · translucent plane z = 0</span>
      </figcaption>
    </figure>
  )
}
