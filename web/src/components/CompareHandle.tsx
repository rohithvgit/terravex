import { useRef } from 'react'

interface Props {
  pos: number
  a: number
  b: number
  onChange: (pos: number) => void
}

/** Draggable divider for the before/after swipe. Also keyboard operable. */
export default function CompareHandle({ pos, a, b, onChange }: Props) {
  const host = useRef<HTMLDivElement>(null)

  const setFrom = (clientX: number) => {
    const r = host.current?.getBoundingClientRect()
    if (!r) return
    onChange(Math.min(97, Math.max(3, ((clientX - r.left) / r.width) * 100)))
  }

  return (
    <div ref={host} className="compare-layer">
      <span className="compare-tag compare-tag--l" style={{ left: `calc(${pos}% - 8px)`, transform: 'translateX(-100%)' }}>
        Before · {a}
      </span>
      <span className="compare-tag compare-tag--r" style={{ left: `calc(${pos}% + 8px)` }}>
        After · {b}
      </span>
      <div
        className="compare-handle"
        style={{ left: `${pos}%` }}
        role="slider"
        tabIndex={0}
        aria-label="Before and after swipe position"
        aria-valuemin={3}
        aria-valuemax={97}
        aria-valuenow={Math.round(pos)}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId)
          setFrom(e.clientX)
        }}
        onPointerMove={(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) setFrom(e.clientX)
        }}
        onKeyDown={(e) => {
          if (e.key === 'ArrowLeft') onChange(Math.max(3, pos - 3))
          if (e.key === 'ArrowRight') onChange(Math.min(97, pos + 3))
        }}
      >
        <span className="compare-handle__knob">‹ ›</span>
      </div>
    </div>
  )
}
