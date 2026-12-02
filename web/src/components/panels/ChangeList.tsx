import { useEffect, useRef } from 'react'
import { TYPE_META, TYPE_ORDER } from '../../lib/config'
import type { ChangeFeature, ChangeType } from '../../lib/types'

interface Props {
  all: ChangeFeature[]
  visible: ChangeFeature[]
  filters: Set<ChangeType>
  selectedId: string | null
  onToggle: (t: ChangeType) => void
  onSelect: (id: string) => void
  isSample: boolean
  hideFlagged: boolean
  onHideFlagged: (v: boolean) => void
}

export default function ChangeList({ all, visible, filters, selectedId, onToggle, onSelect, isSample, hideFlagged, onHideFlagged }: Props) {
  const nFlagged = all.filter((c) => (c.properties.suspect_flags?.length ?? 0) > 0).length
  const listRef = useRef<HTMLUListElement>(null)

  useEffect(() => {
    if (!selectedId) return
    listRef.current?.querySelector<HTMLElement>(`[data-id="${selectedId}"]`)?.scrollIntoView({ block: 'nearest' })
  }, [selectedId])

  return (
    <section className="panel panel--left glass" aria-label={isSample ? 'Detected changes (sample)' : 'Model change candidates (unreviewed)'}>
      <header className="panel__head">
        <h2>{isSample ? 'Detected changes' : 'Model candidates'}</h2>
        <span className="count">{visible.length}/{all.length}</span>
      </header>
      {!isSample && (
        <label className="hideflag">
          <input type="checkbox" checked={hideFlagged} onChange={(e) => onHideFlagged(e.target.checked)} />
          Hide {nFlagged} with a warning flag (likely false positives)
        </label>
      )}
      <div className="chips" role="group" aria-label="Filter by type">
        {TYPE_ORDER.map((t) => {
          const on = filters.has(t)
          return (
            <button
              key={t}
              className={`chip${on ? ' chip--on' : ''}`}
              style={{ '--c': TYPE_META[t].css } as React.CSSProperties}
              aria-pressed={on}
              onClick={() => onToggle(t)}
            >
              <i /> {TYPE_META[t].short}
              <b>{all.filter((c) => c.properties.type === t).length}</b>
            </button>
          )
        })}
      </div>
      <ul className="clist" ref={listRef}>
        {visible.map((f) => {
          const p = f.properties
          return (
            <li key={p.id}>
              <button
                data-id={p.id}
                className={`citem${p.id === selectedId ? ' citem--sel' : ''}`}
                style={{ '--c': TYPE_META[p.type].css } as React.CSSProperties}
                onClick={() => onSelect(p.id)}
              >
                <i className="citem__bar" />
                <span className="citem__main">
                  <span className="citem__top">
                    <b>{TYPE_META[p.type].label}</b>
                    <em>{p.id}</em>
                  </span>
                  <span className="citem__sub">
                    {isSample ? `${p.name} · ` : ''}{p.length_km.toFixed(1)} km · {p.year_from}→{p.year_to}
                  </span>
                </span>
                {(p.suspect_flags?.length ?? 0) > 0 && (
                  <span className="citem__flag" title={`Possible false positive (${p.suspect_flags!.length} flag${p.suspect_flags!.length > 1 ? 's' : ''}): open it to see why`} aria-label="has warning flags">⚠</span>
                )}
                <span className="citem__conf" title={isSample ? 'sample value' : 'uncalibrated model score, not a probability that the change is real'}>{Math.round(p.confidence * 100)}%</span>
              </button>
            </li>
          )
        })}
        {visible.length === 0 && <li className="empty">No changes match the current filters.</li>}
      </ul>
    </section>
  )
}
