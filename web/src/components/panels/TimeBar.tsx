import { useEffect, useState } from 'react'
import { YEARS } from '../../lib/config'
import type { CompareState } from '../../lib/types'

interface Props {
  year: number
  onYear: (y: number) => void
  compare: CompareState
  onCompare: (patch: Partial<CompareState>) => void
}

export default function TimeBar({ year, onYear, compare, onCompare }: Props) {
  const [playing, setPlaying] = useState(false)

  useEffect(() => {
    if (!playing || compare.on) return
    const id = window.setInterval(() => {
      onYear(year >= YEARS[YEARS.length - 1] ? YEARS[0] : year + 1)
    }, 1700)
    return () => clearInterval(id)
  }, [playing, year, onYear, compare.on])

  const first = YEARS[0], last = YEARS[YEARS.length - 1]

  return (
    <section className="timebar glass" aria-label="Time controls">
      {!compare.on ? (
        <>
          <button className="icon-btn icon-btn--lg" onClick={() => setPlaying((p) => !p)} aria-label={playing ? 'Pause timeline' : 'Play timeline'}>
            {playing ? '❚❚' : '▶'}
          </button>
          <div className="timebar__track">
            <input type="range" min={first} max={last} step={1} value={year}
              onChange={(e) => { setPlaying(false); onYear(Number(e.target.value)) }}
              aria-label="Imagery year"
              style={{ '--p': `${((year - first) / (last - first)) * 100}%` } as React.CSSProperties} />
            <div className="ticks" aria-hidden>
              {YEARS.map((y) => <span key={y} className={y === year ? 'on' : ''}>{y}</span>)}
            </div>
          </div>
          <output className="timebar__year">{year}</output>
        </>
      ) : (
        <div className="timebar__compare">
          <label>Before
            <select value={compare.a} onChange={(e) => onCompare({ a: Number(e.target.value) })}>
              {YEARS.map((y) => <option key={y} value={y}>{y}</option>)}
            </select>
          </label>
          <span aria-hidden>⇄</span>
          <label>After
            <select value={compare.b} onChange={(e) => onCompare({ b: Number(e.target.value) })}>
              {YEARS.map((y) => <option key={y} value={y}>{y}</option>)}
            </select>
          </label>
        </div>
      )}
      <button className={`btn btn--sm ${compare.on ? 'btn--primary' : 'btn--ghost'}`}
        onClick={() => { setPlaying(false); onCompare({ on: !compare.on }) }} aria-pressed={compare.on}>
        {compare.on ? 'Exit compare' : 'Compare years'}
      </button>
    </section>
  )
}
