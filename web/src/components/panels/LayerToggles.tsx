import { TYPE_META, TYPE_ORDER } from '../../lib/config'
import { downloadCSV, downloadGeoJSON } from '../../lib/report'
import type { ChangeFeature, LayerState } from '../../lib/types'

interface Props {
  layers: LayerState
  onChange: (k: keyof LayerState) => void
  report: ChangeFeature[]
  isSample: boolean
}

export default function LayerToggles({ layers, onChange, report, isSample }: Props) {
  const ITEMS: { key: keyof LayerState; label: string }[] = [
    { key: 'sat', label: 'Satellite' },
    { key: 'mask', label: isSample ? 'Road mask (sample)' : 'Predicted roads (model)' },
    { key: 'changes', label: isSample ? 'Change mask (sample)' : 'Change candidates (unreviewed)' },
  ]
  return (
    <section className="panel glass" aria-label="Layers and report">
      <h2 className="panel__title">Layers</h2>
      <div className="toggles">
        {ITEMS.map((i) => (
          <button key={i.key} className={`toggle${layers[i.key] ? ' toggle--on' : ''}`} role="switch"
            aria-checked={layers[i.key]} onClick={() => onChange(i.key)}>
            <span className="toggle__track"><i /></span>
            {i.label}
          </button>
        ))}
      </div>
      <ul className="legend">
        {TYPE_ORDER.map((t) => (
          <li key={t}><i style={{ background: TYPE_META[t].css, boxShadow: `0 0 8px ${TYPE_META[t].css}` }} />{TYPE_META[t].label}</li>
        ))}
      </ul>
      <h2 className="panel__title">Change report</h2>
      <div className="report">
        <button className="btn btn--ghost btn--sm" onClick={() => downloadGeoJSON(report, isSample)} disabled={!report.length}>GeoJSON</button>
        <button className="btn btn--ghost btn--sm" onClick={() => downloadCSV(report)} disabled={!report.length}>CSV</button>
      </div>
      <p className="stats__note">
        Exports the {report.length} {isSample ? 'change' : 'candidate'}{report.length === 1 ? '' : 's'} matching current filters
        {isSample ? ' (sample data).' : ', marked unreviewed model output.'}
      </p>
    </section>
  )
}
