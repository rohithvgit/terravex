import { useMemo } from 'react'
import CountUp from '../CountUp'
import type { ChangeFeature, DatasetMeta } from '../../lib/types'

interface Props {
  changes: ChangeFeature[]
  meta: DatasetMeta | null
  isSample: boolean
  reduced: boolean
}

interface Card {
  label: string
  sub?: string
  value?: number
  decimals?: number
  unit?: string
  /** shown instead of a number (e.g. "Not measured") */
  text?: string
}

export default function StatCards({ changes, meta, isSample, reduced }: Props) {
  const newKm = useMemo(
    () => changes.filter((c) => c.properties.type === 'new_road').reduce((s, c) => s + c.properties.length_km, 0),
    [changes],
  )
  const cards: Card[] = isSample
    ? [
        { label: 'New road', unit: 'km', value: newKm, decimals: 1 },
        { label: 'Segments changed', value: changes.length, decimals: 0 },
        { label: 'IoU', sub: 'road mask', value: meta?.model?.iou, decimals: 2, text: 'n/a' },
        { label: 'F1 score', sub: 'change', value: meta?.model?.f1, decimals: 2, text: 'n/a' },
      ]
    : [
        { label: 'New-road candidates', unit: 'km', value: newKm, decimals: 1 },
        { label: 'Candidates', sub: 'unreviewed', value: changes.length, decimals: 0 },
        { label: 'Change accuracy', sub: 'IoU / F1', text: 'Not measured' },
        meta?.reference?.road_model_vs_osm_test_f1 != null
          ? { label: 'Road model vs OSM', sub: 'F1, held-out tiles; agreement, not accuracy', value: meta.reference.road_model_vs_osm_test_f1, decimals: 2 }
          : { label: 'Road model vs OSM', text: 'n/a' },
      ]
  return (
    <div className="stats">
      {cards.map((c) => (
        <div className="stat glass" key={c.label}>
          <div className={`stat__value${c.value == null ? ' stat__value--text' : ''}`}>
            {c.value != null ? (
              <>
                <CountUp value={c.value} decimals={c.decimals ?? 0} reduced={reduced} />
                {c.unit && <small>{c.unit}</small>}
              </>
            ) : (
              c.text
            )}
          </div>
          <div className="stat__label">{c.label}</div>
          {c.sub && <div className="stat__sub">{c.sub}</div>}
        </div>
      ))}
      <p className="stats__note">
        {isSample
          ? 'Sample data: figures are illustrative, not from a real model run.'
          : 'Model candidates, unreviewed. "Not measured" means no independent review has been done. The F1 shown is agreement with OpenStreetMap labels on held-out tiles (reported from a training run), not the accuracy of roads, changes or these candidates.'}
      </p>
    </div>
  )
}
