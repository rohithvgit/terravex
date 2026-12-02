import { useMemo } from 'react'
import { motion } from 'motion/react'
import { FLAG_TEXT, TYPE_META } from '../../lib/config'
import { buildCrop, type Crop } from '../../lib/tiles'
import type { ChangeFeature, LngLat } from '../../lib/types'

const W = 184, H = 138

function CropView({ crop, label, color }: { crop: Crop; label: string; color: string }) {
  return (
    <figure className="crop" style={{ width: crop.width, height: crop.height }}>
      {crop.tiles.map((t) => (
        <img key={t.url} src={t.url} alt="" width={256} height={256} draggable={false}
          style={{ left: t.left, top: t.top }} />
      ))}
      <svg width={crop.width} height={crop.height} aria-hidden>
        <polyline points={crop.path.map((p) => p.join(',')).join(' ')} fill="none" stroke="rgba(0,0,0,.55)" strokeWidth={5} strokeLinecap="round" strokeLinejoin="round" />
        <polyline points={crop.path.map((p) => p.join(',')).join(' ')} fill="none" stroke={color} strokeWidth={2.4} strokeLinecap="round" strokeLinejoin="round" strokeDasharray="6 4" />
      </svg>
      <figcaption>{label}</figcaption>
    </figure>
  )
}

interface Props {
  feature: ChangeFeature
  onClose: () => void
  reduced: boolean
}

export default function ChangeCard({ feature, onClose, reduced }: Props) {
  const p = feature.properties
  const meta = TYPE_META[p.type]
  const crops = useMemo(() => {
    const coords = feature.geometry.coordinates as LngLat[]
    const c = coords[Math.floor(coords.length / 2)]
    const z = p.length_km > 3 ? 14 : 15
    return [buildCrop(c, coords, p.year_from, z, W, H), buildCrop(c, coords, p.year_to, z, W, H)]
  }, [feature, p.length_km, p.year_from, p.year_to])

  return (
    <motion.aside
      className="card glass"
      role="dialog"
      aria-label={`${meta.label} ${p.id}`}
      initial={reduced ? false : { opacity: 0, y: 24, scale: 0.97 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, y: 16, transition: { duration: 0.2 } }}
      transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
      style={{ '--c': meta.css } as React.CSSProperties}
    >
      <header className="card__head">
        <span className="pill"><i /> {meta.label}</span>
        <span className="card__id">{p.id} · {p.subtype.replace('_', ' ')}</span>
        <button className="icon-btn" onClick={onClose} aria-label="Close change details">×</button>
      </header>
      <div className="card__crops">
        <CropView crop={crops[0]} label={`Before · ${p.year_from}`} color={meta.css} />
        <CropView crop={crops[1]} label={`After · ${p.year_to}`} color={meta.css} />
      </div>
      <dl className="card__grid">
        <div><dt>Length</dt><dd>{p.length_km.toFixed(2)} km</dd></div>
        <div><dt>Area</dt><dd>{p.area_m2.toLocaleString()} m²</dd></div>
        <div><dt>Years compared</dt><dd>{p.year_from} → {p.year_to}</dd></div>
        <div>
          <dt>{p.sample ? 'Confidence' : 'Model score (uncalibrated)'}</dt>
          <dd>
            {Math.round(p.confidence * 100)}%
            <span className="meter"><i style={{ width: `${p.confidence * 100}%` }} /></span>
          </dd>
        </div>
      </dl>
      {!p.sample && (
        <div className="card__review">
          <b>Model candidate · unreviewed.</b>{' '}
          {p.suspect_flags && p.suspect_flags.length > 0 ? (
            <>
              Check first, possible false positive:
              <ul className="card__flags">
                {p.suspect_flags.map((f) => <li key={f}>{FLAG_TEXT[f] ?? f}</li>)}
              </ul>
            </>
          ) : (
            <>No automatic warning flag. That does <b>not</b> mean it is real.</>
          )}
          {p.info_flags?.includes('matches_osm_major_road') && <p>Lies on a road mapped in OpenStreetMap (2026): a new road, or an existing one the 2019 map missed.</p>}
        </div>
      )}
      <p className="card__foot">
        {p.sample ? `${p.name} · sample data` : 'Crops are EOX display composites, not the imagery the model used.'}
      </p>
    </motion.aside>
  )
}
