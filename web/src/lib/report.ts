import type { ChangeFeature } from './types'

function download(name: string, mime: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: mime }))
  const a = document.createElement('a')
  a.href = url
  a.download = name
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function downloadGeoJSON(features: ChangeFeature[], isSample: boolean) {
  const fc = {
    type: 'FeatureCollection',
    metadata: isSample
      ? { generator: 'TERRAVEX', sample: true, note: 'SAMPLE data, not model output.' }
      : {
          generator: 'TERRAVEX', sample: false, status: 'model_output_unvalidated',
          note: 'Model candidates, UNREVIEWED. Every feature needs manual review. No accuracy has been measured. suspect_flags are untuned heuristics: a flag means check first; no flag does not mean confirmed.',
        },
    features,
  }
  download('terravex-change-report.geojson', 'application/geo+json', JSON.stringify(fc, null, 2))
}

export function downloadCSV(features: ChangeFeature[]) {
  const head = ['id', 'type', 'subtype', 'location', 'length_km', 'width_m', 'area_m2', 'score_or_confidence', 'year_from', 'year_to', 'lng', 'lat', 'sample', 'needs_review', 'suspect_flags']
  const rows = features.map((f) => {
    const p = f.properties
    const mid = f.geometry.coordinates[Math.floor(f.geometry.coordinates.length / 2)]
    return [p.id, p.type, p.subtype, p.name, p.length_km, p.width_m, p.area_m2, p.confidence, p.year_from, p.year_to, mid[0], mid[1], p.sample, p.needs_review ?? false, (p.suspect_flags ?? []).join('|')]
  })
  const esc = (v: string | number | boolean) => `"${String(v).replace(/"/g, '""')}"`
  const csv = [head, ...rows].map((r) => r.map(esc).join(',')).join('\n')
  download('terravex-change-report.csv', 'text/csv', csv)
}
