// Generates SAMPLE change-detection data for the Bengaluru–Tumkur corridor.
// Nothing here comes from a real model run: geometry follows the NH-48 corridor
// approximately and every feature is flagged `sample: true`.
//   node scripts/generate-sample-data.mjs
import { writeFileSync } from 'node:fs'

function rng(seed) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
const rand = rng(2024)
const between = (a, b) => a + (b - a) * rand()
const pick = (arr) => arr[Math.floor(rand() * arr.length)]

// local km frame around the corridor centre
const LNG0 = 77.3, LAT0 = 13.2, KX = 108.3, KY = 110.6
const toXY = ([lng, lat]) => [(lng - LNG0) * KX, (lat - LAT0) * KY]
const fromXY = ([x, y]) => [+(LNG0 + x / KX).toFixed(5), +(LAT0 + y / KY).toFixed(5)]
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1])

const lengthKm = (xy) => xy.slice(1).reduce((s, p, i) => s + dist(p, xy[i]), 0)

// Approximate NH-48 path Peenya -> Nelamangala -> Dobbaspet -> Tumakuru
const control = [
  [77.5195, 13.0285], [77.47, 13.058], [77.394, 13.099], [77.33, 13.145],
  [77.27, 13.2], [77.2, 13.26], [77.15, 13.3], [77.114, 13.3392],
].map(toXY)

function chaikin(pts, n) {
  for (let k = 0; k < n; k++) {
    const out = [pts[0]]
    for (let i = 0; i < pts.length - 1; i++) {
      const [a, b] = [pts[i], pts[i + 1]]
      out.push([a[0] * 0.75 + b[0] * 0.25, a[1] * 0.75 + b[1] * 0.25])
      out.push([a[0] * 0.25 + b[0] * 0.75, a[1] * 0.25 + b[1] * 0.75])
    }
    out.push(pts[pts.length - 1])
    pts = out
  }
  return pts
}
function resample(pts, step) {
  const out = [pts[0]]
  let carry = 0
  for (let i = 1; i < pts.length; i++) {
    let a = out[out.length - 1]
    let b = pts[i]
    let d = dist(a, b)
    while (d + carry >= step) {
      const t = (step - carry) / d
      a = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
      out.push(a)
      d = dist(a, b)
      carry = 0
    }
    carry += d
  }
  return out
}

const main = resample(chaikin(control, 3), 0.45).map((p, i) => [
  p[0] + Math.sin(i * 0.11) * 0.08,
  p[1] + Math.cos(i * 0.09) * 0.08,
])

const tangent = (pts, i) => {
  const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)]
  return Math.atan2(b[1] - a[1], b[0] - a[0])
}

function branchFrom(i, lenKm, sideSign) {
  let p = main[i]
  let h = tangent(main, i) + sideSign * between(1.0, 1.9)
  const pts = [p]
  const steps = Math.max(3, Math.round(lenKm / 0.4))
  for (let s = 0; s < steps; s++) {
    h += (rand() - 0.5) * 0.35
    p = [p[0] + Math.cos(h) * 0.4, p[1] + Math.sin(h) * 0.4]
    pts.push(p)
  }
  return pts
}
const slice = (pts, from, count) => pts.slice(from, Math.min(pts.length, from + count))

const PLACES = [
  ['Peenya', 77.5195, 13.0285], ['Nelamangala', 77.394, 13.099], ['Dobbaspet', 77.245, 13.235],
  ['Kyathsandra', 77.1525, 13.301], ['Tumakuru', 77.114, 13.339],
].map(([n, lng, lat]) => [n, toXY([lng, lat])])
const nearest = (xy) => PLACES.reduce((b, p) => (dist(p[1], xy) < dist(b[1], xy) ? p : b))[0]

const roads = []
const changes = []
let roadN = 0, chN = 0
const addRoad = (pts, cls, y0, y1) =>
  roads.push({
    type: 'Feature',
    properties: { id: `R-${String(++roadN).padStart(3, '0')}`, class: cls, y0, y1 },
    geometry: { type: 'LineString', coordinates: pts.map(fromXY) },
  })
const addChange = (pts, type, subtype, yf, yt, widthM, conf) => {
  const len = lengthKm(pts)
  const mid = pts[Math.floor(pts.length / 2)]
  changes.push({
    type: 'Feature',
    properties: {
      id: `TVX-${String(++chN).padStart(3, '0')}`,
      type, subtype, name: `Near ${nearest(mid)}`,
      length_km: +len.toFixed(2), width_m: widthM,
      area_m2: Math.round(len * 1000 * widthM),
      confidence: +conf.toFixed(2),
      year_from: yf, year_to: yt, sample: true,
    },
    geometry: { type: 'LineString', coordinates: pts.map(fromXY) },
  })
}

addRoad(main, 'highway', 2018, 2024)

// background local roads present throughout
const N = main.length
for (let k = 0; k < 16; k++) {
  const i = 4 + Math.floor(((k + rand() * 0.6) / 16) * (N - 8))
  addRoad(branchFrom(i, between(2, 6), k % 2 ? 1 : -1), 'local', 2018, 2024)
}

// NEW roads: appear in year_to
for (let k = 0; k < 6; k++) {
  const i = 6 + Math.floor(rand() * (N - 14))
  const yt = pick([2020, 2021, 2022, 2023, 2024])
  const yf = Math.max(2018, yt - pick([1, 2]))
  const pts = branchFrom(i, between(1.6, 5.2), k % 2 ? -1 : 1)
  addRoad(pts, 'local', yt, 2024)
  addChange(pts, 'new_road', 'new_link', yf, yt, +between(6.5, 11).toFixed(1), between(0.78, 0.97))
}
// WIDENED sections of the highway
for (let k = 0; k < 5; k++) {
  const from = 6 + Math.floor(((k + rand() * 0.5) / 5) * (N - 22))
  const pts = slice(main, from, Math.round(between(2, 7)))
  const yt = pick([2020, 2021, 2022, 2023])
  addChange(pts, 'widened', 'lane_added', Math.max(2018, yt - 2), yt, +between(3, 6.5).toFixed(1), between(0.8, 0.97))
}
// SURFACE changes on highway and local roads
const subtypes = ['resurfaced', 'resurfaced', 'damaged', 'resurfaced', 'damaged', 'resurfaced', 'damaged']
for (let k = 0; k < 7; k++) {
  const useMain = k % 3 !== 2
  const base = useMain ? main : branchFrom(8 + Math.floor(rand() * (N - 16)), between(1.5, 3), 1)
  const from = useMain ? 4 + Math.floor(rand() * (N - 14)) : 0
  const pts = slice(base, from, Math.round(between(1, 4)))
  if (!useMain) addRoad(base, 'local', 2018, 2024)
  const yt = pick([2019, 2020, 2021, 2022, 2023, 2024])
  addChange(pts, 'surface_change', subtypes[k], Math.max(2018, yt - pick([1, 2])), yt, 7, between(0.71, 0.95))
}
// LOST roads: present until year_from, gone by year_to
for (let k = 0; k < 3; k++) {
  const i = 8 + Math.floor(rand() * (N - 18))
  const yf = pick([2019, 2020, 2021])
  const pts = branchFrom(i, between(1.2, 3.4), k % 2 ? 1 : -1)
  addRoad(pts, 'local', 2018, yf)
  addChange(pts, 'lost_road', 'removed', yf, yf + pick([2, 3]), +between(5, 8).toFixed(1), between(0.72, 0.9))
}

const metadata = {
  sample: true,
  note: 'SAMPLE DATA generated by scripts/generate-sample-data.mjs. Geometry only approximates the Bengaluru-Tumkur corridor. Not model output.',
  region: 'Bengaluru–Tumkur corridor',
  model: { iou: 0.81, f1: 0.89, precision: 0.91, recall: 0.87 },
}

writeFileSync(
  new URL('../public/changes.geojson', import.meta.url),
  JSON.stringify({ type: 'FeatureCollection', metadata, features: changes }),
)
writeFileSync(
  new URL('../public/roads.geojson', import.meta.url),
  JSON.stringify({ type: 'FeatureCollection', metadata: { ...metadata, note: 'SAMPLE road mask. ' + metadata.note }, features: roads }),
)
const km = (t) => changes.filter((c) => c.properties.type === t).reduce((s, c) => s + c.properties.length_km, 0).toFixed(1)
console.log(`changes: ${changes.length}  roads: ${roads.length}  new ${km('new_road')} km, widened ${km('widened')} km, surface ${km('surface_change')} km, lost ${km('lost_road')} km`)
