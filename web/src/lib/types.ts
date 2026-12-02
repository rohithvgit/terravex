export type ChangeType = 'new_road' | 'widened' | 'surface_change' | 'lost_road'
export type LngLat = [number, number]

export interface LineGeometry {
  type: 'LineString'
  coordinates: LngLat[]
}

export interface ChangeProps {
  id: string
  type: ChangeType
  subtype: string
  name: string
  length_km: number
  width_m: number
  area_m2: number
  /** sample data: invented; model candidates: an UNCALIBRATED model score (not a probability the change is real) */
  confidence: number
  year_from: number
  year_to: number
  sample: boolean
  /** model candidates only */
  needs_review?: boolean
  qa_flags?: string[]
  /** heuristic "check this first" flags (water-level change, cloud/haze/shadow, field/crop edge, ...). Untuned; no flag does NOT mean confirmed. */
  suspect_flags?: string[]
  info_flags?: string[]
  osm_major_overlap?: number | null
}
export interface ChangeFeature {
  type: 'Feature'
  properties: ChangeProps
  geometry: LineGeometry
}

export interface RoadProps {
  id: string
  class: string
  y0: number
  y1: number
  /** model roads only: predicted in both years / only 2024 / only 2019 */
  epoch?: string
}
export interface RoadFeature {
  type: 'Feature'
  properties: RoadProps
  geometry: LineGeometry
}

export interface ModelMetrics {
  iou: number
  f1: number
  precision: number
  recall: number
}
export interface DatasetMeta {
  /** true = invented sample data; false = model output (unreviewed) */
  sample: boolean
  note?: string
  region?: string
  /** sample data only. null/absent for model output: no accuracy has been measured. */
  model?: ModelMetrics | null
  status?: string
  limits?: string[]
  model_variant?: string
  /** agreement between the road model and OSM labels on held-out tiles, as reported from a training run. NOT accuracy. */
  reference?: { road_model_vs_osm_test_f1?: number; meaning?: string; source?: string }
}

export interface Region {
  id: string
  name: string
  center: LngLat
  zoom: number
  /** true when a changes.geojson exists for this region */
  hasData: boolean
}

export interface LayerState {
  sat: boolean
  mask: boolean
  changes: boolean
}
export interface CompareState {
  on: boolean
  a: number
  b: number
  /** swipe handle position, percent from the left */
  pos: number
}
export type Phase = 'intro' | 'globe' | 'study'
