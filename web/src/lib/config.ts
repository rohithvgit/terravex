import type { ChangeType, Region } from './types'

/** Years with a Sentinel-2 cloudless mosaic on EOX. */
export const YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024] as const
export const DEFAULT_YEAR = 2024

/**
 * Study regions. Edit this list to change the pulsing markers on the globe.
 * Only a region with `hasData: true` has a changes.geojson (see public/).
 */
export const REGIONS: Region[] = [
  { id: 'blr-tumkur', name: 'Bengaluru–Tumkur Corridor', center: [77.3, 13.19], zoom: 9.6, hasData: true },
  { id: 'hyd-orr', name: 'Hyderabad Outer Ring Road', center: [78.4, 17.4], zoom: 9, hasData: false },
  { id: 'che-blr', name: 'Chennai–Bengaluru Expressway', center: [79.4, 12.95], zoom: 8.2, hasData: false },
]
export const PRIMARY_REGION = REGIONS[0]

export const GLOBE_HOME = { center: [62, 16] as [number, number], zoom: 2.2, pitch: 0, bearing: 0 }

export const TYPE_META: Record<ChangeType, { label: string; short: string; rgb: [number, number, number]; css: string }> = {
  new_road: { label: 'New road', short: 'New', rgb: [34, 211, 238], css: '#22d3ee' },
  widened: { label: 'Widened', short: 'Widened', rgb: [59, 130, 246], css: '#3b82f6' },
  surface_change: { label: 'Surface change', short: 'Surface', rgb: [245, 158, 11], css: '#f59e0b' },
  lost_road: { label: 'Lost road', short: 'Lost', rgb: [239, 68, 68], css: '#ef4444' },
}
export const TYPE_ORDER: ChangeType[] = ['new_road', 'widened', 'surface_change', 'lost_road']

const EOX = 'https://tiles.maps.eox.at/wmts/1.0.0'
export const eoxTiles = (layer: string) => `${EOX}/${layer}_3857/default/g/{z}/{y}/{x}.jpg`
export const eoxTileUrl = (layer: string, z: number, x: number, y: number) =>
  `${EOX}/${layer}_3857/default/g/${z}/${y}/${x}.jpg`
export const s2Layer = (year: number) => `s2cloudless-${year}`

/** Plain-language meaning of the heuristic warning flags on model candidates (untuned; "check first", not "wrong"). */
export const FLAG_TEXT: Record<string, string> = {
  road_like_signal_in_both_years: 'A road-like line is already visible in the other year: likely a model miss, not a change',
  possible_water_level_change: 'Water appears or disappears next to it: shoreline or lake-level change',
  possible_cloud_haze_or_shadow: 'Few clear observations or a local brightness jump: cloud, haze or shadow',
  possible_field_or_crop_edge: 'The surroundings changed a lot in vegetation: crop, ploughing or field edge',
  not_linear: 'Short or compact shape, not road-like',
  osm_2026_shows_road_here: 'OpenStreetMap (2026) shows a road here, so it probably was not lost',
}
