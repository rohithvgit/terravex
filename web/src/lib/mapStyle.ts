import type { Map as MapLibreMap, StyleSpecification, LayerSpecification } from 'maplibre-gl'
import { YEARS, eoxTiles, s2Layer } from './config'

const BASE_ID = 'bluemarble'
export const yearLayerId = (y: number) => `s2-${y}`

interface StyleOpts {
  year: number
  lite: boolean
}

/**
 * Raster stack, bottom to top: seven Sentinel-2 cloudless year layers, then a
 * darkened NASA Blue Marble that fades out between zoom 3.5 and 6. That gives a
 * dark satellite Earth from space and true Sentinel-2 detail on approach.
 */
export function buildStyle({ year, lite }: StyleOpts): StyleSpecification {
  const sources: StyleSpecification['sources'] = {
    [BASE_ID]: { type: 'raster', tiles: [eoxTiles('bluemarble')], tileSize: 256, maxzoom: 8 },
  }
  const layers: LayerSpecification[] = []

  for (const y of YEARS) {
    sources[yearLayerId(y)] = {
      type: 'raster',
      tiles: [eoxTiles(s2Layer(y))],
      tileSize: 256,
      maxzoom: 15,
    }
    layers.push({
      id: yearLayerId(y),
      type: 'raster',
      source: yearLayerId(y),
      minzoom: lite ? 0 : 2.5,
      layout: { visibility: y === year ? 'visible' : 'none' },
      paint: {
        'raster-opacity': y === year ? 1 : 0,
        'raster-fade-duration': 250,
        'raster-saturation': -0.05,
        'raster-brightness-max': 0.95,
      },
    })
  }

  layers.push({
    id: BASE_ID,
    type: 'raster',
    source: BASE_ID,
    maxzoom: 6.2,
    paint: {
      'raster-opacity': ['interpolate', ['linear'], ['zoom'], 0, 1, 3.5, 1, 6, 0],
      'raster-brightness-max': 0.55,
      'raster-contrast': 0.18,
      'raster-saturation': -0.15,
      'raster-fade-duration': 0,
    },
  })

  const style: StyleSpecification = { version: 8, sources, layers }
  if (!lite) {
    style.projection = { type: 'globe' }
    style.sky = {
      'sky-color': '#1d63d8',
      'horizon-color': '#6fe3ff',
      'fog-color': '#0a1830',
      'sky-horizon-blend': 0.55,
      'horizon-fog-blend': 0.6,
      'atmosphere-blend': ['interpolate', ['linear'], ['zoom'], 0, 1, 5, 1, 7.5, 0],
    }
  }
  return style
}

const current = new WeakMap<MapLibreMap, number>()
/** Tell applyYear which year the style was built with, so the first call is a no-op. */
export const initYear = (map: MapLibreMap, year: number) => current.set(map, year)

/** Crossfade to a year: the incoming layer is raised above the rest and fades in. */
export function applyYear(map: MapLibreMap, year: number, instant = false) {
  if (current.get(map) === year) return
  const id = yearLayerId(year)
  if (!map.getLayer(id)) return
  current.set(map, year)

  const hideOthers = () => {
    if (current.get(map) !== year) return
    for (const y of YEARS) {
      const lid = yearLayerId(y)
      if (y === year || !map.getLayer(lid)) continue
      map.setPaintProperty(lid, 'raster-opacity-transition', { duration: 0, delay: 0 })
      map.setPaintProperty(lid, 'raster-opacity', 0)
      map.setLayoutProperty(lid, 'visibility', 'none')
    }
  }

  map.setLayoutProperty(id, 'visibility', 'visible')
  if (instant) {
    map.setPaintProperty(id, 'raster-opacity-transition', { duration: 0, delay: 0 })
    map.setPaintProperty(id, 'raster-opacity', 1)
    hideOthers()
    return
  }
  map.moveLayer(id, BASE_ID)
  map.setPaintProperty(id, 'raster-opacity-transition', { duration: 0, delay: 0 })
  map.setPaintProperty(id, 'raster-opacity', 0)
  requestAnimationFrame(() => {
    if (current.get(map) !== year) return
    map.setPaintProperty(id, 'raster-opacity-transition', { duration: 700, delay: 0 })
    map.setPaintProperty(id, 'raster-opacity', 1)
  })
  window.setTimeout(hideOthers, 780)
}
