import { eoxTileUrl, s2Layer } from './config'
import type { LngLat } from './types'

/** Fractional slippy-map tile coordinates. */
export function lngLatToTile(lng: number, lat: number, z: number) {
  const n = 2 ** z
  const x = ((lng + 180) / 360) * n
  const r = (lat * Math.PI) / 180
  const y = ((1 - Math.log(Math.tan(r) + 1 / Math.cos(r)) / Math.PI) / 2) * n
  return { x, y }
}

export interface Crop {
  tiles: { url: string; left: number; top: number }[]
  /** line vertices in crop pixel space */
  path: [number, number][]
  width: number
  height: number
}

/**
 * Builds a w*h pixel crop of EOX Sentinel-2 imagery centred on `center`, as a
 * 3x3 grid of 256px tiles. No extra requests beyond ordinary tiles.
 */
export function buildCrop(center: LngLat, line: LngLat[], year: number, z: number, w: number, h: number): Crop {
  const c = lngLatToTile(center[0], center[1], z)
  const tx = Math.floor(c.x), ty = Math.floor(c.y)
  const originX = (tx - 1) * 256, originY = (ty - 1) * 256 // world px of the grid's top-left
  const centerPx = [c.x * 256, c.y * 256]
  const shiftX = w / 2 - (centerPx[0] - originX)
  const shiftY = h / 2 - (centerPx[1] - originY)
  const tiles = []
  for (let dy = 0; dy < 3; dy++) {
    for (let dx = 0; dx < 3; dx++) {
      tiles.push({
        url: eoxTileUrl(s2Layer(year), z, tx - 1 + dx, ty - 1 + dy),
        left: dx * 256 + shiftX,
        top: dy * 256 + shiftY,
      })
    }
  }
  const path = line.map(([lng, lat]) => {
    const p = lngLatToTile(lng, lat, z)
    return [p.x * 256 - originX + shiftX, p.y * 256 - originY + shiftY] as [number, number]
  })
  return { tiles, path, width: w, height: h }
}
