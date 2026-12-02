import { useEffect, useImperativeHandle, useMemo, useRef, type Ref } from 'react'
import '../lib/maplibreSetup'
import { Map as MapLibreMap, type IControl } from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import { MapLibreOverlay } from '@deck.gl/maplibre'
import { GeoJsonLayer, ScatterplotLayer } from '@deck.gl/layers'
import { GLOBE_HOME, PRIMARY_REGION, REGIONS, TYPE_META } from '../lib/config'
import { applyYear, buildStyle, initYear } from '../lib/mapStyle'
import { reportError } from '../lib/diagnostics'
import type { ChangeFeature, CompareState, LayerState, LngLat, Phase, Region, RoadFeature } from '../lib/types'

export interface MapHandle {
  zoomIn(): void
  zoomOut(): void
  flyHome(): void
  flyToRegion(r: Region): void
  flyToChange(f: ChangeFeature): void
}

interface Props {
  handleRef: Ref<MapHandle>
  lite: boolean
  reduced: boolean
  active: boolean
  phase: Phase
  year: number
  compare: CompareState
  layers: LayerState
  changes: ChangeFeature[]
  roads: RoadFeature[]
  selectedId: string | null
  onInteract: () => void
  onSelect: (id: string) => void
  onRegion: (r: Region) => void
}

const asData = (x: unknown) => x as never
const rgba = (f: unknown, a: number): [number, number, number, number] => {
  const [r, g, b] = TYPE_META[(f as ChangeFeature).properties.type].rgb
  return [r, g, b, a]
}
const mid = (f: ChangeFeature): LngLat => f.geometry.coordinates[Math.floor(f.geometry.coordinates.length / 2)]

interface Frame {
  p: Props
  changesFC: unknown
  roadsFC: unknown
  selectedFC: unknown
}

function buildLayers(map: MapLibreMap, fr: Frame, t: number) {
  const { p } = fr
  const out = []
  const markersVisible = p.phase !== 'study' && map.getZoom() < 7

  const study = p.phase === 'study'

  if (p.layers.mask && study) {
    out.push(
      new GeoJsonLayer({
        id: 'roads-mask',
        data: asData(fr.roadsFC),
        getLineColor: [150, 235, 255, 175],
        getLineWidth: 12,
        lineWidthUnits: 'meters',
        lineWidthMinPixels: 1.4,
        lineWidthMaxPixels: 5,
        lineCapRounded: true,
        lineJointRounded: true,
      }),
    )
  }
  if (p.layers.changes && study) {
    const onClick = (info: { object?: unknown }) => {
      if (info.object) p.onSelect((info.object as ChangeFeature).properties.id)
    }
    out.push(
      new GeoJsonLayer({
        id: 'changes-glow',
        data: asData(fr.changesFC),
        pickable: true,
        onClick,
        getLineColor: (f) => rgba(f, 62),
        getLineWidth: 80,
        lineWidthUnits: 'meters',
        lineWidthMinPixels: 12,
        lineCapRounded: true,
        lineJointRounded: true,
      }),
      new GeoJsonLayer({
        id: 'changes-core',
        data: asData(fr.changesFC),
        getLineColor: (f) => rgba(f, 255),
        getLineWidth: 24,
        lineWidthUnits: 'meters',
        lineWidthMinPixels: 3.4,
        lineCapRounded: true,
        lineJointRounded: true,
      }),
    )
    if (p.selectedId) {
      out.push(
        new GeoJsonLayer({
          id: 'changes-selected',
          data: asData(fr.selectedFC),
          getLineColor: [255, 255, 255, 235],
          getLineWidth: 40,
          lineWidthUnits: 'meters',
          lineWidthMinPixels: 6,
          lineCapRounded: true,
        }),
      )
    }
  }
  if (markersVisible) {
    const ph = p.reduced ? 0.35 : (t * 0.00045) % 1
    const ph2 = (ph + 0.5) % 1
    for (const [id, phase] of [['pulse-a', ph], ['pulse-b', ph2]] as const) {
      out.push(
        new ScatterplotLayer<Region>({
          id: `region-${id}`,
          data: REGIONS,
          getPosition: (r) => r.center,
          radiusUnits: 'pixels',
          getRadius: 7 + phase * 34,
          getFillColor: (r) => (r.hasData ? [34, 211, 238, Math.round(140 * (1 - phase))] : [96, 165, 250, Math.round(110 * (1 - phase))]),
          stroked: false,
          updateTriggers: { getRadius: phase, getFillColor: phase },
        }),
      )
    }
    out.push(
      new ScatterplotLayer<Region>({
        id: 'region-core',
        data: REGIONS,
        pickable: true,
        onClick: (info) => info.object && p.onRegion(info.object),
        getPosition: (r) => r.center,
        radiusUnits: 'pixels',
        getRadius: 5.5,
        getFillColor: (r) => (r.hasData ? [165, 243, 252, 255] : [147, 197, 253, 235]),
        stroked: true,
        getLineColor: [255, 255, 255, 220],
        lineWidthUnits: 'pixels',
        getLineWidth: 1.4,
      }),
    )
  }
  return out
}

export default function MapView(props: Props) {
  const { handleRef, lite, reduced, compare } = props
  const containerRef = useRef<HTMLDivElement>(null)
  const compareEl = useRef<HTMLDivElement>(null)
  const mapRef = useRef<MapLibreMap | null>(null)
  const cmpRef = useRef<MapLibreMap | null>(null)
  const overlayRef = useRef<MapLibreOverlay | null>(null)
  const readyRef = useRef(false)
  const interacted = useRef(false)
  const rotating = useRef(false)

  // derived data, stable identities so deck.gl does not re-upload each frame
  const changesFC = useMemo(() => ({ type: 'FeatureCollection', features: props.changes }), [props.changes])
  const roadsFC = useMemo(
    () => ({
      type: 'FeatureCollection',
      features: props.roads.filter((r) => r.properties.y0 <= props.year && props.year <= r.properties.y1),
    }),
    [props.roads, props.year],
  )
  const selectedFC = useMemo(
    () => ({ type: 'FeatureCollection', features: props.changes.filter((c) => c.properties.id === props.selectedId) }),
    [props.changes, props.selectedId],
  )

  const frame = useRef<Frame>({ p: props, changesFC, roadsFC, selectedFC })
  useEffect(() => {
    frame.current = { p: props, changesFC, roadsFC, selectedFC }
  })

  const pushFailed = useRef(false)
  const push = () => {
    const map = mapRef.current, overlay = overlayRef.current
    if (!map || !overlay || !readyRef.current || pushFailed.current) return
    try {
      overlay.setProps({ layers: buildLayers(map, frame.current, performance.now()) })
    } catch (err) {
      pushFailed.current = true // stop the per-frame loop from repeating the same failure
      reportError('deck.gl layers', err)
    }
  }

  /* ---------- imperative handle ---------- */
  useImperativeHandle(handleRef, () => ({
    zoomIn: () => mapRef.current?.zoomTo(mapRef.current.getZoom() + 1, { duration: reduced ? 0 : 450 }),
    zoomOut: () => mapRef.current?.zoomTo(mapRef.current.getZoom() - 1, { duration: reduced ? 0 : 450 }),
    flyHome: () =>
      mapRef.current?.flyTo({ ...GLOBE_HOME, duration: reduced ? 0 : 2600, essential: true }),
    flyToRegion: (r) =>
      mapRef.current?.flyTo({ center: r.center, zoom: r.zoom, pitch: 0, bearing: 0, duration: reduced ? 0 : 3200, essential: true }),
    flyToChange: (f) => {
      const len = f.properties.length_km
      mapRef.current?.flyTo({
        center: mid(f),
        zoom: len > 3 ? 13.2 : len > 1.5 ? 14 : 14.8,
        pitch: lite ? 0 : 35,
        duration: reduced ? 0 : 2400,
        essential: true,
      })
    },
  }))

  /* ---------- map lifecycle ---------- */
  useEffect(() => {
    const container = containerRef.current
    if (!container) return
    const dpr = Math.min(window.devicePixelRatio || 1, lite ? 1.5 : 2)
    let map: MapLibreMap
    try {
      map = new MapLibreMap({
        container,
        style: buildStyle({ year: frame.current.p.year, lite }),
        center: lite ? PRIMARY_REGION.center : [74, 8],
        zoom: lite ? PRIMARY_REGION.zoom : 1.15,
        pitch: lite ? 0 : 80,
        maxPitch: 85,
        minZoom: 0.6,
        maxZoom: 16.5,
        attributionControl: false,
        pixelRatio: dpr,
        fadeDuration: 150,
        canvasContextAttributes: { antialias: !lite },
      })
    } catch (err) {
      const gl2 = !!document.createElement('canvas').getContext('webgl2')
      reportError(gl2 ? 'map init' : 'WebGL2 unavailable', err)
      return
    }
    mapRef.current = map
    pushFailed.current = false
    map.on('error', (e) => reportError('map error', (e as { error?: unknown }).error ?? e))
    initYear(map, frame.current.p.year)

    const interact = () => {
      if (interacted.current) return
      interacted.current = true
      rotating.current = false
      frame.current.p.onInteract()
    }
    map.on('movestart', (e) => {
      if ((e as { originalEvent?: unknown }).originalEvent) interact()
    })

    map.on('load', () => {
      try {
        const overlay = new MapLibreOverlay({ layers: [], useDevicePixels: dpr })
        map.addControl(overlay as unknown as IControl)
        overlayRef.current = overlay
        readyRef.current = true
      } catch (err) {
        reportError('deck.gl overlay init', err)
      }
      push()

      try {
        if (lite) return
        if (reduced) {
          map.jumpTo({ ...GLOBE_HOME })
          return
        }
        map.flyTo({ ...GLOBE_HOME, duration: 7500, curve: 1.2, essential: true, easing: (t) => 1 - Math.pow(1 - t, 3) })
        map.once('moveend', () => {
          if (!interacted.current && frame.current.p.phase !== 'study') rotating.current = true
        })
      } catch (err) {
        reportError('intro fly-in', err)
      }
    })

    let raf = 0
    let last = performance.now()
    const tick = (now: number) => {
      raf = requestAnimationFrame(tick)
      const dt = Math.min((now - last) / 1000, 0.1)
      last = now
      const p = frame.current.p
      if (!p.active || !readyRef.current) return
      try {
        if (rotating.current && p.phase !== 'study') {
          const c = map.getCenter()
          map.setCenter([c.lng + dt * 3.2, c.lat])
        }
        if (!reduced && p.phase !== 'study' && map.getZoom() < 7) push()
      } catch (err) {
        rotating.current = false
        reportError('render loop', err)
      }
    }
    raf = requestAnimationFrame(tick)

    return () => {
      cancelAnimationFrame(raf)
      readyRef.current = false
      overlayRef.current?.finalize()
      overlayRef.current = null
      map.remove()
      mapRef.current = null
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lite, reduced])

  /* ---------- reactive updates ---------- */
  useEffect(() => {
    const map = mapRef.current
    if (map && readyRef.current && map.isStyleLoaded()) applyYear(map, props.year)
  }, [props.year])

  useEffect(() => {
    if (props.phase === 'study') rotating.current = false
    push()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [props.layers, props.phase, changesFC, roadsFC, selectedFC, props.changes])

  // after the map's own events move things (zoom crossing 7 toggles markers)
  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    map.on('zoomend', push)
    return () => {
      map.off('zoomend', push)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lite, reduced])

  /* ---------- compare (before/after) map ---------- */
  useEffect(() => {
    const main = mapRef.current
    const el = compareEl.current
    if (!compare.on || !main || !el) return
    const dpr = Math.min(window.devicePixelRatio || 1, lite ? 1.5 : 2)
    const cm = new MapLibreMap({
      container: el,
      style: buildStyle({ year: frame.current.p.compare.a, lite }),
      center: main.getCenter(),
      zoom: main.getZoom(),
      pitch: main.getPitch(),
      bearing: main.getBearing(),
      maxPitch: 85,
      interactive: false,
      attributionControl: false,
      pixelRatio: dpr,
      fadeDuration: 0,
    })
    initYear(cm, frame.current.p.compare.a)
    cmpRef.current = cm
    const sync = () =>
      cm.jumpTo({ center: main.getCenter(), zoom: main.getZoom(), pitch: main.getPitch(), bearing: main.getBearing() })
    main.on('move', sync)
    return () => {
      main.off('move', sync)
      cm.remove()
      cmpRef.current = null
    }
  }, [compare.on, lite])

  useEffect(() => {
    const cm = cmpRef.current
    if (!cm || !compare.on) return
    if (cm.isStyleLoaded()) applyYear(cm, compare.a)
    else cm.once('load', () => applyYear(cm, compare.a))
  }, [compare.a, compare.on])

  return (
    <div className="mapview">
      <div ref={containerRef} className="mapview__map" />
      {compare.on && (
        <div
          ref={compareEl}
          className="mapview__compare"
          style={{ clipPath: `inset(0 ${100 - compare.pos}% 0 0)` }}
        />
      )}
    </div>
  )
}
