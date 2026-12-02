import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import MapView, { type MapHandle } from './MapView'
import Stars from './Stars'
import Intro from './Intro'
import GlobeFallback from './GlobeFallback'
import CompareHandle from './CompareHandle'
import StatCards from './panels/StatCards'
import ChangeList from './panels/ChangeList'
import ChangeCard from './panels/ChangeCard'
import LayerToggles from './panels/LayerToggles'
import TimeBar from './panels/TimeBar'
import ZoomControls from './panels/ZoomControls'
import Attribution from './panels/Attribution'
import { useChangeData } from '../hooks/useChangeData'
import { detectProfile } from '../lib/device'
import { DEFAULT_YEAR, PRIMARY_REGION, TYPE_ORDER } from '../lib/config'
import type { ChangeType, CompareState, LayerState, Phase, Region } from '../lib/types'
import '../styles/experience.css'

const slide = (x: number, reduced: boolean) => ({
  initial: reduced ? false : { opacity: 0, x },
  animate: { opacity: 1, x: 0 },
  exit: { opacity: 0, x, transition: { duration: 0.25 } },
  transition: { duration: 0.6, ease: [0.16, 1, 0.3, 1] as const },
})

export default function Experience() {
  const [profile] = useState(detectProfile)
  if (profile === 'none') return <GlobeFallback />
  return <Stage lite={profile === 'lite'} />
}

function Stage({ lite }: { lite: boolean }) {
  const reduced = useReducedMotion() ?? false
  const { changes, roads, meta, dataset, error } = useChangeData()
  const isSample = dataset === 'sample'   // false while loading, so "sample" never flashes up for real data
  const [hideFlagged, setHideFlagged] = useState(false)

  const [phase, setPhase] = useState<Phase>(lite ? 'study' : 'intro')
  const [year, setYear] = useState(DEFAULT_YEAR)
  const [compare, setCompare] = useState<CompareState>({ on: false, a: 2018, b: 2024, pos: 50 })
  const [layers, setLayers] = useState<LayerState>({ sat: true, mask: true, changes: true })
  const [filters, setFilters] = useState<Set<ChangeType>>(() => new Set(TYPE_ORDER))
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [active, setActive] = useState(true)

  const handle = useRef<MapHandle>(null)
  const root = useRef<HTMLDivElement>(null)

  // pause animation loops when the experience is offscreen
  useEffect(() => {
    const el = root.current
    if (!el) return
    const io = new IntersectionObserver(([e]) => setActive(e.isIntersecting))
    io.observe(el)
    return () => io.disconnect()
  }, [])

  const visible = useMemo(
    () => changes.filter((c) => filters.has(c.properties.type) && !(hideFlagged && (c.properties.suspect_flags?.length ?? 0) > 0)),
    [changes, filters, hideFlagged],
  )
  const selected = useMemo(() => changes.find((c) => c.properties.id === selectedId) ?? null, [changes, selectedId])

  const onInteract = useCallback(() => setPhase((p) => (p === 'intro' ? 'globe' : p)), [])

  const enterStudy = useCallback(() => {
    setPhase('study')
    handle.current?.flyToRegion(PRIMARY_REGION)
  }, [])

  const backToGlobe = useCallback(() => {
    setPhase('globe')
    setSelectedId(null)
    setCompare((c) => ({ ...c, on: false }))
    handle.current?.flyHome()
  }, [])

  const onRegion = useCallback(
    (r: Region) => {
      if (r.hasData) return enterStudy()
      handle.current?.flyToRegion(r)
      setNotice(`${r.name}: no data for this region yet. Only ${PRIMARY_REGION.name} has change data.`)
      window.setTimeout(() => setNotice(null), 4500)
    },
    [enterStudy],
  )

  const onSelect = useCallback(
    (id: string) => {
      setSelectedId(id)
      const f = changes.find((c) => c.properties.id === id)
      if (f) handle.current?.flyToChange(f)
    },
    [changes],
  )

  const toggleFilter = (t: ChangeType) =>
    setFilters((s) => {
      const n = new Set(s)
      if (n.has(t)) n.delete(t)
      else n.add(t)
      return n
    })

  const patchCompare = useCallback(
    (patch: Partial<CompareState>) => setCompare((c) => ({ ...c, ...patch })),
    [],
  )

  const study = phase === 'study'
  const effectiveYear = compare.on ? compare.b : year

  return (
    <div ref={root} className={`stage${layers.sat ? '' : ' stage--nosat'}${compare.on ? ' stage--compare' : ''}`}>
      {!lite && <Stars />}
      <MapView
        handleRef={handle}
        lite={lite}
        reduced={reduced}
        active={active}
        phase={phase}
        year={effectiveYear}
        compare={compare}
        layers={layers}
        changes={visible}
        roads={roads}
        selectedId={selectedId}
        onInteract={onInteract}
        onSelect={onSelect}
        onRegion={onRegion}
      />
      <div className="stage__vignette" aria-hidden />

      <AnimatePresence>{phase === 'intro' && <Intro reduced={reduced} onStart={enterStudy} />}</AnimatePresence>

      {phase !== 'intro' && (
        <header className="brand">
          <span className="brand__mark">TERRAVEX</span>
          <span className="brand__tag">AI-Powered Geospatial Infrastructure Intelligence</span>
          {study && (
            <button className="btn btn--ghost btn--sm brand__back" onClick={backToGlobe}>← Globe</button>
          )}
        </header>
      )}

      {phase === 'globe' && (
        <motion.div className="cta-dock" {...slide(0, reduced)}>
          <button className="btn btn--primary" onClick={enterStudy}>Enter {PRIMARY_REGION.name}</button>
        </motion.div>
      )}

      <AnimatePresence>
        {study && (
          <motion.div key="left" className="col col--left" {...slide(-40, reduced)}>
            <ChangeList all={changes} visible={visible} filters={filters} selectedId={selectedId}
              onToggle={toggleFilter} onSelect={onSelect} isSample={isSample} hideFlagged={hideFlagged} onHideFlagged={setHideFlagged} />
          </motion.div>
        )}
        {study && (
          <motion.div key="right" className="col col--right" {...slide(40, reduced)}>
            <StatCards changes={changes} meta={meta} isSample={isSample} reduced={reduced} />
            <LayerToggles layers={layers} onChange={(k) => setLayers((l) => ({ ...l, [k]: !l[k] }))} report={visible} isSample={isSample} />
          </motion.div>
        )}
        {study && (
          <motion.div key="time" className="dock" {...slide(0, reduced)}>
            <TimeBar year={year} onYear={setYear} compare={compare} onCompare={patchCompare} />
          </motion.div>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {study && selected && (
          <ChangeCard key={selected.properties.id} feature={selected} reduced={reduced} onClose={() => setSelectedId(null)} />
        )}
      </AnimatePresence>

      {study && compare.on && (
        <CompareHandle pos={compare.pos} a={compare.a} b={compare.b} onChange={(pos) => patchCompare({ pos })} />
      )}

      <ZoomControls
        onIn={() => handle.current?.zoomIn()}
        onOut={() => handle.current?.zoomOut()}
        onReset={backToGlobe}
      />

      {study && dataset && (
        <div className={`datatag${isSample ? ' datatag--sample' : ''}`} role="note">
          {isSample ? (
            <><b>SAMPLE DATA</b> · invented for demonstration; the model output was not found</>
          ) : (
            <><b>Model candidates, unreviewed</b> · no accuracy measured · expect many false positives</>
          )}
        </div>
      )}
      {notice && <div className="notice glass" role="status">{notice}</div>}
      {error && <div className="notice glass notice--err" role="alert">Could not load data: {error}</div>}
      <Attribution />
    </div>
  )
}
