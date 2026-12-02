import { useEffect, useState } from 'react'
import type { ChangeFeature, DatasetMeta, RoadFeature } from '../lib/types'

interface Data {
  changes: ChangeFeature[]
  roads: RoadFeature[]
  meta: DatasetMeta | null
  /** 'model' = real model candidates (unreviewed); 'sample' = invented fallback data */
  dataset: 'model' | 'sample' | null
  error: string | null
}

const load = async (base: string, signal: AbortSignal) => {
  const [c, r] = await Promise.all(
    ['changes', 'roads'].map((n) =>
      fetch(`${base}/${n}.geojson`, { signal }).then((res) => {
        if (!res.ok) throw new Error(`${base}/${n}.geojson: HTTP ${res.status}`)
        return res.json()
      }),
    ),
  )
  return { changes: c.features as ChangeFeature[], roads: r.features as RoadFeature[], meta: c.metadata as DatasetMeta }
}

/** Loads /changes.geojson + /roads.geojson (model candidates). If they are missing, falls back to the clearly marked sample set in /sample. */
export function useChangeData(): Data {
  const [state, setState] = useState<Data>({ changes: [], roads: [], meta: null, dataset: null, error: null })

  useEffect(() => {
    const ac = new AbortController()
    load('', ac.signal)
      .catch((first) => {
        if (first?.name === 'AbortError') throw first
        console.warn('[TERRAVEX] model candidates not found, falling back to SAMPLE data:', first)
        return load('/sample', ac.signal)
      })
      .then((d) => setState({ ...d, dataset: d.meta?.sample === false ? 'model' : 'sample', error: null }))
      .catch((e) => {
        if (e?.name !== 'AbortError') setState((s) => ({ ...s, error: String(e) }))
      })
    return () => ac.abort()
  }, [])

  return state
}
