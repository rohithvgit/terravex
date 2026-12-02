import { setWorkerUrl } from 'maplibre-gl'
// maplibre-gl v6 derives its worker URL from import.meta.url. Vite's dependency
// pre-bundling moves maplibre-gl.mjs into node_modules/.vite/deps, so that guess
// points at a file that doesn't exist ("Worker failed to load"). The worker file is
// self-contained, so hand MapLibre a URL Vite resolves itself (dev and build).
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url'

setWorkerUrl(workerUrl)
