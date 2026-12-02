import { lazy, Suspense } from 'react'
import { DiagnosticsOverlay, ErrorBoundary } from './components/ErrorBoundary'

const Experience = lazy(() => import('./components/Experience'))

export default function App() {
  return (
    <ErrorBoundary>
      <main>
        <Suspense fallback={<div className="boot" role="status" aria-label="Loading TERRAVEX"><span>TERRAVEX</span></div>}>
          <Experience />
        </Suspense>
      </main>
      <DiagnosticsOverlay />
    </ErrorBoundary>
  )
}
