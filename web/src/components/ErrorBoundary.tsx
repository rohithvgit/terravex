import { Component, type ErrorInfo, type ReactNode } from 'react'
import { dismissError, useDiagnostics } from '../lib/diagnostics'

interface State {
  error: Error | null
  componentStack: string
}

/** Catches render errors (including failed lazy imports) and shows them on screen. */
export class ErrorBoundary extends Component<{ children: ReactNode }, State> {
  state: State = { error: null, componentStack: '' }

  static getDerivedStateFromError(error: Error): Partial<State> {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('[TERRAVEX:render]', error, info.componentStack)
    this.setState({ componentStack: info.componentStack ?? '' })
  }

  render() {
    const { error, componentStack } = this.state
    if (!error) return this.props.children
    return (
      <div className="errscreen" role="alert">
        <h1>TERRAVEX failed to render</h1>
        <p className="errscreen__msg">{error.message}</p>
        <pre>{error.stack}</pre>
        {componentStack && (
          <>
            <h2>Component stack</h2>
            <pre>{componentStack}</pre>
          </>
        )}
        <button className="btn btn--ghost btn--sm" onClick={() => location.reload()}>Reload</button>
      </div>
    )
  }
}

/** Non-fatal errors from async code (map init, layers, WebGL) shown over the UI. */
export function DiagnosticsOverlay() {
  const items = useDiagnostics()
  if (!items.length) return null
  return (
    <div className="diag" role="alert">
      {items.map((d) => (
        <div className="diag__item" key={d.id}>
          <div className="diag__head">
            <b>{d.source}</b>
            <button onClick={() => dismissError(d.id)} aria-label="Dismiss">×</button>
          </div>
          <p>{d.message}</p>
          {d.stack && <pre>{d.stack}</pre>}
        </div>
      ))}
    </div>
  )
}
