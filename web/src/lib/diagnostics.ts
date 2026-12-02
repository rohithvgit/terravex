import { useSyncExternalStore } from 'react'

export interface Diag {
  id: number
  source: string
  message: string
  stack?: string
}

let items: Diag[] = []
let nextId = 1
const subs = new Set<() => void>()
const emit = () => subs.forEach((s) => s())

/** Log an error to the console and show it on screen. */
export function reportError(source: string, err: unknown) {
  const e = err instanceof Error ? err : new Error(typeof err === 'string' ? err : JSON.stringify(err))
  console.error(`[TERRAVEX:${source}]`, err)
  if (items.some((i) => i.source === source && i.message === e.message)) return
  items = [...items, { id: nextId++, source, message: e.message, stack: e.stack }]
  emit()
}

export const dismissError = (id: number) => {
  items = items.filter((i) => i.id !== id)
  emit()
}

export function useDiagnostics(): Diag[] {
  return useSyncExternalStore(
    (cb) => {
      subs.add(cb)
      return () => subs.delete(cb)
    },
    () => items,
  )
}

/** Surface uncaught errors and unhandled promise rejections too. */
export function installGlobalHandlers() {
  window.addEventListener('error', (e) => reportError('window.error', e.error ?? e.message))
  window.addEventListener('unhandledrejection', (e) => reportError('unhandled-rejection', e.reason))
}
