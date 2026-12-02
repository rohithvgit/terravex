export type Profile = 'full' | 'lite' | 'none'

/**
 * full: globe + sky + stars + intro.
 * lite: flat Mercator map, no globe/sky/stars/auto-rotate (phones, weak devices).
 * none: no WebGL2, so show the static fallback.
 */
export function detectProfile(): Profile {
  if (typeof window === 'undefined') return 'none'
  try {
    const c = document.createElement('canvas')
    if (!c.getContext('webgl2')) return 'none'
  } catch {
    return 'none'
  }
  const nav = navigator as Navigator & { deviceMemory?: number }
  const small = window.matchMedia('(max-width: 767px)').matches
  const touchOnly = window.matchMedia('(hover: none) and (pointer: coarse)').matches
  const weak = (nav.hardwareConcurrency ?? 8) <= 2 || (nav.deviceMemory ?? 8) <= 2
  return small || touchOnly || weak ? 'lite' : 'full'
}

export const prefersReducedMotion = () =>
  typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
