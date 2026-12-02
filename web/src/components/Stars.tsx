import { useEffect, useRef } from 'react'

/** Static procedural star field drawn once behind the (transparent) globe canvas. */
export default function Stars() {
  const ref = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const c = ref.current
    if (!c) return
    const draw = () => {
      const w = (c.width = Math.round(window.innerWidth * 1.5))
      const h = (c.height = Math.round(window.innerHeight * 1.5))
      const ctx = c.getContext('2d')!
      ctx.clearRect(0, 0, w, h)
      let s = 1337
      const rnd = () => ((s = (Math.imul(s, 1664525) + 1013904223) | 0) >>> 0) / 4294967296
      const count = Math.round((w * h) / 2600)
      for (let i = 0; i < count; i++) {
        const x = rnd() * w, y = rnd() * h
        const m = rnd()
        const r = m > 0.985 ? 1.6 : m > 0.9 ? 1.1 : 0.7
        const tint = rnd()
        ctx.fillStyle =
          tint > 0.8 ? `rgba(160,215,255,${0.45 + m * 0.5})` : tint > 0.65 ? `rgba(255,235,210,${0.4 + m * 0.5})` : `rgba(235,244,255,${0.3 + m * 0.6})`
        ctx.beginPath()
        ctx.arc(x, y, r, 0, Math.PI * 2)
        ctx.fill()
      }
    }
    draw()
    let t = 0
    const onResize = () => {
      clearTimeout(t)
      t = window.setTimeout(draw, 200)
    }
    window.addEventListener('resize', onResize)
    return () => {
      clearTimeout(t)
      window.removeEventListener('resize', onResize)
    }
  }, [])

  return <canvas ref={ref} className="stars" aria-hidden />
}
