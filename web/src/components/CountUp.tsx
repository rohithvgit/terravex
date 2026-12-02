import { useEffect, useRef, useState } from 'react'
import { animate, useInView } from 'motion/react'

interface Props {
  value: number
  decimals?: number
  suffix?: string
  reduced: boolean
}

export default function CountUp({ value, decimals = 0, suffix = '', reduced }: Props) {
  const ref = useRef<HTMLSpanElement>(null)
  const inView = useInView(ref, { once: true })
  const [v, setV] = useState(0)
  const from = useRef(0)

  useEffect(() => {
    if (reduced || !inView) return
    const ctrl = animate(from.current, value, {
      duration: 1.5,
      ease: [0.16, 1, 0.3, 1],
      onUpdate: (x) => {
        from.current = x
        setV(x)
      },
    })
    return () => ctrl.stop()
  }, [inView, value, reduced])

  return (
    <span ref={ref}>
      {(reduced ? value : v).toFixed(decimals)}
      {suffix}
    </span>
  )
}
