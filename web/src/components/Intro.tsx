import { motion } from 'motion/react'
import { PRIMARY_REGION } from '../lib/config'

interface Props {
  reduced: boolean
  onStart: () => void
}

const rise = (delay: number, reduced: boolean) =>
  reduced
    ? {}
    : {
        initial: { opacity: 0, y: 22 },
        animate: { opacity: 1, y: 0 },
        transition: { duration: 1, delay, ease: [0.16, 1, 0.3, 1] as const },
      }

/** Large cinematic title card. Fades out on the first real interaction. */
export default function Intro({ reduced, onStart }: Props) {
  return (
    <motion.div
      className="intro"
      exit={{ opacity: 0, y: -12, transition: { duration: 0.7 } }}
    >
      <motion.p className="intro__eyebrow" {...rise(1.2, reduced)}>
        <span className="dot-pulse" /> Road surface change detection
      </motion.p>
      <motion.h1 className="intro__wordmark" {...rise(1.4, reduced)}>
        TERRAVEX
      </motion.h1>
      <motion.p className="intro__tagline" {...rise(1.65, reduced)}>
        AI-Powered Geospatial Infrastructure Intelligence
      </motion.p>
      <motion.p className="intro__sub" {...rise(1.85, reduced)}>
        AI-based detection of road surface changes using multitemporal satellite images.
      </motion.p>
      <motion.div className="intro__cta" {...rise(2.05, reduced)}>
        <button className="btn btn--primary" onClick={onStart}>
          Explore {PRIMARY_REGION.name}
        </button>
        <span className="intro__hint">Drag to rotate · scroll or pinch to zoom</span>
      </motion.div>
    </motion.div>
  )
}
