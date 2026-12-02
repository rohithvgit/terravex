interface Props {
  onIn: () => void
  onOut: () => void
  onReset: () => void
}

export default function ZoomControls({ onIn, onOut, onReset }: Props) {
  return (
    <div className="zoom glass" role="group" aria-label="Map zoom">
      <button onClick={onIn} aria-label="Zoom in">+</button>
      <button onClick={onOut} aria-label="Zoom out">−</button>
      <button onClick={onReset} aria-label="Reset view to globe" className="zoom__reset">⌖</button>
    </div>
  )
}
