/** Static, CSS-only globe for devices without WebGL2. */
export default function GlobeFallback() {
  return (
    <div className="fallback">
      <div className="fallback__sphere" aria-hidden>
        <span className="gf-dot" style={{ top: '38%', left: '60%' }} />
        <span className="gf-dot" style={{ top: '55%', left: '38%', animationDelay: '-1.2s' }} />
        <span className="gf-dot" style={{ top: '66%', left: '64%', animationDelay: '-2s' }} />
      </div>
      <div className="fallback__text">
        <h1 className="intro__wordmark">TERRAVEX</h1>
        <p className="intro__tagline">AI-Powered Geospatial Infrastructure Intelligence</p>
        <p className="intro__sub">
          The interactive satellite globe needs WebGL2, which this browser or device does not provide.
        </p>
      </div>
    </div>
  )
}
