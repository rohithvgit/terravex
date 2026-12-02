/** Required EOX / Copernicus / NASA attribution, always on screen. */
export default function Attribution() {
  return (
    <p className="attrib">
      <a href="https://cloudless.eox.at" target="_blank" rel="noreferrer">EOxCloudless</a> by{' '}
      <a href="https://eox.at" target="_blank" rel="noreferrer">EOX IT Services GmbH</a> (Contains modified Copernicus Sentinel data 2017–2024),{' '}
      <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/" target="_blank" rel="noreferrer">CC BY-NC-SA 4.0</a> (non-commercial).
      Blue Marble © <a href="https://www.nasa.gov" target="_blank" rel="noreferrer">NASA</a>, via{' '}
      <a href="https://maps.eox.at" target="_blank" rel="noreferrer">EOX::Maps</a>.
    </p>
  )
}
