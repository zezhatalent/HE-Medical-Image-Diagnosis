import { useCallback, useEffect, useRef, useState } from 'react'

const API_BASE = 'http://localhost:8000'

function fmtMs(ms) {
  if (ms == null) return '—'
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms.toFixed(2)} ms`
}

function ResultCard({ title, subtitle, result, accent }) {
  if (!result) return null
  const cls = result.class_name ?? '—'
  const conf = result.confidence
  return (
    <div className={`card result-card accent-${accent}`}>
      <div className="card-header">
        <h3>{title}</h3>
        <span className="subtitle">{subtitle}</span>
      </div>
      <div className="result-body">
        <div className={`badge badge-${cls.toLowerCase()}`}>{cls}</div>
        <div className="conf">Confidence {(conf * 100).toFixed(2)}%</div>
        {result.logits && (
          <div className="logits">
            logits: [{result.logits.map((v) => v.toFixed(3)).join(', ')}]
          </div>
        )}
      </div>
    </div>
  )
}

function LatencyBar({ label, value, max, color }) {
  const width = value == null || !max ? 0 : Math.max(2, (value / max) * 100)
  return (
    <div className="latency-row">
      <span className="latency-label">{label}</span>
      <div className="latency-track">
        <div className="latency-fill" style={{ width: `${width}%`, background: color }} />
      </div>
      <span className="latency-value">{fmtMs(value)}</span>
    </div>
  )
}

export default function App() {
  const [imageFile, setImageFile] = useState(null)
  const [imageUrl, setImageUrl] = useState(null)
  const [busy, setBusy] = useState(false)
  const [plain, setPlain] = useState(null)
  const [encDemo, setEncDemo] = useState(null)
  const [bench, setBench] = useState(null)
  const [benchBusy, setBenchBusy] = useState(false)
  const [health, setHealth] = useState(null)
  const [error, setError] = useState(null)
  const fileInput = useRef(null)

  // health + auto-load a sample image
  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => setHealth({ status: 'offline' }))
    fetch(`${API_BASE}/sample/0`)
      .then((r) => {
        const label = r.headers.get('X-Label')
        return r.blob().then((blob) => ({ blob, label }))
      })
      .then(({ blob, label }) => {
        setImageFile(blob)
        setImageUrl(URL.createObjectURL(blob))
        window.__sampleLabel = label
      })
      .catch(() => {})
  }, [])

  const onSelectFile = useCallback((file) => {
    if (!file) return
    setImageFile(file)
    setImageUrl(URL.createObjectURL(file))
    setPlain(null)
    setEncDemo(null)
    setError(null)
  }, [])

  const runPlaintext = async () => {
    if (!imageFile) return
    setBusy(true)
    setError(null)
    try {
      const fd = new FormData()
      fd.append('file', imageFile, imageFile.name || 'image.png')
      const res = await fetch(`${API_BASE}/predict/plaintext`, { method: 'POST', body: fd })
      if (!res.ok) throw new Error((await res.json()).detail || res.statusText)
      setPlain(await res.json())
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  const runEncrypted = async () => {
    if (!imageFile) return
    setBusy(true)
    setError(null)
    try {
      const fd = new FormData()
      fd.append('file', imageFile, imageFile.name || 'image.png')
      const res = await fetch(`${API_BASE}/predict/encrypted-demo`, { method: 'POST', body: fd })
      if (!res.ok) throw new Error((await res.json()).detail || res.statusText)
      setEncDemo(await res.json())
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  const runMiniBench = async () => {
    setBenchBusy(true)
    setError(null)
    try {
      const res = await fetch(`${API_BASE}/benchmark/mini?n=10`)
      if (!res.ok) throw new Error((await res.json()).detail || res.statusText)
      setBench(await res.json())
    } catch (e) {
      setError(e.message)
    } finally {
      setBenchBusy(false)
    }
  }

  const trained = health?.model_trained
  const heEnabled = health?.tenseal_available
  const maxLat = Math.max(plain?.latency_ms ?? 0, encDemo?.latency?.encrypted_ms ?? 0, 1)

  return (
    <div className="page">
      <header className="hero">
        <div className="hero-inner">
          <h1>Privacy-Preserving Medical Image Diagnosis</h1>
          <p className="hero-sub">
            Homomorphic encryption (TenSEAL / CKKS) — the server classifies
            your X-ray on ciphertext and never sees the plaintext image.
          </p>
          <div className="status-row">
            <span className={`pill ${heEnabled ? 'pill-ok' : 'pill-err'}`}>
              TenSEAL: {heEnabled ? 'ready' : 'not installed'}
            </span>
            <span className={`pill ${trained ? 'pill-ok' : 'pill-warn'}`}>
              Model: {trained ? 'trained' : 'untrained (random weights)'}
            </span>
            {health?.status === 'offline' && (
              <span className="pill pill-err">Backend offline — start with start.bat</span>
            )}
          </div>
        </div>
      </header>

      <main className="layout">
        <section className="card upload-card">
          <h3>1 · Upload a chest X-ray</h3>
          <div
            className="dropzone"
            onClick={() => fileInput.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              onSelectFile(e.dataTransfer.files?.[0])
            }}
          >
            {imageUrl ? (
              <img className="preview" src={imageUrl} alt="preview" />
            ) : (
              <span>Click or drop a 64x64 PNG here</span>
            )}
            <input
              ref={fileInput}
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => onSelectFile(e.target.files?.[0])}
            />
          </div>
          {window.__sampleLabel != null && (
            <div className="hint">
              Sample loaded (true label: {window.__sampleLabel === '1' ? 'Abnormal' : 'Normal'}) — upload
              your own image or press Predict.
            </div>
          )}
        </section>

        <section className="card controls-card">
          <h3>2 · Run inference</h3>
          <div className="btn-row">
            <button className="btn btn-plain" onClick={runPlaintext} disabled={busy || !imageFile}>
              {busy ? 'Working…' : 'Run Plaintext'}
            </button>
            <button
              className="btn btn-he"
              onClick={runEncrypted}
              disabled={busy || !imageFile || !heEnabled}
              title={heEnabled ? '' : 'TenSEAL is not installed'}
            >
              {busy ? 'Working…' : 'Run Encrypted (CKKS)'}
            </button>
          </div>
          {error && <div className="error">{error}</div>}
        </section>

        <section className="results">
          <ResultCard
            title="Plaintext result"
            subtitle="baseline, done in clear"
            result={plain}
            accent="blue"
          />
          <ResultCard
            title="Encrypted result"
            subtitle="computed on ciphertext, then decrypted"
            result={encDemo?.encrypted}
            accent="orange"
          />
        </section>

        {encDemo && (
          <section className="card">
            <h3>3 · Latency comparison</h3>
            <LatencyBar
              label="Plaintext"
              value={encDemo.latency?.plaintext_ms}
              max={maxLat}
              color="#1864ab"
            />
            <LatencyBar
              label="Encrypted"
              value={encDemo.latency?.encrypted_ms}
              max={maxLat}
              color="#e8590c"
            />
            <div className="metric-grid">
              <div className="metric">
                <div className="metric-value">
                  {(encDemo.latency?.encrypted_overhead_x ?? 0).toFixed(1)}x
                </div>
                <div className="metric-label">latency overhead</div>
              </div>
              <div className="metric">
                <div className="metric-value">
                  {encDemo.ciphertext_size_bytes
                    ? `${(encDemo.ciphertext_size_bytes.input / 1024).toFixed(0)} KB`
                    : '—'}
                </div>
                <div className="metric-label">input ciphertext</div>
              </div>
              <div className="metric">
                <div className="metric-value">
                  {encDemo.ciphertext_size_bytes
                    ? `${(encDemo.ciphertext_size_bytes.output / 1024).toFixed(0)} KB`
                    : '—'}
                </div>
                <div className="metric-label">output ciphertext</div>
              </div>
            </div>
            <p className="note">
              {encDemo.note} In this demo mode the browser cannot run TenSEAL,
              so encrypt/decrypt happen on the server. The real private flow is
              shown in tools/client_demo.py.
            </p>
          </section>
        )}

        <section className="card">
          <div className="card-header-row">
            <h3>4 · Mini benchmark (accuracy + latency on test images)</h3>
            <button className="btn btn-ghost" onClick={runMiniBench} disabled={benchBusy || !heEnabled}>
              {benchBusy ? 'Running… (HE is slow)' : 'Run on 10 images'}
            </button>
          </div>
          {bench && (
            <table className="bench-table">
              <thead>
                <tr>
                  <th>Mode</th>
                  <th>Accuracy</th>
                  <th>Avg latency</th>
                  <th>Input ciphertext</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Plaintext</td>
                  <td>{(bench.plaintext.accuracy * 100).toFixed(1)}%</td>
                  <td>{fmtMs(bench.plaintext.avg_latency_ms)}</td>
                  <td>—</td>
                </tr>
                <tr>
                  <td>Encrypted (CKKS)</td>
                  <td>{(bench.encrypted.accuracy * 100).toFixed(1)}%</td>
                  <td>{fmtMs(bench.encrypted.avg_latency_ms)}</td>
                  <td>
                    {bench.encrypted.avg_input_ciphertext_bytes
                      ? `${(bench.encrypted.avg_input_ciphertext_bytes / 1024).toFixed(0)} KB`
                      : '—'}
                  </td>
                </tr>
              </tbody>
            </table>
          )}
          {bench && <p className="note">{bench.note}</p>}
        </section>
      </main>

      <footer className="footer">
        <p>
          Synthetic chest X-ray-like images only — no real patient data. Training:{' '}
          <code>python tools/train_model.py</code> · Private client:{' '}
          <code>python tools/client_demo.py</code> · Report:{' '}
          <code>python tools/generate_report.py</code>
        </p>
      </footer>
    </div>
  )
}
