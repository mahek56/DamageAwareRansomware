import { useEffect, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useApp } from '../store'
import Controls from '../components/Controls'
import TraceView from '../components/TraceView'
import { Card, ModelTag } from '../components/ui'
import { modelColor, modelName } from '../constants'
import { pct, shortId } from '../utils'

export default function Demo() {
  const { overview, alpha, calibration } = useApp()
  const [file, setFile] = useState(null)
  const [state, setState] = useState({ loading: false, error: null, result: null })
  const [seed, setSeed] = useState('0')
  const [drag, setDrag] = useState(false)
  const input = useRef(null)
  const [params] = useSearchParams()
  const initialAt = Number(params.get('at') || 0)
  const [sampleList, setSampleList] = useState([])
  useEffect(() => { fetch('/demo/index.json').then((r) => (r.ok ? r.json() : [])).then(setSampleList).catch(() => setSampleList([])) }, [])

  useEffect(() => {
    const want = params.get('sample'); const item = want && sampleList.find((x) => x.file.startsWith(want))
    if (item && !file) loadSample(item)
  }, [sampleList])

  useEffect(() => {
    if (!file) return
    let live = true
    setState((s) => ({ ...s, loading: true, error: null }))
    const q = new URLSearchParams({ calibration, alpha, filename: file.name })
    fetch('/api/analyze?' + q, { method: 'POST', body: file })
      .then(async (r) => { if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`); return r.json() })
      .then((result) => live && setState({ loading: false, error: null, result }))
      .catch((e) => live && setState({ loading: false, error: String(e.message || e), result: null }))
    return () => { live = false }
  }, [file, alpha, calibration])

  const pick = (f) => f && setFile(f)
  const loadSample = async (s) => { const r = await fetch('/demo/' + s.file); pick(new File([await r.blob()], s.file, { type: 'application/json' })) }
  const res = state.result
  const probs = res ? Object.entries(res.final_probs).map(([m, bySeed]) => [m, bySeed[seed]]).filter(([, p]) => p) : []

  if (!overview) return null
  return (
    <>
      <section className="hero">
        <div className="kicker">Live demo · streaming replay console</div>
        <h1>How many files are lost <span className="grad">before the alarm?</span></h1>
        <p>Upload a sandbox report and watch each detector read it one event at a time. Scores are model output; the files-modified count is the number of distinct files successfully written, renamed, deleted or copied so far.</p>
        <div className="pills">{overview.models.map((m) => <span key={m} className="pill"><span className="dot" style={{ background: modelColor(m), color: modelColor(m) }} />{modelName(m)}</span>)}</div>
      </section>
      <Controls showSubset={false} />
      <Card title="Run the detectors on a sandbox report">
        <p>Upload a <b>CAPE sandbox report</b> (<code>report.json</code>, the same format as the dataset). The detectors replay its API calls event by event and show where each one would alert and how many files had been modified by then. Executables cannot be analysed: running one needs a sandbox. Nothing is stored; the file is processed in memory on this machine.</p>
        <div className={`drop ${drag ? 'over' : ''} ${file ? 'has' : ''}`} onClick={() => input.current.click()}
          onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files[0]) }}>
          <input ref={input} type="file" accept=".json,application/json" hidden onChange={(e) => pick(e.target.files[0])} />
          <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"><path d="M12 16V4M7 9l5-5 5 5M5 20h14" /></svg>
          {file ? <><div className="big"><b>{file.name}</b></div><div>{(file.size / 1e6).toFixed(1)} MB · click or drop to replace</div></> : <><div className="big">Drop a CAPE <code>report.json</code></div><div>or click to browse · up to 250 MB</div></>}
        </div>
        {sampleList.length > 0 && (
          <div className="samples"><span className="muted">No file handy? Try a sample from the test split:</span>
            {sampleList.map((s) => <button key={s.file} title={s.description} onClick={() => loadSample(s)}>{s.title}</button>)}</div>
        )}
      </Card>

      {state.loading && <div className="note">Parsing the report and running {overview.models.length} detectors × {overview.seeds.length} seeds… large reports can take a few seconds.</div>}
      {state.error && <div className="note err">{state.error}</div>}

      {res && !state.loading && (
        <>
          <Card title={res.filename}>
            <div className="facts">
              <span><b>{res.n_calls.toLocaleString()}</b> API calls in <b>{res.n_procs}</b> processes</span>
              <span><b>{res.n_events}</b> events seen by the models ({res.n_events_full.toLocaleString()} in full trace)</span>
              <span><b>{res.total_damage_full}</b> files modified in the full trace</span>
              {res.target?.name && <span>target <code>{res.target.name}</code></span>}
              {res.cape_families.length > 0 && <span>CAPE detection: <b>{res.cape_families.join(', ')}</b></span>}
              <span>sha256 <code>{shortId(res.sha256)}…</code></span>
            </div>
            {res.in_dataset
              ? <div className="note">{res.in_dataset.split === 'train' ? <b>This report is in the training set ({res.in_dataset.label}), so these results are not held-out. </b> : <>This report is in the dataset's <b>{res.in_dataset.split}</b> split (labelled <b>{res.in_dataset.label}</b>). </>}</div>
              : <div className="note">Not in the dataset, so there is no ground-truth label for it.</div>}
            {res.missing_models.length > 0 && <div className="note">{res.missing_models.length} of {overview.models.length * overview.seeds.length} saved models are not available yet (training still running), so only some seeds are shown. Seed 0 is used by default.</div>}
            {res.unknown_tokens > 0 && <div className="note">{res.unknown_tokens} of {res.n_events} events use API names the models never saw in training (mapped to UNK).</div>}
            <h4>What each detector thinks the program is (final 4-class output, seed {seed})</h4>
            <div className="tablewrap"><table>
              <thead><tr><th>Detector</th>{res.classes.map((c) => <th key={c}>{c}</th>)}</tr></thead>
              <tbody>{probs.map(([m, p]) => <tr key={m}><td><ModelTag m={m} /></td>{p.map((v, i) => <td key={i} style={{ fontWeight: v === Math.max(...p) ? 700 : 400 }}>{pct(v, 0)}</td>)}</tr>)}</tbody>
            </table></div>
          </Card>
          <TraceView trace={res} seeds={overview.seeds.map(String)} seed={seed} setSeed={setSeed} initialAt={initialAt} />
        </>
      )}
    </>
  )
}
