import { useState } from 'react'
import { useApp } from '../store'
import { useGet } from '../api'
import Controls from '../components/Controls'
import TraceView from '../components/TraceView'
import { Card, Loading } from '../components/ui'
import { LABEL_COLORS, modelColor, modelName } from '../constants'
import { shortId } from '../utils'

export default function Replay() {
  const { overview, alpha, calibration } = useApp()
  const [label, setLabel] = useState('ransomware')
  const [split, setSplit] = useState('test')
  const [sel, setSel] = useState(null)
  const [seed, setSeed] = useState('0')
  const list = useGet('/api/traces', { split, label, limit: 40, calibration, alpha })
  const id = sel ?? list.data?.items?.[0]?.id
  const tr = useGet(id ? `/api/trace/${id}` : '/api/health', id ? { calibration, alpha } : {}, !!id)
  const trace = id && tr.data?.id === id ? tr.data : null
  if (!overview) return <Loading state={{ loading: true }} />
  return (
    <>
      <Controls showSubset={false} />
      <div className="replay">
        <Card title="Dataset traces" className="side">
          <div className="filters">
            <select value={split} onChange={(e) => { setSplit(e.target.value); setSel(null) }}><option value="test">test</option><option value="val">val</option></select>
            <select value={label} onChange={(e) => { setLabel(e.target.value); setSel(null) }}>{['ransomware', 'benign', 'rat', 'spyware'].map((l) => <option key={l}>{l}</option>)}</select>
          </div>
          <Loading state={list} />
          <ul className="tlist">
            {list.data?.items.map((it) => (
              <li key={it.id} className={it.id === id ? 'on' : ''} onClick={() => setSel(it.id)}>
                <div><code>{shortId(it.id)}</code><span className="lab" style={{ color: LABEL_COLORS[it.label] }}>{it.label}</span></div>
                <div className="sub">{it.total_damage_full} files in full trace
                  <span className="mini">{Object.entries(it.alerts).map(([m, a]) => <i key={m} title={`${modelName(m)}: ${a.flagged ? 'alerted' : 'never alerted'}`} style={{ background: a.flagged ? modelColor(m) : 'transparent', borderColor: modelColor(m) }} />)}</span>
                </div>
              </li>
            ))}
          </ul>
          <p className="muted">Filled dot = that detector alerted (seed {list.data?.seed_shown}).</p>
        </Card>
        <div className="main">
          {!trace && <Loading state={tr} />}
          {trace && (
            <>
              <Card title={<><code>{shortId(trace.id)}</code> <span className="lab" style={{ color: LABEL_COLORS[trace.label] }}>{trace.label}</span></>}>
                <div className="facts"><span><b>{trace.split}</b> split</span><span><b>{trace.n_events}</b> events seen by models ({trace.n_events_full} in full trace)</span><span><b>{trace.total_damage_full}</b> files modified in full trace</span></div>
              </Card>
              <TraceView trace={trace} seeds={overview.seeds.map(String)} seed={seed} setSeed={setSeed} />
            </>
          )}
        </div>
      </div>
    </>
  )
}
