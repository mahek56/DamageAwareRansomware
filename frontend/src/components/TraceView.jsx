import { useEffect, useMemo, useRef, useState } from 'react'
import { Area, AreaChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { AXIS, GRID, TIP, modelColor, modelName } from '../constants'

const CATS = {
  writes: /^NtWriteFile$|^WriteFile/, reads: /^NtReadFile$|^ReadFile/, deletes: /^DeleteFile|^NtDeleteFile|^RemoveDirectory/,
  renames: /^MoveFile|Rename/, fileinfo: /FileInformation|QueryAttributesFile|QueryFullAttributesFile|^GetFileAttributes|^FindFirstFile/,
}
const pct1 = (x) => (x === null || x === undefined ? '—' : `${(100 * x).toFixed(1)}%`)

export default function TraceView({ trace, seeds, seed, setSeed, initialAt = 0 }) {
  const n = trace.n_events
  const [t, setT] = useState(Math.min(initialAt, n))
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(100)
  const [focusSel, setFocusSel] = useState(null)
  const ref = useRef(t)
  ref.current = t

  useEffect(() => { setT(Math.min(initialAt, n)); setPlaying(false) }, [trace.id, trace.sha256, n])
  useEffect(() => {
    if (!playing) return
    const h = setInterval(() => {
      const next = Math.min(n, ref.current + Math.max(1, Math.round(speed / 20)))
      setT(next)
      if (next >= n) setPlaying(false)
    }, 50)
    return () => clearInterval(h)
  }, [playing, speed, n])

  const dets = useMemo(() => Object.fromEntries(Object.entries(trace.detectors).map(([m, bySeed]) => [m, bySeed[seed]]).filter(([, d]) => d)), [trace, seed])
  const models = Object.keys(dets)
  const focus = models.includes(focusSel) ? focusSel : models[0]
  const cum = useMemo(() => {
    const out = Object.fromEntries(Object.keys(CATS).map((k) => [k, new Int32Array(trace.tokens.length + 1)]))
    trace.tokens.forEach((tok, i) => { for (const k in CATS) out[k][i + 1] = out[k][i] + (CATS[k].test(tok) ? 1 : 0) })
    return out
  }, [trace])

  const cps = trace.checkpoints
  const scoreAt = (m, at) => { let j = -1; for (let i = 0; i < cps.length && cps[i] <= at; i++) j = i; return j < 0 ? null : dets[m].scores[j] }
  const fired = (m) => dets[m].caught && t >= dets[m].events_seen
  const files = t ? trace.cum_damage[t - 1] : 0
  const status = t >= n && n > 0 ? 'COMPLETE' : playing ? 'STREAMING' : t === 0 ? 'IDLE' : 'PAUSED'
  const fd = dets[focus]
  const alertsAt = {}
  models.forEach((m) => { if (dets[m].caught) (alertsAt[dets[m].events_seen] ??= []).push(m) })
  const stream = []
  for (let i = t; i >= Math.max(1, t - 17); i--) stream.push({ i, tok: trace.tokens[i - 1], d: trace.dmg[i - 1], a: alertsAt[i] || [] })
  const dmgData = useMemo(() => trace.cum_damage.map((c, i) => ({ i: i + 1, cum: c })), [trace])
  const scoreData = useMemo(() => cps.map((c, i) => ({ c, ...Object.fromEntries(models.map((m) => [m, dets[m].scores[i]])) })).filter((r) => r.c <= Math.max(n, 8)), [trace, dets])
  const act = [['files modified', files, 'hot'], ['writes', cum.writes[t], ''], ['reads', cum.reads[t], 'rd'], ['deletes', cum.deletes[t], 'dl'], ['renames', cum.renames[t], 'dl'], ['file information', cum.fileinfo[t], '']]

  return (
    <>
      <div className="cmdbar">
        <div className="left">
          <label className="seedsel">detector
            <select value={focus} onChange={(e) => setFocusSel(e.target.value)}>{models.map((m) => <option key={m} value={m}>{modelName(m)}</option>)}</select></label>
          <label className="seedsel">seed
            <select value={seed} onChange={(e) => setSeed(e.target.value)}>{seeds.map((s) => <option key={s}>{s}</option>)}</select></label>
        </div>
        <div className="left">
          <button className="btn" onClick={() => { setPlaying(false); setT(0) }}>Reset</button>
          <button className="btn primary" onClick={() => { if (t >= n) setT(0); setPlaying((p) => !p) }}>{playing ? 'Pause' : t >= n ? 'Replay' : t > 0 ? 'Resume' : 'Start replay'}</button>
        </div>
      </div>

      <div className="strip">
        <div className="tile"><div className="k">Replay status</div><div className={`v ${status === 'STREAMING' ? 'green' : status === 'COMPLETE' ? 'cyan' : ''}`}>{status}</div></div>
        <div className="tile"><div className="k">Event position</div><div className="v">{t || '—'}<span className="muted"> / {n}</span></div></div>
        <div className="tile"><div className="k">Files modified</div><div className={`v ${files > 0 ? 'red' : ''}`}>{files}</div></div>
        <div className="tile"><div className="k">Current score · {modelName(focus)}</div><div className="v cyan">{pct1(scoreAt(focus, t))}</div></div>
        <div className="tile"><div className="k">Threshold</div><div className="v amber">{pct1(fd?.tau)}</div></div>
        <div className="tile"><div className="k">First alert</div><div className={`v ${fd && fired(focus) ? 'red' : ''}`}>{fd?.caught ? (t >= fd.events_seen ? `event ${fd.events_seen}` : 'Not yet') : 'Never'}</div></div>
      </div>

      <div className="console">
        <section className="panel">
          <header><div><h3>Live event stream</h3><div className="sub">API-call order, newest first · amber rows modified files</div></div></header>
          <div className="stream">
            {t === 0 && <div className="empty">Press <b>Start replay</b> to stream this report's API calls.</div>}
            {stream.map((e) => (
              <div key={e.i} className={`row ${e.a.length ? 'alert' : e.d > 0 ? 'hit' : ''}`}>
                <span className="n">{String(e.i).padStart(5, '0')}</span>
                <span>{e.tok}{e.a.map((m) => <span key={m} className="tag" style={{ background: modelColor(m) }}>ALERT · {modelName(m).split(' ')[0]}</span>)}</span>
                <span>{e.d > 0 ? <b style={{ color: 'var(--warn)' }}>+{e.d} file{e.d > 1 ? 's' : ''}</b> : ''}</span>
              </div>
            ))}
          </div>
        </section>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <section className="panel">
            <header><div><h3>Detection signal</h3><div className="sub">ransomware score vs. each detector's threshold (marker)</div></div></header>
            <div className="sig">
              {models.map((m) => {
                const sc = scoreAt(m, t), d = dets[m]
                return (
                  <div key={m} style={{ '--c': modelColor(m) }}>
                    <div className="top"><span><span className="dot" style={{ background: modelColor(m), color: modelColor(m) }} />{modelName(m)}</span>
                      <span className={`chip ${fired(m) ? 'bad' : 'ok'}`}>{fired(m) ? 'ALERT' : 'NO ALERT'}</span></div>
                    <div className="meter"><div className="fill" style={{ width: `${(sc ?? 0) * 100}%` }} /><div className="th" style={{ left: `${d.tau * 100}%` }} /></div>
                    <div className="ft"><span>score {sc === null ? '—' : sc.toFixed(3)} · threshold {d.tau.toFixed(3)}</span>
                      <span>{d.caught ? <><b>{d.damage_before_alert}</b> files modified before the alert</> : <><b>{d.damage_before_alert}</b> files, never alerted (worst case)</>}</span></div>
                  </div>
                )
              })}
            </div>
          </section>
          <section className="panel">
            <header><div><h3>Observable activity</h3><div className="sub">Counts of observed API events so far. Files modified is the D1 damage measure.</div></div></header>
            <div className="counters">{act.map(([k, v, cl]) => <div key={k} className={`counter ${cl}`}><div className="k">{k}</div><div className="v">{v}</div></div>)}</div>
          </section>
        </div>
      </div>

      <section className="panel timeline">
        <header><div><h3>Trace timeline</h3><div className="sub">Progress through the report · coloured ticks mark each detector's alert</div></div>
          {trace.label && <span className="chip warn">ground truth: {trace.label}</span>}</header>
        <div className="bar"><div className="prog" style={{ width: `${n ? (t / n) * 100 : 0}%` }} />
          {models.filter((m) => dets[m].caught).map((m) => <span key={m} className="mk" style={{ '--c': modelColor(m), left: `${(dets[m].events_seen / n) * 100}%` }} title={`${modelName(m)} alerts at event ${dets[m].events_seen}`} />)}</div>
        <input type="range" min={0} max={n} value={t} style={{ width: '100%', accentColor: 'var(--accent)' }} onChange={(e) => { setPlaying(false); setT(Number(e.target.value)) }} />
        <div className="tl-foot"><span>{n ? ((t / n) * 100).toFixed(1) : 0}% of the {n} events the models see ({trace.n_events_full?.toLocaleString?.() ?? n} in the full trace)</span>
          <label>Speed: <b>{speed}</b> events/sec <input type="range" min={20} max={800} step={20} value={speed} onChange={(e) => setSpeed(Number(e.target.value))} /></label></div>
      </section>

      <div className="charts2">
        <section className="panel"><header><div><h3>Files modified over the trace</h3><div className="sub">cumulative D1 damage · lines mark alerts</div></div></header>
          <ResponsiveContainer width="100%" height={230}>
            <AreaChart data={dmgData} margin={{ top: 8, right: 14, left: 0, bottom: 0 }}>
              <defs><linearGradient id="dmgfill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#ff6b81" stopOpacity={0.55} /><stop offset="100%" stopColor="#ff6b81" stopOpacity={0.02} /></linearGradient></defs>
              <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
              <XAxis type="number" dataKey="i" domain={[0, n]} {...AXIS} /><YAxis width={44} allowDecimals={false} {...AXIS} />
              <Tooltip {...TIP} formatter={(v) => [v, 'files modified']} labelFormatter={(v) => `after event ${v}`} />
              <Area type="stepAfter" dataKey="cum" stroke="#ff6b81" strokeWidth={2} fill="url(#dmgfill)" isAnimationActive={false} />
              {models.filter((m) => dets[m].caught).map((m) => <ReferenceLine key={m} x={dets[m].events_seen} stroke={modelColor(m)} strokeWidth={2} />)}
              <ReferenceLine x={t} stroke="#e6edf8" strokeDasharray="4 3" />
            </AreaChart>
          </ResponsiveContainer></section>
        <section className="panel"><header><div><h3>Ransomware score at each checkpoint</h3><div className="sub">dashed = that detector's threshold</div></div></header>
          <ResponsiveContainer width="100%" height={230}>
            <LineChart data={scoreData} margin={{ top: 8, right: 14, left: 0, bottom: 0 }}>
              <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
              <XAxis type="number" dataKey="c" domain={[0, n]} {...AXIS} /><YAxis domain={[0, 1]} width={44} {...AXIS} />
              <Tooltip {...TIP} formatter={(v, name) => [Number(v).toFixed(3), modelName(name)]} labelFormatter={(v) => `after ${v} events`} />
              {models.map((m) => <Line key={m} dataKey={m} stroke={modelColor(m)} strokeWidth={2} dot={{ r: 2 }} isAnimationActive={false} />)}
              {models.map((m) => <ReferenceLine key={`t${m}`} y={dets[m].tau} stroke={modelColor(m)} strokeDasharray="5 4" />)}
              <ReferenceLine x={t} stroke="#e6edf8" strokeDasharray="4 3" />
            </LineChart>
          </ResponsiveContainer></section>
      </div>
    </>
  )
}
