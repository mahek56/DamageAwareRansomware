import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useApp } from '../store'
import { useGet } from '../api'
import { Card, Loading } from '../components/ui'
import { AXIS, GRID, LABEL_COLORS, TIP } from '../constants'
import { pct } from '../utils'

export default function Data() {
  const { overview } = useApp()
  const a = useGet('/api/audit')
  const md = useGet('/api/audit/markdown')
  if (!overview) return <Loading state={{ loading: true }} />
  return (
    <>
      <Card title="Dataset after audit, dedup and cluster split">
        <div className="tablewrap"><table>
          <thead><tr><th>Class</th><th>train</th><th>val</th><th>test</th><th>total</th></tr></thead>
          <tbody>{Object.entries(overview.counts).map(([l, c]) => <tr key={l}><td style={{ color: LABEL_COLORS[l] }}><b>{l}</b></td><td>{c.train}</td><td>{c.val}</td><td>{c.test}</td><td>{c.train + c.val + c.test}</td></tr>)}</tbody>
        </table></div>
        <p className="muted">Splits are by behaviour cluster (near-duplicate sequences stay together). Damage level {overview.damage_level}; models see at most {overview.n_cap} events per trace.</p>
      </Card>
      <Loading state={a} />
      {a.data && (
        <>
          <Card title="Trace length by class (p10 / median / p90 / max)">
            <div className="tablewrap"><table>
              <thead><tr><th>Class</th><th>traces</th><th>API calls</th><th>events after collapsing</th><th>processes</th><th>traces with no file modified</th></tr></thead>
              <tbody>{a.data.classes.map((c) => <tr key={c.label}><td><b>{c.label}</b></td><td>{c.n}</td><td>{c.calls_p10_p50_p90_max.join(' / ')}</td><td>{c.events_p10_p50_p90_max.join(' / ')}</td><td>{c.procs_p10_p50_p90_max.join(' / ')}</td><td>{c.zero_file_traces}</td></tr>)}</tbody>
            </table></div>
          </Card>
          <Card title={`How much damage starts inside the models' view? (${a.data.ransomware_with_damage} ransomware traces with damage)`}>
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={a.data.cap_coverage.map((c) => ({ name: `first ${c.cap} events`, share: c.share_first_damage_inside }))} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                <CartesianGrid stroke={GRID} strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" {...AXIS} /><YAxis {...AXIS} tickFormatter={(v) => pct(v, 0)} domain={[0, 1]} width={46} />
                <Tooltip {...TIP} formatter={(v) => pct(v)} /><Bar dataKey="share" fill="#4cc2ff" radius={[8, 8, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
            <p className="muted">Share of damaging ransomware traces whose first file modification falls inside the first N events. Models are capped at {overview.n_cap}.</p>
          </Card>
        </>
      )}
      <Card title="Full audit report"><details><summary>Show docs/AUDIT.md</summary><pre className="md">{md.data ?? md.error ?? 'loading…'}</pre></details></Card>
    </>
  )
}
