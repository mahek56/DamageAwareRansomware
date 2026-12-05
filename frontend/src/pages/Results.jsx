import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useApp } from '../store'
import { useGet } from '../api'
import Controls from '../components/Controls'
import { Card, Loading, ModelTag, OrderChips } from '../components/ui'
import { AXIS, GRID, METRIC_INFO, TIP, modelColor, modelName } from '../constants'
import { byModel, fmt, fmtCI } from '../utils'

const COLS = ['recall', 'never_caught', 'caught_zero_damage', 'median_damage', 'p90_damage', 'mean_damage', 'median_frac', 'fpr_benign', 'fpr_nonransom']

function MetricBars({ rows, models, metric }) {
  const info = METRIC_INFO[metric]
  const data = models.map((m) => {
    const r = rows[m]?.[metric]
    return { m, name: modelName(m), mean: r?.mean ?? 0, err: r ? [Math.max(r.mean - r.ci_lo, 0), Math.max(r.ci_hi - r.mean, 0)] : [0, 0] }
  })
  return (
    <div className="chart">
      <h4>{info.label}</h4>
      <ResponsiveContainer width="100%" height={210}>
        <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
          <CartesianGrid stroke={GRID} strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="name" {...AXIS} />
          <YAxis tickFormatter={(v) => (info.pct ? `${Math.round(v * 100)}%` : v)} width={46} {...AXIS} />
          <Tooltip {...TIP} formatter={(v) => fmt(metric, v)} />
          <Bar dataKey="mean" radius={[8, 8, 0, 0]} isAnimationActive={false}>
            {data.map((d) => <Cell key={d.m} fill={modelColor(d.m)} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <ul className="ci">{models.map((m) => <li key={m}><ModelTag m={m} /> {fmtCI(metric, rows[m]?.[metric])}</li>)}</ul>
    </div>
  )
}

function Cdf({ calibration, alpha, subset, models }) {
  const s = useGet('/api/cdf', { calibration, alpha, subset })
  if (s.loading || s.error) return <Loading state={s} />
  const { grid, curves } = s.data
  const data = grid.map((d, i) => ({ x: Math.log10(1 + d), ...Object.fromEntries(models.map((m) => [m, curves[m][i]])) }))
  const ticks = [0, 1, 10, 100, 1000, 10000].filter((d) => d <= grid[grid.length - 1] * 1.5).map((d) => Math.log10(1 + d))
  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={data} margin={{ top: 8, right: 16, left: 0, bottom: 14 }}>
        <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
        <XAxis type="number" dataKey="x" {...AXIS} domain={[0, 'dataMax']} ticks={ticks} tickFormatter={(v) => Math.round(10 ** v - 1)} label={{ value: 'files modified before the alert (never caught = worst case)', position: 'insideBottom', offset: -8, fontSize: 12 }} />
        <YAxis {...AXIS} domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} width={46} />
        <Tooltip {...TIP} labelFormatter={(v) => `${Math.round(10 ** v - 1)} files`} formatter={(v, n) => [`${(v * 100).toFixed(1)}%`, modelName(n)]} />
        <Legend formatter={modelName} verticalAlign="top" />
        {models.map((m) => <Line key={m} type="stepAfter" dataKey={m} stroke={modelColor(m)} strokeWidth={2} dot={false} isAnimationActive={false} />)}
      </LineChart>
    </ResponsiveContainer>
  )
}

export default function Results() {
  const { overview, alpha, calibration, subset } = useApp()
  const res = useGet('/api/results', { calibration, alpha })
  const rk = useGet('/api/rankings', { calibration })
  const other = calibration === 'benign' ? 'nonransom' : 'benign'
  const cmp = useGet('/api/results', { calibration: other, alpha }, !!overview?.calibrations.includes(other))
  if (!overview) return <Loading state={{ loading: true }} />
  const models = overview.models
  const rows = res.data ? byModel(res.data.rows, { subset, alpha }) : {}
  const allRows = res.data ? byModel(res.data.rows, { subset: 'all', alpha }) : {}
  const medians = models.map((m) => rows[m]?.median_damage?.mean)
  const nrFpr = models.map((m) => allRows[m]?.fpr_nonransom?.mean).filter((v) => v !== undefined)
  const cmpRows = cmp.data ? byModel(cmp.data.rows, { subset, alpha }) : null
  const ranks = (rk.data?.rows ?? []).filter((r) => Math.abs(r.alpha - alpha) < 1e-9 && r.subset === subset)

  return (
    <>
      <Controls />
      <Card title="What is measured">
        <p>
          Each detector reads a recorded sandbox trace event by event. At the false-alarm budget chosen above, its threshold is picked on validation traces only.
          <b> Damage</b> is the number of distinct files modified (successful write, rename, delete or copy) before the first alert; ransomware that is never caught is counted at
          its full-trace damage. Test set: {overview.n_test_ransomware} ransomware traces, {overview.seeds.length} seeds, 95% bootstrap intervals over test traces.
        </p>
      </Card>

      <Loading state={res} />
      {res.data && (
        <>
          <div className="kpis">
            {models.map((m) => {
              const r = rows[m] || {}, a = allRows[m] || {}, top = Math.max(...models.map((k) => rows[k]?.recall?.mean ?? 0))
              return (
                <div className="kpi" key={m} style={{ '--c': modelColor(m) }}>
                  {r.recall?.mean === top && <span className="best">highest recall</span>}
                  <div className="name"><ModelTag m={m} /></div>
                  <div className="big">{fmt('recall', r.recall?.mean, 0)}</div>
                  <div className="lbl">ransomware recall at a {Math.round(alpha * 100)}% false-alarm budget</div>
                  <dl>
                    <div><dt>Never caught</dt><dd>{fmt('never_caught', r.never_caught?.mean, 0)}</dd></div>
                    <div><dt>Mean files modified</dt><dd>{fmt('mean_damage', r.mean_damage?.mean)}</dd></div>
                    <div><dt>90th pct files</dt><dd>{fmt('p90_damage', r.p90_damage?.mean)}</dd></div>
                    <div><dt>Benign FPR</dt><dd>{fmt('fpr_benign', a.fpr_benign?.mean)}</dd></div>
                  </dl>
                </div>
              )
            })}
          </div>

          <Card title={`Results at a ${Math.round(alpha * 100)}% false-alarm budget`}>
            <div className="tablewrap">
              <table>
                <thead>
                  <tr><th>Detector</th>{COLS.map((c) => <th key={c} title={METRIC_INFO[c].hint}>{METRIC_INFO[c].label}</th>)}</tr>
                </thead>
                <tbody>
                  {models.map((m) => (
                    <tr key={m}>
                      <td><ModelTag m={m} /></td>
                      {COLS.map((c) => <td key={c}>{fmtCI(c, (c.startsWith('fpr') ? allRows : rows)[m]?.[c])}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <ul className="callouts">
              {medians.every((v) => v === 0) && <li><b>Median files modified is 0 for every detector.</b> Most ransomware is alerted before it touches a file, so the median cannot rank them; the tail (90th percentile), the mean and the never-caught share do.</li>}
              {nrFpr.length > 0 && <li>At this threshold the detectors also flag <b>{fmt('fpr_nonransom', Math.min(...nrFpr), 0)}–{fmt('fpr_nonransom', Math.max(...nrFpr), 0)}</b> of non-ransomware test traces (benign, RAT, spyware). {calibration === 'benign' ? 'Switch the calibration above to count those as false alarms.' : 'Here those count as false alarms when the threshold is chosen.'}</li>}
            </ul>
          </Card>

          <div className="grid3">
            <Card><MetricBars rows={rows} models={models} metric="recall" /></Card>
            <Card><MetricBars rows={rows} models={models} metric="mean_damage" /></Card>
            <Card><MetricBars rows={rows} models={models} metric="p90_damage" /></Card>
          </div>

          <Card title="Does the answer depend on how the threshold is calibrated?">
            {cmpRows ? (
              <div className="tablewrap">
                <table>
                  <thead><tr><th>Detector</th><th>Recall: benign only</th><th>Recall: + RAT + spyware</th><th>Mean files: benign only</th><th>Mean files: + RAT + spyware</th></tr></thead>
                  <tbody>
                    {models.map((m) => {
                      const a = calibration === 'benign' ? rows : cmpRows, b = calibration === 'benign' ? cmpRows : rows
                      return <tr key={m}><td><ModelTag m={m} /></td><td>{fmt('recall', a[m]?.recall?.mean)}</td><td>{fmt('recall', b[m]?.recall?.mean)}</td><td>{fmt('mean_damage', a[m]?.mean_damage?.mean)}</td><td>{fmt('mean_damage', b[m]?.mean_damage?.mean)}</td></tr>
                    })}
                  </tbody>
                </table>
              </div>
            ) : <Loading state={cmp} />}
          </Card>

          <Card title="Damage before the alert, all test ransomware">
            <Cdf calibration={calibration} alpha={alpha} subset={subset} models={models} />
          </Card>

          <Card title="RQ2: does ranking by trace fraction match ranking by damage?">
            <div className="tablewrap">
              <table>
                <thead><tr><th>Damage metric</th><th>Order by damage (best first)</th><th>Order by median trace fraction</th><th>Pairs ordered oppositely</th><th>Share of resamples with any such pair</th></tr></thead>
                <tbody>
                  {ranks.map((r) => (
                    <tr key={r.damage_metric}>
                      <td>{METRIC_INFO[r.damage_metric].label}</td>
                      <td><OrderChips text={r.order_by_damage} /></td>
                      <td><OrderChips text={r.order_by_median_trace_fraction} /></td>
                      <td>{r.discordant_pairs_point}</td>
                      <td>{fmt('recall', r.p_any_discordant_bootstrap, 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="muted">"=" marks a tie. Differences smaller than the seed-to-seed and bootstrap spread should be read as no clear difference.</p>
          </Card>
        </>
      )}
    </>
  )
}
