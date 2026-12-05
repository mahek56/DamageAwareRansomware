import { METRIC_INFO } from './constants'

export function byModel(rows, { subset = 'all', alpha = null } = {}) {
  const out = {}
  for (const r of rows) {
    if (r.subset !== subset) continue
    if (r.alpha !== null && alpha !== null && Math.abs(r.alpha - alpha) > 1e-9) continue
    ;(out[r.model] ??= {})[r.metric] = r
  }
  return out
}

export const pct = (x, d = 1) => (x === null || x === undefined ? '–' : `${(100 * x).toFixed(d)}%`)
export const num = (x, d = 1) => (x === null || x === undefined ? '–' : Number(x).toFixed(d))

export function fmt(metric, v, d) {
  const info = METRIC_INFO[metric] || {}
  if (v === null || v === undefined) return '–'
  if (info.pct) return pct(v, d ?? 1)
  if (metric === 'macro_f1_full') return Number(v).toFixed(3)
  if (metric === 'ms_per_event_offline') return Number(v).toFixed(4)
  return Number(v).toFixed(Math.abs(v) >= 100 ? 0 : 1)
}

export function fmtCI(metric, r) {
  if (!r) return '–'
  const base = fmt(metric, r.mean)
  if (r.ci_lo === null || r.ci_hi === null) return base
  return `${base} [${fmt(metric, r.ci_lo)}, ${fmt(metric, r.ci_hi)}]`
}

export const shortId = (id) => id.slice(0, 12)
