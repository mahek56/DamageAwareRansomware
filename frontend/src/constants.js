export const MODELS = {
  bag: { name: 'Bag-of-APIs', color: '#38bdf8' },
  gru: { name: 'GRU', color: '#fb7185' },
  cnn: { name: 'CNN (XRan-style)', color: '#34d399' },
  transformer: { name: 'Transformer', color: '#a78bfa' },
}
export const modelName = (m) => MODELS[m]?.name ?? m
export const modelColor = (m) => MODELS[m]?.color ?? '#888'

export const CALIBRATIONS = [
  { id: 'benign', label: 'Benign only', note: 'primary (D13)' },
  { id: 'nonransom', label: 'Benign + RAT + spyware', note: 'sensitivity' },
]
export const SUBSETS = [
  { id: 'all', label: 'All ransomware' },
  { id: 'damaging', label: 'With damage only' },
]
export const LABEL_COLORS = { benign: '#94a3b8', ransomware: '#fb7185', rat: '#fbbf24', spyware: '#a78bfa' }

export const METRIC_INFO = {
  recall: { label: 'Recall', pct: true, hint: 'share of ransomware traces alerted at any checkpoint' },
  never_caught: { label: 'Never caught', pct: true, hint: 'counted at worst-case (full-trace) damage' },
  caught_zero_damage: { label: 'Caught with zero damage', pct: true, hint: 'alerted before any file was modified' },
  median_damage: { label: 'Median files modified', hint: 'D1: distinct files first modified before the alert' },
  p90_damage: { label: '90th percentile files', hint: 'the tail: how bad the unlucky traces get' },
  mean_damage: { label: 'Mean files modified', hint: 'never-caught traces at worst case' },
  median_frac: { label: 'Median trace fraction at alert', pct: true, hint: 'share of the (capped) trace seen when the alert fired; never caught = 100%' },
  fpr_benign: { label: 'Realized benign FPR', pct: true, hint: 'benign test traces flagged at any checkpoint' },
  fpr_nonransom: { label: 'Non-ransomware FPR', pct: true, hint: 'benign + RAT + spyware test traces flagged' },
  macro_f1_full: { label: '4-class macro-F1', hint: 'full (capped) traces, test split' },
  ms_per_event_offline: { label: 'ms per event (offline)', hint: 'offline scoring time, not streaming latency' },
}

export const AXIS = { tick: { fill: '#8b95a7', fontSize: 12 }, axisLine: { stroke: 'rgba(139,149,167,.35)' }, tickLine: false }
export const GRID = 'rgba(139,149,167,.2)'
export const TIP = {
  contentStyle: { background: 'var(--card-solid)', border: '1px solid var(--line)', borderRadius: 12, color: 'var(--ink)', boxShadow: '0 10px 30px rgba(0,0,0,.35)' },
  labelStyle: { color: 'var(--muted)' }, itemStyle: { color: 'var(--ink)' }, cursor: { fill: 'rgba(148,163,184,.08)', stroke: 'rgba(148,163,184,.3)' },
}
