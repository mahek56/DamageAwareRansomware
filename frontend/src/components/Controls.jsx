import { useApp } from '../store'
import { CALIBRATIONS, SUBSETS } from '../constants'

function Seg({ label, options, value, onChange, title }) {
  return (
    <div className="ctl" title={title}>
      <span className="ctl-label">{label}</span>
      <div className="seg">
        {options.map((o) => (
          <button key={o.id} className={o.id === value ? 'on' : ''} onClick={() => onChange(o.id)}>
            {o.label}
            {o.note && <small>{o.note}</small>}
          </button>
        ))}
      </div>
    </div>
  )
}

export default function Controls({ showSubset = true }) {
  const { overview, alpha, setAlpha, calibration, setCalibration, subset, setSubset } = useApp()
  if (!overview) return null
  const cals = CALIBRATIONS.filter((c) => overview.calibrations.includes(c.id))
  return (
    <div className="controls">
      <Seg label="False-alarm budget" title="Each detector gets its own threshold so at most this share of validation traces is flagged"
        options={overview.alphas.map((a) => ({ id: a, label: `${Math.round(a * 100)}%` }))} value={alpha} onChange={setAlpha} />
      <Seg label="Threshold calibrated on" options={cals} value={calibration} onChange={setCalibration}
        title="Which validation traces count as false alarms when choosing the threshold" />
      {showSubset && <Seg label="Ransomware set" options={SUBSETS} value={subset} onChange={setSubset} title="Zero-file duds are excluded in 'With damage only'" />}
    </div>
  )
}
