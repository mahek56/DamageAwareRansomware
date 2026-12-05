import { modelColor, modelName } from '../constants'

export const Card = ({ title, children, className = '', right }) => (
  <section className={`card ${className}`}>
    {(title || right) && <header><h3>{title}</h3>{right}</header>}
    {children}
  </section>
)

export const ModelDot = ({ m }) => <span className="dot" style={{ background: modelColor(m), color: modelColor(m) }} />
export const ModelTag = ({ m }) => <span className="mtag"><ModelDot m={m} />{modelName(m)}</span>

export function Loading({ state }) {
  if (state.loading) return <div className="skeleton" />
  if (state.error) return <div className="note err">Could not load data: {state.error}. Is the API running on port 8000?</div>
  return null
}

export function OrderChips({ text }) {
  const parts = text.split(/( < | = )/)
  return (
    <span className="order">
      {parts.map((p, i) => (p === ' < ' || p === ' = ' ? <b key={i}>{p.trim()}</b> : <ModelTag key={i} m={p} />))}
    </span>
  )
}
