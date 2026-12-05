import { NavLink, Route, Routes, Navigate } from 'react-router-dom'
import { useApp } from './store'
import Demo from './pages/Demo.jsx'
import Replay from './pages/Replay.jsx'
import Stats from './pages/Stats.jsx'

const Logo = () => (
  <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" style={{ color: 'var(--accent)' }}>
    <path d="M12 3 4 6v6c0 4.5 3.2 7.6 8 9 4.8-1.4 8-4.5 8-9V6l-8-3Z" /><path d="M7 12h2.5l1.5-3 2 6 1.5-3H17" />
  </svg>
)

export default function App() {
  const { overview, overviewError } = useApp()
  return (
    <div className="app">
      <header className="top">
        <div className="brand"><div className="logo"><Logo /></div><div><b>DamageAware</b><small>EN2025 recorded-trace evaluation</small></div></div>
        <div className="right">
          <nav>
            <NavLink to="/demo">Live demo</NavLink>
            <NavLink to="/replay">Trace explorer</NavLink>
            <NavLink to="/stats">Stats</NavLink>
          </nav>
          <span className={`chip ${overview ? 'ok' : overviewError ? 'bad' : ''}`}><i />{overview ? 'ONLINE' : overviewError ? 'OFFLINE' : 'CONNECTING'}</span>
        </div>
      </header>
      <main>
        {overviewError && <div className="note err">API not reachable ({overviewError}). Start it with: uvicorn damageaware.api.app:app --port 8000</div>}
        <Routes>
          <Route path="/" element={<Navigate to="/demo" replace />} />
          <Route path="/demo" element={<Demo />} />
          <Route path="/replay" element={<Replay />} />
          <Route path="/stats" element={<Stats />} />
          <Route path="*" element={<Navigate to="/demo" replace />} />
        </Routes>
      </main>
    </div>
  )
}
