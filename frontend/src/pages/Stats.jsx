import { useState } from 'react'
import Results from './Results.jsx'
import Data from './Data.jsx'

export default function Stats() {
  const [tab, setTab] = useState('results')
  return (
    <>
      <section className="hero"><div className="kicker">Stats · evaluation results</div><h1>What the evaluation <span className="grad">actually shows</span></h1></section>
      <div className="subtabs">
        <button className={tab === 'results' ? 'on' : ''} onClick={() => setTab('results')}>Evaluation results</button>
        <button className={tab === 'data' ? 'on' : ''} onClick={() => setTab('data')}>Dataset and audit</button>
      </div>
      {tab === 'results' ? <Results /> : <Data />}
    </>
  )
}
