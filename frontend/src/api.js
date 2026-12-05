import { useEffect, useState } from 'react'

export async function get(path, params = {}) {
  const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== ''))
  const res = await fetch(path + (q.toString() ? '?' + q : ''))
  if (!res.ok) throw new Error(`${res.status} ${path}`)
  return (res.headers.get('content-type') || '').includes('json') ? res.json() : res.text()
}

export function useGet(path, params = {}, enabled = true) {
  const [state, setState] = useState({ data: null, loading: true, error: null })
  const key = path + JSON.stringify(params)
  useEffect(() => {
    if (!enabled) return
    let live = true
    setState((s) => ({ ...s, loading: true, error: null }))
    get(path, params)
      .then((data) => live && setState({ data, loading: false, error: null }))
      .catch((error) => live && setState({ data: null, loading: false, error: String(error.message || error) }))
    return () => { live = false }
  }, [key, enabled])
  return state
}
