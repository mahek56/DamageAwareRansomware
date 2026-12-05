import { createContext, useContext, useState } from 'react'
import { useGet } from './api'

const Ctx = createContext(null)

export function Provider({ children }) {
  const overview = useGet('/api/overview')
  const [alpha, setAlpha] = useState(0.05)
  const [calibration, setCalibration] = useState('benign')
  const [subset, setSubset] = useState('all')
  return (
    <Ctx.Provider value={{ overview: overview.data, overviewError: overview.error, alpha, setAlpha, calibration, setCalibration, subset, setSubset }}>
      {children}
    </Ctx.Provider>
  )
}

export const useApp = () => useContext(Ctx)
