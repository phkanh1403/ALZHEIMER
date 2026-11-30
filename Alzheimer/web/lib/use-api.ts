'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import { errorText } from './format'

/** Load data from the API: {data, error, loading, reload}. Stale responses (older deps) are ignored. */
export function useApi<T>(load: () => Promise<T>, deps: unknown[]) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const ticket = useRef(0)

  // eslint-disable-next-line react-hooks/exhaustive-deps
  const run = useCallback(load, deps)

  const reload = useCallback(async () => {
    const id = ++ticket.current
    setLoading(true)
    setError(null)
    try {
      const value = await run()
      if (id === ticket.current) setData(value)
    } catch (err) {
      if (id === ticket.current) {
        setError(errorText(err))
        setData(null)
      }
    } finally {
      if (id === ticket.current) setLoading(false)
    }
  }, [run])

  useEffect(() => {
    void reload()
  }, [reload])

  return { data, error, loading, reload, setData }
}
