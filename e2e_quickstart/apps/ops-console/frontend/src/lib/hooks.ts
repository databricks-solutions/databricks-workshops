import { useCallback, useEffect, useRef, useState } from 'react'
import { get, post, pollTask, type TaskState } from './api'

/** Load a GET endpoint once on mount (page load). `reload(true)` re-fetches with ?refresh=1. */
export function useApi<T>(path: string | null, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState<boolean>(!!path)
  const seq = useRef(0)

  const load = useCallback(
    async (refresh = false) => {
      if (!path) return
      const id = ++seq.current
      setLoading(true)
      setError(null)
      try {
        const sep = path.includes('?') ? '&' : '?'
        const d = await get<T>(refresh ? `${path}${sep}refresh=true` : path)
        if (id === seq.current) setData(d)
      } catch (e) {
        if (id === seq.current) setError((e as Error).message)
      } finally {
        if (id === seq.current) setLoading(false)
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [path, ...deps],
  )

  useEffect(() => {
    void load(false)
  }, [load])

  return { data, error, loading, reload: load, setData }
}

/** Start a server-side task (POST) and follow its progress until done. */
export function useTask<R, P = Record<string, unknown>>() {
  const [task, setTask] = useState<TaskState<R, P> | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const abort = useRef<AbortController | null>(null)

  useEffect(() => () => abort.current?.abort(), [])

  const start = useCallback(async (path: string, body?: unknown) => {
    abort.current?.abort()
    const ctl = new AbortController()
    abort.current = ctl
    setBusy(true)
    setError(null)
    try {
      const t0 = await post<TaskState<R, P>>(path, body)
      const t = await pollTask<R, P>(t0, setTask, { signal: ctl.signal })
      if (t.status === 'error') setError(t.error || 'failed')
      return t
    } catch (e) {
      setError((e as Error).message)
      return null
    } finally {
      if (!ctl.signal.aborted) setBusy(false)
    }
  }, [])

  return { task, error, busy, start, setTask }
}
