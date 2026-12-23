// Thin fetch wrapper + task polling. All data comes from the FastAPI backend (/api/*).

export class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

async function parse<T>(res: Response): Promise<T> {
  const text = await res.text()
  let body: unknown = null
  try {
    body = text ? JSON.parse(text) : null
  } catch {
    body = { error: text }
  }
  if (!res.ok) {
    const b = body as { error?: string; detail?: string } | null
    throw new ApiError(b?.error || b?.detail || `HTTP ${res.status}`, res.status)
  }
  return body as T
}

export async function get<T>(path: string): Promise<T> {
  return parse<T>(await fetch(`/api${path}`, { headers: { accept: 'application/json' } }))
}

export async function post<T>(path: string, body?: unknown): Promise<T> {
  return parse<T>(
    await fetch(`/api${path}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', accept: 'application/json' },
      body: JSON.stringify(body ?? {}),
    }),
  )
}

export interface TaskState<R = unknown, P = Record<string, unknown>> {
  id: string
  kind: string
  status: 'running' | 'done' | 'error'
  progress: P
  result: R | null
  error: string | null
  elapsed_s: number
}

/** Poll a server-side task until it finishes. Polling stops as soon as the task is done (bounded work only). */
export async function pollTask<R, P>(
  initial: TaskState<R, P>,
  onUpdate: (t: TaskState<R, P>) => void,
  opts: { intervalMs?: number; signal?: AbortSignal } = {},
): Promise<TaskState<R, P>> {
  let t = initial
  onUpdate(t)
  let delay = opts.intervalMs ?? 350
  while (t.status === 'running') {
    if (opts.signal?.aborted) return t
    await new Promise((r) => setTimeout(r, delay))
    t = await get<TaskState<R, P>>(`/tasks/${t.id}`)
    onUpdate(t)
    delay = Math.min(delay * 1.15, 1500)
  }
  return t
}

// ---- shared types --------------------------------------------------------------------------------------------
export interface UiConfig {
  app_name: string
  title: string
  mock: boolean
  in_app: boolean
  workspace_host: string
  workspace_id: string
  catalog: string | null
  schema: string
  demo_id: string
  budget_usd: number
  idle_stop_minutes: number
  self_stop: boolean
  pace: 'steady' | 'lean'
  chat_model: string
  fast_model: string
  genie_space_id: string | null
  warehouses: { sql: string | null; rt: string | null }
  zerobus: { state: string; detail: string | null }
  lakebase: { configured: boolean; endpoint: string; database: string }
  user: { email: string | null; name: string | null; id: string | null }
}

export type Engine = 'lakebase' | 'rt' | 'sql'

export interface Lane {
  engine: Engine
  status?: 'running' | 'warming' | 'done' | 'error'
  message?: string
  ok?: boolean
  latency_ms?: number
  connect_ms?: number
  cold?: boolean
  cold_ms?: number | null
  state_before?: string
  found?: boolean
  row?: Record<string, unknown> | null
  source?: string
  error?: string
  hint?: string | null
  warming?: boolean
}
