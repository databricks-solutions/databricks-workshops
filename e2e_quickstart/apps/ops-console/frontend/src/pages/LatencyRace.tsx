import { useEffect, useMemo, useRef, useState } from 'react'
import { Database, Flag, Gauge, Play, Search, Shuffle, Snowflake, Timer, Zap } from 'lucide-react'
import { get, type Engine, type Lane } from '../lib/api'
import { useApi, useTask } from '../lib/hooks'
import { ENGINE_META, ms, num, usd } from '../lib/format'
import { Button, Card, EngineDot, Notice, PageHeader, Pill, Spinner, cx } from '../components/ui'

const ENGINES: Engine[] = ['lakebase', 'rt', 'sql']

interface RaceResult {
  customer_id: string
  lanes: Record<Engine, Lane>
  profile: Record<string, unknown> | null
}
interface RaceProgress {
  customer_id?: string
  lanes?: Record<Engine, Lane>
}
interface BenchEngine {
  engine: Engine
  n?: number
  done?: number
  errors: number
  cold?: number
  p50: number | null
  p95: number | null
  min?: number | null
  max?: number | null
  mean?: number | null
  cold_ms?: number | null
  last_error?: string | null
}
interface BenchResult {
  n: number
  engines: Record<Engine, BenchEngine>
}
interface BenchProgress {
  total?: number
  engines?: Record<Engine, BenchEngine>
}
interface EngineStatus {
  engine: Engine
  configured: boolean
  state?: string
  table?: string | null
  name?: string
  size?: string
  error?: string
}
type StatusMap = Record<Engine, EngineStatus> & { table?: string | null }

function stateTone(engine: Engine, s?: string) {
  if (!s || s === 'UNKNOWN') return { tone: 'neutral' as const, label: 'unknown' }
  if (engine === 'lakebase') {
    if (s === 'ACTIVE') return { tone: 'good' as const, label: 'active' }
    return { tone: 'warn' as const, label: `${s.toLowerCase()} · wakes on first query` }
  }
  if (s === 'RUNNING') return { tone: 'good' as const, label: 'running' }
  if (s === 'STARTING') return { tone: 'running' as const, label: 'starting' }
  if (s === 'STOPPED' || s === 'STOPPING') return { tone: 'warn' as const, label: 'stopped · wakes on first query' }
  return { tone: 'bad' as const, label: s.toLowerCase() }
}

function CustomerPicker({ value, onChange, onSubmit }: { value: string; onChange: (v: string) => void; onSubmit: () => void }) {
  const [q, setQ] = useState(value)
  const [results, setResults] = useState<Record<string, unknown>[]>([])
  const [open, setOpen] = useState(false)
  const [searching, setSearching] = useState(false)
  const timer = useRef<number | undefined>(undefined)
  useEffect(() => {
    setQ(value)
  }, [value])

  const search = (text: string) => {
    window.clearTimeout(timer.current)
    if (text.trim().length < 2) {
      setResults([])
      return
    }
    timer.current = window.setTimeout(async () => {
      setSearching(true)
      try {
        const d = await get<{ results: Record<string, unknown>[] }>(`/customers/search?q=${encodeURIComponent(text.trim())}`)
        setResults(d.results)
        setOpen(true)
      } catch {
        setResults([])
      } finally {
        setSearching(false)
      }
    }, 280)
  }

  return (
    <div className="relative min-w-[260px] flex-1">
      <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-ink-3" />
      <input
        id="race-customer"
        name="customer"
        autoComplete="off"
        value={q}
        onChange={(e) => {
          setQ(e.target.value)
          onChange(e.target.value.trim())
          search(e.target.value)
        }}
        onFocus={() => results.length && setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 150)}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            setOpen(false)
            onSubmit()
          }
        }}
        placeholder="Customer id (C0001234) or name"
        className="h-9 w-full rounded-lg border border-hair bg-white pr-9 pl-9 text-[13.5px] outline-none placeholder:text-ink-3 focus:border-[#9ec5f4] focus:ring-2 focus:ring-[#cde2fb]"
        aria-label="Customer"
      />
      {searching && (
        <div className="absolute top-1/2 right-3 -translate-y-1/2">
          <Spinner />
        </div>
      )}
      {open && results.length > 0 && (
        <ul className="absolute z-20 mt-1 max-h-72 w-full overflow-auto rounded-lg border border-hair bg-white py-1 shadow-lg">
          {results.map((r) => (
            <li key={String(r.customer_id)}>
              <button
                className="flex w-full items-center justify-between gap-3 px-3 py-1.5 text-left text-[13px] hover:bg-hair-2"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => {
                  onChange(String(r.customer_id))
                  setQ(String(r.customer_id))
                  setOpen(false)
                }}
              >
                <span>
                  <span className="font-medium text-ink">{String(r.full_name ?? '')}</span>
                  <span className="ml-2 text-ink-3">
                    {String(r.city ?? '')}
                    {r.state ? `, ${String(r.state)}` : ''}
                  </span>
                </span>
                <span className="font-mono text-[12px] text-ink-2">{String(r.customer_id)}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function LaneRow({ engine, lane, maxMs }: { engine: Engine; lane?: Lane; maxMs: number }) {
  const meta = ENGINE_META[engine]
  const running = !lane || lane.status === 'running' || lane.status === 'warming'
  const ok = lane?.ok
  const width = ok && lane?.latency_ms != null ? Math.max(0.6, (100 * lane.latency_ms) / maxMs) : 0
  return (
    <div className="grid grid-cols-[150px_1fr] items-center gap-4 py-3 sm:grid-cols-[190px_1fr_110px]">
      <div className="min-w-0">
        <div className="flex items-center gap-2 text-[14px] font-medium text-ink">
          <EngineDot color={meta.color} />
          {meta.label}
        </div>
        <div className="truncate pl-[18px] text-[12px] text-ink-3">{meta.sub}</div>
      </div>
      <div className="min-w-0">
        <div className="relative h-6 w-full rounded-md bg-[#f1f1ee]">
          {running ? (
            <div className="lp-shimmer absolute inset-y-0 left-0 w-1/3 rounded-md" style={{ background: meta.soft }} />
          ) : ok ? (
            <div
              className="lp-grow absolute inset-y-0 left-0 rounded-r-[4px]"
              style={{ width: `max(3px, ${width}%)`, background: meta.color, opacity: lane?.cold ? 0.55 : 1 }}
            />
          ) : null}
        </div>
        <div className="mt-1 min-h-[18px] text-[12px] text-ink-2">
          {lane?.status === 'warming' && (
            <span className="inline-flex items-center gap-1 text-[#8a5a00]">
              <Snowflake className="size-3.5" /> {lane.message}
            </span>
          )}
          {lane?.status === 'running' && <span className="text-ink-3">querying…</span>}
          {lane && !running && ok && (
            <span className="inline-flex flex-wrap items-center gap-x-2">
              {lane.found ? <span>row found</span> : <span className="text-[#8a5a00]">no row for this id</span>}
              {lane.cold && (
                <span className="inline-flex items-center gap-1 text-[#8a5a00]">
                  <Snowflake className="size-3.5" /> cold start
                  {engine === 'lakebase'
                    ? ` (${lane.state_before ? `compute was ${lane.state_before.toLowerCase()}, ` : ''}wake + connect ${ms(lane.connect_ms)})`
                    : ` (warehouse was ${lane.state_before?.toLowerCase()})`}{' '}
                  · race again for warm
                  latency
                </span>
              )}
            </span>
          )}
          {lane && !running && !ok && (
            <span className={cx(lane.warming ? 'text-[#8a5a00]' : 'text-critical')}>
              {lane.error}
              {lane.hint && <span className="text-ink-2"> · {lane.hint}</span>}
            </span>
          )}
        </div>
      </div>
      <div className="col-span-2 text-left sm:col-span-1 sm:text-right">
        <span className="text-[20px] font-semibold tracking-[-0.02em] tabular text-ink">{ok ? ms(lane?.latency_ms) : running ? '…' : '—'}</span>
      </div>
    </div>
  )
}

function Profile({ p, lanes }: { p: Record<string, unknown> | null; lanes?: Record<Engine, Lane> }) {
  if (!p)
    return (
      <div className="py-8 text-center text-[13px] text-ink-3">
        <Database className="mx-auto mb-2 size-6" />
        Race a customer to see their 360° profile.
      </div>
    )
  const risk = String(p.churn_risk ?? '')
  const riskTone = risk === 'high' ? 'bad' : risk === 'medium' ? 'warn' : 'good'
  const rows: [string, string][] = [
    ['Segment', String(p.segment ?? '—')],
    ['Loyalty tier', String(p.loyalty_tier ?? '—')],
    ['Orders', num(p.orders_count as number)],
    ['Lifetime value', usd(p.lifetime_value as number)],
    ['Avg order value', usd(p.avg_order_value as number)],
    ['Last order', `${String(p.last_order_date ?? '—')} (${num(p.days_since_last_order as number)} d ago)`],
    ['Favorite category', String(p.favorite_category ?? '—')],
    ['Sessions (30d)', num(p.sessions_30d as number)],
    ['Tickets · negative 90d', `${num(p.tickets_count as number)} · ${num(p.negative_tickets_90d as number)}`],
    ['Returns', num(p.returns_count as number)],
  ]
  return (
    <div>
      <div className="flex items-start justify-between gap-3">
        <div className="text-[17px] font-semibold text-ink">{String(p.full_name ?? '')}</div>
        <Pill tone={riskTone}>churn risk {risk || '—'}</Pill>
      </div>
      <div className="mt-0.5 text-[12.5px] text-ink-2">
        <span className="font-mono">{String(p.customer_id)}</span> · {String(p.email_masked ?? '')}
      </div>
      <div className="text-[12.5px] text-ink-2">
        {String(p.city ?? '')}, {String(p.state ?? '')} · {String(p.region ?? '')}
      </div>
      <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2 text-[12.5px]">
        {rows.map(([k, v]) => (
          <div key={k} className="min-w-0">
            <dt className="text-ink-3">{k}</dt>
            <dd className="truncate text-ink">{v}</dd>
          </div>
        ))}
      </dl>
      {lanes && (
        <div className="mt-3 space-y-0.5 border-t border-hair-2 pt-2 text-[11.5px] text-ink-3">
          {ENGINES.map((e) =>
            lanes[e]?.row ? (
              <div key={e}>
                {ENGINE_META[e].label}: refreshed_at {String((lanes[e].row as Record<string, unknown>).refreshed_at ?? '—').replace('T', ' ').slice(0, 19)}
              </div>
            ) : null,
          )}
        </div>
      )}
    </div>
  )
}

function BenchView({ total, engines, done }: { total: number; engines?: Record<Engine, BenchEngine>; done: boolean }) {
  const maxP95 = Math.max(...ENGINES.map((e) => engines?.[e]?.p95 ?? 0), 0.01)
  return (
    <div className="space-y-3">
      {ENGINES.map((e) => {
        const s = engines?.[e]
        const meta = ENGINE_META[e]
        const count = (s?.done ?? s?.n ?? 0) as number
        return (
          <div key={e} className="grid grid-cols-[150px_1fr_150px] items-center gap-3 sm:grid-cols-[190px_1fr_170px]">
            <div className="flex items-center gap-2 text-[13.5px] text-ink">
              <EngineDot color={meta.color} />
              {meta.label}
            </div>
            <div>
              <div className="relative h-5 rounded-md bg-[#f1f1ee]" title={s?.p50 != null ? `p50 ${ms(s.p50)} · p95 ${ms(s.p95)}` : undefined}>
                {s?.p50 != null && (
                  <div className="absolute inset-y-0 left-0 rounded-r-[4px] transition-[width] duration-500" style={{ width: `max(3px, ${(100 * s.p50) / maxP95}%)`, background: meta.color }} />
                )}
                {s?.p95 != null && (
                  <div className="absolute inset-y-[-3px] w-[2px] rounded bg-ink" style={{ left: `calc(${Math.min(100, (100 * s.p95) / maxP95)}% - 1px)` }} title={`p95 ${ms(s.p95)}`} />
                )}
              </div>
              {!done && (
                <div className="mt-1 h-1 rounded-full bg-hair-2">
                  <div className="h-1 rounded-full bg-ink-3 transition-[width]" style={{ width: `${(100 * count) / Math.max(total, 1)}%` }} />
                </div>
              )}
            </div>
            <div className="text-right text-[12.5px] tabular text-ink-2">
              <span className="font-semibold text-ink">p50 {ms(s?.p50)}</span> · p95 {ms(s?.p95)}
              {s?.errors ? <div className="text-critical">{s.errors} errors</div> : null}
            </div>
          </div>
        )
      })}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 pt-1 text-[11.5px] text-ink-3">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-4 rounded-sm bg-ink-3" /> bar = p50
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-3 w-[2px] bg-ink" /> tick = p95
        </span>
        <span>linear scale · same random customers on every engine · first cold lookup excluded</span>
      </div>
    </div>
  )
}

export default function LatencyRace() {
  const status = useApi<StatusMap>('/race/status')
  const race = useTask<RaceResult, RaceProgress>()
  const bench = useTask<BenchResult, BenchProgress>()
  const [cid, setCid] = useState('')

  const lanes = (race.task?.result?.lanes ?? race.task?.progress?.lanes) as Record<Engine, Lane> | undefined
  const maxMs = useMemo(() => Math.max(...ENGINES.map((e) => (lanes?.[e]?.ok ? lanes[e].latency_ms ?? 0 : 0)), 0.01), [lanes])
  const done = race.task?.status === 'done'
  const lb = lanes?.lakebase
  const sq = lanes?.sql
  const rt = lanes?.rt

  const go = async (id?: string) => {
    const r = await race.start('/race/run', id ? { customer_id: id } : {})
    if (r?.result?.customer_id) setCid(r.result.customer_id)
    status.reload()
  }
  const randomRace = async () => {
    const d = await get<{ customer_ids: string[] }>('/race/sample?n=1')
    setCid(d.customer_ids[0])
    await go(d.customer_ids[0])
  }

  const benchEngines = (bench.task?.result?.engines ?? bench.task?.progress?.engines) as Record<Engine, BenchEngine> | undefined
  const benchTotal = bench.task?.result?.n ?? (bench.task?.progress?.total as number | undefined) ?? 25

  return (
    <div>
      <PageHeader
        title="Latency Race"
        subtitle="One customer-360 point lookup, three engines, fired in parallel from this app: the Lakebase synced copy (Postgres), Lakehouse//RT and Serverless SQL on the same gold Delta table (result cache defeated)."
      />

      <div className="mb-4 grid gap-3 sm:grid-cols-3">
        {ENGINES.map((e) => {
          const s = status.data?.[e]
          const t = stateTone(e, s?.state)
          return (
            <div key={e} className="flex items-center justify-between gap-2 rounded-xl border border-hair bg-surface px-4 py-2.5">
              <div className="flex min-w-0 items-center gap-2 text-[13px] font-medium text-ink">
                <EngineDot color={ENGINE_META[e].color} />
                <span className="truncate">{ENGINE_META[e].label}</span>
              </div>
              {status.loading && !status.data ? (
                <Spinner />
              ) : !s?.configured ? (
                <Pill tone="neutral">not configured</Pill>
              ) : (
                <Pill tone={t.tone}>{t.label}</Pill>
              )}
            </div>
          )
        })}
      </div>

      <div className="grid gap-5 xl:grid-cols-3">
        <div className="min-w-0 space-y-5 xl:col-span-2">
          <Card
            title="Race a lookup"
            subtitle={`SELECT … FROM gold_customer_360 WHERE customer_id = ? · same query on every engine`}
            actions={race.task && <span className="text-[12px] text-ink-3">{race.task.status === 'running' ? 'racing…' : `customer ${race.task.result?.customer_id ?? ''}`}</span>}
          >
            <div className="flex flex-wrap items-center gap-2">
              <CustomerPicker value={cid} onChange={setCid} onSubmit={() => cid && go(cid)} />
              <Button icon={<Shuffle className="size-4" />} onClick={randomRace} disabled={race.busy}>
                Random customer
              </Button>
              <Button variant="primary" icon={<Play className="size-4" />} onClick={() => go(cid || undefined)} busy={race.busy}>
                Race
              </Button>
            </div>
            {race.error && <Notice tone="bad" className="mt-3">{race.error}</Notice>}
            <div className="mt-3 divide-y divide-hair-2">
              {ENGINES.map((e) => (
                <LaneRow key={e} engine={e} lane={race.task ? lanes?.[e] : { engine: e, status: 'done', ok: false }} maxMs={maxMs} />
              ))}
            </div>
            {!race.task && <p className="mt-1 text-[12.5px] text-ink-3">Pick a customer (or hit Random) and race. Bars share one linear scale.</p>}
            {done && lb?.ok && !lb.cold && (
              <div className="mt-3 flex items-start gap-2.5 rounded-lg bg-lb-soft px-3.5 py-2.5 text-[13px] text-ink">
                <Flag className="mt-0.5 size-4 shrink-0 text-lb" />
                <span>
                  Lakebase answered in <b>{ms(lb.latency_ms)}</b>
                  {[
                    { l: rt, name: 'Lakehouse//RT' },
                    { l: sq, name: 'Serverless SQL' },
                  ].map(({ l, name }) =>
                    l?.ok && !l.cold && lb.latency_ms ? (
                      <span key={name}>
                        {' '}· <b>{Math.max(1, Math.round((l.latency_ms ?? 0) / lb.latency_ms))}×</b> faster than {name}
                      </span>
                    ) : l?.ok && l.cold ? (
                      <span key={name} className="text-ink-2"> · {name} was waking up, so it isn't compared (race again)</span>
                    ) : null,
                  )}
                  . Warehouse timings include the Statement Execution API round trip an app pays.
                </span>
              </div>
            )}
          </Card>

          <Card
            title="Run 25 lookups"
            subtitle="25 random customers per engine, sequential, all three engines at once → p50 / p95"
            actions={
              <Button variant="dark" icon={<Timer className="size-4" />} onClick={() => bench.start('/race/bench', { n: 25 })} busy={bench.busy}>
                Run 25 lookups
              </Button>
            }
          >
            {bench.error && <Notice tone="bad" className="mb-3">{bench.error}</Notice>}
            {!bench.task ? (
              <p className="text-[13px] text-ink-2">
                Takes ~10–30 s. Lakebase answers from a Postgres primary-key index; the warehouses run the SQL engine over Delta files (via the Statement
                Execution API) on every call.
              </p>
            ) : (
              <BenchView total={benchTotal} engines={benchEngines} done={bench.task.status !== 'running'} />
            )}
          </Card>
        </div>

        <div className="min-w-0 space-y-5">
          <Card title="Customer 360" subtitle="From the first engine that answered">
            <Profile p={(race.task?.result?.profile ?? null) as Record<string, unknown> | null} lanes={lanes} />
          </Card>
          <Card title="When to use which">
            <div className="space-y-3.5 text-[13px]">
              <div className="flex gap-3">
                <Zap className="mt-0.5 size-4 shrink-0 text-lb" />
                <div>
                  <div className="font-medium text-ink">Lakebase (Postgres)</div>
                  <div className="text-ink-2">OLTP: point reads and transactional writes in milliseconds for apps and agents. Synced tables bring gold data in; scale-to-zero when idle.</div>
                </div>
              </div>
              <div className="flex gap-3">
                <Gauge className="mt-0.5 size-4 shrink-0 text-rt" />
                <div>
                  <div className="font-medium text-ink">Lakehouse//RT</div>
                  <div className="text-ink-2">Sub-second analytical reads at high concurrency directly on lakehouse Delta tables: app serving, embedded analytics, API-style queries. No copy to maintain.</div>
                </div>
              </div>
              <div className="flex gap-3">
                <Database className="mt-0.5 size-4 shrink-0 text-sq" />
                <div>
                  <div className="font-medium text-ink">Serverless SQL</div>
                  <div className="text-ink-2">Heavy, ad-hoc and BI workloads: big scans, joins, ETL, dashboards and the Genie Agent. Optimized for throughput rather than per-query latency.</div>
                </div>
              </div>
              <p className="border-t border-hair-2 pt-2.5 text-[12px] text-ink-3">Measure your own mix on the Warehouse Fit page.</p>
            </div>
          </Card>
        </div>
      </div>
    </div>
  )
}
