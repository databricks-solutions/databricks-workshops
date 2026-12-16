import { useEffect, useRef, useState } from 'react'
import { BarChart3, ExternalLink, FlaskConical, Play, RefreshCw, Scale } from 'lucide-react'
import { get, post } from '../lib/api'
import { useApi } from '../lib/hooks'
import { ago, ms } from '../lib/format'
import { Button, Card, Empty, EngineDot, ExtLink, Notice, PageHeader, Pill, Skeleton, cx } from '../components/ui'

interface Rec {
  run_id: string
  archetype: string
  category: string
  sql_p50_ms: number | null
  rt_p50_ms: number | null
  sql_p90_ms: number | null
  rt_p90_ms: number | null
  speedup_p50: number | null
  recommendation: string | null
  reason: string | null
}
interface Run {
  run_id: string
  mode: string
  started_at: string
  finished_at: string | null
  verdict: string | null
  summary: string | null
}
interface JobRun {
  run_id: number
  life_cycle_state: string | null
  result_state: string | null
  message: string | null
  url: string | null
  already_running?: boolean
}
interface FitData {
  available: boolean
  message?: string
  runs?: Run[]
  recommendations?: Rec[]
  cached_at?: string
  job: { id: string | null; url: string | null }
  dashboard_url: string | null
  active_run: JobRun | null
}

const ACTIVE = ['PENDING', 'QUEUED', 'RUNNING', 'TERMINATING', 'BLOCKED', 'WAITING_FOR_RETRY']

function runTone(r: JobRun) {
  if (r.life_cycle_state && ACTIVE.includes(r.life_cycle_state)) return 'running' as const
  if (r.result_state === 'SUCCESS' || r.result_state === 'SUCCEEDED') return 'good' as const
  if (r.result_state) return 'bad' as const
  return 'neutral' as const
}

function recTone(rec: string | null) {
  const r = rec ?? ''
  if (/\bRT\b|realtime|real-time|lakehouse\/\/rt/i.test(r) && !/\bnot\b.*\bRT\b|\bstay\b|\bkeep\b/i.test(r)) return 'rt'
  if (/sql|serverless/i.test(r)) return 'sql'
  return 'other'
}

function P50Chart({ recs }: { recs: Rec[] }) {
  const rows = recs.filter((r) => r.sql_p50_ms != null || r.rt_p50_ms != null).slice(0, 12)
  const max = Math.max(...rows.flatMap((r) => [r.sql_p50_ms ?? 0, r.rt_p50_ms ?? 0]), 1)
  if (!rows.length) return null
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-4 text-[12px] text-ink-2">
        <span className="inline-flex items-center gap-1.5">
          <EngineDot color="var(--color-rt)" /> Lakehouse//RT p50
        </span>
        <span className="inline-flex items-center gap-1.5">
          <EngineDot color="var(--color-sq)" /> Serverless SQL p50
        </span>
        <span className="text-ink-3">linear scale · ms</span>
      </div>
      {rows.map((r) => (
        <div key={r.archetype + r.category} className="grid grid-cols-[140px_1fr] items-center gap-3 sm:grid-cols-[180px_1fr]">
          <div className="min-w-0">
            <div className="truncate text-[13px] text-ink" title={r.archetype}>
              {r.archetype}
            </div>
            <div className="truncate text-[11.5px] text-ink-3">{r.category}</div>
          </div>
          <div className="space-y-[2px]">
            {(
              [
                ['rt', r.rt_p50_ms, 'var(--color-rt)'],
                ['sql', r.sql_p50_ms, 'var(--color-sq)'],
              ] as const
            ).map(([k, v, c]) => (
              <div key={k} className="flex items-center gap-2" title={`${k === 'rt' ? 'Lakehouse//RT' : 'Serverless SQL'} p50 ${ms(v)}`}>
                <div className="h-2.5 flex-1">
                  {v != null ? (
                    <div className="lp-grow h-2.5 rounded-r-[4px]" style={{ width: `max(3px, ${(100 * v) / max}%)`, background: c }} />
                  ) : (
                    <div className="text-[11px] leading-[10px] text-ink-3">n/a</div>
                  )}
                </div>
                <span className="w-16 shrink-0 text-right text-[11.5px] tabular text-ink-2">{ms(v)}</span>
              </div>
            ))}
          </div>
        </div>
      ))}
    </div>
  )
}

export default function WarehouseFit() {
  const { data, error, loading, reload } = useApi<FitData>('/fit')
  const [run, setRun] = useState<JobRun | null>(null)
  const [starting, setStarting] = useState(false)
  const [runErr, setRunErr] = useState<string | null>(null)
  const timer = useRef<number | undefined>(undefined)

  useEffect(() => {
    if (data?.active_run && !run) setRun(data.active_run)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data])

  // follow an active job run (Jobs API only; stops when the run ends)
  useEffect(() => {
    window.clearTimeout(timer.current)
    if (!run || !run.life_cycle_state || !ACTIVE.includes(run.life_cycle_state)) return
    timer.current = window.setTimeout(async () => {
      try {
        const r = await get<JobRun>(`/fit/run/${run.run_id}`)
        setRun(r)
        if (r.life_cycle_state && !ACTIVE.includes(r.life_cycle_state)) void reload(true)
      } catch {
        /* keep last state */
      }
    }, 10000)
    return () => window.clearTimeout(timer.current)
  }, [run, reload])

  const start = async () => {
    setStarting(true)
    setRunErr(null)
    try {
      setRun(await post<JobRun>('/fit/run'))
    } catch (e) {
      setRunErr((e as Error).message)
    } finally {
      setStarting(false)
    }
  }

  const latest = data?.runs?.[0]
  const recs = data?.recommendations ?? []
  const active = !!run?.life_cycle_state && ACTIVE.includes(run.life_cycle_state)

  return (
    <div>
      <PageHeader
        title="Warehouse Fit"
        subtitle="Which of your queries belong on Lakehouse//RT and which on Serverless SQL? The benchmark job replays query archetypes on both warehouses and recommends an engine per archetype."
        actions={
          <>
            {data?.dashboard_url && (
              <Button icon={<BarChart3 className="size-4" />} onClick={() => window.open(data.dashboard_url!, '_blank')}>
                Fit dashboard
              </Button>
            )}
            <Button variant="primary" icon={<Play className="size-4" />} onClick={start} busy={starting} disabled={active || !data?.job?.id}>
              Run benchmark
            </Button>
          </>
        }
      />
      {error && <Notice tone="bad" className="mb-4">{error}</Notice>}
      {runErr && <Notice tone="bad" className="mb-4">{runErr}</Notice>}
      {run && (
        <div className="mb-5 flex flex-wrap items-center gap-3 rounded-xl border border-hair bg-surface px-4 py-3 text-[13px]">
          <FlaskConical className="size-4 text-ink-2" />
          <span className="text-ink">
            Benchmark run <span className="font-mono">{run.run_id}</span>
            {run.already_running ? ' (already running)' : ''}
          </span>
          <Pill tone={runTone(run)}>{(run.result_state ?? run.life_cycle_state ?? 'unknown').toLowerCase()}</Pill>
          {active && <span className="text-ink-3">status refreshes every 10 s · typically 10–20 min</span>}
          {run.url && <ExtLink href={run.url}>Open run</ExtLink>}
        </div>
      )}

      {loading && !data ? (
        <Card>
          <div className="space-y-3">
            <Skeleton className="h-5 w-1/2" />
            <Skeleton className="h-24 w-full" />
            <p className="text-[12px] text-ink-3">Reading fit_runs / fit_recommendations on Serverless SQL…</p>
          </div>
        </Card>
      ) : data && !data.available ? (
        <Card>
          <Empty
            icon={<Scale className="size-6" />}
            title={data.message ?? 'No benchmark yet'}
            action={
              <Button variant="primary" icon={<Play className="size-4" />} onClick={start} busy={starting} disabled={active || !data.job?.id}>
                Run benchmark
              </Button>
            }
          >
            The launch job runs a first synthetic benchmark. Run it again any time; results land in <code className="rounded bg-hair-2 px-1">fit_runs</code> and{' '}
            <code className="rounded bg-hair-2 px-1">fit_recommendations</code>.
          </Empty>
        </Card>
      ) : (
        data && (
          <div className="space-y-5">
            {latest && (
              <Card
                title="Latest verdict"
                subtitle={`Run ${latest.run_id} · ${latest.mode} · started ${ago(latest.started_at)}`}
                actions={
                  <Button variant="ghost" icon={<RefreshCw className={cx('size-4', loading && 'animate-spin')} />} onClick={() => reload(true)}>
                    Refresh
                  </Button>
                }
              >
                <p className="text-[15px] leading-6 text-ink">{latest.verdict ?? '—'}</p>
                {latest.summary && <p className="mt-1 text-[13px] text-ink-2">{latest.summary}</p>}
              </Card>
            )}
            <div className="grid gap-5 xl:grid-cols-5">
              <Card title="p50 latency by archetype" className="xl:col-span-2">
                <P50Chart recs={recs} />
              </Card>
              <Card title="Recommendations" className="xl:col-span-3" bodyClass="px-0 py-0">
                <div className="overflow-x-auto">
                  <table className="w-full text-[12.5px]">
                    <thead>
                      <tr className="border-b border-hair text-left text-ink-2">
                        <th className="px-4 py-2 font-medium">Archetype</th>
                        <th className="px-2 py-2 text-right font-medium">SQL p50 / p90</th>
                        <th className="px-2 py-2 text-right font-medium">RT p50 / p90</th>
                        <th className="px-2 py-2 text-right font-medium">Speedup</th>
                        <th className="px-4 py-2 font-medium">Recommendation</th>
                      </tr>
                    </thead>
                    <tbody>
                      {recs.map((r) => {
                        const tone = recTone(r.recommendation)
                        return (
                          <tr key={r.archetype + r.category} className="border-b border-hair-2 align-top last:border-0">
                            <td className="px-4 py-2">
                              <div className="font-medium text-ink">{r.archetype}</div>
                              <div className="text-[11.5px] text-ink-3">{r.category}</div>
                            </td>
                            <td className="px-2 py-2 text-right whitespace-nowrap tabular text-ink-2">
                              {ms(r.sql_p50_ms)} / {ms(r.sql_p90_ms)}
                            </td>
                            <td className="px-2 py-2 text-right whitespace-nowrap tabular text-ink-2">
                              {ms(r.rt_p50_ms)} / {ms(r.rt_p90_ms)}
                            </td>
                            <td className="px-2 py-2 text-right tabular font-medium text-ink">{r.speedup_p50 != null ? `${Number(r.speedup_p50).toFixed(1)}×` : '—'}</td>
                            <td className="px-4 py-2">
                              <span className="inline-flex items-center gap-1.5 font-medium text-ink">
                                <EngineDot color={tone === 'rt' ? 'var(--color-rt)' : tone === 'sql' ? 'var(--color-sq)' : 'var(--color-ink-3)'} />
                                {r.recommendation ?? '—'}
                              </span>
                              {r.reason && <div className="mt-0.5 text-[11.5px] text-ink-2">{r.reason}</div>}
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
                {recs.length === 0 && <div className="px-4 py-6 text-[13px] text-ink-2">No recommendations recorded for the latest run.</div>}
              </Card>
            </div>
            <div className="flex flex-wrap items-center gap-3 text-[12px] text-ink-3">
              <span>Read on page load via Serverless SQL · cached {ago(data.cached_at)}</span>
              {data.job?.url && (
                <a href={data.job.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 hover:text-ink">
                  Benchmark job <ExternalLink className="size-3" />
                </a>
              )}
            </div>
          </div>
        )
      )}
    </div>
  )
}
