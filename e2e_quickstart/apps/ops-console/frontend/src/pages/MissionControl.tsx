import { useState } from 'react'
import {
  AppWindow,
  BarChart3,
  Bot,
  Briefcase,
  CheckCircle2,
  Circle,
  Database,
  ExternalLink,
  FolderTree,
  MinusCircle,
  RefreshCw,
  Server,
  Sparkles,
  Workflow,
  XCircle,
} from 'lucide-react'
import { useApi } from '../lib/hooks'
import { ago, dateShort, usd } from '../lib/format'
import { Button, Card, Notice, PageHeader, Pill, Skeleton, cx } from '../components/ui'

interface Mission {
  id: string
  week: number
  week_title: string
  title: string
  genie_code: boolean
  status: 'done' | 'pending' | 'failed' | 'skipped'
  verified_at: string | null
  detail: string | null
}
interface LinkItem {
  group: string
  label: string
  url: string
  id: string | null
  kind: string
}
interface MissionData {
  launch: { status: string; label: string; detail: string | null }
  missions: Mission[]
  missions_done: number
  missions_total: number
  links: LinkItem[]
  state: { path: string | null; updated_at: string | null; created_at: string | null; owner: string | null; missing: boolean }
  lakebase: { project: string; database: string; synced_table: string | null; ops: { ops_ready: boolean; can_write_orders: boolean; error: string | null; role: string | null } }
}
interface Spend {
  available: boolean
  message?: string
  total_usd?: number
  budget_usd?: number
  pct?: number
  dbus?: number
  first_date?: string
  last_date?: string
  days_elapsed?: number
  run_rate_usd_per_day?: number
  projected_30d_usd?: number
  plan_to_date_usd?: number | null
  by_module?: { module: string; usd: number }[]
  by_day?: { date: string; usd: number }[]
  cached_at?: string
  cache_minutes?: number
}

const KIND_ICON: Record<string, typeof Database> = {
  schema: FolderTree,
  pipeline: Workflow,
  job: Briefcase,
  warehouse: Server,
  dashboard: BarChart3,
  genie: Sparkles,
  lakebase: Database,
  app: AppWindow,
}

function launchTone(status: string) {
  if (status === 'launched') return 'good' as const
  if (status === 'failed') return 'bad' as const
  if (status === 'not_found') return 'warn' as const
  return 'running' as const
}

function MissionIcon({ status }: { status: Mission['status'] }) {
  if (status === 'done') return <CheckCircle2 className="size-[18px] text-good" aria-label="done" />
  if (status === 'failed') return <XCircle className="size-[18px] text-critical" aria-label="failed" />
  if (status === 'skipped') return <MinusCircle className="size-[18px] text-ink-3" aria-label="skipped" />
  return <Circle className="size-[18px] text-[#c9c8c1]" aria-label="pending" />
}

function Progress({ done, total }: { done: number; total: number }) {
  const pct = total ? (100 * done) / total : 0
  return (
    <div>
      <div className="flex items-baseline justify-between text-[12.5px]">
        <span className="text-ink-2">Missions verified</span>
        <span className="font-medium tabular text-ink">
          {done} / {total}
        </span>
      </div>
      <div className="mt-1.5 h-2 w-full rounded-full bg-[#dde9f8]" role="progressbar" aria-valuenow={done} aria-valuemax={total}>
        <div className="lp-grow h-2 rounded-full bg-lb" style={{ width: `${Math.max(pct, done ? 3 : 0)}%` }} />
      </div>
    </div>
  )
}

function SpendMeter({ spend, loading, onRefresh }: { spend: Spend | null; loading: boolean; onRefresh: () => void }) {
  const [hover, setHover] = useState<number | null>(null)
  if (loading && !spend) {
    return (
      <div className="space-y-3">
        <Skeleton className="h-11 w-40" />
        <Skeleton className="h-2.5 w-full" />
        <Skeleton className="h-16 w-full" />
        <p className="text-[12px] text-ink-3">Querying fin_usage_daily on Serverless SQL (wakes the warehouse if it's stopped)…</p>
      </div>
    )
  }
  if (!spend?.available) {
    return (
      <div className="space-y-3">
        <div className="text-[13.5px] text-ink">{spend?.message ?? 'Cost data appears after the first daily run'}</div>
        <p className="text-[12.5px] text-ink-2">
          The daily job attributes every Launchpad resource's DBUs from <code className="rounded bg-hair-2 px-1">system.billing.usage</code> and
          writes <code className="rounded bg-hair-2 px-1">fin_usage_daily</code>. Spend limit: {usd(spend?.budget_usd ?? 1000, 0)}.
        </p>
      </div>
    )
  }
  const pct = spend.pct ?? 0
  const sev = pct >= 80 ? 'bad' : pct >= 50 ? 'warn' : 'ok'
  const fill = sev === 'bad' ? '#d03b3b' : sev === 'warn' ? '#fab219' : '#2a78d6'
  const track = sev === 'bad' ? '#f6d5d5' : sev === 'warn' ? '#fdecbf' : '#dde9f8'
  const projected = spend.projected_30d_usd ?? 0
  const planPct = spend.plan_to_date_usd != null && spend.budget_usd ? (100 * spend.plan_to_date_usd) / spend.budget_usd : null
  const over = projected > (spend.budget_usd ?? 1000)
  const mods = (spend.by_module ?? []).slice(0, 6)
  const maxMod = Math.max(...mods.map((m) => m.usd), 0.01)
  const days = spend.by_day ?? []
  const maxDay = Math.max(...days.map((d) => d.usd), 0.01)
  return (
    <div className="space-y-4">
      <div>
        <div className="flex items-baseline gap-2">
          <span className="text-[44px] leading-none font-semibold tracking-[-0.03em] text-ink">{usd(spend.total_usd)}</span>
        </div>
        <div className="mt-1.5 text-[13px] text-ink-2">
          of {usd(spend.budget_usd, 0)} limit · <span className="font-medium text-ink">{pct.toFixed(1)}%</span> · {spend.days_elapsed} days
        </div>
        <div className="relative mt-2.5 h-2.5 w-full rounded-full" style={{ background: track }} role="meter" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
          <div className="lp-grow h-2.5 rounded-full" style={{ width: `${Math.min(100, Math.max(pct, 1.5))}%`, background: fill }} />
          {planPct != null && (
            <div className="absolute -top-1 -bottom-1 w-[2px] rounded bg-ink" style={{ left: `calc(${Math.min(100, planPct)}% - 1px)` }} title={`Typical to date ${usd(spend.plan_to_date_usd)}`} />
          )}
        </div>
        {planPct != null && (
          <div className="mt-1.5 flex items-center gap-1.5 text-[12px] text-ink-2">
            <span className="inline-block h-3 w-[2px] rounded bg-ink" /> typical for day {spend.days_elapsed}: {usd(spend.plan_to_date_usd, 0)}
            <span className="text-ink-3">
              ({(spend.total_usd ?? 0) <= (spend.plan_to_date_usd ?? 0) ? `${usd((spend.plan_to_date_usd ?? 0) - (spend.total_usd ?? 0), 0)} below typical` : `${usd((spend.total_usd ?? 0) - (spend.plan_to_date_usd ?? 0), 0)} above typical`})
            </span>
          </div>
        )}
        <div className="mt-2 flex flex-wrap items-center gap-2 text-[12.5px] text-ink-2">
          <span>
            Projected 30-day: <span className="font-medium text-ink">{usd(projected, 0)}</span> at {usd(spend.run_rate_usd_per_day)}/day
          </span>
          {over ? <Pill tone="bad">over your limit</Pill> : <Pill tone="good">within your limit</Pill>}
        </div>
      </div>

      {days.length > 1 && (
        <div>
          <div className="mb-1 flex items-baseline justify-between text-[12px] text-ink-2">
            <span>Daily spend</span>
            <span className="tabular text-ink-3">
              {hover != null ? `${dateShort(days[hover].date)} · ${usd(days[hover].usd)}` : `${dateShort(days[0].date)} – ${dateShort(days[days.length - 1].date)}`}
            </span>
          </div>
          <div className="flex h-14 items-end gap-[2px]" onMouseLeave={() => setHover(null)}>
            {days.map((d, i) => (
              <div key={d.date} className="flex h-full flex-1 cursor-default items-end" onMouseEnter={() => setHover(i)} title={`${d.date}: ${usd(d.usd)}`}>
                <div
                  className="mx-auto w-full max-w-[18px] rounded-t-[3px] transition-opacity"
                  style={{
                    height: `${Math.max(4, (100 * d.usd) / maxDay)}%`,
                    background: i === days.length - 1 ? '#2a78d6' : '#9ec5f4',
                    opacity: hover == null || hover === i ? 1 : 0.55,
                  }}
                />
              </div>
            ))}
          </div>
        </div>
      )}

      {mods.length > 0 && (
        <div>
          <div className="mb-1.5 text-[12px] text-ink-2">By module</div>
          <div className="space-y-1.5">
            {mods.map((m) => (
              <div key={m.module} className="grid grid-cols-[88px_1fr_64px] items-center gap-2 text-[12.5px]">
                <span className="truncate text-ink-2">{m.module}</span>
                <div className="h-2 rounded-r-[4px] bg-transparent">
                  <div className="lp-grow h-2 rounded-r-[4px] bg-lb" style={{ width: `${Math.max(2, (100 * m.usd) / maxMod)}%` }} />
                </div>
                <span className="text-right tabular text-ink">{usd(m.usd)}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="flex items-center justify-between border-t border-hair-2 pt-2.5 text-[11.5px] text-ink-3">
        <span>
          fin_usage_daily · through {dateShort(spend.last_date)} · cached {spend.cache_minutes} min ({ago(spend.cached_at)})
        </span>
        <button onClick={onRefresh} className="inline-flex items-center gap-1 hover:text-ink" title="Re-runs the query on Serverless SQL">
          <RefreshCw className={cx('size-3.5', loading && 'animate-spin')} /> Refresh
        </button>
      </div>
    </div>
  )
}

export default function MissionControl() {
  const { data, error, loading, reload } = useApi<MissionData>('/mission')
  const spend = useApi<Spend>('/spend')

  const weeks = new Map<number, Mission[]>()
  for (const m of data?.missions ?? []) weeks.set(m.week, [...(weeks.get(m.week) ?? []), m])
  const groups = new Map<string, LinkItem[]>()
  for (const l of data?.links ?? []) groups.set(l.group, [...(groups.get(l.group) ?? []), l])

  return (
    <div>
      <PageHeader
        title="Mission Control"
        subtitle="Your 30-day tour of the Data Intelligence Platform: launch status, guided missions, spend against budget and a link to every resource the demo created."
        actions={
          <Button icon={<RefreshCw className={cx('size-4', loading && 'animate-spin')} />} onClick={() => reload(true)} disabled={loading}>
            Refresh
          </Button>
        }
      />
      {error && (
        <Notice tone="bad" title="Couldn't load Mission Control" className="mb-4">
          {error}
        </Notice>
      )}

      <div className="grid gap-5 lg:grid-cols-3">
        <div className="min-w-0 space-y-5 lg:col-span-2">
          <Card
            title="Launch status"
            actions={data && <Pill tone={launchTone(data.launch.status)}>{data.launch.label}</Pill>}
          >
            {!data ? (
              <div className="space-y-3">
                <Skeleton className="h-4 w-2/3" />
                <Skeleton className="h-2 w-full" />
              </div>
            ) : (
              <div className="space-y-4">
                <p className="text-[13.5px] text-ink-2">{data.launch.detail}</p>
                <Progress done={data.missions_done} total={data.missions_total} />
                <div className="grid gap-3 text-[12.5px] sm:grid-cols-3">
                  <div>
                    <div className="text-ink-3">State file</div>
                    <div className="truncate text-ink" title={data.state.path ?? ''}>
                      {data.state.missing ? 'not found yet' : `updated ${ago(data.state.updated_at)}`}
                    </div>
                  </div>
                  <div>
                    <div className="text-ink-3">Owner</div>
                    <div className="truncate text-ink">{data.state.owner ?? '—'}</div>
                  </div>
                  <div>
                    <div className="text-ink-3">Lakebase app tables</div>
                    <div className="text-ink">
                      {data.lakebase.ops.ops_ready ? (data.lakebase.ops.can_write_orders ? 'ready (read/write)' : 'read-only (grants missing)') : 'not ready'}
                    </div>
                  </div>
                </div>
                {data.lakebase.ops.error && !data.lakebase.ops.can_write_orders && (
                  <Notice tone="warn" title="Lakebase needs a grant">
                    {data.lakebase.ops.error}
                  </Notice>
                )}
              </div>
            )}
          </Card>

          <Card title="Missions" subtitle="Each mission is verified automatically by a checkpoint validator. ★ = built with Genie Code.">
            {!data ? (
              <div className="space-y-2">
                {Array.from({ length: 6 }).map((_, i) => (
                  <Skeleton key={i} className="h-8 w-full" />
                ))}
              </div>
            ) : (
              <div className="columns-1 gap-x-8 md:columns-2">
                {[...weeks.entries()].map(([week, ms]) => (
                  <div key={week} className="mb-5 break-inside-avoid">
                    <div className="mb-1.5 flex items-baseline justify-between">
                      <h3 className="text-[12px] font-semibold tracking-wide text-ink-2 uppercase">
                        {week === 0 ? 'Day 0' : `Week ${week}`} · {ms[0].week_title}
                      </h3>
                      <span className="text-[11.5px] tabular text-ink-3">
                        {ms.filter((m) => m.status === 'done').length}/{ms.length}
                      </span>
                    </div>
                    <ul className="divide-y divide-hair-2">
                      {ms.map((m) => (
                        <li key={m.id} className="flex items-start gap-2.5 py-2" title={m.detail ?? undefined}>
                          <MissionIcon status={m.status} />
                          <div className="min-w-0 flex-1">
                            <p className="text-[13.5px] leading-[19px] text-ink">
                              <span className="mr-1.5 font-mono text-[11.5px] text-ink-3">{m.id}</span>
                              <span className={cx(m.status === 'done' && 'text-ink-2')}>{m.title}</span>
                              {m.genie_code && (
                                <span className="ml-1.5 inline-block rounded bg-[#f1edff] px-1.5 py-px align-[1px] text-[11px] leading-4 font-medium whitespace-nowrap text-[#4b3bb5]">
                                  ★ Genie Code
                                </span>
                              )}
                            </p>
                            {m.status === 'done' && m.verified_at && <div className="text-[11.5px] text-ink-3">verified {ago(m.verified_at)}</div>}
                            {m.status === 'failed' && m.detail && <div className="text-[11.5px] text-critical">{m.detail}</div>}
                          </div>
                        </li>
                      ))}
                    </ul>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </div>

        <div className="min-w-0 space-y-5">
          <Card title="Spend vs your limit" subtitle="Demo DBUs at list price">
            <SpendMeter spend={spend.data} loading={spend.loading} onRefresh={() => spend.reload(true)} />
            {spend.error && <Notice tone="bad" className="mt-3">{spend.error}</Notice>}
          </Card>

          <Card title="Resources" subtitle="Everything the demo created, one click away" bodyClass="px-2 py-2">
            {!data ? (
              <div className="space-y-2 p-3">
                {Array.from({ length: 5 }).map((_, i) => (
                  <Skeleton key={i} className="h-7 w-full" />
                ))}
              </div>
            ) : data.links.length === 0 ? (
              <div className="p-4 text-[13px] text-ink-2">Resource links appear once the bundle is deployed.</div>
            ) : (
              <div className="space-y-2">
                {[...groups.entries()].map(([group, items]) => (
                  <div key={group}>
                    <div className="px-3 pt-2 pb-1 text-[11px] font-semibold tracking-wide text-ink-3 uppercase">{group}</div>
                    {items.map((l) => {
                      const Icon = KIND_ICON[l.kind] ?? Bot
                      return (
                        <a
                          key={l.label + l.url}
                          href={l.url}
                          target="_blank"
                          rel="noreferrer"
                          className="group flex items-center gap-2.5 rounded-lg px-3 py-1.5 text-[13px] text-ink hover:bg-hair-2"
                        >
                          <Icon className="size-4 shrink-0 text-ink-3 group-hover:text-ink-2" />
                          <span className="min-w-0 flex-1 truncate">{l.label}</span>
                          <ExternalLink className="size-3.5 shrink-0 text-ink-3 opacity-0 group-hover:opacity-100" />
                        </a>
                      )
                    })}
                  </div>
                ))}
              </div>
            )}
          </Card>
        </div>
      </div>
    </div>
  )
}
