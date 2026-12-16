import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { BarChart3, ExternalLink, Info, RotateCw } from 'lucide-react'
import { useApi } from '../lib/hooks'
import { Button, Card, Empty, Notice, PageHeader, Segmented, Spinner } from '../components/ui'

interface Dash {
  key: 'executive' | 'finops' | 'warehouse_fit'
  title: string
  id: string | null
  embed_url?: string
  open_url?: string
  published?: boolean | null
}

const LABELS: Record<Dash['key'], string> = { executive: 'Executive', finops: 'FinOps & Spend', warehouse_fit: 'Warehouse Fit' }

function Embed({ d }: { d: Dash }) {
  const [loaded, setLoaded] = useState(false)
  const [slow, setSlow] = useState(false)
  const [nonce, setNonce] = useState(0)

  useEffect(() => {
    setLoaded(false)
    setSlow(false)
    const t = setTimeout(() => setSlow(true), 12000)
    return () => clearTimeout(t)
  }, [d.embed_url, nonce])

  return (
    <div className="relative overflow-hidden rounded-xl border border-hair bg-white">
      {!loaded && (
        <div className="absolute inset-0 z-10 grid place-items-center bg-white">
          <div className="flex max-w-md flex-col items-center gap-3 px-6 text-center">
            <Spinner label="Loading the published dashboard…" />
            {slow && (
              <div className="text-[13px] text-ink-2">
                Taking a while. Your browser may be blocking the embedded Databricks sign-in (third-party cookies), or the
                dashboard isn't published yet.
                <div className="mt-3 flex justify-center gap-2">
                  <Button variant="dark" icon={<ExternalLink className="size-4" />} onClick={() => window.open(d.open_url, '_blank')}>
                    Open in Databricks
                  </Button>
                  <Button icon={<RotateCw className="size-4" />} onClick={() => setNonce(nonce + 1)}>
                    Retry
                  </Button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
      <iframe
        key={`${d.embed_url}-${nonce}`}
        src={d.embed_url}
        title={d.title}
        className="block h-[calc(100vh-260px)] min-h-[620px] w-full"
        onLoad={() => setLoaded(true)}
        allow="clipboard-write; fullscreen"
      />
    </div>
  )
}

export default function Dashboards() {
  const { data, error, loading } = useApi<{ dashboards: Dash[] }>('/dashboards')
  const [params, setParams] = useSearchParams()
  const key = (params.get('d') as Dash['key']) || 'executive'
  const dashes = data?.dashboards ?? []
  const current = dashes.find((d) => d.key === key) ?? dashes[0]

  return (
    <div>
      <PageHeader
        title={`${LABELS[(current?.key ?? key) as Dash['key']] ?? 'Executive'} dashboard`}
        subtitle="The published AI/BI dashboard, embedded. It renders with your own Databricks identity, so row-level security and masks apply to you, not the app."
        actions={
          current?.open_url && (
            <Button variant="dark" icon={<ExternalLink className="size-4" />} onClick={() => window.open(current.open_url, '_blank')}>
              Open in Databricks
            </Button>
          )
        }
      />
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <Segmented
          value={current?.key ?? key}
          onChange={(v) => setParams({ d: v })}
          options={(dashes.length ? dashes : (Object.keys(LABELS) as Dash['key'][]).map((k) => ({ key: k, id: null }) as Dash)).map((d) => ({
            value: d.key,
            label: LABELS[d.key],
            disabled: !d.id,
            title: d.id ? undefined : 'Not deployed yet',
          }))}
        />
        <div className="flex items-center gap-1.5 text-[12.5px] text-ink-3">
          <Info className="size-3.5" /> Blank frame? Sign in to Databricks in this browser and allow third-party cookies, or open it directly.
        </div>
      </div>
      {error && <Notice tone="bad">{error}</Notice>}
      {loading && !data ? (
        <Card>
          <Spinner label="Loading dashboards…" />
        </Card>
      ) : !current?.id ? (
        <Card>
          <Empty icon={<BarChart3 className="size-6" />} title="Dashboard not deployed yet">
            The bundle deploys the Launchpad dashboards; this page embeds them once their IDs are configured (LP_EXEC_DASHBOARD_ID, …).
          </Empty>
        </Card>
      ) : current.published === false ? (
        <Card>
          <Empty
            icon={<BarChart3 className="size-6" />}
            title="This dashboard isn't published yet"
            action={
              <Button variant="dark" icon={<ExternalLink className="size-4" />} onClick={() => window.open(current.open_url, '_blank')}>
                Open in Databricks
              </Button>
            }
          >
            Embedding shows the published version. The launch job publishes it; you can also publish it from the dashboard editor.
          </Empty>
        </Card>
      ) : (
        <Embed d={current} />
      )}
    </div>
  )
}
