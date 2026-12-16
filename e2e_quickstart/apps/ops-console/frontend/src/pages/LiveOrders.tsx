import { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowRight, CheckCircle2, Minus, Plus, RefreshCw, Send, ShoppingCart, Waves, Zap } from 'lucide-react'
import { get, post } from '../lib/api'
import { useApi, useTask } from '../lib/hooks'
import { ms, num, timeShort, usd } from '../lib/format'
import { Button, Card, CodeBlock, Empty, Notice, PageHeader, Pill, Stat, cx } from '../components/ui'

interface Product {
  product_id: string
  product_name?: string
  category?: string
  brand?: string
  unit_price?: number | null
}
interface Store {
  store_id: string
  store_name?: string
  store_type?: string
  region?: string
}
interface CatalogData {
  products: Product[]
  stores: Store[]
  customers: string[]
  source: string | null
  error: string | null
}
interface Order {
  order_id: string
  customer_id: string
  product_id: string
  product_name?: string | null
  store_id: string
  quantity: number
  amount: number | null
  status: string
  created_at: string
  zerobus?: string | null
}
interface Recent {
  available: boolean
  error?: string
  orders: Order[]
  stats: { orders?: number; units?: number; revenue?: number; last_hour?: number }
  query_ms?: number
  zerobus?: { state: string; detail: string | null; sent?: number; failed?: number; table?: string | null }
}
interface PlaceResult {
  order: Order
  inventory: { before: { on_hand: number; reserved: number }; after: { on_hand: number; reserved: number }; seeded_by_app: boolean }
  timing_ms: { transaction: number; connect: number }
  zerobus: string
  sql: string
}
interface SimProgress {
  placed?: number
  failed?: number
  total?: number
  revenue?: number
  p50_ms?: number | null
  last?: { order_id?: string; product?: string; store?: string; amount?: number; error?: string }[]
}
interface SimResult {
  placed: number
  failed: number
  revenue: number
  p50_ms: number | null
  p95_ms: number | null
  seconds: number
}

function zbTone(s?: string | null) {
  if (s === 'sent') return 'good' as const
  if (s === 'queued') return 'running' as const
  if (s === 'failed' || s === 'dropped') return 'bad' as const
  return 'neutral' as const
}

const SELECT = 'h-9 w-full rounded-lg border border-hair bg-white px-2.5 text-[13.5px] outline-none focus:border-[#9ec5f4] focus:ring-2 focus:ring-[#cde2fb]'

function Loop() {
  const steps = [
    { t: 'Ops Console', s: 'this app', c: 'bg-navy text-white' },
    { t: 'Lakebase', s: 'app_orders', c: 'bg-lb-soft text-[#1c5cab]' },
    { t: 'Daily job', s: 'export → lb_app_orders', c: 'bg-hair-2 text-ink' },
    { t: 'Pipeline', s: 'silver_app_orders', c: 'bg-hair-2 text-ink' },
    { t: 'Gold', s: 'dashboards · Genie Agent · RT', c: 'bg-rt-soft text-[#9c3f12]' },
  ]
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-1.5">
        {steps.map((st, i) => (
          <div key={st.t} className="flex items-center gap-1.5">
            <div className={cx('rounded-lg px-2.5 py-1.5', st.c)}>
              <div className="text-[12.5px] font-medium">{st.t}</div>
              <div className="text-[11px] opacity-75">{st.s}</div>
            </div>
            {i < steps.length - 1 && <ArrowRight className="size-3.5 text-ink-3" />}
          </div>
        ))}
      </div>
      <div className="flex flex-wrap items-center gap-1.5 text-[12px] text-ink-2">
        <Waves className="size-3.5 text-sq" />
        In parallel, each order is streamed through <b className="font-medium text-ink">Zerobus Ingest</b> straight into the Delta table
        <code className="rounded bg-hair-2 px-1">bronze_app_events</code> (seconds, no message bus).
      </div>
      <p className="text-[12.5px] text-ink-2">
        Writes land in Postgres in a few milliseconds inside one transaction (order + inventory). The lakehouse picks them up on the next daily run, so
        tomorrow's dashboards and Genie Agent answers include today's app orders.
      </p>
    </div>
  )
}

export default function LiveOrders() {
  const cat = useApi<CatalogData>('/orders/catalog')
  const [recent, setRecent] = useState<Recent | null>(null)
  const [recentErr, setRecentErr] = useState<string | null>(null)
  const [customer, setCustomer] = useState('')
  const [product, setProduct] = useState('')
  const [store, setStore] = useState('')
  const [qty, setQty] = useState(1)
  const [placing, setPlacing] = useState(false)
  const [placed, setPlaced] = useState<PlaceResult | null>(null)
  const [placeErr, setPlaceErr] = useState<string | null>(null)
  const sim = useTask<SimResult, SimProgress>()
  const [simCountText, setSimCountText] = useState('20')
  const [simSecsText, setSimSecsText] = useState('30')
  const clamp = (t: string, lo: number, hi: number, dflt: number) => Math.max(lo, Math.min(hi, Math.round(Number(t)) || dflt))
  const simCount = clamp(simCountText, 1, 50, 20)
  const simSecs = clamp(simSecsText, 5, 120, 30)
  const pollRef = useRef<number | undefined>(undefined)

  const loadRecent = async () => {
    try {
      setRecent(await get<Recent>('/orders/recent?limit=20'))
      setRecentErr(null)
    } catch (e) {
      setRecentErr((e as Error).message)
    }
  }
  useEffect(() => {
    void loadRecent()
  }, [])

  useEffect(() => {
    const d = cat.data
    if (!d) return
    if (!customer && d.customers?.length) setCustomer(d.customers[0])
    if (!product && d.products?.length) setProduct(d.products[0].product_id)
    if (!store && d.stores?.length) setStore((d.stores.find((s) => s.store_id !== 'S000') ?? d.stores[0]).store_id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cat.data])

  // refresh the list only while a simulation runs (Lakebase only, never a warehouse)
  useEffect(() => {
    window.clearInterval(pollRef.current)
    if (sim.busy) pollRef.current = window.setInterval(() => void loadRecent(), 2000)
    else if (sim.task) void loadRecent()
    return () => window.clearInterval(pollRef.current)
  }, [sim.busy, sim.task])

  const prod = useMemo(() => cat.data?.products.find((p) => p.product_id === product), [cat.data, product])

  const place = async () => {
    setPlacing(true)
    setPlaceErr(null)
    try {
      const r = await post<PlaceResult>('/orders', { customer_id: customer, product_id: product, store_id: store, quantity: qty })
      setPlaced(r)
      void loadRecent()
    } catch (e) {
      setPlaceErr((e as Error).message)
    } finally {
      setPlacing(false)
    }
  }

  const sp = (sim.task?.result ?? sim.task?.progress) as (SimProgress & Partial<SimResult>) | undefined
  const simTotal = (sim.task?.progress?.total as number | undefined) ?? simCount
  const zb = recent?.zerobus

  return (
    <div>
      <PageHeader
        title="Live Orders"
        subtitle="Place orders the way a storefront would: each one is a single Postgres transaction in Lakebase that writes app_orders and moves stock in inventory."
        actions={
          zb && (
            <Pill tone={zb.state === 'ready' ? 'good' : zb.state === 'off' ? 'neutral' : zb.state === 'unknown' ? 'info' : 'warn'}>
              Zerobus: {zb.state === 'ready' ? 'streaming' : zb.state === 'unknown' ? 'idle (first order connects)' : zb.state}
            </Pill>
          )
        }
      />
      {cat.error && <Notice tone="bad" className="mb-4">{cat.error}</Notice>}
      {cat.data?.error && !cat.data.products.length && (
        <Notice tone="warn" title="Product catalog unavailable" className="mb-4">
          {cat.data.error}
        </Notice>
      )}

      <div className="grid gap-5 xl:grid-cols-5">
        <div className="min-w-0 space-y-5 xl:col-span-2">
          <Card title="Place an order" subtitle={cat.data?.source ? `Products & stores read from the lakehouse via ${cat.data.source}` : undefined}>
            <div className="space-y-3">
              <label className="block">
                <span className="mb-1 block text-[12.5px] text-ink-2">Customer</span>
                <div className="flex gap-2">
                  <select id="order-customer" name="customer" className={SELECT} value={customer} onChange={(e) => setCustomer(e.target.value)}>
                    {(cat.data?.customers ?? []).map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                    {customer && !(cat.data?.customers ?? []).includes(customer) && <option value={customer}>{customer}</option>}
                  </select>
                </div>
              </label>
              <label className="block">
                <span className="mb-1 block text-[12.5px] text-ink-2">Product</span>
                <select id="order-product" name="product" className={SELECT} value={product} onChange={(e) => setProduct(e.target.value)}>
                  {(cat.data?.products ?? []).map((p) => (
                    <option key={p.product_id} value={p.product_id}>
                      {p.product_name ?? p.product_id}
                      {p.unit_price != null ? ` · ${usd(p.unit_price)}` : ''}
                    </option>
                  ))}
                </select>
              </label>
              <div className="grid grid-cols-[1fr_auto] gap-3">
                <label className="block">
                  <span className="mb-1 block text-[12.5px] text-ink-2">Store</span>
                  <select id="order-store" name="store" className={SELECT} value={store} onChange={(e) => setStore(e.target.value)}>
                    {(cat.data?.stores ?? []).map((s) => (
                      <option key={s.store_id} value={s.store_id}>
                        {s.store_name ?? s.store_id} ({s.store_id})
                      </option>
                    ))}
                  </select>
                </label>
                <div>
                  <span className="mb-1 block text-[12.5px] text-ink-2">Qty</span>
                  <div className="flex h-9 items-center rounded-lg border border-hair bg-white">
                    <button className="px-2.5 text-ink-2 hover:text-ink" onClick={() => setQty(Math.max(1, qty - 1))} aria-label="decrease">
                      <Minus className="size-3.5" />
                    </button>
                    <span className="w-6 text-center text-[13.5px] tabular">{qty}</span>
                    <button className="px-2.5 text-ink-2 hover:text-ink" onClick={() => setQty(Math.min(20, qty + 1))} aria-label="increase">
                      <Plus className="size-3.5" />
                    </button>
                  </div>
                </div>
              </div>
              <div className="flex items-center justify-between pt-1">
                <div className="text-[13px] text-ink-2">
                  Total <span className="font-semibold text-ink">{prod?.unit_price != null ? usd(prod.unit_price * qty) : '—'}</span>
                </div>
                <Button variant="primary" icon={<Send className="size-4" />} onClick={place} busy={placing} disabled={!customer || !product || !store}>
                  Place order
                </Button>
              </div>
              {placeErr && <Notice tone="bad">{placeErr}</Notice>}
              {placed && (
                <div className="space-y-2.5 rounded-lg border border-[#bfe3bf] bg-[#f5fbf5] px-3.5 py-3">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 text-[13.5px] font-medium text-ink">
                      <CheckCircle2 className="size-4 text-good" /> Order committed in {ms(placed.timing_ms.transaction)}
                    </div>
                    <Pill tone={zbTone(placed.zerobus)}>Zerobus {placed.zerobus}</Pill>
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-[12.5px]">
                    <div>
                      <div className="text-ink-3">Order</div>
                      <div className="truncate font-mono text-[12px] text-ink">{placed.order.order_id}</div>
                    </div>
                    <div>
                      <div className="text-ink-3">Amount</div>
                      <div className="text-ink">{usd(placed.order.amount)}</div>
                    </div>
                    <div className="col-span-2">
                      <div className="text-ink-3">
                        Inventory at {placed.order.store_id} · {placed.order.product_id}
                        {placed.inventory.seeded_by_app ? ' (first order here: stock initialized to 100)' : ''}
                      </div>
                      <div className="text-ink tabular">
                        on hand {placed.inventory.before.on_hand} → <b>{placed.inventory.after.on_hand}</b> · reserved {placed.inventory.before.reserved} →{' '}
                        <b>{placed.inventory.after.reserved}</b>
                      </div>
                    </div>
                  </div>
                  <CodeBlock code={placed.sql} label="Transaction SQL" defaultOpen={false} />
                </div>
              )}
            </div>
          </Card>

          <Card
            title="Simulate traffic"
            subtitle="Random orders placed server-side, spread over the window (bounded: ≤ 50 orders, ≤ 120 s)"
            actions={
              <Button variant="dark" icon={<Zap className="size-4" />} busy={sim.busy} onClick={() => {
                  setSimCountText(String(simCount))
                  setSimSecsText(String(simSecs))
                  void sim.start('/orders/simulate', { count: simCount, seconds: simSecs })
                }}>
                Start
              </Button>
            }
          >
            <div className="flex flex-wrap items-center gap-3 text-[13px] text-ink-2">
              <label className="flex items-center gap-2">
                Orders
                <input id="sim-count" name="sim-count" type="number" min={1} max={50} value={simCountText} onChange={(e) => setSimCountText(e.target.value)} onBlur={() => setSimCountText(String(simCount))} className="h-8 w-16 rounded-md border border-hair px-2 tabular" />
              </label>
              <label className="flex items-center gap-2">
                over
                <input id="sim-seconds" name="sim-seconds" type="number" min={5} max={120} value={simSecsText} onChange={(e) => setSimSecsText(e.target.value)} onBlur={() => setSimSecsText(String(simSecs))} className="h-8 w-16 rounded-md border border-hair px-2 tabular" />
                seconds
              </label>
            </div>
            {sim.error && <Notice tone="bad" className="mt-3">{sim.error}</Notice>}
            {sim.task && (
              <div className="mt-3 space-y-2">
                <div className="h-2 rounded-full bg-[#dde9f8]">
                  <div className="h-2 rounded-full bg-lb transition-[width] duration-300" style={{ width: `${(100 * ((sp?.placed ?? 0) + (sp?.failed ?? 0))) / Math.max(simTotal, 1)}%` }} />
                </div>
                <div className="flex flex-wrap gap-x-4 gap-y-1 text-[12.5px] text-ink-2">
                  <span>
                    <b className="text-ink">{sp?.placed ?? 0}</b> / {simTotal} placed
                  </span>
                  {!!sp?.failed && <span className="text-critical">{sp.failed} failed</span>}
                  <span>revenue {usd(sp?.revenue ?? 0)}</span>
                  <span>p50 txn {ms(sp?.p50_ms)}</span>
                  {sim.task.status === 'done' && sim.task.result && <span>p95 txn {ms(sim.task.result.p95_ms)} · done in {sim.task.result.seconds}s</span>}
                </div>
              </div>
            )}
          </Card>

          <Card title="The loop: OLTP → lakehouse">
            <Loop />
          </Card>
        </div>

        <div className="min-w-0 space-y-5 xl:col-span-3">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <Stat label="App orders" value={num(recent?.stats.orders)} />
            <Stat label="Units" value={num(recent?.stats.units)} />
            <Stat label="Revenue" value={usd(recent?.stats.revenue ?? null, 0)} />
            <Stat label="Last hour" value={num(recent?.stats.last_hour)} sub={recent?.query_ms != null ? `queried in ${ms(recent.query_ms)}` : undefined} />
          </div>
          <Card
            title="Recent orders"
            subtitle="SELECT … FROM app_orders ORDER BY created_at DESC LIMIT 20 (Lakebase)"
            actions={
              <Button variant="ghost" icon={<RefreshCw className="size-4" />} onClick={() => void loadRecent()}>
                Refresh
              </Button>
            }
            bodyClass="px-0 py-0"
          >
            {recentErr && <Notice tone="bad" className="m-4">{recentErr}</Notice>}
            {recent && !recent.available && (
              <Notice tone="warn" title="Lakebase isn't ready for orders" className="m-4">
                {recent.error}
              </Notice>
            )}
            {recent?.available && recent.orders.length === 0 ? (
              <Empty icon={<ShoppingCart className="size-6" />} title="No app orders yet">
                Place one on the left or simulate a burst of traffic.
              </Empty>
            ) : (
              recent?.available && (
                <div className="overflow-x-auto">
                  <table className="w-full text-[12.5px]">
                    <thead>
                      <tr className="border-b border-hair text-left text-ink-2">
                        <th className="px-4 py-2 font-medium">Time</th>
                        <th className="px-2 py-2 font-medium">Customer</th>
                        <th className="px-2 py-2 font-medium">Product · store</th>
                        <th className="px-2 py-2 text-right font-medium">Qty</th>
                        <th className="px-2 py-2 text-right font-medium">Amount</th>
                        <th className="px-4 py-2 font-medium">Zerobus</th>
                      </tr>
                    </thead>
                    <tbody>
                      {recent.orders.map((o) => (
                        <tr key={o.order_id} className="border-b border-hair-2 last:border-0 hover:bg-[#fafaf8]" title={`order ${o.order_id}`}>
                          <td className="px-4 py-1.5 whitespace-nowrap tabular text-ink-2">{timeShort(o.created_at)}</td>
                          <td className="px-2 py-1.5 font-mono text-[11.5px]">{o.customer_id}</td>
                          <td className="max-w-[260px] px-2 py-1.5">
                            <div className="truncate" title={o.product_id}>
                              {o.product_name ?? o.product_id}
                            </div>
                            <div className="font-mono text-[11px] text-ink-3">{o.store_id}</div>
                          </td>
                          <td className="px-2 py-1.5 text-right tabular">{o.quantity}</td>
                          <td className="px-2 py-1.5 text-right whitespace-nowrap tabular">{usd(o.amount)}</td>
                          <td className="px-4 py-1.5">{o.zerobus ? <Pill tone={zbTone(o.zerobus)}>{o.zerobus}</Pill> : <span className="text-ink-3">—</span>}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )
            )}
            {zb && zb.state !== 'ready' && zb.detail && (
              <div className="border-t border-hair-2 px-4 py-2.5 text-[12px] text-ink-3">Zerobus: {zb.detail}</div>
            )}
          </Card>
        </div>
      </div>
    </div>
  )
}
