export const usd = (v: number | null | undefined, digits = 2) =>
  v == null || Number.isNaN(v)
    ? '—'
    : v.toLocaleString('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: digits, minimumFractionDigits: digits })

export const usdCompact = (v: number | null | undefined) => {
  if (v == null || Number.isNaN(v)) return '—'
  if (Math.abs(v) >= 1_000_000) return `$${(v / 1_000_000).toFixed(1)}M`
  if (Math.abs(v) >= 10_000) return `$${(v / 1000).toFixed(1)}K`
  return usd(v, 0)
}

export const num = (v: number | null | undefined, digits = 0) =>
  v == null || Number.isNaN(Number(v)) ? '—' : Number(v).toLocaleString('en-US', { maximumFractionDigits: digits })

/** Latency with sensible precision: 0.84 ms, 3.2 ms, 184 ms, 1.24 s */
export const ms = (v: number | null | undefined) => {
  if (v == null || Number.isNaN(v)) return '—'
  if (v < 1) return `${v.toFixed(2)} ms`
  if (v < 10) return `${v.toFixed(1)} ms`
  if (v < 1000) return `${Math.round(v)} ms`
  return `${(v / 1000).toFixed(2)} s`
}

export const ago = (iso: string | null | undefined) => {
  if (!iso) return '—'
  const t = new Date(iso).getTime()
  if (Number.isNaN(t)) return String(iso)
  const s = Math.round((Date.now() - t) / 1000)
  if (s < 45) return 'just now'
  if (s < 3600) return `${Math.round(s / 60)} min ago`
  if (s < 86400) return `${Math.round(s / 3600)} h ago`
  return `${Math.round(s / 86400)} d ago`
}

/** Date-only strings (YYYY-MM-DD) are calendar dates: parse them as local dates, not UTC midnight. */
const toDate = (iso: string) => {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso)
  return m ? new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3])) : new Date(iso)
}

export const dateShort = (iso: string | null | undefined) => {
  if (!iso) return '—'
  const d = toDate(iso)
  if (Number.isNaN(d.getTime())) return String(iso)
  return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })
}

export const timeShort = (iso: string | null | undefined) => {
  if (!iso) return '—'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return String(iso)
  return d.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', second: '2-digit' })
}

export const ENGINE_META = {
  lakebase: {
    label: 'Lakebase',
    sub: 'Postgres · synced copy',
    color: 'var(--color-lb)',
    soft: 'var(--color-lb-soft)',
  },
  rt: {
    label: 'Lakehouse//RT',
    sub: 'RT warehouse · Delta',
    color: 'var(--color-rt)',
    soft: 'var(--color-rt-soft)',
  },
  sql: {
    label: 'Serverless SQL',
    sub: 'SQL warehouse · Delta',
    color: 'var(--color-sq)',
    soft: 'var(--color-sq-soft)',
  },
} as const
