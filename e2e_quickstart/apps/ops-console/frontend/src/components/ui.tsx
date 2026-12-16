import { useState, type ReactNode } from 'react'
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  Copy,
  ExternalLink,
  Info,
  Loader2,
  XCircle,
} from 'lucide-react'

export function cx(...c: (string | false | null | undefined)[]) {
  return c.filter(Boolean).join(' ')
}

export function Card({
  title,
  subtitle,
  actions,
  children,
  className,
  bodyClass,
}: {
  title?: ReactNode
  subtitle?: ReactNode
  actions?: ReactNode
  children: ReactNode
  className?: string
  bodyClass?: string
}) {
  return (
    <section className={cx('min-w-0 rounded-xl border border-hair bg-surface shadow-[0_1px_2px_rgba(16,35,43,0.04)]', className)}>
      {(title || actions) && (
        <header className="flex items-start justify-between gap-3 border-b border-hair-2 px-5 py-3.5">
          <div className="min-w-0">
            {title && <h2 className="text-[15px] font-semibold tracking-[-0.01em] text-ink">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-[13px] text-ink-2">{subtitle}</p>}
          </div>
          {actions && <div className="flex shrink-0 items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={cx('px-5 py-4', bodyClass)}>{children}</div>
    </section>
  )
}

type BtnVariant = 'primary' | 'secondary' | 'ghost' | 'dark'
export function Button({
  children,
  onClick,
  disabled,
  busy,
  variant = 'secondary',
  icon,
  type = 'button',
  className,
  title,
}: {
  children?: ReactNode
  onClick?: () => void
  disabled?: boolean
  busy?: boolean
  variant?: BtnVariant
  icon?: ReactNode
  type?: 'button' | 'submit'
  className?: string
  title?: string
}) {
  const styles: Record<BtnVariant, string> = {
    primary: 'bg-lava text-white hover:bg-[#e62e1a] disabled:bg-[#f3a79c] shadow-sm',
    dark: 'bg-navy text-white hover:bg-navy-2 disabled:opacity-50 shadow-sm',
    secondary: 'bg-white text-ink border border-hair hover:bg-hair-2 disabled:opacity-50',
    ghost: 'text-ink-2 hover:bg-hair-2 hover:text-ink disabled:opacity-50',
  }
  return (
    <button
      type={type}
      title={title}
      onClick={onClick}
      disabled={disabled || busy}
      className={cx(
        'inline-flex h-9 items-center justify-center gap-2 rounded-lg px-3.5 text-[13.5px] font-medium transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-lava/40 disabled:cursor-not-allowed',
        styles[variant],
        className,
      )}
    >
      {busy ? <Loader2 className="size-4 animate-spin" /> : icon}
      {children}
    </button>
  )
}

export type Tone = 'good' | 'warn' | 'bad' | 'info' | 'neutral' | 'running'
const toneCls: Record<Tone, string> = {
  good: 'bg-[#e7f6e7] text-good-ink',
  warn: 'bg-[#fff4d9] text-[#7a5200]',
  bad: 'bg-[#fbe9e9] text-[#9d2424]',
  info: 'bg-lb-soft text-[#1c5cab]',
  neutral: 'bg-hair-2 text-ink-2',
  running: 'bg-lava-soft text-[#b3260f]',
}
const toneIcon: Record<Tone, ReactNode> = {
  good: <CheckCircle2 className="size-3.5" />,
  warn: <AlertTriangle className="size-3.5" />,
  bad: <XCircle className="size-3.5" />,
  info: <Info className="size-3.5" />,
  neutral: <Circle className="size-3" />,
  running: <Loader2 className="size-3.5 animate-spin" />,
}
export function Pill({ tone = 'neutral', children, icon = true, className }: { tone?: Tone; children: ReactNode; icon?: boolean; className?: string }) {
  return (
    <span className={cx('inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[12px] font-medium whitespace-nowrap', toneCls[tone], className)}>
      {icon && toneIcon[tone]}
      {children}
    </span>
  )
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 text-[13px] text-ink-2">
      <Loader2 className="size-4 animate-spin text-ink-3" />
      {label}
    </div>
  )
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cx('animate-pulse rounded-md bg-hair-2', className)} />
}

export function Notice({ tone = 'info', title, children, className }: { tone?: 'info' | 'warn' | 'bad' | 'good'; title?: ReactNode; children?: ReactNode; className?: string }) {
  const cls = {
    info: 'border-[#cde2fb] bg-[#f3f8fe]',
    warn: 'border-[#f6dc9a] bg-[#fffaee]',
    bad: 'border-[#f1c4c4] bg-[#fdf4f4]',
    good: 'border-[#bfe3bf] bg-[#f3faf3]',
  }[tone]
  const icon = {
    info: <Info className="mt-0.5 size-4 shrink-0 text-[#256abf]" />,
    warn: <AlertTriangle className="mt-0.5 size-4 shrink-0 text-[#b07800]" />,
    bad: <XCircle className="mt-0.5 size-4 shrink-0 text-critical" />,
    good: <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-good" />,
  }[tone]
  return (
    <div className={cx('flex gap-2.5 rounded-lg border px-3.5 py-2.5 text-[13px] text-ink', cls, className)}>
      {icon}
      <div className="min-w-0">
        {title && <div className="font-medium">{title}</div>}
        {children && <div className={cx('text-ink-2', title ? 'mt-0.5' : '')}>{children}</div>}
      </div>
    </div>
  )
}

export function Empty({ icon, title, children, action }: { icon?: ReactNode; title: ReactNode; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 px-6 py-10 text-center">
      {icon && <div className="mb-1 rounded-full bg-hair-2 p-3 text-ink-3">{icon}</div>}
      <div className="text-[14.5px] font-medium text-ink">{title}</div>
      {children && <div className="max-w-md text-[13px] text-ink-2">{children}</div>}
      {action && <div className="mt-2">{action}</div>}
    </div>
  )
}

export function ExtLink({ href, children, className }: { href: string; children: ReactNode; className?: string }) {
  return (
    <a href={href} target="_blank" rel="noreferrer" className={cx('inline-flex items-center gap-1 text-[#1c5cab] hover:underline', className)}>
      {children}
      <ExternalLink className="size-3.5 shrink-0" />
    </a>
  )
}

export function CodeBlock({ code, label = 'SQL', defaultOpen = true }: { code: string; label?: string; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen)
  const [copied, setCopied] = useState(false)
  return (
    <div className="overflow-hidden rounded-lg border border-[#1f3a45] bg-navy">
      <div className="flex items-center justify-between px-3 py-1.5 text-[12px] text-white/70">
        <button className="inline-flex items-center gap-1 hover:text-white" onClick={() => setOpen(!open)}>
          {open ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
          {label}
        </button>
        <button
          className="inline-flex items-center gap-1 hover:text-white"
          onClick={() => {
            void navigator.clipboard?.writeText(code)
            setCopied(true)
            setTimeout(() => setCopied(false), 1200)
          }}
        >
          {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      {open && (
        <pre className="max-h-80 overflow-auto border-t border-white/10 px-3 py-2.5 font-mono text-[12.5px] leading-5 text-[#e8eef0]">
          <code>{code}</code>
        </pre>
      )}
    </div>
  )
}

export function DataTable({
  columns,
  rows,
  maxRows = 50,
  className,
}: {
  columns: string[]
  rows: unknown[][]
  maxRows?: number
  className?: string
}) {
  const shown = rows.slice(0, maxRows)
  const numeric = columns.map((_, i) => shown.length > 0 && shown.every((r) => r[i] == null || (r[i] !== '' && !Number.isNaN(Number(r[i])))))
  return (
    <div className={cx('overflow-auto rounded-lg border border-hair', className)}>
      <table className="w-full border-collapse text-[12.5px]">
        <thead className="sticky top-0 bg-[#f4f4f1]">
          <tr>
            {columns.map((c, i) => (
              <th key={c + i} className={cx('border-b border-hair px-2.5 py-1.5 font-medium whitespace-nowrap text-ink-2', numeric[i] ? 'text-right' : 'text-left')}>
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {shown.map((r, ri) => (
            <tr key={ri} className="odd:bg-white even:bg-[#fafaf8]">
              {r.map((v, ci) => (
                <td key={ci} className={cx('border-b border-hair-2 px-2.5 py-1.5 whitespace-nowrap', numeric[ci] ? 'text-right tabular' : '')}>
                  {v == null ? <span className="text-ink-3">null</span> : numeric[ci] ? Number(v).toLocaleString('en-US', { maximumFractionDigits: 2 }) : String(v)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length > maxRows && <div className="px-2.5 py-1.5 text-[12px] text-ink-3">Showing {maxRows} of {rows.length} rows</div>}
    </div>
  )
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
}: {
  value: T
  options: { value: T; label: ReactNode; disabled?: boolean; title?: string }[]
  onChange: (v: T) => void
}) {
  return (
    <div className="inline-flex rounded-lg border border-hair bg-white p-0.5" role="tablist">
      {options.map((o) => (
        <button
          key={o.value}
          role="tab"
          aria-selected={value === o.value}
          disabled={o.disabled}
          title={o.title}
          onClick={() => onChange(o.value)}
          className={cx(
            'inline-flex h-8 items-center gap-1.5 rounded-md px-3 text-[13px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40',
            value === o.value ? 'bg-navy text-white shadow-sm' : 'text-ink-2 hover:text-ink',
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Stat({ label, value, sub, className }: { label: ReactNode; value: ReactNode; sub?: ReactNode; className?: string }) {
  return (
    <div className={cx('rounded-lg border border-hair-2 bg-white px-3.5 py-3', className)}>
      <div className="text-[12px] text-ink-2">{label}</div>
      <div className="mt-0.5 text-[22px] font-semibold tracking-[-0.02em] text-ink">{value}</div>
      {sub && <div className="mt-0.5 text-[12px] text-ink-3">{sub}</div>}
    </div>
  )
}

export function PageHeader({ title, subtitle, actions }: { title: ReactNode; subtitle?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
      <div className="min-w-0">
        <h1 className="text-[22px] font-semibold tracking-[-0.02em] text-ink">{title}</h1>
        {subtitle && <p className="mt-1 max-w-3xl text-[13.5px] text-ink-2">{subtitle}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  )
}

export function EngineDot({ color }: { color: string }) {
  return <span className="inline-block size-2.5 shrink-0 rounded-full" style={{ background: color }} />
}
