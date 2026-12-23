import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import {
  Bot,
  Gauge,
  LayoutDashboard,
  Menu,
  Moon,
  Rocket,
  Scale,
  ShoppingCart,
  X,
} from 'lucide-react'
import { get, type UiConfig } from '../lib/api'
import { cx } from './ui'

const ConfigCtx = createContext<UiConfig | null>(null)
export const useConfig = () => useContext(ConfigCtx)

const NAV = [
  { to: '/', label: 'Mission Control', icon: Rocket, end: true },
  { to: '/dashboards', label: 'Executive dashboard', icon: LayoutDashboard },
  { to: '/race', label: 'Latency Race', icon: Gauge },
  { to: '/orders', label: 'Live Orders', icon: ShoppingCart },
  { to: '/ask', label: 'Ask AI', icon: Bot },
  { to: '/fit', label: 'Warehouse Fit', icon: Scale },
]

function Mark() {
  return (
    <svg viewBox="0 0 32 32" className="size-8 shrink-0" aria-hidden>
      <rect width="32" height="32" rx="8" fill="#183540" />
      <path d="M7 22 L13.5 11 L17.5 17.5 L20 14 L25 22 Z" fill="#ff5a36" />
      <circle cx="22.5" cy="9.5" r="2.5" fill="#f5c26b" />
    </svg>
  )
}

function Sidebar({ cfg, onNavigate }: { cfg: UiConfig | null; onNavigate?: () => void }) {
  return (
    <div className="flex h-full flex-col bg-navy text-white">
      <div className="flex items-center gap-2.5 px-4 pt-5 pb-4">
        <Mark />
        <div className="min-w-0 leading-tight">
          <div className="truncate text-[13px] font-semibold">Lakeshore Outfitters</div>
          <div className="truncate text-[12px] text-white/60">Quickstart Ops Console</div>
        </div>
      </div>
      <nav className="flex-1 space-y-0.5 px-2.5">
        {NAV.map(({ to, label, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            onClick={onNavigate}
            className={({ isActive }) =>
              cx(
                'group relative flex items-center gap-2.5 rounded-lg px-3 py-2 text-[13.5px] transition-colors',
                isActive ? 'bg-white/10 font-medium text-white' : 'text-white/70 hover:bg-white/5 hover:text-white',
              )
            }
          >
            {({ isActive }) => (
              <>
                {isActive && <span className="absolute top-1.5 bottom-1.5 left-0 w-[3px] rounded-r bg-lava" />}
                <Icon className={cx('size-4 shrink-0', isActive ? 'text-[#ff7a63]' : 'text-white/55 group-hover:text-white/80')} />
                {label}
              </>
            )}
          </NavLink>
        ))}
      </nav>
      <div className="space-y-1 border-t border-white/10 px-4 py-3.5 text-[11.5px] text-white/50">
        {cfg?.catalog && (
          <div className="truncate" title={`${cfg.catalog}.${cfg.schema}`}>
            Schema <span className="text-white/75">{cfg.catalog}.{cfg.schema}</span>
          </div>
        )}
        <div className="truncate">
          App <span className="text-white/75">{cfg?.app_name ?? '…'}</span>
          {cfg?.mock && <span className="ml-1.5 rounded bg-[#f5c26b] px-1 py-px text-[10px] font-semibold text-navy">MOCK</span>}
        </div>
      </div>
    </div>
  )
}

function IdleBanner({ cfg }: { cfg: UiConfig | null }) {
  const minutes = cfg?.idle_stop_minutes ?? 30
  // Steady pace keeps the app on (the idle watchdog is off); lean pace stops it after the idle limit.
  if (cfg && !cfg.self_stop && cfg.pace !== 'steady') return null
  const steady = cfg?.pace === 'steady'
  return (
    <div className="flex items-center gap-2 border-b border-[#f1e2b5] bg-[#fffaf0] px-4 py-1.5 text-[12.5px] text-[#6b5313] sm:px-6">
      <Moon className="size-3.5 shrink-0" />
      {steady ? (
        <span>Steady pace keeps this app running between your sessions.</span>
      ) : (
        <span>
          This app stops after {minutes} idle minutes, so it isn't running when nobody is using it.
          <span className="hidden sm:inline"> Restart it any time from Compute → Apps.</span>
        </span>
      )}
    </div>
  )
}

export function Layout() {
  const [cfg, setCfg] = useState<UiConfig | null>(null)
  const [open, setOpen] = useState(false)
  const loc = useLocation()

  useEffect(() => {
    get<UiConfig>('/config').then(setCfg).catch(() => setCfg(null))
  }, [])
  useEffect(() => {
    setOpen(false)
  }, [loc.pathname])
  useEffect(() => {
    const page = NAV.find((n) => (n.end ? loc.pathname === n.to : loc.pathname.startsWith(n.to)))
    document.title = `${page?.label ?? 'Quickstart'} · Quickstart Ops Console`
  }, [loc.pathname])

  return (
    <ConfigCtx.Provider value={cfg}>
      <div className="flex h-full min-h-screen">
        <aside className="hidden w-60 shrink-0 lg:block">
          <div className="fixed inset-y-0 w-60">
            <Sidebar cfg={cfg} />
          </div>
        </aside>
        {open && (
          <div className="fixed inset-0 z-40 lg:hidden">
            <div className="absolute inset-0 bg-black/40" onClick={() => setOpen(false)} />
            <div className="absolute inset-y-0 left-0 w-64 shadow-xl">
              <Sidebar cfg={cfg} onNavigate={() => setOpen(false)} />
            </div>
          </div>
        )}
        <div className="flex min-w-0 flex-1 flex-col">
          <header className="sticky top-0 z-30 border-b border-hair bg-page/90 backdrop-blur">
            <div className="flex h-13 items-center gap-3 px-4 sm:px-6">
              <button className="rounded-md p-1.5 text-ink-2 hover:bg-hair-2 lg:hidden" onClick={() => setOpen(!open)} aria-label="Menu">
                {open ? <X className="size-5" /> : <Menu className="size-5" />}
              </button>
              <div className="min-w-0 flex-1 truncate text-[13.5px] font-medium text-ink">
                Lakeshore Outfitters <span className="text-ink-3">·</span> <span className="text-ink-2">Quickstart Ops Console</span>
              </div>
              {cfg?.user?.email && (
                <div className="hidden items-center gap-2 text-[12.5px] text-ink-2 sm:flex" title="Signed in via Databricks Apps">
                  <span className="grid size-6 place-items-center rounded-full bg-navy text-[11px] font-semibold text-white">
                    {cfg.user.email.slice(0, 1).toUpperCase()}
                  </span>
                  {cfg.user.email}
                </div>
              )}
            </div>
            <IdleBanner cfg={cfg} />
          </header>
          <main className="mx-auto w-full max-w-[1400px] flex-1 px-4 py-6 sm:px-6 lg:px-8">
            <Outlet />
          </main>
          <footer className="px-4 pb-5 text-center text-[11.5px] text-ink-3 sm:px-6">
            Fictional retailer · synthetic data · Databricks End-to-End Quickstart
          </footer>
        </div>
      </div>
    </ConfigCtx.Provider>
  )
}

export function Shell({ children }: { children: ReactNode }) {
  return <div className="space-y-5">{children}</div>
}
