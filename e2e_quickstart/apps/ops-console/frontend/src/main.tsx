import { StrictMode, Suspense, lazy, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Route, Routes } from 'react-router-dom'
import './index.css'
import { Layout } from './components/Layout'
import MissionControl from './pages/MissionControl'
import { Spinner } from './components/ui'

const Dashboards = lazy(() => import('./pages/Dashboards'))
const LatencyRace = lazy(() => import('./pages/LatencyRace'))
const LiveOrders = lazy(() => import('./pages/LiveOrders'))
const AskAI = lazy(() => import('./pages/AskAI'))
const WarehouseFit = lazy(() => import('./pages/WarehouseFit'))
const page = (el: ReactNode) => <Suspense fallback={<Spinner label="Loading…" />}>{el}</Suspense>

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<MissionControl />} />
          <Route path="dashboards" element={page(<Dashboards />)} />
          <Route path="race" element={page(<LatencyRace />)} />
          <Route path="orders" element={page(<LiveOrders />)} />
          <Route path="ask" element={page(<AskAI />)} />
          <Route path="fit" element={page(<WarehouseFit />)} />
          <Route path="*" element={<MissionControl />} />
        </Route>
      </Routes>
    </BrowserRouter>
  </StrictMode>,
)
