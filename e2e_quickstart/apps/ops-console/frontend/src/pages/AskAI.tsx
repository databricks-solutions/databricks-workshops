import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { ArrowUp, Bot, Loader2, RotateCcw, Sparkles, User } from 'lucide-react'
import { post, pollTask, type TaskState } from '../lib/api'
import { ms, num } from '../lib/format'
import { useConfig } from '../components/Layout'
import { Button, CodeBlock, DataTable, Notice, PageHeader, Pill, Segmented, cx } from '../components/ui'

type Mode = 'assistant' | 'genie'

interface Step {
  tool?: string
  sql?: string
  status: string
  error?: string
  columns?: string[]
  rows?: unknown[][]
  row_count?: number
  sql_ms?: number
}
interface AssistantResult {
  answer: string
  steps: Step[]
  model: string
  route: string | null
  usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number }
  latency_ms: { total: number; llm: number; sql: number }
}
interface GenieResult {
  conversation_id: string
  message_id: string
  status: string
  text: string | null
  sql: string | null
  description: string | null
  columns: string[]
  rows: unknown[][]
  row_count: number | null
  suggested: string[]
  error: string | null
  latency_ms: number
}
interface Msg {
  id: string
  role: 'user' | 'assistant'
  mode: Mode
  text: string
  pending?: boolean
  phase?: string
  steps?: Step[]
  assistant?: AssistantResult
  genie?: GenieResult
  error?: string
}

/** End a markdown list before a following paragraph (Genie often uses a single newline, which markdown treats as a
 * lazy continuation of the last list item). */
const tidyMarkdown = (md: string) =>
  md.replace(/^((?:\s*(?:[-*+]|\d+\.)\s.+\n)+)(?=\S)(?!\s*(?:[-*+]|\d+\.)\s)/gm, '$1\n')

const SUGGESTIONS = [
  'Which region had the highest net revenue over the last 30 days?',
  'Top 5 products by revenue in the last 30 days, with their return rate',
  'How many platinum customers have high churn risk?',
  'What is the cart-to-purchase rate by device this week vs last week?',
]

const PHASES: Record<string, string> = {
  thinking: 'Thinking…',
  running_sql: 'Running SQL on Lakehouse//RT…',
  SUBMITTED: 'Submitted…',
  FETCHING_METADATA: 'Reading table metadata…',
  FILTERING_CONTEXT: 'Choosing relevant tables…',
  ASKING_AI: 'Writing SQL…',
  PENDING_WAREHOUSE: 'Waiting for the SQL warehouse…',
  EXECUTING_QUERY: 'Running the query…',
}

function StepView({ s, i }: { s: Step; i: number }) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center gap-2 text-[12px] text-ink-2">
        <span className="font-medium text-ink">Query {i + 1}</span>
        {s.status === 'ok' && <Pill tone="good">{num(s.row_count)} rows · {ms(s.sql_ms)}</Pill>}
        {s.status === 'running' && <Pill tone="running">running</Pill>}
        {s.status === 'rejected' && <Pill tone="warn">rejected by guard</Pill>}
        {s.status === 'error' && <Pill tone="bad">error</Pill>}
      </div>
      {s.sql && <CodeBlock code={s.sql} label="SQL (Lakehouse//RT, read-only)" defaultOpen={false} />}
      {s.error && <div className="text-[12px] text-critical">{s.error}</div>}
      {s.columns && s.rows && s.rows.length > 0 && <DataTable columns={s.columns} rows={s.rows} maxRows={8} className="max-h-60" />}
    </div>
  )
}

function AssistantBubble({ m }: { m: Msg }) {
  const r = m.assistant
  const g = m.genie
  return (
    <div className="flex gap-3">
      <div className={cx('grid size-7 shrink-0 place-items-center rounded-full', m.mode === 'genie' ? 'bg-[#f1edff] text-[#4b3bb5]' : 'bg-navy text-white')}>
        {m.mode === 'genie' ? <Sparkles className="size-3.5" /> : <Bot className="size-3.5" />}
      </div>
      <div className="min-w-0 flex-1 space-y-2.5">
        {m.pending && (
          <div className="flex items-center gap-2 text-[13px] text-ink-2">
            <Loader2 className="size-4 animate-spin" /> {PHASES[m.phase ?? 'thinking'] ?? m.phase}
          </div>
        )}
        {m.error && <Notice tone="bad">{m.error}</Notice>}
        {r && (
          <>
            <div className="md">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{tidyMarkdown(r.answer)}</ReactMarkdown>
            </div>
            {r.steps.length > 0 && (
              <details className="group rounded-lg border border-hair-2 bg-white px-3 py-2">
                <summary className="cursor-pointer text-[12.5px] font-medium text-ink-2 select-none">
                  {r.steps.length} SQL {r.steps.length === 1 ? 'query' : 'queries'} on Lakehouse//RT
                </summary>
                <div className="mt-2.5 space-y-3">
                  {r.steps.map((s, i) => (
                    <StepView key={i} s={s} i={i} />
                  ))}
                </div>
              </details>
            )}
            <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11.5px] text-ink-3">
              <span>{r.model}{r.route ? ` via ${r.route === 'gateway' ? 'Unity Gateway' :r.route === 'serving' ? 'serving endpoint' : r.route}` : ''}</span>
              <span>
                {num(r.usage.prompt_tokens)} in · {num(r.usage.completion_tokens)} out tokens
              </span>
              <span>
                {ms(r.latency_ms.total)} total · LLM {ms(r.latency_ms.llm)} · SQL {ms(r.latency_ms.sql)}
              </span>
            </div>
          </>
        )}
        {!r && m.steps && m.steps.length > 0 && m.pending && (
          <div className="space-y-3">
            {m.steps.map((s, i) => (
              <StepView key={i} s={s} i={i} />
            ))}
          </div>
        )}
        {g && (
          <>
            {g.text && (
              <div className="md">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{tidyMarkdown(g.text)}</ReactMarkdown>
              </div>
            )}
            {g.description && <div className="text-[13px] text-ink-2">{g.description}</div>}
            {g.sql && <CodeBlock code={g.sql} label="Generated SQL (Genie)" defaultOpen={false} />}
            {g.columns.length > 0 && <DataTable columns={g.columns} rows={g.rows} maxRows={12} className="max-h-72" />}
            {g.error && <Notice tone="warn">{g.error}</Notice>}
            <div className="flex flex-wrap gap-x-3 text-[11.5px] text-ink-3">
              <span>Genie · {g.status.toLowerCase()}</span>
              {g.row_count != null && <span>{num(g.row_count)} rows</span>}
              <span>{ms(g.latency_ms)}</span>
            </div>
          </>
        )}
      </div>
    </div>
  )
}

export default function AskAI() {
  const cfg = useConfig()
  const hasGenie = !!cfg?.genie_space_id
  const [mode, setMode] = useState<Mode>('assistant')
  const [msgs, setMsgs] = useState<Msg[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [conversationId, setConversationId] = useState<string | null>(null)
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [msgs])

  const patch = (id: string, p: Partial<Msg>) => setMsgs((all) => all.map((m) => (m.id === id ? { ...m, ...p } : m)))

  const ask = async (q: string) => {
    const question = q.trim()
    if (!question || busy) return
    setInput('')
    setBusy(true)
    const uid = crypto.randomUUID()
    const aid = crypto.randomUUID()
    const history = msgs
      .filter((m) => m.mode === 'assistant' && !m.pending && !m.error)
      .map((m) => ({ role: m.role, content: m.role === 'user' ? m.text : m.assistant?.answer ?? '' }))
    setMsgs((all) => [...all, { id: uid, role: 'user', mode, text: question }, { id: aid, role: 'assistant', mode, text: '', pending: true, phase: mode === 'genie' ? 'SUBMITTED' : 'thinking' }])
    try {
      if (mode === 'assistant') {
        const t0 = await post<TaskState<AssistantResult, { phase?: string; steps?: Step[] }>>('/ai/assistant', { question, history })
        const t = await pollTask(t0, (t) => patch(aid, { phase: t.progress.phase, steps: t.progress.steps }))
        if (t.status === 'error') patch(aid, { pending: false, error: t.error ?? 'failed' })
        else patch(aid, { pending: false, assistant: t.result ?? undefined })
      } else {
        const t0 = await post<TaskState<GenieResult, { phase?: string }>>('/ai/genie', { question, conversation_id: conversationId })
        const t = await pollTask(t0, (t) => patch(aid, { phase: t.progress.phase }), { intervalMs: 800 })
        if (t.status === 'error') patch(aid, { pending: false, error: t.error ?? 'failed' })
        else {
          patch(aid, { pending: false, genie: t.result ?? undefined })
          if (t.result?.conversation_id) setConversationId(t.result.conversation_id)
        }
      }
    } catch (e) {
      patch(aid, { pending: false, error: (e as Error).message })
    } finally {
      setBusy(false)
    }
  }

  const reset = () => {
    setMsgs([])
    setConversationId(null)
  }
  const shown = msgs.filter((m) => m.mode === mode)
  const lastGenie = [...msgs].reverse().find((m) => m.genie)?.genie

  return (
    <div className="flex h-full flex-col">
      <PageHeader
        title="Ask AI"
        subtitle={
          mode === 'assistant'
            ? `An FMAPI model (${cfg?.chat_model ?? 'chat model'}) with one tool, run_sql: read-only SELECTs on the gold tables via Lakehouse//RT (guarded, ≤ 200 rows, 30 s timeout).`
            : 'The Genie Agent answers with SQL it writes against the curated Lakeshore Analyst data, running on Serverless SQL.'
        }
        actions={
          <>
            <Segmented
              value={mode}
              onChange={(v) => setMode(v)}
              options={[
                { value: 'assistant', label: <><Bot className="size-3.5" /> Assistant</> },
                { value: 'genie', label: <><Sparkles className="size-3.5" /> Ask Genie</>, disabled: !hasGenie, title: hasGenie ? undefined : 'The launch job creates the Genie Agent once gold tables exist' },
              ]}
            />
            <Button variant="ghost" icon={<RotateCcw className="size-4" />} onClick={reset} disabled={busy || msgs.length === 0}>
              New chat
            </Button>
          </>
        }
      />
      {!hasGenie && cfg && (
        <Notice tone="info" className="mb-4" title="Ask Genie appears after launch">
          The launch job creates the “Quickstart · Lakeshore Analyst” Genie Agent once the gold tables exist, then records it in the state file.
        </Notice>
      )}

      <div className="flex min-h-[520px] flex-1 flex-col rounded-xl border border-hair bg-surface">
        <div className="flex-1 space-y-5 overflow-y-auto px-5 py-5">
          {shown.length === 0 && (
            <div className="mx-auto max-w-2xl py-8 text-center">
              <div className="mx-auto mb-3 grid size-11 place-items-center rounded-full bg-navy text-white">
                {mode === 'genie' ? <Sparkles className="size-5" /> : <Bot className="size-5" />}
              </div>
              <div className="text-[15px] font-medium text-ink">Ask about Lakeshore Outfitters' business</div>
              <div className="mt-1 text-[13px] text-ink-2">Answers come from the gold tables your pipeline built. Try one of these:</div>
              <div className="mt-4 grid gap-2 sm:grid-cols-2">
                {SUGGESTIONS.map((s) => (
                  <button key={s} onClick={() => void ask(s)} className="rounded-lg border border-hair bg-white px-3 py-2 text-left text-[13px] text-ink hover:border-[#c9c8c1] hover:bg-[#fafaf8]">
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}
          {shown.map((m) =>
            m.role === 'user' ? (
              <div key={m.id} className="flex justify-end gap-3">
                <div className="max-w-[80%] rounded-2xl rounded-tr-sm bg-navy px-3.5 py-2 text-[14px] text-white">{m.text}</div>
                <div className="grid size-7 shrink-0 place-items-center rounded-full bg-hair-2 text-ink-2">
                  <User className="size-3.5" />
                </div>
              </div>
            ) : (
              <AssistantBubble key={m.id} m={m} />
            ),
          )}
          {mode === 'genie' && lastGenie?.suggested?.length ? (
            <div className="flex flex-wrap gap-2 pl-10">
              {lastGenie.suggested.map((s) => (
                <button key={s} onClick={() => void ask(s)} disabled={busy} className="rounded-full border border-hair bg-white px-3 py-1 text-[12.5px] text-ink-2 hover:text-ink">
                  {s}
                </button>
              ))}
            </div>
          ) : null}
          <div ref={endRef} />
        </div>
        <form
          className="flex items-end gap-2 border-t border-hair-2 p-3"
          onSubmit={(e) => {
            e.preventDefault()
            void ask(input)
          }}
        >
          <textarea
            id="ask-question"
            name="question"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                void ask(input)
              }
            }}
            rows={1}
            placeholder={mode === 'genie' ? 'Ask Genie a question…' : 'Ask the assistant a question about sales, customers, products…'}
            className="max-h-40 min-h-10 flex-1 resize-none rounded-lg border border-hair bg-white px-3 py-2 text-[14px] outline-none placeholder:text-ink-3 focus:border-[#9ec5f4] focus:ring-2 focus:ring-[#cde2fb]"
          />
          <Button type="submit" variant="primary" busy={busy} disabled={!input.trim()} icon={<ArrowUp className="size-4" />} className="h-10">
            Ask
          </Button>
        </form>
      </div>
    </div>
  )
}
