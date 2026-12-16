/** Fold canonical snapshots and older per-delta trace records into logical events. */
export function normalizeTraceEvents(events) {
  const unique = new Map()
  for (const event of events || []) {
    if (event?.id) unique.set(event.id, event)
  }
  const ordered = [...unique.values()].sort((a, b) =>
    (a.sequence || 0) - (b.sequence || 0)
    || String(a.timestamp || '').localeCompare(String(b.timestamp || ''))
  )
  const result = []
  const streams = new Map()
  for (const event of ordered) {
    const meta = event.metadata || {}
    const key = event.type === 'reasoning_summary' && meta.source_event_id
      ? JSON.stringify([event.trace_id || '', meta.span || '', event.type, meta.source_event_id])
      : null
    const index = key ? streams.get(key) : undefined
    if (index != null) {
      const previous = result[index]
      result[index] = {
        ...event,
        id: previous.id,
        timestamp: previous.timestamp,
        sequence: previous.sequence,
        parent_id: previous.parent_id,
        output: meta.stream_mode === 'snapshot'
          ? event.output
          : String(previous.output || '') + String(event.output || ''),
      }
    } else {
      if (key) streams.set(key, result.length)
      result.push({ ...event })
    }
  }
  return result
}

const TOOL_TYPES = new Set(['tool_call', 'tool_result', 'file_operation', 'code_execution'])
const HIDDEN_STAGES = new Set(['understand', 'generate', 'generate_done', 'tool', 'tool_done', 'reason', 'agent_reasoning', 'agent_reasoning_done', 'model_usage'])
export const formatTraceValue = value => typeof value === 'string' ? value : value == null ? '' : JSON.stringify(value, null, 2)
const isResult = e => e.type === 'tool_result' || e.metadata?.artifact_kind === 'tool_result'
  || ['tool_end', 'tool_error', 'tool_done'].includes(e.metadata?.stage)
const scope = e => JSON.stringify([e.trace_id || '', e.metadata?.span || ''])
const callKey = e => e.metadata?.tool_call_id && scope(e) + ':' + e.metadata.tool_call_id
const layer = e => e.metadata?.legacy_kind || (e.metadata?.stage === 'tool' ? 'artifact' : 'tool')
const operation = event => ({ id: event.id, event, kind: 'operation', results: [] })

export function toolName(e) {
  const title = e.metadata?.title || ''
  return e.metadata?.tool || title.match(/^调用\s+(.+)$|^(.+?)\s+(?:返回|完成|失败)$/)?.slice(1).find(Boolean) || ''
}

export function traceObject(value) {
  if (value && typeof value === 'object') return value
  if (typeof value !== 'string' || !value.trimStart().startsWith('{')) return {}
  try { return JSON.parse(value) } catch { return {} }
}

// Older traces recorded two views of a call: model arguments and registry invocation.
// Pair only complementary layers, never collapse retries just because names match.
function sameInput(a, b) {
  if (a === b) return true
  const left = traceObject(a), right = traceObject(b)
  if ((left.expression && left.expression === b) || (right.expression && right.expression === a)) return true
  const keys = Object.keys(left)
  return keys.length > 0 && keys.length === Object.keys(right).length
    && keys.every(k => JSON.stringify(left[k]) === JSON.stringify(right[k]))
}

export function buildTraceRows(events) {
  const rows = []
  const byId = new Map(), byCall = new Map(), preflight = new Map()
  const tools = []
  const normalized = normalizeTraceEvents(events)
  const keyedReturns = new Set(normalized.filter(isResult).map(callKey).filter(Boolean))
  for (const event of normalized) {
    const { type, metadata: meta = {} } = event
    const stage = meta.stage, key = callKey(event), group = scope(event)
    if (type === 'agent_start' || type === 'final_response') continue
    if (type === 'reasoning_summary') {
      const text = formatTraceValue(event.output)
        .replace(/调用\s*calculator\s*(?=计算)/gi, '')
        .replace(/调用\s*kb_search\s*(?=检索|搜索)/gi, '')
        .replace(/调用\s*kb_read\s*(?=读取)/gi, '')
      if (text) rows.push({ id: event.id, event, kind: 'commentary', text, results: [] })
      continue
    }
    if (type === 'planning' && HIDDEN_STAGES.has(stage)) continue
    const name = toolName(event)
    const inScope = row => scope(row.event) === group
    const active = tool => tools.filter(row => inScope(row) && row.tool === tool && !row.results.some(isResult))
    const parent = byId.get(event.parent_id)
    let row = byCall.get(key) || (parent && inScope(parent) ? parent : null)
    if (type === 'planning' && ['retrieve', 'retrieve_done'].includes(stage)) {
      const start = stage === 'retrieve' && meta.title === 'retrieve'
      if (!start && !key && !row) {
        const searches = active('kb_search')
        row = preflight.get(group)
        // A legacy count with no ID cannot safely be attributed to a parallel
        // query. Keep it in the raw trace, and use the per-call results here.
        if (!row && searches.length > 1) continue
        row ||= searches[0]
      }
      if (!row) {
        row = operation(event)
        rows.push(row)
        if (start) preflight.set(group, row)
      } else {
        row.results.push(event)
      }
      if (stage === 'retrieve_done' && preflight.get(group) === row) {
        row.event = { ...row.event, metadata: { ...row.event.metadata, title: '知识库检索' } }
        preflight.delete(group)
      }
      continue
    }
    if (!TOOL_TYPES.has(type)) {
      rows.push(operation(event))
      continue
    }
    if (stage === 'progress') {
      const candidates = active(name)
      row ||= !key && candidates.length === 1 ? candidates[0] : null
      if (row) row.progress = event
      else rows.push(operation(event))
      continue
    }
    if (isResult(event)) {
      if (!key && stage === 'tool_end' && name) {
        // Older registries used one shared parent per tool name. For overlapping
        // model calls, rely on their keyed returns rather than a possibly wrong parent.
        const pending = active(name)
        if (pending.length > 1 && pending.every(r => keyedReturns.has(r.key) && r.layers.has('artifact'))) continue
      }
      if (!row && !key) {
        const candidates = tools.filter(r => inScope(r) && (!name || r.tool === name)
          && r.layers.has(layer(event)) && !r.results.some(e => isResult(e) && layer(e) === layer(event)))
        if (candidates.length === 1) row = candidates[0]
      }
      if (row) row.results.push(event)
      else rows.push(operation(event))
      continue
    }
    if (!row && name) {
      row = active(name).find(r => !r.layers.has(layer(event)) && !(key && r.key)
        && sameInput(r.event.input, event.input))
    }
    if (!row) {
      row = { ...operation(event), tool: name, layers: new Set() }
      tools.push(row)
      rows.push(row)
    }
    row.layers.add(layer(event))
    if (key) {
      row.key = key
      byCall.set(key, row)
    }
    byId.set(event.id, row)
  }
  return rows
}

export function traceOutput(row) {
  const result = row.results.find(e => ['tool_error', 'tool_end'].includes(e.metadata?.stage))
    || row.results.find(isResult) || row.results.at(-1) || row.event
  return result.output ?? (isResult(result) ? result.input : null)
}

export function traceRowStatus(row, { running = false, error = '', stopped = false } = {}) {
  const events = [row.event, ...row.results]
  if (events.some(e => e.status === 'error' || e.type === 'error' || e.metadata?.is_error
    || ['timeout', 'error'].includes(e.metadata?.retrieval_status))) return 'error'
  const failure = /^(?:知识库检索暂时失败|（知识库检索失败|检索失败|无法访问此文件|本次未授权|未授权知识库|同名文件缺少|本次检索范围不匹配|片段无法定位|(?:error|错误)[:：]|(?:error|timeout) · )/i
  if (events.some(e => failure.test(formatTraceValue(e.output)))) return 'error'
  if (events.some(e => isResult(e) || e.status === 'completed' || e.metadata?.stage === 'retrieve_done')
    || row.event.metadata?.streaming === false) return 'completed'
  if (row.event.status !== 'running' && row.event.metadata?.title !== 'retrieve') return row.event.status || 'info'
  if (running) return 'running'
  return error || stopped ? 'stopped' : 'incomplete'
}
