import assert from 'node:assert/strict'
import test from 'node:test'
import { buildTraceRows } from '../src/utils/agent-trace.js'
import { describeOperation, traceElapsed } from '../src/utils/trace-presentation.js'

const event = (id, type, stage, extra = {}, metadata = {}) => ({
  trace_id: 'one', status: 'running', id, type, metadata: { stage, span: 'main', ...metadata }, ...extra,
})
const model = (id, query, key = id) => event(id, 'tool_call', 'tool', { input: JSON.stringify({ query }) },
  { tool_call_id: key, title: '调用 kb_search' })
const invoke = (id, query, key) => event(id, 'tool_call', 'tool_start', { input: JSON.stringify({ query }, null, 2) },
  { tool: 'kb_search', tool_call_id: key })
const count = (id, n, key) => event(id, 'planning', 'retrieve', { output: 'hit · ' + n + ' 条', status: 'info' },
  { title: '知识库检索', tool_call_id: key })
const end = (id, parent_id, output) => event(id, 'tool_result', 'tool_end', { output, parent_id, status: 'completed' },
  { tool: 'kb_search', elapsed_ms: 2400 })
const render = (events, props = {}) => buildTraceRows(events).map(row => describeOperation(row, props))

test('public updates keep the action and remove redundant tool names', () => {
  const note = event('n', 'reasoning_summary', 'reason', { output:'已查到时限，并调用 calculator 计算百分比。' })
  assert.equal(buildTraceRows([note])[0].text, '已查到时限，并计算百分比。')
  assert.match(note.output, /calculator/)
})

test('one live search updates in place through model, registry, progress and two returns', () => {
  const events = [model('a', '动作识别'), invoke('b', '动作识别'),
    event('p', 'tool_call', 'progress', { input: '正在召回' }, { tool: 'kb_search' })]
  const [live] = render(events, { running: true })
  assert.equal(live.label, '正在检索“动作识别” · 正在召回')
  const rows = render([...events, count('h', 4), end('c', 'b', '[K1] 来源 "Flora.pdf" · id\n正文'),
    event('d', 'tool_result', 'tool', { output: '截断…' }, { tool_call_id: 'a' })])
  assert.equal(rows.length, 1)
  assert.equal(rows[0].id, live.id)
  assert.equal(rows[0].ms, 2400)
  assert.equal(rows[0].label, '检索“动作识别”，找到 4 个片段')
  assert.match(rows[0].output, /正文/)
})

test('parallel searches with equal queries and subsequent retries remain distinct', () => {
  const rows = render([model('a', '同词'), model('b', '同词'), invoke('i2', '同词', 'b'), invoke('i1', '同词', 'a'),
    count('h2', 2, 'b'), count('h1', 3, 'a'), end('r2', 'i2', 'b'), end('r1', 'i1', 'a'),
    model('c', '同词'), invoke('i3', '同词'), end('r3', 'i3', '已达到本轮补查上限，请使用已有证据。')])
  assert.equal(rows.length, 3)
  assert.match(rows[0].label, /3 个片段/)
  assert.match(rows[1].label, /2 个片段/)
  assert.match(rows[2].label, /补查上限/)
})

test('legacy overlapping calls do not inherit each other’s unkeyed results', () => {
  const rows = render([model('a', '甲'), model('b', '乙'), invoke('i1', '甲'), invoke('i2', '乙'),
    count('ha', 3), count('hb', 2), end('bad', 'i2', '甲'), end('orphan', 'root', '乙'),
    event('ra','tool_result','tool',{ output:'甲' },{ tool_call_id:'a' }),
    event('rb','tool_result','tool',{ output:'乙' },{ tool_call_id:'b' })])
  assert.deepEqual(rows.map(r => r.output), ['甲', '乙'])
})

test('a preflight names only files reported for this operation', () => {
  const [row] = render([event('s','planning','retrieve',{}, {title:'retrieve'}),
    event('m','planning','retrieve', {output:'hit · 3 条'}, {hit_count:3, hit_files:['合同.pdf'], file_count:1}),
    event('f','planning','retrieve_done', {output:'知识库命中 3 条'})])
  assert.equal(row.label, '在《合同.pdf》中找到 3 个片段')
})

test('preflight timeouts are not reported as a successful zero-hit search', () => {
  const [row] = render([event('s','planning','retrieve',{}, { title: 'retrieve' }),
    event('m','planning','retrieve', { output: 'timeout · 0 条' }, { retrieval_status: 'timeout', hit_count: 0 }),
    event('e','planning','retrieve_done', { output: '知识库命中 0 条' })])
  assert.equal(row.status, 'error')
  assert.match(row.label, /超时/)
})

test('legacy calculator records without a model call ID produce a single equation', () => {
  const rows = render([event('a','tool_call','tool',{ input:'4 / 2' },{ tool:'calculator' }),
    event('b','tool_call','tool_start',{ input:'{"expression":"4 / 2"}' },{ tool:'calculator' }),
    end('c','b','4 / 2 = 2'), event('d','tool_result','tool',{ output:'4 / 2 = 2' },{ tool:'calculator' })])
  assert.equal(rows.length, 1)
  assert.equal(rows[0].label, '计算 4 / 2 = 2')
})

test('section misses, file pagination and truncated outputs reflect the actual read', () => {
  const read = (output, section) => render([
    event('a', 'tool_call', 'tool_start', { input:{file_id:'f', section} }, {tool:'kb_read'}),
    end('b','a',output)], {sources:[{file_id:'f',title:'Flora.pdf'}]})[0]
  assert.match(read({total:0, excerpts:[]}, '相关工作').label, /Flora.pdf.*未找到章节“相关工作”/)
  assert.match(read('{"total": 13, "offset": 5, "returned": 5, "filename": "File.pdf", "next": 10, "excerpts": ["…').label, /File.pdf.*6–10/)
  assert.equal(read('无法访问此文件。').status, 'error')
})

test('time comes from the whole run, not the sum of parallel calls', () => {
  assert.equal(traceElapsed([event('f', 'final_response', '', {}, {elapsed_ms:281300})], 789), '4 分钟 41 秒')
  assert.equal(traceElapsed([], 10.5), '10 秒')
  assert.equal(traceElapsed([]), '')
})
