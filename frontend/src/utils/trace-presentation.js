import { formatTraceValue, toolName, traceObject, traceOutput, traceRowStatus } from './agent-trace.js'

function compact(value, limit = 44) {
  const text = typeof value === 'string' ? value.replace(/\s+/g, ' ').trim() : ''
  return text.length > limit ? text.slice(0, limit) + '…' : text
}

function readSummary(output) {
  // New read responses put the page metadata before excerpts. The registry
  // intentionally truncates long documents, so only parse the complete prefix.
  const prefix = output.split(/,\s*"(?:excerpts|files)"\s*:/)[0]
  const page = traceObject(output)
  return Object.keys(page).length ? page : traceObject(prefix + '}')
}

function readLabel(args, output, sources, status) {
  const page = readSummary(output)
  const source = args.file_id && sources.find(s => s.file_id === args.file_id)
  const file = compact(page.filename || source?.title, 36)
  const section = compact(args.section, 24)
  const target = (file ? '《' + file + '》' : '') + (section ? '“' + section + '”' : '')
  if (page.files || /"files"\s*:\s*\[/.test(output) || (!args.file_id && !target && status === 'running')) {
    return page.total != null ? '查看了文件列表，共 ' + page.total + ' 份文件' : '查看知识库文件列表'
  }
  const count = page.returned ?? page.excerpts?.length
  const offset = Number(page.offset || 0)
  if (count === 0 || page.total === 0) {
    if (section && !offset) return (file ? '在《' + file + '》中' : '') + '未找到章节“' + section + '”'
    return (target || '文件') + '没有更多可读片段'
  }
  if (count > 0) {
    const range = count === 1 ? offset + 1 : (offset + 1) + '–' + (offset + count)
    return '读取了' + (target || '文件') + '的第 ' + range + ' 个片段'
  }
  return (status === 'completed' ? '读取了' : '读取') + (target || '知识库文件')
}

function searchLabel(row, args, output, status) {
  const query = compact(args.query)
  const action = query ? '检索“' + query + '”' : '检索知识库'
  if (/^已达到本轮补查上限/.test(output)) return '已达补查上限' + (query ? '，未检索“' + query + '”' : '')
  if (/未授权|范围不匹配/.test(output.slice(0, 20))) return action + ' · 未获授权'
  const metric = [row.event, ...row.results].find(e => e.metadata?.hit_count != null || /^(hit|error|empty|timeout) ·/.test(e.output))
  if (metric?.metadata?.retrieval_status === 'timeout' || /^timeout ·/.test(metric?.output)) return action + ' · 检索超时'
  if (status === 'error') return action + ' · 检索失败'
  if (status === 'running') return action
  const count = metric?.metadata?.hit_count ?? metric?.output?.match(/·\s*(\d+)/)?.[1] ?? output.match(/^知识库命中\s*(\d+)/)?.[1]
  if (Number(count) === 0 || /^(?:本次没有找到|知识库无相关|（知识库中未找到)/.test(output)) return action + ' · 未找到相关片段'
  if (count != null) {
    const files = metric?.metadata?.file_count
    const title = compact(metric?.metadata?.hit_files?.[0], 32)
    const scope = files === 1 && title ? '《' + title + '》' : files > 1 ? files + ' 份文件' : ''
    if (!query) return '在' + (scope || '知识库') + '中找到 ' + count + ' 个片段'
    return action + '，找到 ' + count + ' 个片段' + (scope ? '，来自' + scope : '')
  }
  const file = compact(output.match(/^\[K\d+\] 来源 "(.+?)" ·/)?.[1], 34)
  if (file) return action + ' · 找到《' + file + '》中的内容'
  return (status === 'completed' ? '已' : '') + action
}

const verbs = {
  read_file: '读取', write_file: '写入', edit_file: '编辑', create_file: '创建', list_files: '查看目录',
  read_skill: '查看技能', task: '执行子任务', spawn_tasks: '分派子任务', apply_patch: '应用修改',
  task_start: '执行子任务', task_end: '子任务完成', task_error: '子任务失败', task_skip: '跳过子任务',
}

export function describeOperation(row, context = {}) {
  const { event } = row
  const meta = event.metadata || {}
  const status = traceRowStatus(row, context)
  const tool = meta.stage?.startsWith('retrieve') ? 'kb_search' : toolName(event)
  const args = traceObject(event.input)
  const output = formatTraceValue(traceOutput(row)).trim()
  const retrieval = [event, ...row.results].find(e => e.metadata?.retrieval_mode)?.metadata
  const progress = compact(row.progress?.input || row.progress?.output)
  let label
  if (tool === 'kb_search') {
    label = searchLabel(row, args, output, status)
  } else if (tool === 'kb_read') {
    label = readLabel(args, output, context.sources || [], status)
  } else if (tool === 'calculator') {
    const expression = compact(args.expression || event.input)
    const equation = status === 'completed' && output && /^[\d\s.+=*/%()^e-]+$/i.test(output)
      ? compact(output.includes('=') ? output : expression + ' = ' + output, 70) : expression
    label = '计算 ' + equation
  } else if (tool === 'web_search') {
    label = '搜索网页' + (args.query ? '“' + compact(args.query) + '”' : '')
    if (output === 'No search results found.') label += ' · 未找到结果'
    else if (output.startsWith('本轮为内部资料')) label = '本轮仅查内部资料，未联网'
    else if (status === 'completed') label = '已' + label
  } else if (event.type === 'code_execution') {
    label = status === 'completed' ? '运行了命令' : '运行命令'
  } else {
    const target = compact(args.file_path || args.path || args.filename || args.slug || args.description)
    const verb = verbs[tool] || verbs[meta.stage] || tool || meta.title || (event.type === 'error' ? '执行遇到问题' : '处理任务')
    label = (status === 'completed' && tool ? '已' : '') + verb + (target ? ' ' + target : '')
  }
  if (status === 'running' && !label.startsWith('正在')) label = '正在' + label + (progress ? ' · ' + progress : '')
  if (status === 'stopped') label += ' · 已停止'
  if (status === 'incomplete') label += ' · 未收到结果'
  if (status === 'error' && tool !== 'kb_search') label += ' · 失败'
  const ms = [...row.results, event].find(e => e.metadata?.elapsed_ms != null)?.metadata.elapsed_ms
  return { ...row, label, tool, status, output, ms, retrieval }
}

export function traceElapsed(events, seconds) {
  const ms = events.find(e => e.type === 'final_response' && e.metadata?.elapsed_ms != null)?.metadata.elapsed_ms
  const elapsed = ms != null ? ms / 1000 : seconds
  if (elapsed == null || !Number.isFinite(elapsed) || elapsed < 0) return ''
  if (elapsed < 1) return '不到 1 秒'
  const minutes = Math.floor(elapsed / 60)
  const rest = Math.floor(elapsed % 60)
  return [minutes && minutes + ' 分钟', rest && rest + ' 秒'].filter(Boolean).join(' ')
}
