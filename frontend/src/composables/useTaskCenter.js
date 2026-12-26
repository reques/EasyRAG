import { computed, inject, onScopeDispose, provide, reactive, ref, watch } from 'vue'
import { stageLabel } from '../utils/kb-files'
import api from '../api'
import { readSessionOwner } from '../utils/workspace-sessions'

const key = Symbol('workspace tasks')
export const useTaskCenter = () => inject(key, null)

export function provideTaskCenter() {
  const jobs = ref([])
  const open = ref(false)
  const running = computed(() => jobs.value.filter(j => j.state === 'running'))
  const owner = readSessionOwner(localStorage)
  const storageKey = 'easyrag.tasks:' + owner
  const monitors = new Map()
  const fileListeners = new Set()
  function onRestoredFiles(callback) {
    fileListeners.add(callback)
    onScopeDispose(() => fileListeners.delete(callback))
  }
  let disposed = false
  let serial = 0

  function start(kind, title, target, message) {
    const job = reactive({ id: ++serial, kind, title, target, message, state: 'running', progress: null })
    jobs.value.unshift(job)
    jobs.value = jobs.value.filter((j, index) => j.state === 'running' || index < 50)
    return job
  }
  function finish(job, state, message) {
    Object.assign(job, { state, message, progress: null })
    if (state !== 'failed') delete job.retry
  }
  function clear() {
    jobs.value = jobs.value.filter(j => j.state === 'running')
  }

  // One request per endpoint per tick, even for a batch of uploads to the same library.
  function follow(job, remoteId, onFiles) {
    if (disposed || !remoteId) {
      finish(job, 'unknown', '无法获取任务编号，请返回来源查看')
      return Promise.resolve(job)
    }
    job.remoteId = remoteId
    const { kb, session } = job.target
    const path = job.kind === 'agent' ? '/chat/conversations/' + session + '/stream'
      : '/knowledge/bases/' + kb + (job.kind === 'graph' ? '/graph/status' : '/files')
    return new Promise(resolve => {
      if (!monitors.has(path)) {
        const group = { entries: [], timer: setTimeout(() => check(path), 1200) }
        monitors.set(path, group)
      }
      monitors.get(path).entries.push({ job, onFiles, resolve, misses: 0, changedAt: Date.now() })
    })
  }

  async function check(path) {
    const group = monitors.get(path)
    if (disposed || !group || owner !== readSessionOwner(localStorage)) return
    group.entries = group.entries.filter(entry => entry.job.state === 'running')
    if (!group.entries.length) { monitors.delete(path); return }
    const batch = [...group.entries]
    let data, status
    try { data = await api.get(path) }
    catch (error) { status = error.response?.status }
    if (disposed || owner !== readSessionOwner(localStorage)) return
    for (const entry of batch) {
      const { job, onFiles } = entry
      if (job.state !== 'running') continue
      job.offline = !data
      const fileJob = job.kind === 'file'
      const item = fileJob ? data?.find?.(file => file.id === job.remoteId)
        : job.kind === 'agent' ? data?.stream : data?.run
      if (!item || item.id !== job.remoteId) {
        job.message = data ? '正在核对任务状态…' : '连接中断，正在重试…'
        if ([403, 404].includes(status) || ++entry.misses >= (data ? 4 : 12)) {
          finish(job, 'unknown', '无法确认状态，请返回来源查看')
        }
      } else {
        entry.misses = 0
        if (fileJob) {
          job.title = item.filename || job.title
          job.message = item.progress_message || stageLabel(item.processing_stage)
          job.progress = item.progress ?? null
          if (onFiles) onFiles(data, item)
          else for (const listener of fileListeners) listener(job.target.kb, data)
          const current = [item.status, job.message, job.progress].join(':')
          if (current !== entry.last) {
            entry.last = current
            entry.changedAt = Date.now()
          } else if (Date.now() - entry.changedAt > 600000) {
            finish(job, 'unknown', '进度已停滞超过 10 分钟，请查看文件状态')
          }
        } else if (job.kind === 'graph') {
          job.message = '构建图谱' + (item.total_chunks ? ' · ' + item.processed_chunks + ' / ' + item.total_chunks + ' 块' : '中')
          job.progress = item.total_chunks ? Math.floor(100 * item.processed_chunks / item.total_chunks) : null
        } else job.message = item.status === 'cancel_requested' ? '正在停止' : '生成回答中'
        if (item.status === 'completed') finish(job, 'done', fileJob ? '已索引 · ' + (item.chunk_count ?? 0) + ' 个分块' : '已完成')
        else if (['interrupted', 'cancelled'].includes(item.status)) finish(job, 'stopped', item.status === 'cancelled' ? '已停止' : '已中断，可返回对话继续')
        else if (['error', 'failed'].includes(item.status)) finish(job, 'failed', item.error_message || '任务失败')
      }
      if (job.state !== 'running') {
        group.entries.splice(group.entries.indexOf(entry), 1)
        entry.resolve(job)
      }
    }
    if (group.entries.length) group.timer = setTimeout(() => check(path), data ? 2000 : 5000)
    else monitors.delete(path)
  }

  function agent(session, stream, title) {
    if (!session || !stream || disposed) return
    const current = jobs.value.find(j => j.kind === 'agent' && j.remoteId === stream)
    if (current) return current
    const job = start('agent', title || '智能对话', { session }, '生成回答中')
    follow(job, stream)
    return job
  }
  async function evaluate(kb, title, tab, request) {
    const job = start('evaluation', title, { kb, tab }, '评测中')
    try {
      const result = await request()
      finish(job, result.status === 'failed' ? 'failed' : 'done', result.status === 'failed' ? '评测失败' : '评测完成')
      return result
    } catch (err) {
      finish(job, err.response ? 'failed' : 'unknown', err.response ? '评测失败' : '连接中断，请查看评测历史')
      throw err
    }
  }

  // Only opaque, server-issued identifiers survive a reload. Never store prompts or File objects.
  if (owner !== 'guest') {
    try {
      for (const { kind, remoteId, target } of JSON.parse(sessionStorage.getItem(storageKey) || '[]')) {
        const label = { file: '文档索引', agent: '智能对话', graph: '知识图谱' }[kind]
        if (label && remoteId && (kind === 'agent' ? target.session : target.kb)) {
          follow(start(kind, label, target, '恢复进度中'), remoteId)
        }
      }
    } catch { /* Storage can be disabled. */ }
    watch(() => running.value.filter(j => j.remoteId).map(({ kind, remoteId, target }) => ({ kind, remoteId, target })), records => {
      try { sessionStorage.setItem(storageKey, JSON.stringify(records)) } catch { /* In-memory tracking still works. */ }
    })
  }
  onScopeDispose(() => {
    disposed = true
    for (const group of monitors.values()) clearTimeout(group.timer)
    monitors.clear()
  })
  const center = { onRestoredFiles, jobs, running, open, start, finish, follow, evaluate, agent, clear }
  provide(key, center)
  return center
}
