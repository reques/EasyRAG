<template>
  <section v-if="traceId || rows.length || running || error || (canObserve && streamId)" class="trace-process" aria-label="执行过程" :aria-busy="running">
    <div class="trace-heading">
      <button v-if="rows.length || running" type="button" class="trace-toggle" :aria-expanded="open" @click="toggleLog">
        <Loader2 v-if="running" :size="14" class="spin" />
        <CircleAlert v-else-if="hasIssue" :size="14" class="trace-warning" />
        <CheckCircle2 v-else-if="completed" :size="14" class="trace-success" />
        <span>{{ heading }}</span>
        <ChevronRight :size="14" class="trace-chevron" :class="{ expanded: open }" />
      </button>
      <router-link v-if="traceId" :to="{path:'/observability',query:{tab:'traces',trace:traceId}}">查看执行详情 <ArrowUpRight :size="12" /></router-link>
      <button v-if="canObserve && streamId" type="button" :disabled="observabilityLoading" @click="loadObservability">查看观测</button>
    </div>
    <div v-if="canObserve && streamId && (observability || observabilityError)" class="trace-observability">
      <template v-if="observability">
        <code :title="streamId">{{ streamId }}</code>
        <a v-if="safeObservabilityUrl" :href="safeObservabilityUrl" target="_blank" rel="noopener noreferrer">在 Langfuse 查看</a>
        <span>{{ observabilityLabel }}</span>
      </template>
      <span v-if="observabilityError" role="status">{{ observabilityError }}</span>
    </div>
    <ol v-if="open && rows.length" class="trace-flow">
      <li v-for="row in rows" :key="row.id" :class="[`trace-${row.kind}`, `status-${row.status}`]">
        <p v-if="row.kind === 'commentary'" class="trace-commentary-text">{{ row.text }}<span v-if="running && row.event.metadata?.streaming" class="trace-caret" aria-hidden="true"></span></p>
        <template v-else>
          <button type="button" class="trace-operation-head" :aria-expanded="expanded.has(row.id)" @click="toggle(row.id)">
            <Loader2 v-if="row.status === 'running'" :size="15" class="spin" />
            <CircleAlert v-else-if="['error', 'stopped', 'incomplete'].includes(row.status)" :size="15" />
            <component v-else :is="operationIcon(row)" :size="15" />
            <span>{{ row.label }}</span>
            <CheckCircle2 v-if="row.status === 'completed'" :size="13" class="trace-success" />
            <small v-if="row.ms != null" class="trace-time">{{ duration(row.ms) }}</small>
            <span v-if="worker(row)" class="trace-worker">{{ worker(row) }}</span>
            <ChevronRight :size="13" class="trace-chevron" :class="{ expanded: expanded.has(row.id) }" />
          </button>
          <div v-if="expanded.has(row.id)" class="trace-operation-details">
            <div v-if="row.tool" class="trace-caption">
              <code>{{ row.tool }}</code>
              <router-link v-if="row.tool.includes('__')" class="trace-service" :to="{ name: 'Mcp', query: { tool: row.tool } }">
                {{ row.status === 'error' ? '检查 MCP 服务' : '查看 MCP 服务' }} <ArrowUpRight :size="13" />
              </router-link>
            </div>
            <template v-if="row.retrieval">
              <b>{{ row.retrieval.retrieval_mode === 'hybrid' ? '混合检索' : '增强检索' }}</b>
              <p v-for="(file, i) in row.retrieval.hit_files" :key="i">{{ file }}</p>
              <p v-if="row.retrieval.file_count > 5">另有 {{ row.retrieval.file_count - 5 }} 份文件</p>
            </template>
            <div v-if="row.event.input != null"><b>输入</b><pre>{{ formatTraceValue(row.event.input) }}</pre></div>
            <div v-if="row.output"><b>{{ row.status === 'error' ? '错误' : '返回内容' }}</b><pre>{{ row.output }}</pre></div>
            <p v-else-if="row.status === 'running'">等待返回…</p>
            <p v-else-if="row.event.input == null">没有更多详情</p>
          </div>
        </template>
      </li>
    </ol>
    <p v-if="error" class="trace-error" role="alert"><CircleAlert :size="13" /> {{ error }}</p>
  </section>
</template>

<script setup>
import { computed, reactive, ref, watch } from 'vue'
import api from '../api'
import { Activity, CheckCircle2, ArrowUpRight, BookOpen, Calculator, ChevronRight, CircleAlert, FilePenLine, FileText, Loader2, Search, Terminal, Wrench } from 'lucide-vue-next'
import { buildTraceRows, formatTraceValue } from '../utils/agent-trace.js'
import { describeOperation, traceElapsed } from '../utils/trace-presentation.js'

const emit = defineEmits(['inspect'])
const props = defineProps({
  events: { type: Array, default: () => [] },
  elapsed: Number,
  sources: { type: Array, default: () => [] },
  running: { type: Boolean, default: false },
  error: { type: String, default: '' },
  stopped: { type: Boolean, default: false },
  reading: Boolean,
  streamId: { type: String, default: '' },
  canObserve: { type: Boolean, default: false },
  traceId: { type: String, default: '' },
})
const observability = ref(null)
const observabilityLoading = ref(false)
const observabilityError = ref('')
const safeObservabilityUrl = computed(() => {
  const value = observability.value?.url
  try { return ['http:', 'https:'].includes(new URL(value).protocol) ? value : '' } catch { return '' }
})
const observabilityLabel = computed(() => ({
  disabled: '观测未启用', misconfigured: '观测配置不完整', unavailable: '观测暂不可用',
  historical: '历史执行无观测关联', not_sampled: '本次执行未采样',
  not_enabled_for_execution: '本次执行时未启用观测', initialized: '已关联，远端接收与索引状态未确认',
  stopped: '观测已停止',
})[observability.value?.export_state] || '观测状态未知')
watch(() => props.streamId, () => { observability.value = null; observabilityError.value = '' })
async function loadObservability() {
  const id = props.streamId
  observabilityLoading.value = true
  observabilityError.value = ''
  try {
    const result = await api.get(`/chat/streams/${encodeURIComponent(id)}/observability`)
    if (props.streamId === id) observability.value = result
  } catch {
    if (props.streamId === id) observabilityError.value = '无法读取此执行的观测信息'
  } finally { observabilityLoading.value = false }
}
const rows = computed(() => buildTraceRows(props.events).map(row =>
  row.kind === 'commentary' ? row : describeOperation(row, props)))
const operations = computed(() => rows.value.filter(row => row.kind === 'operation'))
const warnings = computed(() => operations.value.filter(row => ['error', 'incomplete', 'stopped'].includes(row.status)))
const completed = computed(() => operations.value.filter(row => row.status === 'completed').length)
const hasIssue = computed(() => !!props.error || props.stopped || warnings.value.length > 0)
const manualOpen = ref(null)
const open = computed(() => manualOpen.value ?? (props.running || hasIssue.value))
// Leave the current log in place when the reader has scrolled up during a run.
watch(() => props.running, running => {
  if (!running && props.reading && manualOpen.value == null) manualOpen.value = true
})
const expanded = reactive(new Set())
const seenWarnings = new Set()
watch(warnings, issues => {
  for (const row of issues) {
    if (seenWarnings.has(row.id)) continue
    seenWarnings.add(row.id)
    expanded.add(row.id)
    manualOpen.value = true
  }
}, { immediate: true })
function toggleLog() {
  manualOpen.value = !open.value
  if (manualOpen.value) emit('inspect')
}
function toggle(id) {
  if (expanded.has(id)) expanded.delete(id)
  else {
    expanded.add(id)
    manualOpen.value = true
    emit('inspect')
  }
}
function duration(ms) {
  return ms >= 1000 ? (ms / 1000).toFixed(1) + ' 秒' : ms + ' 毫秒'
}
const heading = computed(() => {
  const elapsed = traceElapsed(props.events, props.elapsed)
  if (props.running) {
    const active = operations.value.filter(row => row.status === 'running')
    const workers = new Set(active.map(worker).filter(Boolean))
    const phase = props.events.at(-1)?.metadata?.stage === 'generate' ? '正在生成回答' : '正在执行'
    const activity = workers.size > 1 ? workers.size + ' 个智能体并行执行' : phase
    return [activity, elapsed && '已用时 ' + elapsed].filter(Boolean).join(' · ')
  }
  const state = props.stopped ? '已停止' : props.error ? '执行中断' : warnings.value.length ? '有 ' + warnings.value.length + ' 步异常' : ''
  const count = completed.value ? '已完成 ' + completed.value + ' 步' : ''
  return [state, count, elapsed && '用时 ' + elapsed].filter(Boolean).join(' · ') || '执行过程'
})
function operationIcon(row) {
  if (row.event.type === 'code_execution') return Terminal
  if (row.event.type === 'file_operation') return FilePenLine
  return ({ kb_search: BookOpen, kb_read: FileText, web_search: Search, calculator: Calculator })[row.tool]
    || (row.event.type.startsWith('tool') ? Wrench : Activity)
}
function worker(row) {
  const span = row.event.metadata?.span
  return span && span !== 'main' ? span : ''
}
</script>

<style scoped>
.trace-process { margin: 4px 0 21px; color: var(--gray-600); font-size: 13px; line-height: 1.7; }
.trace-heading, .trace-caption, .trace-observability { display: flex; align-items: center; flex-wrap: wrap; gap: 6px 16px; font-size: 12px; }
.trace-heading :is(button, a), .trace-operation-head { display: inline-flex; align-items: center; gap: 4px; padding: 2px 0; border: 0; background: transparent; color: inherit; text-decoration: none; font: inherit; cursor: pointer; transition: color .15s; }
.trace-heading a { font-size: 11px; gap: 2px; color: var(--gray-500); }
.trace-observability { margin-top: 8px; }
.trace-observability code { max-width: 180px; overflow: hidden; text-overflow: ellipsis; }
.trace-flow { margin: 14px 0 0; padding: 0; list-style: none; }
.trace-flow > li, .trace-operation-details { animation: appear var(--motion-normal) var(--ease-out); }
.trace-success { color: var(--green); animation: ui-pop var(--motion-dialog) var(--ease-out); }
.trace-warning { color: var(--orange); }
.trace-time { flex-shrink: 0; color: var(--gray-500); font-size: 11px; font-variant-numeric: tabular-nums; }
.status-running .trace-operation-head > .spin { color: var(--accent); }
.trace-worker { font-size: 11px; color: var(--accent); padding: 1px 6px; background: var(--accent-soft); border-radius: 6px; }
.trace-flow > li + li { margin-top: 13px; }
.trace-operation + .trace-operation { margin-top: 5px; }
.trace-commentary-text { margin: 0; font-size: 14px; line-height: 1.85; color: var(--gray-800); white-space: pre-wrap; overflow-wrap: anywhere; }
.trace-operation-head { display: flex; gap: 8px; max-width: 100%; text-align: left; }
.trace-operation-head > svg { flex-shrink: 0; stroke-width: 1.7; }
.trace-operation-head > span { min-width: 0; overflow-wrap: anywhere; }
.trace-heading :is(button, a):hover, .trace-operation-head:hover, .trace-operation-head[aria-expanded=true], .status-running .trace-operation-head { color: var(--gray-900); }
.trace-process :is(button, a):focus-visible { outline: 2px solid var(--gray-500); outline-offset: 3px; border-radius: 3px; }
.trace-chevron { transition: transform .15s; }
.trace-chevron.expanded { transform: rotate(90deg); }
.trace-operation-details { margin: 6px 0 8px 7px; padding: 3px 0 3px 16px; border-left: 1px solid var(--gray-200); overflow-wrap: anywhere; }
.trace-service { display: inline-flex; align-items: center; gap: 3px; color: var(--accent); text-decoration: none; }
.trace-service:hover { text-decoration: underline; }
.trace-caption { margin-bottom: 6px; }
.trace-operation-details b { font-size: 12px; font-weight: 500; }
.trace-operation-details pre { margin: 3px 0 8px; max-height: 220px; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; font: 12px/1.7 ui-monospace, SFMono-Regular, Consolas, monospace; color: var(--gray-800); }
.trace-operation-details p { margin: 0; }
.trace-error { display: flex; align-items: center; gap: 7px; }
.trace-error, .status-error .trace-operation-head { color: var(--color-error-700); }
.trace-caret { display: inline-block; width: 2px; height: 1em; margin-left: 3px; vertical-align: -.1em; background: currentColor; animation: blink 1s step-end infinite; }
.spin { animation: spin 1s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes blink { 50% { opacity: 0; } }
@media (prefers-reduced-motion: reduce) { .trace-chevron { transition: none; } .spin, .trace-caret { animation: none; } }
</style>
