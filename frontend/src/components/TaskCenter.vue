<template>
  <BaseDialog title="任务中心" :icon="ListChecks" class="job-center" @cancel="open = false">
    <template #description>后台任务会在切换页面后继续执行</template>
    <nav aria-label="筛选任务">
      <button v-for="tab in tabs" :key="tab.id" :aria-pressed="filter === tab.id" @click="filter = tab.id">
        {{ tab.label }} <small>{{ tab.count }}</small>
      </button>
    </nav>
    <TransitionGroup name="job" tag="div" class="job-list">
      <article v-for="job in visible" :key="job.id" :class="job.state">
        <component :is="icons[job.kind]" :size="18" />
        <button class="job-body" @click="visit(job)">
          <strong>{{ job.title }}</strong>
          <span>{{ job.message }} <b v-if="job.progress != null">{{ job.progress }}%</b></span>
          <progress v-if="job.state === 'running'" max="100" :value="job.progress ?? undefined" :aria-label="job.title" />
        </button>
        <button v-if="job.state === 'failed' && job.retry" class="retry" @click="job.retry()">重试</button>
        <CheckCircle2 v-else-if="job.state === 'done'" :size="15" />
        <CircleAlert v-else-if="job.state === 'failed'" :size="15" />
        <ChevronRight :size="14" />
      </article>
      <p key="empty" v-if="!visible.length" role="status">{{ jobs.length ? '当前筛选下没有任务' : '在知识库中上传文件、构建图谱或发起评测后，可在这里查看进度。' }}</p>
    </TransitionGroup>
    <template #actions>
      <button class="clear" :disabled="jobs.length === running.length" @click="clear(); filter = 'all'">清除已结束记录</button>
    </template>
  </BaseDialog>
</template>

<script setup>
import { computed, ref } from 'vue'
import { useRouter } from 'vue-router'
import { Bot, ChartColumn, CheckCircle2, ChevronRight, CircleAlert, FileText, ListChecks, Network } from 'lucide-vue-next'
import BaseDialog from './ui/BaseDialog.vue'
import { useTaskCenter } from '../composables/useTaskCenter'

const { jobs, running, open, clear } = useTaskCenter()
const router = useRouter()
const icons = { agent: Bot, file: FileText, graph: Network, evaluation: ChartColumn }
const filter = ref('all')
const tabs = computed(() => [
  { id: 'all', label: '全部', count: jobs.value.length },
  { id: 'running', label: '进行中', count: running.value.length },
  { id: 'failed', label: '失败', count: jobs.value.filter(j => j.state === 'failed').length },
])
const visible = computed(() => filter.value === 'all'
  ? [...running.value, ...jobs.value.filter(j => j.state !== 'running')]
  : jobs.value.filter(j => j.state === filter.value))
function visit(job) {
  open.value = false
  const { session, kb, tab } = job.target
  if (session) router.push({ path: '/', query: { session } })
  else router.push({ path: '/knowledge', query: { kb, tab, file: job.kind === 'file' && job.state === 'done' ? job.remoteId : undefined } })
}
</script>

<style scoped>
nav, article, button { display:flex; align-items:center; gap:8px; }
nav { padding-bottom:10px; border-bottom:1px solid var(--border); }
button { color:var(--gray-600); border:0; background:none; font-size:13px; padding:6px 8px; border-radius:7px; }
button:hover, button[aria-pressed=true] { color:var(--accent); background:var(--accent-soft); }
button:disabled { opacity:.45; }
.job-enter-active, .job-move { transition:opacity var(--motion-fast), transform var(--motion-dialog) var(--ease-out); }
.job-enter-from { opacity:0; transform:translateY(4px); }
@media (max-width:420px) {
  nav { gap:2px; }
  nav button { gap:4px; padding-inline:5px; }
}
.job-list { max-height:50dvh; overflow:auto; }
article { padding:12px 4px; gap:10px; color:var(--gray-500); border-bottom:1px solid var(--border); }
article:last-child { border:0; }
article > svg { flex:none; }
.job-body { min-width:0; flex:1; display:grid; text-align:left; gap:5px; padding:4px; }
strong { overflow:hidden; white-space:nowrap; text-overflow:ellipsis; color:var(--foreground); font-weight:550; }
span { font-size:12px; overflow-wrap:anywhere; }
b { float:right; font-variant-numeric:tabular-nums; }
progress { width:100%; height:5px; accent-color:var(--accent); }
.running, .retry { color:var(--accent); }
.failed, .failed span { color:var(--color-error-700); }
.done { color:var(--color-success-700); }
p { margin:32px 18px; color:var(--gray-500); font-size:13px; text-align:center; line-height:1.8; }
</style>
