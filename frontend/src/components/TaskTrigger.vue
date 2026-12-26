<template>
  <button type="button" class="task-trigger" :class="{ busy: running.length }" title="任务中心"
    :aria-label="'任务中心，' + running.length + ' 项进行中'" @click="open = true">
    <LoaderCircle v-if="running.length" class="spin" :size="16" /><ListChecks v-else :size="17" />
    <span v-if="running.length">{{ running.length }}</span>
    <i v-else-if="jobs.some(j => j.state === 'failed')" />
  </button>
</template>
<script setup>
import { ListChecks, LoaderCircle } from 'lucide-vue-next'
import { useTaskCenter } from '../composables/useTaskCenter'
const { jobs, open, running } = useTaskCenter()
</script>
<style scoped>
.task-trigger { position:relative; display:inline-flex; align-items:center; justify-content:center; gap:5px; min-width:32px; height:32px; padding:0 7px; color:var(--gray-600); background:none; border:none; border-radius:8px; font-size:12px; }
.task-trigger:hover, .busy { background:var(--accent-soft); color:var(--accent); }
.spin { animation:progress-spin 1.2s linear infinite; }
@keyframes progress-spin { to { transform:rotate(360deg); } }
i { position:absolute; top:4px; right:3px; width:6px; height:6px; border-radius:50%; background:var(--color-error-600); }
</style>
