<template>
  <div class="kb-scope" ref="root" @keydown.esc="close">
    <button type="button" class="trigger" :class="{ chosen: scope.mode !== 'auto' }"
      :aria-expanded="open" :disabled="disabled" :title="'检索范围 · ' + label"
      :aria-label="'检索范围 · ' + label" @click="toggle">
      <BookOpen :size="15" /><span>{{ label }}</span><ChevronDown :size="12" />
    </button>
    <button v-if="scope.mode === 'selected'" type="button" class="clear" aria-label="恢复自动检索" title="恢复自动检索"
      :disabled="disabled" @click="scope = { mode: 'auto' }; close()"><X :size="13" /></button>
    <section v-if="open" aria-label="知识库检索范围">
      <header>检索范围<button type="button" aria-label="关闭" @click="close"><X :size="14" /></button></header>
      <label>知识库
        <select :value="scope.base_id || scope.mode" :disabled="disabled" @change="selectBase">
          <option value="auto">自动判断</option>
          <option value="all">全部知识库</option>
          <option value="off">不使用知识库</option>
          <optgroup label="指定知识库">
            <option v-for="kb in bases" :key="kb.id" :value="kb.id">{{ kb.name }}</option>
          </optgroup>
        </select>
      </label>
      <label v-if="scope.mode === 'selected'">文件
        <select :value="scope.file_id || ''" :disabled="disabled || loading"
          @change="scope = { ...scope, file_id: $event.target.value || null }">
          <option value="">全部文件</option>
          <option v-if="scope.file_id && !files.some(file => file.id === scope.file_id)" :value="scope.file_id" disabled>{{ loading ? '读取中…' : '文件不可用' }}</option>
          <option v-for="file in files" :disabled="file.status !== 'completed'" :key="file.id" :value="file.id">{{ file.filename }}</option>
        </select>
      </label>
      <p v-if="error" role="alert">{{ error }}</p>
      <p v-else>{{ loading ? '正在读取目录…' : hints[scope.mode] }}</p>
    </section>
  </div>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import { onClickOutside } from '@vueuse/core'
import { BookOpen, ChevronDown, X } from 'lucide-vue-next'
import api from '../api'

const scope = defineModel({ type: Object, required: true })
defineProps({ disabled: Boolean })
const root = ref(null), open = ref(false), loading = ref(false)
const bases = ref([]), files = ref([]), error = ref('')
const hints = {
  auto: '涉及内部资料时自动检索。',
  all: '每次提问先检索所有可访问的知识库。',
  off: '本轮不检索知识库，已有对话历史仍会保留。',
  selected: '每次提问先检索选定范围，回答下方可查看原文。',
}
const label = computed(() => {
  const { base_id, file_id, mode } = scope.value
  if (file_id) return files.value.find(f => f.id === file_id)?.filename || '指定文件'
  if (base_id) return bases.value.find(k => k.id === base_id)?.name || '指定知识库'
  return { auto: '知识库', all: '全部知识库', off: '已关闭' }[mode]
})
const close = () => { open.value = false }
onClickOutside(root, close)
function selectBase(event) {
  const id = event.target.value
  scope.value = ['auto','off','all'].includes(id) ? { mode: id } : { mode: 'selected', base_id: id }
}
function toggle() { open.value = !open.value }

watch([() => scope.value.base_id, open], async ([id, visible], previous, onCleanup) => {
  let current = true
  onCleanup(() => { current = false })
  if (id !== previous?.[0]) files.value = []
  if (!visible && !id) { loading.value = false; return }
  loading.value = true
  error.value = ''
  try {
    const [kb, docs] = await Promise.all([
      api.get('/knowledge/bases'),
      id ? api.get('/knowledge/bases/' + encodeURIComponent(id) + '/files') : [],
    ])
    if (current) {
      bases.value = kb
      files.value = docs
    }
  } catch {
    if (current) error.value = '无法读取目录，请重新选择或稍后再试。'
  } finally {
    if (current) loading.value = false
  }
}, { immediate: true })
</script>

<style scoped>
.kb-scope { display: inline-flex; position: relative; }
button { background: transparent; border: none; cursor: pointer; display: inline-flex; align-items: center; color: var(--gray-600); }
.trigger { gap: 5px; border-radius: 8px; padding: 0 7px; height: 30px; font-size: 12px; }
.trigger:hover { background: var(--gray-50); }
.trigger.chosen { color: var(--accent); background: var(--accent-soft); }
.trigger span { max-width: 100px; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.clear { padding-inline: 4px; border-radius: 6px; color: var(--accent); }
.clear:hover { background: var(--gray-50); }
section { position: absolute; bottom: calc(100% + 10px); left: 0; width: min(292px, 76vw); z-index: 30;
  display: grid; gap: 12px; padding: 15px; border: 1px solid var(--gray-150); background: var(--raised);
  box-shadow: 0 8px 32px #0002; border-radius: 14px; color: var(--gray-800); }
header { display: flex; justify-content: space-between; font-weight: 600; font-size: 14px; }
label { min-width: 0; display: grid; gap: 6px; font-size: 12px; }
select { width: 100%; min-width: 0; padding: 7px; font-size: 13px; border: 1px solid var(--gray-150);
  background: var(--gray-0); color: inherit; border-radius: 7px; }
p { color: var(--gray-600); font-size: 12px; line-height: 1.6; margin: 0; }
@media (max-width: 980px) { .trigger span, .trigger svg:last-child { display:none; } }
</style>
