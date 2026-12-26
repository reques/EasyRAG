<template>
  <section v-if="match" class="composer-picker" aria-label="插入上下文或命令" @mousedown.prevent>
    <header>
      <button v-if="base" type="button" @click="base = null"><ChevronLeft :size="14" />{{ base.name }}</button>
      <template v-else-if="match[1] === '@'">
        <button v-for="tab in ['知识库', '记忆']" :key="tab" type="button" :aria-pressed="mode === tab" @click="mode = tab">{{ tab }}</button>
      </template>
      <strong v-else>命令与技能</strong>
      <small>↑↓ 选择 · Enter 确认</small>
    </header>
    <p v-if="loading">正在读取…</p>
    <p v-else-if="error" role="alert">{{ error }}</p>
    <div v-else-if="items.length" ref="list" class="choices">
      <div v-for="(item, i) in items" :key="item.kind + item.id" :class="{ active: i === index }" @mousemove="index = i">
        <button type="button" @click="choose(item)">
          <component :is="icons[item.kind]" :size="15" />
          <span>{{ item.name }}</span>
        </button>
        <button v-if="item.kind === 'base' && !base" type="button" class="files" @click="selectBase(item)">选文件 <ChevronRight :size="13" /></button>
      </div>
    </div>
    <p v-else>没有匹配项</p>
  </section>
</template>

<script setup>
import { computed, nextTick, onDeactivated, ref, watch } from 'vue'
import { BookOpen, Brain, ChevronLeft, ChevronRight, FileText, Sparkles } from 'lucide-vue-next'
import api from '../api'

const props = defineProps({ skills: Array })
const emit = defineEmits(['choose'])
const match = ref(null), base = ref(null), mode = ref('知识库')
const index = ref(0), list = ref(null), records = ref([]), loading = ref(false), error = ref('')
const icons = { base: BookOpen, file: FileText, memory: Brain, skill: Sparkles, compact: Sparkles, research: Sparkles }
const basePrefix = ref('')
function selectBase(item) {
  basePrefix.value = match.value[2]
  base.value = item
}
const items = computed(() => {
  if (!match.value) return []
  const query = match.value[2].slice(base.value ? basePrefix.value.length : 0).toLowerCase()
  const choices = match.value[1] === '/' ? [
    { kind: 'research', id: 'research', name: '深度研究' },
    { kind: 'compact', id: 'compact', name: '/compact 压缩对话上下文' },
    ...props.skills.map(skill => ({ ...skill, kind: 'skill' })),
  ] : records.value
  return choices.filter(row => row.name.toLowerCase().includes(query))
})
watch([() => match.value?.[1], mode, base], async ([symbol, tab, kb], _, cleanup) => {
  const controller = new AbortController()
  cleanup(() => controller.abort())
  records.value = []
  error.value = ''
  loading.value = false
  if (symbol !== '@') return
  loading.value = true
  const path = kb ? '/knowledge/bases/' + encodeURIComponent(kb.id) + '/files'
    : tab === '记忆' ? '/memory/facts' : '/knowledge/bases'
  try {
    const data = await api.get(path, undefined, controller.signal)
    if (controller.signal.aborted) return
    records.value = kb ? data.filter(f => f.status === 'completed').map(f => ({ kind: 'file', id: f.id, name: f.filename, baseId: kb.id }))
      : tab === '记忆' ? data.map(f => ({ kind: 'memory', id: f.id, name: f.fact }))
        : data.map(b => ({ kind: 'base', id: b.id, name: b.name }))
  } catch {
    if (!controller.signal.aborted) error.value = '无法读取，请稍后重试。'
  } finally { if (!controller.signal.aborted) loading.value = false }
})
watch(items, () => { index.value = 0 })
function close() {
  match.value = null
  base.value = null
  mode.value = '知识库'
}
function update(el) {
  const token = el.value.slice(0, el.selectionStart).match(/(?:^|\s)([@/])([^\s@/]{0,48})$/)
  if (!token || token[0] === '/compact' || el.selectionStart !== el.selectionEnd) return close()
  if (token[1] !== '@' || !token[2].startsWith(basePrefix.value)) base.value = null
  match.value = token
}
function choose(item) {
  const length = match.value[2].length + 1
  close()
  emit('choose', item, length)
}
function keydown(event) {
  if (!match.value || event.isComposing || event.keyCode === 229) return
  const key = event.key
  if (['Control', 'Alt', 'Meta', 'Shift'].includes(key)) return
  if (key.length === 1 || key === 'Backspace' || key === 'Delete') return
  const current = items.value[index.value]
  if (key === 'Escape') close()
  else if (key === 'ArrowRight' && current?.kind === 'base') selectBase(current)
  else if (key === 'ArrowLeft' && base.value) base.value = null
  else if (key === 'Tab' && match.value[1] === '@' && !base.value) mode.value = mode.value === '知识库' ? '记忆' : '知识库'
  else if (current && ['ArrowDown', 'ArrowUp'].includes(key)) {
    index.value = (index.value + (key === 'ArrowUp' ? -1 : 1) + items.value.length) % items.value.length
    nextTick(() => list.value?.children[index.value]?.scrollIntoView({ block: 'nearest' }))
  } else if (key === 'Enter' && !event.shiftKey && !event.ctrlKey && !event.metaKey) {
    if (current) choose(current)
    else if (!loading.value) { close(); return }
  } else { close(); return }
  event.preventDefault()
  event.stopPropagation()
}
onDeactivated(close)
defineExpose({ update, keydown, close })
</script>

<style scoped>
.composer-picker { position: absolute; z-index: 12; bottom: calc(100% + 6px); left: 0; width: min(380px, 100%); padding: 7px; box-shadow: var(--shadow-deep); background: var(--raised); border: 1px solid var(--border); border-radius: 12px; animation: appear var(--motion-fast) var(--ease-out); }
.chat-input--center .composer-picker { bottom: auto; top: calc(100% + 6px); }
header, .choices > div, button { display: flex; align-items: center; gap: 6px; }
button { flex: 1; background: transparent; border: 0; padding: 8px; font-size: 13px; color: var(--foreground); min-width: 0; text-align: left; }
button span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
header { font-size: 12px; padding: 3px 6px 7px; border-bottom: 1px solid var(--border); }
header button, .files { flex: none; color: var(--gray-600); font-size: 12px; border-radius: 6px; padding: 5px; max-width: 55%; overflow-wrap: anywhere; }
small { margin-left: auto; color: var(--gray-500); }
.choices { max-height: min(27dvh, 240px); overflow-y: auto; overscroll-behavior: contain; }
.choices > div.active { background: var(--gray-50); border-radius: 7px; }
button[aria-pressed=true], button.files:hover { background: var(--accent-soft); color: var(--accent); }
button :deep(svg) { flex: none; color: var(--accent); }
p { font-size: 13px; color: var(--gray-500); padding: 12px; }
</style>
