<template>
  <dialog ref="dialog" aria-label="快速切换" @click.self="close" @keydown.esc.stop @close="visible = false">
    <div class="switch-body">
      <div class="switch-input">
        <Search :size="19" />
        <input
          v-model="query"
          autofocus
          role="combobox"
          aria-label="搜索页面、工作区或会话"
          aria-expanded="true"
          aria-controls="switch-results"
          :aria-activedescendant="results.length ? 'switch-option-' + active : undefined"
          placeholder="搜索页面、工作区或会话…"
          @keydown="navigate"
        />
        <button type="button" aria-label="关闭" @click="close"><X :size="16" /></button>
      </div>
      <div id="switch-results" ref="list" role="listbox" aria-label="搜索结果">
        <template v-for="(item, index) in results" :key="item.key">
          <div v-if="item.group !== results[index - 1]?.group" class="switch-group" role="presentation">{{ item.group }}</div>
          <div
            :id="'switch-option-' + index"
            class="switch-option"
            role="option"
            :aria-selected="index === active"
            @pointermove="active = index"
            @click="choose(item)"
          >
            <component :is="item.icon" :size="17" />
            <span>{{ item.label }}</span>
            <small v-if="item.detail">{{ item.detail }}</small>
            <CornerDownLeft v-if="index === active" :size="14" />
          </div>
        </template>
        <p v-if="!results.length" role="status">没有匹配的页面、工作区或会话</p>
      </div>
      <footer><kbd>↑</kbd><kbd>↓</kbd> 选择 <kbd>Enter</kbd> 打开 <kbd>Esc</kbd> 关闭</footer>
    </div>
  </dialog>
</template>

<script setup>
import { computed, nextTick, ref, watch } from 'vue'
import { CornerDownLeft, Folder, MessageSquare, Plus, Search, X } from 'lucide-vue-next'
import { useChatStore } from '../stores/chat'

const props = defineProps({ pages: { type: Array, required: true } })
const emit = defineEmits(['page', 'chat', 'create'])
const store = useChatStore()
const dialog = ref(null)
const list = ref(null)
const visible = ref(false)
const query = ref('')
const active = ref(0)
const results = computed(() => {
  if (!visible.value) return []
  const term = query.value.trim().toLowerCase()
  const matches = (...values) => values.some(value => String(value ?? '').toLowerCase().includes(term))
  const found = []
  if (matches('新建会话', 'new')) found.push({ key: 'new', label: '新建会话', icon: Plus, group: '快捷操作', action: 'create' })
  for (const page of props.pages) {
    if (matches(page.label, page.path, page.title)) {
      found.push({ ...page, key: page.path, group: '页面', action: 'page', value: page.path })
    }
  }
  const names = new Map(store.workspaces.map(w => [w.id, w.name]))
  if (term) {
    for (const workspace of store.workspaces) {
      if (matches(workspace.name)) found.push({
        key: 'workspace-' + workspace.id, icon: Folder, group: '工作区', action: 'create',
        value: workspace.id, label: workspace.name, detail: '在此新建会话',
      })
    }
  }
  for (const chat of store.conversations) {
    const workspace = names.get(chat.workspace_id)
    if (chat.has_messages === false || chat.archived_at || !matches(chat.title || '新对话', workspace, chat.id)) continue
    found.push({
      key: chat.id, label: chat.title || '新对话', icon: MessageSquare,
      group: term ? '会话' : '最近会话', detail: workspace, action: 'chat', value: chat.id,
    })
    if (!term && found.length >= 12) break
  }
  return found
})

watch(results, () => {
  active.value = 0
  if (list.value) list.value.scrollTop = 0
})

function open() {
  query.value = ''
  active.value = 0
  visible.value = true
  dialog.value.showModal()
  list.value.scrollTop = 0
}
function close() {
  dialog.value.close()
}
function choose(item) {
  if (!item) return
  close()
  emit(item.action, item.value)
}
async function navigate(event) {
  if (event.isComposing || !results.value.length) return
  if (event.key === 'Enter') {
    event.preventDefault()
    choose(results.value[active.value])
    return
  }
  if (!['ArrowUp', 'ArrowDown'].includes(event.key)) return
  event.preventDefault()
  const count = results.value.length
  active.value = (active.value + (event.key === 'ArrowUp' ? -1 : 1) + count) % count
  await nextTick()
  list.value.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: 'nearest' })
}
defineExpose({ open, close })
</script>

<style scoped>
dialog {
  background: var(--gray-10);
  width: min(560px, calc(100vw - 28px));
  max-width: none;
  max-height: 76dvh;
  margin: min(15vh, 140px) auto 0;
  border: 1px solid var(--gray-150);
  border-radius: 14px;
  box-shadow: 0 18px 68px rgb(20 23 34 / 17%), 0 4px 12px var(--shadow-1);
  color: var(--gray-950);
}
dialog[open] { animation: appear .16s var(--ease-out); }
dialog::backdrop { background: rgb(22 24 36 / 22%); backdrop-filter: blur(2px); }
.switch-body { display: flex; flex-direction: column; max-height: 75dvh; }
.switch-input, .switch-option, footer { display: flex; align-items: center; gap: 10px; }
.switch-input { height: 58px; padding: 0 16px; border-bottom: 1px solid var(--gray-150); color: var(--gray-600); flex: none; }
.switch-input input { flex: 1; font-size: 16px; min-width: 0; outline: none; border: 0; }
.switch-input button { display: grid; place-items: center; width: 28px; height: 28px; background: none; color: inherit; border: 0; border-radius: 6px; }
.switch-input button:hover { background: var(--gray-50); }
#switch-results { min-height: 0; overflow-y: auto; padding: 6px 8px 10px; scroll-padding: 6px; }
.switch-group { padding: 10px 10px 5px; font-size: 12px; color: var(--gray-500); }
.switch-option { padding: 9px 11px; border-radius: 7px; cursor: pointer; }
.switch-option svg { flex: none; color: var(--gray-600); }
.switch-option span, small { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.switch-option span { flex: 1; }
.switch-option[aria-selected=true] { background: var(--accent-soft); }
.switch-option[aria-selected=true] svg { color: var(--accent); }
small { color: var(--gray-600); max-width: 36%; }
p { padding: 40px 0; color: var(--gray-500); text-align: center; }
footer { padding: 11px 16px; border-top: 1px solid var(--gray-150); font-size: 12px; color: var(--gray-600); gap: 5px; }
kbd { padding: 0 5px; border: 1px solid var(--gray-150); border-radius: 4px; font: 11px/19px var(--font-sans); }
kbd:nth-child(n+3) { margin-left: 8px; }
@media (max-width: 760px) {
  dialog { margin-top: 6dvh; }
  footer { display: none; }
  .switch-option { min-height: 44px; }
}
</style>
