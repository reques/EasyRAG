<template>
  <div v-bind="$attrs" class="message-text" v-html="html" @click="activate" @mouseover="showHint" @focusin="showHint"
    @mouseout="hint = null" @focusout="hint = null" @keydown.esc="hint = null"></div>
  <Teleport to="body">
    <div v-if="hint" class="citation-hint" role="tooltip" :style="position">
      <strong>{{ hint.title }}{{ hint.page_start ? ' · 第 ' + hint.page_start + ' 页' : '' }}</strong>
      <p v-if="hint.excerpt">{{ hint.excerpt }}</p>
    </div>
  </Teleport>
</template>

<script setup>
import { computed, onDeactivated, ref } from 'vue'
import { useEventListener } from '@vueuse/core'
import DOMPurify from 'dompurify'
import { marked } from 'marked'

defineOptions({ inheritAttrs: false })
const props = defineProps({ text: String, sources: Array })
const emit = defineEmits(['preview', 'sources'])
const hint = ref(null)
const position = ref({})
const references = computed(() => new Map((props.sources || []).filter(s => /^K\d+$/.test(s.citation)).map(s => [s.citation, s])))
const html = computed(() => {
  if (!props.text) return ''
  const body = DOMPurify.sanitize(marked.parse(props.text, { breaks: true, gfm: true }), {
    RETURN_DOM: true, USE_PROFILES: { html: true }, ALLOW_DATA_ATTR: false,
    FORBID_TAGS: ['button', 'form', 'input', 'select', 'textarea', 'style'],
    FORBID_ATTR: ['style', 'id', 'name'],
  })
  for (const link of body.querySelectorAll('a[href]')) {
    if (!/^https?:\/\//i.test(link.getAttribute('href'))) link.removeAttribute('href')
    else { link.target = '_blank'; link.rel = 'noopener noreferrer' }
  }
  if (references.value.size) {
    const walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT)
    const nodes = []
    while (walker.nextNode()) {
      const node = walker.currentNode
      if (node.data.includes('[K') && !node.parentElement.closest('code, pre, a')) nodes.push(node)
    }
    for (const node of nodes) {
      const fragment = document.createDocumentFragment()
      let offset = 0
      for (const match of node.data.matchAll(/\[(K\d+)\]/g)) {
        const source = references.value.get(match[1])
        if (!source) continue
        fragment.append(node.data.slice(offset, match.index))
        const button = document.createElement('button')
        button.type = 'button'
        button.dataset.cite = match[1]
        button.textContent = match[1]
        button.setAttribute('aria-label', '查看引用 ' + match[1] + ' ' + (source.title || ''))
        fragment.append(button)
        offset = match.index + match[0].length
      }
      if (offset) { fragment.append(node.data.slice(offset)); node.replaceWith(fragment) }
    }
  }
  return body.innerHTML
})

function activate({ target }) {
  const source = references.value.get(target.dataset.cite)
  if (!source) return
  hint.value = null
  if (source.file_id && source.knowledge_base_id) emit('preview', source)
  else emit('sources')
}
function showHint({ target }) {
  const source = references.value.get(target.dataset.cite)
  if (!source) return
  const rect = target.getBoundingClientRect()
  const width = Math.min(innerWidth - 24, 320)
  position.value = {
    width: width + 'px',
    left: Math.max(12, Math.min(innerWidth - width - 12, rect.left - 16)) + 'px',
    ...(rect.top > 175 ? { bottom: innerHeight - rect.top + 8 + 'px' } : { top: rect.bottom + 8 + 'px' }),
  }
  hint.value = source
}
useEventListener(() => hint.value ? window : null, 'scroll', () => { hint.value = null }, true)
onDeactivated(() => { hint.value = null })
</script>

<style scoped>
.message-text :deep(button[data-cite]) {
  display: inline-flex; align-items: center; vertical-align: .12em; padding: 1px 5px; margin-inline: 2px;
  background: var(--accent-soft); color: var(--accent); border: 0; border-radius: 5px; font: 600 11px/1.5 var(--font-sans);
}
.message-text :deep(button[data-cite]:hover) { background: var(--accent); color: var(--surface); }
.citation-hint {
  position: fixed; z-index: 115; padding: 12px 14px; border-radius: var(--radius-lg); pointer-events: none;
  background: var(--raised); color: var(--foreground); font-size: 13px; border: 1px solid var(--border);
  box-shadow: var(--shadow-deep); animation: appear var(--motion-fast) var(--ease-out);
}
.citation-hint strong { display: block; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.citation-hint p { margin-top: 5px; color: var(--gray-600); overflow-wrap: anywhere; display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 5; overflow: hidden; }
</style>
