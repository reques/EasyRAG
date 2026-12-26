<template>
  <component :is="inline ? 'section' : 'dialog'" ref="dialog" class="file-dialog" :class="{ inline, drawer }" aria-labelledby="knowledge-preview-title"
    @click.self="!inline && dismiss()" @cancel.prevent="dismiss">
    <div class="modal preview-modal kbw-preview-modal">
      <header class="preview-header kbw-preview-header">
        <FileText :size="19" />
        <div class="file-heading">
          <h3 id="knowledge-preview-title" :title="name">{{ name }}</h3>
          <p>{{ type.toUpperCase() }}<template v-if="count != null"> · {{ count.toLocaleString() }} 字符</template></p>
        </div>
        <button v-if="type === 'pdf'" class="pdf-toggle" type="button" :disabled="loading"
          @click="loadPreview(!textMode)">{{ textMode ? '查看原版' : '提取文本' }}</button>
        <button type="button" autofocus aria-label="关闭文件预览" title="关闭文件预览 (Esc)" @click="dismiss">
          <X :size="17" />
        </button>
      </header>
      <p v-if="fallback && !loading && !error" class="preview-note" role="status">原版暂时无法打开，已显示提取文本。</p>
      <details v-if="excerpt" class="evidence" :open="!range">
        <summary>{{ range ? '已定位引用片段' : '引用片段' }}{{ page ? ' · 第 ' + page + ' 页' : '' }}</summary>
        <p>{{ excerpt }}</p>
      </details>
      <div v-if="loading" class="preview-loading" role="status"><LoaderCircle :size="20" class="spin" /> 正在加载预览</div>
      <div v-else-if="error" class="preview-error" role="alert">{{ error }}</div>
      <div v-else-if="rawUrl && !textMode" class="preview-binary-wrap">
        <iframe v-if="type === 'pdf'" :src="pdfUrl" :title="name" class="preview-frame" />
        <img v-else :src="rawUrl" :alt="name" class="preview-image" />
      </div>
      <div v-else class="preview-text-wrap" tabindex="0">
        <pre class="preview-text" ref="documentText" @mouseup="selectText" @keyup="selectText" @touchend="selectText"><template v-if="range">{{ text.slice(0, range[0]) }}<mark ref="hit">{{ text.slice(...range) }}</mark>{{ text.slice(range[1]) }}</template><template v-else>{{ text || '（空文件）' }}</template></pre>
      </div>
      <footer v-if="!loading && !error">
        <span v-if="selection" role="status">已选 {{ selection.length }} 字</span>
        <button v-if="selection || excerpt" :disabled="disabled" @click="ask('quote')"><Quote :size="14" />引用</button>
        <button v-if="selection || excerpt" :disabled="disabled" @click="ask('explain')">解释</button>
        <button :disabled="disabled" @click="ask('summarize')">总结</button>
        <button class="primary" :disabled="disabled" @click="ask('ask')"><MessagesSquare :size="14" />提问</button>
      </footer>
    </div>
  </component>
</template>

<script setup>
import { computed, nextTick, onBeforeUnmount, onDeactivated, onMounted, ref } from 'vue'
import { excerptRange, quotePrompt } from '../utils/evidence.js'
import { Quote, MessagesSquare, FileText, LoaderCircle, X } from 'lucide-vue-next'
import api from '../api'

const props = defineProps({
  kbId: { type: String, required: true },
  fileId: { type: String, required: true },
  filename: String,
  fileType: String,
  charCount: Number,
  page: Number,
  inline: Boolean,
  drawer: Boolean,
  excerpt: String,
  disabled: Boolean,
})
const emit = defineEmits(['close', 'ask'])
const dialog = ref(null)
const name = ref(props.filename || '文件预览')
const type = ref((props.fileType || props.filename?.split('.').pop() || '').toLowerCase())
const count = ref(props.charCount)
const loading = ref(true)
const error = ref('')
const text = ref('')
const textMode = ref(false)
const fallback = ref(false)
const rawUrl = ref('')
const pdfUrl = computed(() => Number.isInteger(props.page) && props.page > 0
  ? rawUrl.value + '#page=' + props.page : rawUrl.value)
const controller = new AbortController()
const documentText = ref(null)
const hit = ref(null)
const selection = ref('')
const range = computed(() => rawUrl.value && !textMode.value ? null : excerptRange(text.value, props.excerpt))

function selectText() {
  const current = window.getSelection()
  selection.value = current?.rangeCount && documentText.value?.contains(current.getRangeAt(0).commonAncestorContainer)
    ? current.toString().trim() : ''
}
function ask(action) {
  const quote = selection.value || props.excerpt
  const prompt = action === 'ask' ? '' : quotePrompt(action, name.value, quote)
  emit('ask', { fileId: props.fileId, prompt })
}

function dismiss() {
  dialog.value?.close?.()
  emit('close')
}

onMounted(async () => {
  if (!props.inline) dialog.value.showModal()
  loadPreview(false)
})

async function loadPreview(asText) {
  textMode.value = asText
  fallback.value = false
  error.value = ''
  selection.value = ''
  loading.value = true
  const url = '/knowledge/bases/' + encodeURIComponent(props.kbId) + '/files/' + encodeURIComponent(props.fileId)
  const { signal } = controller
  try {
    if (!asText && ['pdf', 'png', 'jpg', 'jpeg', 'bmp', 'webp'].includes(type.value)) {
      if (rawUrl.value) return
      try {
        const { data } = await api.getBlob(url + '/raw', signal)
        if (signal.aborted) return
        if (type.value === 'pdf' && data.type !== 'application/pdf') throw new Error('文件类型不匹配')
        rawUrl.value = URL.createObjectURL(data)
        return
      } catch (err) {
        if (signal.aborted || type.value !== 'pdf' || [401, 403].includes(err.response?.status)) throw err
        textMode.value = true
        fallback.value = true
      }
    }
    if (!text.value) {
      const data = await api.get(url + '/preview', undefined, signal)
      name.value = data.filename || name.value
      type.value = data.file_type || type.value
      text.value = data.text_content || ''
      count.value ??= text.value.length
    }
  } catch (err) {
    if (!signal.aborted) {
      error.value = err.response?.status === 404
        ? '文件已移除、无权访问或暂无可预览内容。'
        : '文件预览加载失败，请关闭后重试。'
    }
  } finally {
    loading.value = false
    await nextTick()
    if (hit.value) {
      const scroller = documentText.value.parentElement
      scroller.scrollTop += hit.value.getBoundingClientRect().top - scroller.getBoundingClientRect().top - scroller.clientHeight / 3
    }
  }
}

// Both pages are kept alive. Never leave a modal over a different route.
onDeactivated(dismiss)
onBeforeUnmount(() => {
  controller.abort()
  dialog.value?.close?.()
  if (rawUrl.value) URL.revokeObjectURL(rawUrl.value)
})
</script>

<style scoped>
.file-dialog { margin: auto; padding: 0; border: 0; border-radius: var(--radius-lg); color: var(--gray-900); background: transparent; overflow: hidden; }
.file-dialog.drawer { margin:0 0 0 auto; max-width:100vw; max-height:100dvh; border-radius:0; box-shadow:var(--shadow-deep); }
.drawer .preview-modal { width:min(620px,100vw); height:100dvh; max-height:none; border-radius:0; }
@media (prefers-reduced-motion:no-preference) {
  .file-dialog.drawer[open] { animation:preview-in var(--motion-dialog) var(--ease-out); }
}
@keyframes preview-in { from { opacity:0; transform:translateX(24px); } }
.file-dialog::backdrop { background: rgb(0 0 0 / 35%); }
.kbw-preview-modal { width: min(980px, 92vw); height: min(760px, 88dvh); max-height: 88dvh; padding: 0; }
.kbw-preview-header { gap: 12px; min-height: 66px; padding: 12px 18px; border-bottom: 1px solid var(--gray-150); }
.file-heading { min-width: 0; flex: 1; }
.file-heading h3 { display: block; margin: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 14px; }
.file-heading p { margin: 3px 0 0; color: var(--gray-500); font-size: 11px; }
button { display: grid; place-items: center; width: 32px; height: 32px; border: none; border-radius: 8px; background: transparent; cursor: pointer; color: var(--gray-600); }
button:hover { background: var(--gray-50); color: var(--gray-900); }
.preview-note { padding: 8px 14px; font-size: 12px; color: var(--gray-600); background: var(--gray-50); }
.pdf-toggle { width: auto; padding: 0 8px; font-size: 12px; color: var(--accent); background: var(--accent-soft); }
.preview-loading { display: flex; align-items: center; justify-content: center; gap: 8px; flex: 1; }
.preview-text-wrap, .preview-binary-wrap { min-height: 0; overscroll-behavior: contain; background: var(--gray-10); }
.preview-text-wrap { padding: clamp(16px, 4vw, 34px); }
.preview-text { color: var(--gray-800); white-space: pre-wrap; overflow-wrap: anywhere; font: 13px/1.8 var(--font-mono); }
.preview-frame { min-height: 0; }
.inline { display: flex; margin: 0; min-height: 0; flex: 1; border-radius: 0; }
.inline .preview-modal { width: 100%; height: 100%; max-height: none; border: 0; border-radius: 0; box-shadow: none; }
.inline .preview-text-wrap { padding: 18px; }
.inline .preview-header { padding-inline: 12px; }
.inline .preview-text { font: 14px/1.9 var(--font-sans); }
mark { background: var(--accent-soft); color: var(--foreground); border-bottom: 2px solid var(--accent); }
.evidence { padding: 10px 14px; flex: none; background: var(--gray-25); font-size: 12px; border-bottom: 1px solid var(--border); }
.evidence summary { cursor: pointer; color: var(--accent); }
.evidence p { margin: 6px 0 0; white-space: pre-wrap; max-height: 16dvh; overflow: auto; overflow-wrap: anywhere; }
footer { padding: 10px; display: flex; align-items: center; justify-content: flex-end; gap: 5px; border-top: 1px solid var(--border); flex: none; flex-wrap: wrap; }
footer span { margin-right: auto; color: var(--gray-500); font-size: 11px; }
footer button { display: flex; gap: 4px; width: auto; padding: 0 8px; font-size: 12px; color: var(--foreground); background: var(--gray-50); }
footer button:hover { color: var(--accent); background: var(--accent-soft); }
footer button.primary { background: var(--foreground); color: var(--surface); }
footer button:disabled { opacity: .45; }
</style>
