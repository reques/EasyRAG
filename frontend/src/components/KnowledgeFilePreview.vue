<template>
  <dialog ref="dialog" class="file-dialog" aria-labelledby="knowledge-preview-title"
    @click.self="dismiss" @cancel.prevent="dismiss">
    <div class="modal preview-modal kbw-preview-modal">
      <header class="preview-header kbw-preview-header">
        <FileText :size="19" />
        <div class="file-heading">
          <h3 id="knowledge-preview-title" :title="name">{{ name }}</h3>
          <p>{{ type.toUpperCase() }}<template v-if="count != null"> · {{ count.toLocaleString() }} 字符</template></p>
        </div>
        <button type="button" autofocus aria-label="关闭文件预览" title="关闭文件预览 (Esc)" @click="dismiss">
          <X :size="17" />
        </button>
      </header>
      <div v-if="loading" class="preview-loading" role="status"><LoaderCircle :size="20" class="spin" /> 正在加载预览</div>
      <div v-else-if="error" class="preview-error" role="alert">{{ error }}</div>
      <div v-else-if="rawUrl" class="preview-binary-wrap">
        <iframe v-if="type === 'pdf'" :src="pdfUrl" :title="name" class="preview-frame" />
        <img v-else :src="rawUrl" :alt="name" class="preview-image" />
      </div>
      <div v-else class="preview-text-wrap" tabindex="0">
        <pre class="preview-text">{{ text || '（空文件）' }}</pre>
      </div>
    </div>
  </dialog>
</template>

<script setup>
import { computed, onBeforeUnmount, onDeactivated, onMounted, ref } from 'vue'
import { FileText, LoaderCircle, X } from 'lucide-vue-next'
import api from '../api'

const props = defineProps({
  kbId: { type: String, required: true },
  fileId: { type: String, required: true },
  filename: String,
  fileType: String,
  charCount: Number,
  page: Number,
})
const emit = defineEmits(['close'])
const dialog = ref(null)
const name = ref(props.filename || '文件预览')
const type = ref((props.fileType || props.filename?.split('.').pop() || '').toLowerCase())
const count = ref(props.charCount)
const loading = ref(true)
const error = ref('')
const text = ref('')
const rawUrl = ref('')
const pdfUrl = computed(() => Number.isInteger(props.page) && props.page > 0
  ? rawUrl.value + '#page=' + props.page : rawUrl.value)
const controller = new AbortController()

function dismiss() {
  dialog.value?.close()
  emit('close')
}

onMounted(async () => {
  dialog.value.showModal()
  const url = '/knowledge/bases/' + encodeURIComponent(props.kbId) + '/files/' + encodeURIComponent(props.fileId)
  const { signal } = controller
  try {
    if (['pdf', 'png', 'jpg', 'jpeg', 'bmp', 'webp'].includes(type.value)) {
      const { data } = await api.getBlob(url + '/raw', signal)
      if (signal.aborted) return
      if (type.value === 'pdf' && data.type !== 'application/pdf') throw new Error('文件类型不匹配')
      rawUrl.value = URL.createObjectURL(data)
    } else {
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
  }
})

// Both pages are kept alive. Never leave a modal over a different route.
onDeactivated(dismiss)
onBeforeUnmount(() => {
  controller.abort()
  dialog.value?.close()
  if (rawUrl.value) URL.revokeObjectURL(rawUrl.value)
})
</script>

<style scoped>
.file-dialog { margin: auto; padding: 0; border: 0; border-radius: var(--radius-lg); color: var(--gray-900); background: transparent; overflow: hidden; }
.file-dialog::backdrop { background: rgb(0 0 0 / 35%); }
.kbw-preview-modal { width: min(980px, 92vw); height: min(760px, 88dvh); max-height: 88dvh; padding: 0; }
.kbw-preview-header { gap: 12px; min-height: 66px; padding: 12px 18px; border-bottom: 1px solid var(--gray-150); }
.file-heading { min-width: 0; flex: 1; }
.file-heading h3 { display: block; margin: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 14px; }
.file-heading p { margin: 3px 0 0; color: var(--gray-500); font-size: 11px; }
button { display: grid; place-items: center; width: 32px; height: 32px; border: none; border-radius: 8px; background: transparent; cursor: pointer; color: var(--gray-600); }
button:hover { background: var(--gray-50); color: var(--gray-900); }
.preview-loading { display: flex; align-items: center; justify-content: center; gap: 8px; flex: 1; }
.preview-text-wrap, .preview-binary-wrap { min-height: 0; overscroll-behavior: contain; background: var(--gray-10); }
.preview-text-wrap { padding: clamp(16px, 4vw, 34px); }
.preview-text { color: var(--gray-800); white-space: pre-wrap; overflow-wrap: anywhere; font: 13px/1.8 var(--font-mono); }
.preview-frame { min-height: 0; }
</style>
