<template>
  <section class="library" aria-label="文件管理">
    <div class="file-summary">
      <div class="kbw-heading-actions">
        <BaseButton variant="primary" class="kb-fill" @click="emit('upload')" title="上传文件">
          <Upload :size="15" /> 上传
        </BaseButton>
      </div>
      <div class="metrics" aria-label="知识库统计">
        <span><FileText /> {{ number(files.length) }} <small>文件</small></span>
        <span><CircleCheck /> {{ number(totals.done) }} <small>已入库</small></span>
        <span><Database /> {{ number(totals.chunks) }} <small>分块</small></span>
        <span :title="number(totals.chars) + ' 字符'"><Hash /> {{ compact(totals.chars) }} <small>字符</small></span>
      </div>
    </div>
    <div v-if="success" role="status" class="success">{{ success }}</div>
    <div class="file-card">
      <div class="file-toolbar">
        <div class="file-heading">
          <h2>全部文件</h2>
          <span v-if="filtered" aria-live="polite">{{ rows.length }} / {{ files.length }}</span>
        </div>
        <div class="kbw-file-filters">
          <button v-if="filtered" title="清除筛选" aria-label="清除筛选" @click="resetFilters"><X /></button>
          <button v-if="selecting" :disabled="!selected.length" class="with-label copy-names" title="复制文件名" aria-label="复制文件名" @click="copyNames">
            <Copy /><span>复制文件名</span>({{ selected.length }})
          </button>
          <button v-else class="with-label map" aria-label="思维导图" title="思维导图" @click="emit('map')">
            <MapIcon /><span>思维导图</span>
          </button>
          <label class="file-search">
            <Search />
            <input v-model="query" type="search" placeholder="搜索文件" aria-label="搜索文件名或 ID" />
          </label>
          <label class="status-filter" :class="{ applied: status }" :title="status ? labels[status] : '筛选状态'">
            <Filter />
            <select v-model="status" aria-label="筛选索引状态">
              <option value="">全部状态</option>
              <option v-for="(label, key) in labels" :key="key" :value="key">{{ label }}</option>
            </select>
          </label>
          <button title="批量选择" aria-label="批量选择" :aria-pressed="selecting" :disabled="!files.length" @click="toggleSelection"><SquareCheck /></button>
          <button title="刷新" aria-label="刷新" :disabled="loading" @click="emit('refresh')"><RefreshCw :class="{ spin: loading }" /></button>
          <button title="更多操作" aria-haspopup="dialog" aria-label="更多操作" @click="openMenu($event)"><Ellipsis /></button>
        </div>
      </div>

      <div v-if="loading" class="kbw-table-state" role="status"><LoaderCircle class="spin" />正在读取文件列表</div>
      <div v-else-if="error" class="kbw-table-state" role="alert">
        <CircleAlert />{{ error }}<button @click="emit('refresh')">重新加载</button>
      </div>
      <div v-else-if="!files.length" class="kbw-table-state">
        <FileUp :size="28" />
        <strong>知识库中还没有文件</strong>
        <span>支持 TXT、Markdown、PDF、DOCX 和常见图片格式。</span>
        <button class="kb-fill" @click="emit('upload')"><Upload :size="15" /> 上传第一个文件</button>
      </div>
      <div v-else-if="!rows.length" class="kbw-table-state">
        <SearchX /><strong>没有匹配的文件</strong>
        <button @click="resetFilters">清除筛选</button>
      </div>
      <div v-else class="table-scroll" ref="scrollBox" @scroll="onScroll">
        <table class="kbw-file-table" aria-label="知识库文件">
          <thead>
            <tr>
              <th v-if="selecting" class="check"><input type="checkbox" aria-label="选择全部可见文件" :checked="allSelected"
                :indeterminate="!!selected.length && !allSelected" @change="selectAll($event.target.checked)" /></th>
              <th v-for="col in columns" :key="col.key" :class="col.key"
                :aria-sort="sortKey === col.key ? direction : undefined" scope="col">
                <button v-if="col.sort" :title="'按' + col.name + '排序'" @click="sortBy(col.key)">
                  {{ col.name }}
                  <component :is="sortKey !== col.key ? ChevronsUpDown : direction === 'ascending' ? ArrowUp : ArrowDown" :size="14" />
                </button>
                <template v-else>{{ col.name }}</template>
              </th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="file in rows" :key="file.id" :class="{ chosen: selected.includes(file.id) }">
              <td v-if="selecting" class="check">
                <input type="checkbox" v-model="selected" :value="file.id" :aria-label="'选择 ' + file.filename" />
              </td>
              <td class="filename">
                <button class="file-link" :disabled="file.status !== 'completed'"
                  :title="file.filename + (file.status === 'completed' ? ' · 预览文件' : ' · 索引完成后可预览')"
                  @click="emit('preview', file)">
                  <span class="file-icon" :data-ext="fileExtension(file)" aria-hidden="true">
                    <svg viewBox="0 0 18 21" fill="currentColor">
                      <path d="M2 0h9l7 7v12a2 2 0 0 1-2 2H2a2 2 0 0 1-2-2V2a2 2 0 0 1 2-2Z"/>
                      <path d="M11 0v5a2 2 0 0 0 2 2h5" fill="white" fill-opacity=".4"/>
                    </svg>
                    <span>{{ fileMark(file) }}</span>
                  </span>
                  <span>{{ file.filename }}</span>
                </button>
              </td>
              <td class="char_count" :title="number(file.char_count) + ' 字符 · ' + number(file.chunk_count) + ' 分块'">
                {{ compact(file.char_count) }} 字符
              </td>
              <td class="parser" :title="parserDetails(file)">
                <span v-if="file.parser_name" class="parser-symbol" :class="{ mineru: file.parser_name === 'mineru' }">
                  <component :is="file.parser_name === 'mineru' ? ScanText : Cpu" :size="13" />
                </span>
                {{ parserLabel(file) }}
              </td>
              <td class="status" :title="file.progress_message || file.error_message || labels[file.status]">
                <div class="status-label">
                  <CircleCheck v-if="file.status === 'completed'" class="done" />
                  <LoaderCircle v-else-if="file.status === 'processing'" class="spin" />
                  <CircleAlert v-else-if="file.status === 'failed'" class="failed" />
                  <Clock3 v-else />
                  {{ labels[file.status] || file.status || '未知' }}
                  <span v-if="file.status === 'processing'">{{ file.progress || 0 }}%</span>
                </div>
                <small v-if="file.status === 'processing'">{{ file.progress_message || stageLabel(file.processing_stage) }}</small>
              </td>
              <td class="created_at"><time :datetime="file.created_at" :title="file.created_at">
                  <span class="full-time">{{ stamp(file.created_at) }}</span>
                  <span class="short-time">{{ stamp(file.created_at, true) }}</span>
                </time></td>
              <td class="action">
                <button :aria-label="file.filename + ' 的操作'" title="文件操作" aria-haspopup="dialog" @click="openMenu($event, file)">
                  <LoaderCircle v-if="reindexing.includes(file.id)" class="spin" /><Ellipsis v-else />
                </button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
    <div ref="menu" popover="auto" role="dialog" aria-label="文件选项" class="file-menu" @click="closeOnAction">
      <template v-if="target">
        <div class="file-details">
          <strong>{{ target.filename }}</strong>
          <span>{{ number(target.char_count) }} 字符 · {{ number(target.chunk_count) }} 分块</span>
          <span>{{ parserDetails(target) }}</span>
          <span v-if="target.error_message" class="failed">{{ target.error_message }}</span>
        </div>
        <button :disabled="target.status !== 'completed'" @click="emit('preview', target)"><Eye />预览文件</button>
        <button :disabled="target.status !== 'completed'" @click="emit('ask', target)"><MessagesSquare />基于此文件提问</button>
        <button @click="copyText(target.id, '文件 ID')"><Copy />复制文件 ID</button>
        <button :disabled="reindexing.includes(target.id)" @click="emit('reindex', target)"><RefreshCw />重新索引</button>
        <button class="danger" @click="emit('remove', target)"><Trash2 />删除文件</button>
      </template>
      <template v-else>
        <button @click="resetView"><ListRestart />重置排序和筛选</button>
        <button class="danger" :disabled="loading || !files.length || filtered || selecting"
          :title="filtered || selecting ? '先清除筛选并退出选择模式' : undefined" @click="emit('remove-all')">
          <Trash2 />删除全部文件
        </button>
      </template>
    </div>
  </section>
</template>

<script setup>
import BaseButton from './ui/BaseButton.vue'
import { computed, nextTick, onDeactivated, ref, watch } from 'vue'
import { useEventListener } from '@vueuse/core'
import {
  ArrowDown, ArrowUp, ChevronsUpDown, CircleAlert, CircleCheck, Clock3, Copy, Cpu,
  MessagesSquare, Database, Ellipsis, Eye, FileText, FileUp, Filter, Hash, ListRestart, LoaderCircle,
  Map as MapIcon, RefreshCw, ScanText, Search, SearchX, SquareCheck, Trash2, Upload, X,
} from 'lucide-vue-next'
import { fileExtension, filterFiles, parserDetails, parserLabel, stageLabel } from '../utils/kb-files.js'

const props = defineProps({
  files: { type: Array, required: true },
  loading: Boolean,
  reindexing: { type: Array, required: true },
  success: String,
  error: String,
})
const emit = defineEmits(['upload', 'refresh', 'map', 'preview', 'ask', 'reindex', 'remove', 'remove-all', 'notice'])
const columns = [
  { key: 'filename', name: '文件名', sort: true },
  { key: 'char_count', name: '内容量', sort: true },
  { key: 'parser', name: '解析器' },
  { key: 'status', name: '状态', sort: true },
  { key: 'created_at', name: '时间', sort: true },
  { key: 'action', name: '操作' },
]
const labels = { completed: '已入库', pending: '等待中', processing: '处理中', failed: '失败' }
const query = ref('')
const status = ref('')
const sortKey = ref('')
const direction = ref('ascending')
const selecting = ref(false)
const selected = ref([])
const scrollBox = ref(null)
let openedAt = 0
const menu = ref(null)
const target = ref(null)
const filtered = computed(() => !!(status.value || query.value.trim()))
const rows = computed(() => filterFiles(props.files, query.value, status.value, sortKey.value, direction.value))
const allSelected = computed(() => rows.value.length > 0 && selected.value.length === rows.value.length)
const totals = computed(() => props.files.reduce((acc, file) => {
  if (file.status === 'completed') acc.done++
  acc.chunks += Number(file.chunk_count || 0)
  acc.chars += Number(file.char_count || 0)
  return acc
}, { done: 0, chunks: 0, chars: 0 }))

const number = new Intl.NumberFormat('zh-CN').format
const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 }).format
const dateTime = new Intl.DateTimeFormat('zh-CN', {
  hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23',
})
function stamp(value, short = false) {
  if (!value || Number.isNaN(Date.parse(value))) return '—'
  const date = new Date(value)
  const prefix = date.getFullYear() === new Date().getFullYear() ? '' : date.getFullYear() + '年'
  const month = String(date.getMonth() + 1).padStart(2, '0')
  const day = String(date.getDate()).padStart(2, '0')
  if (short) return month + '/' + day + ' ' + dateTime.format(date).slice(0, 5)
  return prefix + month + '月' + day + '日 ' + dateTime.format(date)
}
function fileMark(file) {
  const ext = fileExtension(file)
  return ({ pdf: 'PDF', doc: 'W', docx: 'W', txt: 'T', md: 'M', xlsx: 'X', xls: 'X' })[ext] || ext[0].toUpperCase()
}
function sortBy(key) {
  direction.value = sortKey.value === key && direction.value === 'ascending' ? 'descending' : 'ascending'
  sortKey.value = key
}
function resetFilters() {
  status.value = ''
  query.value = ''
}
function resetView() {
  resetFilters()
  sortKey.value = ''
}
function toggleSelection() {
  selecting.value = !selecting.value
  selected.value = []
}
function selectAll(checked) {
  selected.value = checked ? rows.value.map(file => file.id) : []
}
function copyNames() {
  const ids = new Set(selected.value)
  copyText(rows.value.filter(file => ids.has(file.id)).map(file => file.filename).join('\n'), '文件名')
}
async function copyText(text, label) {
  try {
    await navigator.clipboard.writeText(text)
    emit('notice', label + '已复制。')
  } catch {
    emit('notice', '复制失败，请检查浏览器剪贴板权限。')
  }
}
watch(rows, visible => {
  const ids = new Set(visible.map(file => file.id))
  selected.value = selected.value.filter(id => ids.has(id))
  if (!props.files.length) {
    selecting.value = false
    resetFilters()
  }
  closeMenu()
})

function onScroll() {
  if (openedAt !== scrollBox.value?.scrollTop) closeMenu()
}
function closeMenu() {
  if (menu.value?.matches(':popover-open')) menu.value.hidePopover()
}
function closeOnAction(event) {
  if (event.target.closest('button')) closeMenu()
}
async function openMenu(event, file = null) {
  const anchor = event.currentTarget.getBoundingClientRect()
  openedAt = scrollBox.value?.scrollTop || 0
  target.value = file
  await nextTick()
  const el = menu.value
  if (!el) return
  el.style.left = '0'
  el.style.top = '0'
  el.showPopover()
  const { width, height } = el.getBoundingClientRect()
  const below = anchor.bottom + 5
  const top = below + height < window.innerHeight - 8 ? below : anchor.top - height - 5
  el.style.left = Math.max(8, anchor.right - width) + 'px'
  el.style.top = Math.max(8, top) + 'px'
  el.querySelector('button:enabled')?.focus({ preventScroll: true })
}
onDeactivated(closeMenu)
useEventListener(window, 'resize', closeMenu)
</script>

<style scoped src="../styles/knowledge-files.css"></style>
