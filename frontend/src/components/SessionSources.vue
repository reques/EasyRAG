<template>
  <section ref="card" class="session-status-card session-sources" aria-label="参考来源">
    <button ref="heading" type="button" class="sources-heading" :aria-expanded="expanded"
      aria-controls="session-source-list" @click="expanded = !expanded">
      <BookOpen :size="15" />参考来源
      <span class="source-count">{{ turn.sources.length }}</span>
      <ChevronDown :size="14" class="chevron" />
    </button>
    <div v-show="expanded" id="session-source-list">
      <select v-if="turns.length > 1" :value="turn.uid" aria-label="选择要查看来源的提问"
        :title="turn.question" @change="selected = $event.target.value">
        <option v-for="item in turns" :key="item.uid" :value="item.uid">
          第 {{ item.round }} 轮 · {{ item.question || '查看回答来源' }}
        </option>
      </select>
      <p v-else-if="turn.question" class="question" :title="turn.question">{{ turn.question }}</p>
      <ol :key="turn.uid">
        <li v-for="(source, index) in turn.sources" :key="index">
          <div class="source-row">
            <span class="source-code" :class="{ cited: source.cited }">
              {{ source.citation || (source.type === 'knowledge_graph' ? '图谱' : source.url ? '网页' : '知识库') }}
            </span>
            <a v-if="isWeb(source.url)" class="source-link" :href="source.url" target="_blank"
              rel="noopener noreferrer" :title="source.title || source.url">
              {{ source.title || source.url }} <ExternalLink :size="12" />
            </a>
            <button v-else-if="source.file_id && source.knowledge_base_id" type="button"
              class="source-link" aria-haspopup="dialog" :title="source.title" @click="emit('preview', source)">
              {{ source.title || '查看原文' }}
            </button>
            <span v-else>{{ source.title || '未命名来源' }}</span>
          </div>
          <details v-if="source.excerpt" class="kb-evidence">
            <summary>{{ source.cited ? '已引用' : '相关片段' }}{{ source.page_start ? ' · 第 ' + source.page_start + ' 页' : '' }}</summary>
            <small v-if="source.section_path">{{ source.section_path }}</small>
            <p>{{ source.excerpt }}</p>
          </details>
        </li>
      </ol>
    </div>
  </section>
</template>

<script setup>
import { computed, nextTick, ref } from 'vue'
import { BookOpen, ChevronDown, ExternalLink } from 'lucide-vue-next'

const props = defineProps({ turns: { type: Array, required: true } })
const selected = defineModel({ type: String, default: null })
const emit = defineEmits(['preview'])
const turn = computed(() => props.turns.find(item => item.uid === selected.value) || props.turns[0])
const expanded = ref(true)
const card = ref(null)
const heading = ref(null)
const isWeb = url => /^https?:\/\//i.test(url)

async function reveal() {
  expanded.value = true
  await nextTick()
  heading.value?.focus({ preventScroll: true })
  card.value?.scrollIntoView({ block: 'nearest' })
}
defineExpose({ reveal })
</script>

<style scoped>
.session-sources { flex: none; min-width: 0; font-size: 13px; color: var(--gray-800); }
button, a { padding: 0; background: none; border: 0; font: inherit; color: inherit; cursor: pointer; }
.sources-heading { display: flex; align-items: center; gap: 7px; width: 100%; font-weight: 600; }
.sources-heading > svg:first-child { color: var(--accent); }
.chevron { margin-left: auto; color: var(--gray-500); transition: transform .16s; }
[aria-expanded="false"] .chevron { transform: rotate(-90deg); }
.source-count, .source-code { background: var(--gray-50); color: var(--gray-600); font: 550 11px/19px var(--font-sans); border-radius: 5px; padding: 0 6px; }
.source-code.cited { background: var(--accent-soft); color: var(--accent); }
select, .question { display: block; width: 100%; margin: 10px 0 0; font-size: 12px; color: var(--gray-600); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
select { padding: 6px; background: var(--gray-25); border: 1px solid var(--gray-150); border-radius: 7px; cursor: pointer; }
ol { list-style: none; margin: 10px 0 0; padding: 0; max-height: min(38dvh, 420px); overflow-y: auto; }
li { padding: 10px 0; border-top: 1px solid var(--gray-100); }
li:last-child { padding-bottom: 1px; }
.source-row { display: flex; align-items: flex-start; gap: 8px; line-height: 19px; overflow-wrap: anywhere; }
.source-code { flex: none; }
.source-link { min-width: 0; text-align: left; text-decoration: none; font-weight: 550; overflow-wrap: anywhere; }
.source-link:hover { color: var(--accent); text-decoration: underline; }
.kb-evidence { margin: 5px 0 0; color: var(--gray-600); font-size: 12px; overflow-wrap: anywhere; }
summary { cursor: pointer; width: fit-content; line-height: 20px; }
summary:hover { color: var(--accent); }
small { display: block; margin-top: 6px; }
.kb-evidence p { white-space: pre-wrap; margin: 6px 0 0; padding: 8px 10px; line-height: 1.65; border-left: 2px solid var(--accent); background: var(--gray-25); }
</style>
