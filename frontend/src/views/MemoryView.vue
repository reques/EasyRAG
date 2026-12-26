<template>
  <div class="memory-page">
    <header class="memory-header">
      <div>
        <h1>记忆管理</h1>
        <p>查看和修正跨会话记忆。修改将在下次对话生效。</p>
      </div>
      <BaseButton :loading="loading" @click="loadFacts">
        <template #icon><RefreshCw :size="15" /></template> 刷新
      </BaseButton>
    </header>

    <BaseOverview class="memory-overview" aria-label="记忆概览" :loading="loading && !facts.length && !episodes.length" :items="[
      { icon: BrainCircuit, label: '长期事实', value: facts.length },
      { icon: MessagesSquare, label: '有来源会话', value: sourcedCount },
      { icon: ShieldCheck, label: '情景经历', value: episodes.length },
    ]" />

    <section class="memory-section episode-section">
      <div class="memory-toolbar">
        <div>
          <h2>任务经历</h2>
          <p>记录做过什么、结果、经验和未完成事项；相关经历会在后续任务中被召回。</p>
        </div>
      </div>
      <BaseState v-if="loading && !episodes.length" loading compact title="正在读取任务经历" />
      <BaseState v-else-if="!error && episodes.length === 0" :icon="History" compact
        title="还没有任务经历" description="完成包含工具操作、重要决定或失败经验的任务后，会自动形成情景记忆。" />
      <div v-else class="memory-list">
        <article v-for="episode in episodes" :key="episode.id" class="memory-card episode-card">
          <span class="memory-card-icon"><History :size="16" /></span>
          <div class="memory-card-body">
            <div class="episode-heading">
              <strong>{{ episode.title }}</strong>
              <span :class="['outcome', episode.outcome]">{{ outcomeText(episode.outcome) }}</span>
            </div>
            <p>{{ episode.summary }}</p>
            <small class="episode-goal">目标：{{ episode.goal }}</small>
            <small v-if="episode.lessons" class="episode-detail">经验：{{ episode.lessons }}</small>
            <small v-if="episode.unfinished" class="episode-detail">未完成：{{ episode.unfinished }}</small>
            <div class="memory-card-meta"><span><Clock3 :size="12" /> {{ formatDate(episode.created_at) }}</span>
              <button v-if="episode.source_conversation_id" class="memory-origin" :disabled="opening" @click="openSource(episode.source_conversation_id)">
                <MessagesSquare :size="12" /> 来自对话
              </button>
            </div>
          </div>
          <div class="memory-card-actions">
            <button class="danger" title="删除经历" @click="episodeDeleteTarget = episode">
              <Trash2 :size="15" />
            </button>
          </div>
        </article>
      </div>
    </section>

    <section class="memory-section">
      <div class="memory-toolbar">
        <div>
          <h2>Agent 记住的事实</h2>
          <p>从对话中积累的长期偏好与事实，可随时查看和修正。</p>
        </div>
        <BaseSearch v-model="search" placeholder="搜索记忆内容" />
      </div>

      <BaseState v-if="error" error
        title="记忆加载失败" :description="error">
        <BaseButton @click="loadFacts">重新加载</BaseButton>
      </BaseState>
      <BaseState v-else-if="loading && !facts.length" loading
        title="正在读取记忆" description="正在加载当前账号的长期事实。" />
      <BaseState v-else-if="facts.length === 0" :icon="BrainCircuit"
        title="还没有长期记忆" description="你可以在对话中说明长期偏好或明确说“请记住……”。" />
      <BaseState v-else-if="filteredFacts.length === 0" :icon="SearchX"
        title="没有匹配的记忆" description="换一个关键词，或清空搜索条件。">
        <BaseButton @click="search = ''">清空搜索</BaseButton>
      </BaseState>
      <div v-else class="memory-list">
        <article v-for="fact in filteredFacts" :key="fact.id" class="memory-card">
          <span class="memory-card-icon"><Sparkles :size="16" /></span>
          <div class="memory-card-body">
            <template v-if="editingId === fact.id">
              <textarea
                v-model="editText"
                maxlength="500"
                rows="3"
                aria-label="编辑记忆"
                @keydown.ctrl.enter="saveEdit(fact)"
              />
              <div class="memory-edit-footer">
                <small>{{ editText.length }}/500 · Ctrl + Enter 保存</small>
                <div>
                  <BaseButton :disabled="saving" @click="cancelEdit">
                    <X :size="14" /> 取消
                  </BaseButton>
                  <BaseButton
                    variant="primary"
                    :loading="saving" :disabled="!editText.trim()"
                    @click="saveEdit(fact)"
                  >
                    <template #icon><Save :size="14" /></template> {{ saving ? '保存中…' : '保存' }}
                  </BaseButton>
                </div>
              </div>
            </template>
            <template v-else>
              <p>{{ fact.fact }}</p>
              <div class="memory-card-meta">
                <span><Clock3 :size="12" /> {{ formatDate(fact.created_at) }}</span>
                <button v-if="fact.source_conversation_id" class="memory-origin" :disabled="opening" @click="openSource(fact.source_conversation_id)">
                  <MessagesSquare :size="12" /> 来自对话
                </button>
              </div>
            </template>
          </div>
          <div v-if="editingId !== fact.id" class="memory-card-actions">
            <button title="编辑记忆" @click="startEdit(fact)"><Pencil :size="15" /></button>
            <button class="danger" title="删除记忆" @click="deleteTarget = fact">
              <Trash2 :size="15" />
            </button>
          </div>
        </article>
      </div>
    </section>

    <BaseConfirmDialog v-if="deleteTarget" title="删除这条记忆？" :action="deleteFact" @cancel="deleteTarget = null">
      <strong>{{ deleteTarget.fact }}</strong>
      <p>删除后，Agent 将不再在后续对话中使用这条事实。</p>
    </BaseConfirmDialog>
    <BaseConfirmDialog v-if="episodeDeleteTarget" title="删除这段任务经历？"
      :action="deleteEpisode" @cancel="episodeDeleteTarget = null">
      <strong>{{ episodeDeleteTarget.title }}</strong>
      <p>删除后，这段经验不会再被后续任务召回。</p>
    </BaseConfirmDialog>
  </div>
</template>

<script setup>
import BaseOverview from '../components/ui/BaseOverview.vue'
import BaseSearch from '../components/ui/BaseSearch.vue'
import BaseButton from '../components/ui/BaseButton.vue'
import BaseConfirmDialog from '../components/ui/BaseConfirmDialog.vue'
import BaseState from '../components/ui/BaseState.vue'
import { useRouter } from 'vue-router'
import { useChatStore } from '../stores/chat'
import { inject, computed, onActivated, ref } from 'vue'
import {
  BrainCircuit, Clock3, History, MessagesSquare, Pencil,
  RefreshCw, Save, SearchX, ShieldCheck, Sparkles, Trash2, X,
} from 'lucide-vue-next'
import { notifyKey } from '../composables/useToasts'
import api from '../api'

const notify = inject(notifyKey)
const router = useRouter()
const chat = useChatStore()
const opening = ref(false)
async function openSource(id) {
  if (opening.value) return
  opening.value = true
  try {
    const session = await api.get('/chat/conversations/' + encodeURIComponent(id))
    if (router.currentRoute.value.name !== 'Memory') return
    const existing = chat.conversations.find(item => item.id === session.id)
    if (existing) Object.assign(existing, session)
    else chat.conversations.push(session)
    await router.push({ name: 'Chat', query: { session: id } })
  } catch (err) {
    notify(err.response?.status === 404 ? '来源会话已删除或无法访问。' : '会话打开失败，请稍后重试。', 'error')
  } finally { opening.value = false }
}
const facts = ref([])
const episodes = ref([])
const loading = ref(false)
const error = ref('')
const search = ref('')
const editingId = ref(null)
const editText = ref('')
const saving = ref(false)
const deleteTarget = ref(null)
const episodeDeleteTarget = ref(null)

const sourcedCount = computed(() => facts.value.filter(item => item.source_conversation_id).length)
const filteredFacts = computed(() => {
  const needle = search.value.trim().toLowerCase()
  return needle
    ? facts.value.filter(item => item.fact.toLowerCase().includes(needle))
    : facts.value
})

function errorDetail(err) {
  return err.response?.data?.detail || err.message || '未知错误'
}

async function loadFacts() {
  loading.value = true
  error.value = ''
  try {
    const [loadedFacts, loadedEpisodes] = await Promise.all([
      api.get('/memory/facts', { limit: 200 }),
      api.get('/memory/episodes', { limit: 100 }),
    ])
    facts.value = loadedFacts
    episodes.value = loadedEpisodes
  } catch (err) {
    error.value = errorDetail(err)
  } finally {
    loading.value = false
  }
}

function startEdit(fact) {
  editingId.value = fact.id
  editText.value = fact.fact
}

function cancelEdit() {
  editingId.value = null
  editText.value = ''
}

async function saveEdit(fact) {
  const value = editText.value.trim()
  if (!value || saving.value) return
  saving.value = true
  try {
    const updated = await api.patch(`/memory/facts/${fact.id}`, { fact: value })
    facts.value = facts.value.map(item => item.id === fact.id ? updated : item)
    cancelEdit()
    notify('记忆已更新。')
  } catch (err) {
    notify(`保存失败：${errorDetail(err)}`, 'error')
  } finally {
    saving.value = false
  }
}

async function deleteFact() {
  if (!deleteTarget.value) return
  const id = deleteTarget.value.id
  await api.delete(`/memory/facts/${id}`)
  facts.value = facts.value.filter(item => item.id !== id)
  if (editingId.value === id) cancelEdit()
  deleteTarget.value = null
}

async function deleteEpisode() {
  if (!episodeDeleteTarget.value) return
  const id = episodeDeleteTarget.value.id
  await api.delete(`/memory/episodes/${id}`)
  episodes.value = episodes.value.filter(item => item.id !== id)
  episodeDeleteTarget.value = null
}

function outcomeText(value) {
  return ({ success: '成功', partial: '部分完成', failed: '失败' })[value] || value
}

function formatDate(value) {
  if (!value) return '未知时间'
  return new Intl.DateTimeFormat('zh-CN', {
    year: 'numeric', month: 'short', day: 'numeric',
  }).format(new Date(value))
}

onActivated(() => {
  if (!editingId.value && !saving.value && !deleteTarget.value && !episodeDeleteTarget.value) loadFacts()
})
</script>

<style scoped>
.memory-origin { display: inline-flex; align-items: center; gap: 4px; border: 0; color: var(--accent); font: inherit; background: transparent; }
.memory-origin:hover { text-decoration: underline; text-underline-offset: 3px; }
.memory-page { height: 100%; overflow: auto; padding: 30px 32px 60px; background: var(--gray-0); }
.memory-header { max-width: 980px; margin: 0 auto 24px; display: flex; justify-content: space-between; gap: 24px; align-items: flex-start; }

.memory-header h1 { font-size: 22px; font-weight: 600; line-height: 1.25; color: var(--gray-1000); margin-bottom: 8px; }
.memory-header p, .memory-toolbar p { color: var(--gray-600); font-size: 13px; }

.memory-overview { max-width: 980px; margin: 0 auto 28px; display: flex; flex-wrap: wrap; gap: 10px; }

.memory-section { max-width: 980px; margin: 20px auto 0; background: var(--gray-0); border: 1px solid var(--gray-150); border-radius: var(--radius-lg); overflow: hidden; }
.episode-section { margin-top: 18px; }
.memory-toolbar { padding: 18px 20px; border-bottom: 1px solid var(--gray-100); display: flex; justify-content: space-between; gap: 20px; align-items: center; }
.memory-toolbar h2 { font-size: 16px; margin-bottom: 2px; }

.memory-list { padding: 8px; }
.memory-card { display: flex; gap: 12px; padding: 14px 12px; border-radius: var(--radius-md); border-bottom: 1px solid var(--gray-100); }
.memory-card:last-child { border-bottom: 0; }
.memory-card:hover { background: var(--gray-25); }
.memory-card-icon { width: 30px; height: 30px; border-radius: 7px; background: var(--gray-50); display: grid; place-items: center; flex: 0 0 auto; }
.memory-card-body { flex: 1; min-width: 0; }
.memory-card-body p { font-size: 14px; color: var(--gray-900); overflow-wrap: anywhere; }
.memory-card-meta { display: flex; gap: 14px; margin-top: 7px; color: var(--gray-500); font-size: 11px; }
.memory-card-meta span { display: inline-flex; align-items: center; gap: 4px; }
.memory-card-actions { display: flex; gap: 3px; opacity: 0; transition: opacity .15s; }
.memory-card:hover .memory-card-actions, .memory-card:focus-within .memory-card-actions { opacity: 1; }
.memory-card-actions button { width: 30px; height: 30px; border: 0; border-radius: 6px; background: transparent; color: var(--gray-500); display: grid; place-items: center; }
.memory-card-actions button:hover { background: var(--gray-100); color: var(--gray-900); }
.memory-card-actions button.danger:hover { color: var(--color-error-700); }
.memory-card textarea { width: 100%; resize: vertical; border: 1px solid var(--gray-200); border-radius: var(--radius-md); padding: 9px 10px; outline: 0; color: var(--gray-900); }
.memory-card textarea:focus { border-color: var(--gray-500); }
.memory-edit-footer { display: flex; align-items: center; justify-content: space-between; margin-top: 8px; }
.memory-edit-footer small { color: var(--gray-500); }
.memory-edit-footer > div { display: flex; gap: 7px; }

.episode-heading { display: flex; align-items: center; gap: 8px; margin-bottom: 5px; }
.episode-heading strong { color: var(--gray-900); font-size: 14px; }
.outcome { padding: 2px 7px; border-radius: 999px; font-size: 10px; background: var(--gray-100); color: var(--gray-600); }
.outcome.success { background: var(--green-tile); color: var(--green); }
.outcome.partial { background: var(--orange-tile); color: var(--orange); }
.outcome.failed { background: var(--color-error-50); color: var(--color-error-500); }
.episode-goal, .episode-detail { display: block; margin-top: 6px; color: var(--gray-600); line-height: 1.5; }

@media (max-width: 760px) {
  .memory-page { padding: 24px 16px 48px; }
  .memory-header, .memory-toolbar { flex-direction: column; align-items: stretch; }
  .memory-card-actions { opacity: 1; }
}
</style>
