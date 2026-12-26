<template>
  <div class="layout" :style="{ '--pane-width': width + 'px' }" @keydown.esc="sidebarOpen = false" :class="{ 'is-sidebar-open': sidebarOpen, 'is-sidebar-collapsed': sidebarCollapsed }">
    <button v-if="sidebarOpen" class="sidebar-backdrop" aria-label="关闭侧边栏" @click="sidebarOpen = false"></button>
    <aside class="sidebar" :class="{ resizing }" aria-label="工作空间">
      <div class="sidebar-rail">
        <button class="rail-action sidebar-brand" title="EasyRAG 首页" aria-label="EasyRAG 首页" @click="sessions?.newChat(null)">
          <img src="/mark.svg" alt="" width="25" height="25" />
        </button>
        <button class="rail-action home-action" :class="{ active: route.path === '/' }" aria-label="对话" data-hint="对话" @click="showChat"><House :size="18" /></button>
        <button class="rail-action quick-trigger" data-hint="搜索" :aria-label="'搜索 ' + shortcut" aria-keyshortcuts="Control+k Meta+k" @click="openSwitcher"><Search :size="18" /></button>
        <button class="rail-action" title="新建会话" aria-label="新建会话" @click="sessions?.newChat(null)"><SquarePen :size="17" /></button>
        <button class="rail-action" data-hint="已归档聊天" aria-label="已归档聊天" @click="sessions?.showArchives()"><Archive :size="17" /></button>
        <nav class="rail-pages" aria-label="快捷导航">
          <router-link v-for="page in pages.slice(1)" :key="page.path" :to="destination(page.path)"
            :aria-label="page.label" :data-hint="page.label" class="rail-action" exact-active-class="active">
            <component :is="page.icon" :size="17" />
          </router-link>
        </nav>
        <button class="rail-action sidebar-expand" data-hint="展开侧边栏" aria-keyshortcuts="Control+b Meta+b" aria-label="展开侧边栏" @click="sidebarCollapsed = false"><PanelLeftOpen :size="17" /></button>
        <button class="user-avatar rail-avatar" title="账户设置" aria-label="账户设置" @click="openSettings">{{ avatarLetter }}</button>
      </div>
      <div class="sidebar-pane">
        <div class="sidebar-brand-row">
          <button ref="sidebarBrand" class="brand-copy" :title="'EasyRAG ' + appVersion" @click="sessions?.newChat(null)">
            <img src="/mark.svg" alt="" width="23" height="23" />EasyRAG
          </button>
          <button class="sidebar-collapse" title="收起侧边栏 (Ctrl + B)" aria-keyshortcuts="Control+b Meta+b" aria-label="收起侧边栏" @click="sidebarCollapsed = true"><PanelLeftClose :size="16" /></button>
          <button class="sidebar-close" title="关闭侧边栏" @click="closeSidebar"><X :size="17" /></button>
        </div>
        <nav class="sidebar-nav" aria-label="主导航">
          <div class="sidebar-shortcuts">
            <button class="nav-item compose-entry" @click="sessions?.newChat(null)">
              <SquarePen :size="16" />新建对话
            </button>
            <button class="sidebar-tool quick-trigger" :title="'搜索 · ' + shortcut" aria-label="快速搜索" @click="openSwitcher"><Search :size="16" /></button>
            <button class="sidebar-tool" title="已归档聊天" aria-label="已归档聊天" @click="sessions?.showArchives()"><Archive :size="16" /></button>
          </div>
          <button class="nav-section-title" :aria-expanded="navOpen" @click="navOpen = !navOpen">
            工作空间 <ChevronRight :size="12" />
          </button>
          <div v-show="navOpen" class="nav-pages" :style="{ '--page-index': pages.indexOf(currentPage), '--page-count': pages.length }">
            <router-link v-for="page in pages" :key="page.path"
              :to="destination(page.path)" class="nav-item" :title="page.title" exact-active-class="active"
              @click="closeSidebar">
              <component :is="page.icon" :size="16" /><span>{{ page.label }}</span>
            </router-link>
          </div>
        </nav>
        <div class="sidebar-conversations"><WorkspaceSessions ref="sessions" :in-chat="route.path === '/'" @select="showChat" /></div>
        <div class="sidebar-footer">
          <button class="user-badge" :title="displayName" aria-label="账户设置" @click="openSettings">
            <span class="user-avatar">{{ avatarLetter }}</span>
            <strong>{{ displayName }}</strong>
          </button>
          <button class="sidebar-tool" aria-label="设置" title="设置" @click="openSettings"><Settings :size="16" /></button>
          <button class="btn-logout" title="退出登录" @click="logout"><LogOut :size="15" /></button>
        </div>
      </div>
      <div v-if="!sidebarCollapsed" class="pane-handle" tabindex="0" role="separator" aria-orientation="vertical"
        title="拖动调整宽度，双击恢复默认" aria-label="调整侧栏宽度" :aria-valuenow="width" aria-valuemin="232" aria-valuemax="400"
        @keydown.left.prevent="paneWidth = width - 12" @keydown.right.prevent="paneWidth = width + 12"
        @keydown.home.prevent="paneWidth = 258" @dblclick="paneWidth = 258"
        @pointerdown="startResize" @pointermove="resize" @lostpointercapture="resizing = false" />
    </aside>
    <main class="main" :inert="sidebarOpen">
      <header class="app-topbar" :class="{ 'is-home': route.path === '/' && !chatStore.activeConversationId && !chatStore.activeWorkspaceId }">
        <button type="button" ref="sidebarToggle" class="sidebar-toggle" title="工作区与会话" aria-label="工作区与会话" :aria-expanded="sidebarOpen" @click="sidebarOpen = !sidebarOpen"><PanelLeft :size="18" /></button>
        <div class="app-topbar-copy session-breadcrumb">
          <span v-if="route.path === '/' && (chatStore.activeConversationId || chatStore.activeWorkspaceId)" class="session-workspace-name"><Folder :size="14" /><span>{{ currentWorkspaceName }}</span><span class="session-breadcrumb-divider">/</span></span>
          <span v-if="route.path !== '/'" class="session-workspace-name">工作空间 <ChevronRight :size="14" /></span>
          <component :is="currentPage?.icon" class="breadcrumb-icon" :size="16" />
          <span class="app-topbar-name">{{ pageTitle }}</span>
        </div>
        <div class="app-topbar-meta">
          <button v-if="route.path === '/' && chatStore.activeConversationId" type="button" class="session-id-badge" :title="`Session ID: ${chatStore.activeConversationId}（点击复制）`" @click="copySession"><Copy :size="12" /><span>{{ copied ? '已复制' : `Session ${chatStore.activeConversationId.slice(0, 8)}` }}</span></button>
          <TaskTrigger />
          <ThemeSwitch />
        </div>
      </header>
      <div class="main-content">
        <RouterView v-slot="{ Component }">
          <Transition name="page" mode="out-in">
            <KeepAlive><component :is="Component" /></KeepAlive>
          </Transition>
        </RouterView>
      </div>
    </main>
    <TaskCenter v-if="tasksOpen" />
    <BaseToasts :notices="notices" @dismiss="dismiss" />
    <SettingsCenter v-if="settingsTab" :initial-tab="settingsTab" @close="settingsTab = ''" @use-model="useModel" />
    <QuickSwitch
      ref="switcher" :pages="pages"
      @create="sessions?.newChat($event ?? null)"
      @page="router.push(destination($event))"
      @chat="selectChat"
      @command="runCommand"
      @knowledge="router.push({ path: '/knowledge', query: $event })"
    />
  </div>
</template>

<script setup>
import TaskCenter from '../components/TaskCenter.vue'
import TaskTrigger from '../components/TaskTrigger.vue'
import { provideTaskCenter } from '../composables/useTaskCenter'
import BaseToasts from '../components/ui/BaseToasts.vue'
import { useStorage } from '@vueuse/core'
import { computed, provide, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import { useRouter, useRoute } from 'vue-router'
import { useToasts, notifyKey } from '../composables/useToasts'
import SettingsCenter from '../components/SettingsCenter.vue'
import { Settings, Archive, ChevronRight, Blocks, Bot, BrainCircuit, ChartNoAxesCombined, Copy, Folder, House, LibraryBig, LogOut, MessagesSquare, PanelLeft, PanelLeftClose, PanelLeftOpen, Search, SquarePen, X } from 'lucide-vue-next'
import ThemeSwitch from '../components/ThemeSwitch.vue'
import QuickSwitch from '../components/QuickSwitch.vue'
import WorkspaceSessions from '../components/WorkspaceSessions.vue'
import { useAuthStore } from '../stores/auth'
import { useChatStore } from '../stores/chat'
import api from '../api'

const auth = useAuthStore()
const chatStore = useChatStore()
chatStore.resetForUser()
const { notices, notify, dismiss } = useToasts()
provide(notifyKey, notify)

const { open: tasksOpen } = provideTaskCenter()
const paneWidth = useStorage('easyrag.sidebarWidth', 258)
const width = computed(() => Math.max(232, Math.min(400, Number(paneWidth.value) || 258)))
const resizing = ref(false)
function startResize(event) {
  if (event.button !== 0) return
  event.currentTarget.setPointerCapture(event.pointerId)
  resizing.value = true
}
function resize(event) {
  if (resizing.value) paneWidth.value = Math.min(400, Math.max(232, Math.round(event.clientX)))
}
function runCommand(action) {
  if (action === 'tasks') tasksOpen.value = true
  if (action === 'settings') openSettings()
  if (action === 'archives') sessions.value?.showArchives()
  if (action === 'reset') {
    sidebarCollapsed.value = false
    paneWidth.value = 258
    notify('已恢复默认侧栏布局。')
  }
}

const router = useRouter()
const route = useRoute()
const sessions = ref(null)
const sidebarToggle = ref(null)
const sidebarBrand = ref(null)
const navOpen = useStorage('easyrag.navigationOpen', true)
const sidebarOpen = ref(false)
const compact = window.matchMedia('(max-width: 1060px)')
const closeSidebar = () => { sidebarOpen.value = false }
watch(sidebarOpen, open => {
  if (open) sidebarBrand.value?.focus()
  else sidebarToggle.value?.focus()
}, { flush: 'post' })
const sidebarCollapsed = useStorage('easyrag.sidebarCollapsed', false)
watch(sidebarCollapsed, async collapsed => {
  await nextTick()
  document.querySelector(collapsed ? '.sidebar-expand' : '.sidebar-collapse')?.focus({ preventScroll: true })
})
const copied = ref(false)
const appVersion = ref('v0.3.1')
const displayName = computed(() => auth.user?.display_name?.trim() || auth.username || '账户')
const avatarLetter = computed(() => Array.from(displayName.value)[0].toUpperCase())
const currentWorkspaceName = computed(() => chatStore.workspaces.find(w => w.id === chatStore.activeWorkspaceId)?.name || '最近')
const switcher = ref(null)
const shortcut = /Mac/.test(navigator.platform) ? '⌘ K' : 'Ctrl K'
const pages = [
  { path: '/', label: '对话', title: '智能对话', icon: MessagesSquare },
  { path: '/knowledge', label: '知识库', title: '知识空间', icon: LibraryBig },
  { path: '/agents', label: '智能体', title: '智能体管理', icon: Bot },
  { path: '/observability', label: '观测与评测', title: '观测与评测', icon: ChartNoAxesCombined },
  { path: '/memory', label: '记忆', title: '记忆管理', icon: BrainCircuit },
  { path: '/mcp', label: 'MCP 工具', title: 'MCP 工具中心', icon: Blocks },
]
const currentPage = computed(() => pages.find(page => page.path === route.path))
const pageTitle = computed(() => {
  if (route.path === '/' && chatStore.activeConversation?.title) return chatStore.activeConversation.title
  return currentPage.value?.title || 'EasyRAG'
})
function destination(path) {
  return path === '/' && chatStore.activeConversationId ? { path, query: { session: chatStore.activeConversationId } } : path
}
function selectChat(id) {
  chatStore.selectConversation(id)
  showChat()
}

watch(() => [route.path, route.query.session], ([path, id], previous = []) => {
  if (path !== '/') { sidebarOpen.value = false; return }
  if (typeof id === 'string' && /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(id)) {
    if (id.toLowerCase() !== chatStore.activeConversationId) chatStore.selectConversation(id.toLowerCase())
  } else if (previous[0] === '/' && previous[1] && !id && chatStore.activeConversationId) chatStore.startNewConversation()
}, { immediate: true })
watch(() => [chatStore.activeConversationId, route.path], ([id]) => {
  copied.value = false
  if (route.path !== '/' || (route.query.session || null) === id) return
  const query = { ...route.query }
  if (id) query.session = id
  else delete query.session
  router.replace({ path: '/', query })
}, { immediate: true })

function showChat() {
  sidebarOpen.value = false
  router.push(destination('/'))
}
const settingsTab = ref('')
const modelChange = ref(null)
function openSettings() {
  closeSidebar()
  settingsTab.value = 'profile'
}
function openProviders() {
  closeSidebar()
  settingsTab.value = 'keys'
}
function useModel(model) {
  settingsTab.value = ''
  if (route.path === '/') modelChange.value = { selected: model.id }
  else {
    chatStore.startNewConversation()
    router.push({ path: '/', query: { agent: 'default-chatbot', model: model.id } })
  }
}
provide('modelSettings', {
  openProviders, modelChange,
  refresh: () => { modelChange.value = { selected: '' } },
})
watch(() => route.fullPath, () => {
  if (route.path === '/agents' && route.query.tab === 'providers') {
    openProviders()
    const query = { ...route.query }
    delete query.tab
    router.replace({ path: route.path, query })
  }
}, { immediate: true })
function logout() { auth.logout(); chatStore.resetForUser(); router.push('/login') }
async function copySession() {
  try { await navigator.clipboard.writeText(chatStore.activeConversationId); copied.value = true }
  catch { copied.value = false }
}
async function openSwitcher() {
  if (sidebarOpen.value) {
    closeSidebar()
    await nextTick()
  }
  switcher.value.open()
}
function onWorkspaceShortcut(event) {
  if (event.isComposing || event.repeat || event.altKey || event.shiftKey || !(event.metaKey || event.ctrlKey)) return
  if (event.key.toLowerCase() === 'b' && !compact.matches) {
    if (document.querySelector('dialog[open], [aria-modal="true"], .modal-overlay') || event.target.closest?.('input, [contenteditable]')) return
    event.preventDefault()
    sidebarCollapsed.value = !sidebarCollapsed.value
    return
  }
  if (event.key.toLowerCase() !== 'k') return
  if (document.querySelector('[aria-modal="true"], .modal-overlay')) return
  event.preventDefault()
  if (document.querySelector('dialog[open]')) switcher.value.close()
  else openSwitcher()
}
onUnmounted(() => {
  compact.removeEventListener('change', closeSidebar)
  window.removeEventListener('keydown', onWorkspaceShortcut)
})
onMounted(async () => {
  compact.addEventListener('change', closeSidebar)
  window.addEventListener('keydown', onWorkspaceShortcut)
  void chatStore.loadConversations()
  try { const info = await api.get('/health'); if (info.version) appVersion.value = `v${String(info.version).replace(/^v/, '')}` } catch { /* use build version */ }
})
</script>
