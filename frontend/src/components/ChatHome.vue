<template>
  <div class="home-sections">
    <section aria-labelledby="starter-heading">
      <h2 id="starter-heading">快速开始</h2>
      <div class="starter-grid">
        <button v-for="item in starters" :key="item.id" type="button" @click="$emit('start', item.prompt)">
          <span class="starter-symbol"><component :is="item.icon" :size="19" /></span>
          <span><strong>{{ item.title }}</strong><small>{{ item.description }}</small></span>
          <ArrowUpRight :size="15" />
        </button>
      </div>
    </section>
    <section v-if="recent.length" aria-labelledby="recent-heading">
      <h2 id="recent-heading">最近会话</h2>
      <button v-for="chat in recent" :key="chat.id" type="button" class="home-row" @click="store.selectConversation(chat.id)">
        <MessageSquare :size="16" />
        <span>{{ chat.title || '新对话' }}</span>
        <small>{{ workspaceNames.get(chat.workspace_id) }}</small>
        <time>{{ dateLabel(chat.updated_at || chat.created_at) }}</time>
      </button>
    </section>
    <section v-else-if="!store.loading">
      <h2>探索工作空间</h2>
      <router-link v-for="link in links" :key="link.to" :to="link.to" class="home-row">
        <component :is="link.icon" :size="16" />
        <span>{{ link.title }}</span><small>{{ link.description }}</small><ChevronRight :size="15" />
      </router-link>
    </section>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { ArrowUpRight, FileSearch, Network, Globe2, Blocks, Bot, ChevronRight, LibraryBig, MessageSquare } from 'lucide-vue-next'
import { useChatStore } from '../stores/chat'

defineEmits(['start'])
const store = useChatStore()
const starters = [
  { icon: FileSearch, id: 'find', title: '检索资料', description: '从知识库定位依据', prompt: '请帮我从知识库中查找并总结最相关的资料。' },
  { icon: Network, id: 'map', title: '梳理脉络', description: '理清概念与关系', prompt: '请帮我梳理这个主题的关键概念、关系与结论。' },
  { icon: Globe2, id: 'research', title: '深度研究', description: '交叉验证多个来源', prompt: '请围绕这个主题进行深度研究，并给出有来源的结论。' },
]
const links = [
  { to: '/knowledge', title: '知识库', description: '上传和管理文档', icon: LibraryBig },
  { to: '/agents', title: '智能体', description: '选择角色并连接模型', icon: Bot },
  { to: '/mcp', title: 'MCP 工具', description: '查看可用工具', icon: Blocks },
]
const workspaceNames = computed(() => new Map(store.workspaces.map(w => [w.id, w.name])))
const recent = computed(() => store.conversations
  .filter(c => !c.archived_at && c.has_messages !== false && c.id !== store.activeConversationId)
  .sort((a, b) => (Date.parse(b.updated_at || b.created_at) || 0) - (Date.parse(a.updated_at || a.created_at) || 0))
  .slice(0, 5))
function dateLabel(value) {
  const date = new Date(value)
  if (!value || isNaN(date)) return ''
  const today = new Date()
  if (date.toDateString() === today.toDateString()) return date.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' })
  return date.toLocaleDateString('zh-CN')
}
</script>

<style scoped>
.home-sections { container-type: inline-size; width: 100%; max-width: var(--col); margin: 0 auto; padding-bottom: 48px; }
section { margin-top: 32px; animation: appear .3s var(--ease-out) backwards; }
section + section { animation-delay: .06s; }
h2 { margin-bottom: 12px; font-size: 13px; font-weight: 520; color: var(--gray-600); }
.starter-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
.starter-grid button {
  display: flex;
  align-items: center;
  gap: 12px;
  position: relative;
  text-align: left;
  padding: 15px;
  min-height: 78px;
  border: 1px solid var(--gray-150);
  background: var(--gray-10);
  border-radius: var(--radius-lg);
  color: var(--foreground);
  box-shadow: var(--shadow-card);
}
.starter-grid button:hover { background: var(--gray-25); border-color: var(--gray-200); }
.starter-symbol {
  display: grid;
  width: 34px;
  height: 34px;
  place-items: center;
  flex: none;
  border-radius: 9px;
  background: var(--accent-soft);
  color: var(--accent);
  transition: transform .2s var(--ease-out);
}
button:nth-child(2) .starter-symbol { background: var(--lilac-tile); color: var(--lilac); }
button:nth-child(3) .starter-symbol { background: var(--orange-tile); color: var(--orange); }
.starter-grid button:hover .starter-symbol { transform: translateY(-2px); }
.starter-grid button > svg { position: absolute; right: 12px; top: 12px; color: var(--gray-400); transition: transform .18s; }
.starter-grid button:hover > svg { transform: translate(2px,-2px); color: var(--foreground); }
.starter-grid strong { font-size: 14px; font-weight: 550; }
small, time { font-size: 12px; color: var(--gray-500); }
.starter-grid small { display: block; margin-top: 3px; }
.home-row {
  display: flex;
  width: 100%;
  gap: 12px;
  height: 44px;
  align-items: center;
  background: transparent;
  border: none;
  border-top: 1px solid var(--gray-100);
  font-size: 13px;
  color: var(--gray-800);
  text-align: left;
  padding-inline: 6px;
}
.home-row svg { flex: none; color: var(--gray-500); }
.home-row span { flex: 1; }
.home-row small, .home-row span { overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.home-row small { max-width: 36%; }
.home-row time { width: 86px; text-align: right; font-variant-numeric: tabular-nums; }
.home-row:hover { background: var(--gray-25); }
@container (max-width: 650px) {
  section { margin-top: 24px; }
  .starter-grid { grid-template-columns: 1fr; gap: 8px; }
  .starter-grid button { padding: 8px 12px; min-height: 60px; }

  .starter-grid small { margin: 0; }
  button.home-row small { display: none; }
}
</style>
