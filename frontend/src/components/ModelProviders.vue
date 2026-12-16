<template>
  <div class="provider-center" :aria-busy="busy">
    <div class="row title">
      <h2>{{ form ? (form.id ? '编辑模型连接' : '添加模型连接') : '模型供应商' }}</h2>
      <button v-if="form" :disabled="busy" @click="cancel"><ArrowLeft :size="15" />返回</button>
      <button v-else class="accent" :disabled="busy" @click="edit()"><Plus :size="15" />添加模型</button>
    </div>
    <p v-if="message" role="status" :class="{ failure }">{{ message }}</p>
    <form v-if="form" @submit.prevent="save">
      <p v-if="preset">保存后会新增个人连接，全局预置保持不变。请核对服务地址和模型 ID。</p>
      <p v-else>支持 OpenAI 兼容接口。密钥由后端加密保存。</p>
      <fieldset :disabled="busy">
        <div class="pair">
          <label>供应商<input v-model.trim="form.provider_name" required maxlength="80" placeholder="例如 DeepSeek" /></label>
          <label>连接类型<select v-model="form.provider_type" @change="changeType">
            <option value="cloud">云端模型</option>
            <option value="local">本地 / 局域网模型</option>
          </select></label>
        </div>
        <label>API 地址<input v-model.trim="form.base_url" type="url" required maxlength="512"
          :placeholder="form.provider_type === 'local' ? 'http://host.docker.internal:11434/v1' : 'https://api.example.com/v1'" /></label>
        <label class="check"><input v-model="form.requires_api_key" type="checkbox" />需要 API Key</label>
        <label v-if="form.requires_api_key">API Key
          <input v-model.trim="form.api_key" type="password" autocomplete="new-password" maxlength="8192"
            :required="!form.has_api_key" :placeholder="form.has_api_key ? '已保存，留空保留原密钥' : '输入供应商提供的密钥'" />
        </label>
        <div class="pair">
          <label>模型 ID<input v-model.trim="form.model_name" required maxlength="160" placeholder="供应商提供的模型名称" /></label>
          <label>显示名称<input v-model.trim="form.name" required maxlength="80" placeholder="对话中显示的名称" /></label>
        </div>
        <div class="pair">
          <label>温度<input v-model.number="form.temperature" type="number" min="0" max="2" step="0.1" required /></label>
          <label class="check"><input v-model="form.supports_vision" type="checkbox" />支持图片输入</label>
        </div>
        <footer>
          <button type="button" @click="cancel">取消</button>
          <button type="submit">保存</button>
          <button class="accent" type="submit" value="use">保存并使用</button>
        </footer>
      </fieldset>
    </form>
    <template v-else>
      <p>管理对话与智能体共用的模型和 API Key。全局预置由部署配置提供，个人连接可以编辑。</p>
      <div class="row filters">
        <label class="search"><Search :size="15" /><input type="search" aria-label="搜索模型供应商" placeholder="搜索供应商或模型" v-model.trim="query" /></label>
        <button title="刷新模型目录" aria-label="刷新模型目录" :disabled="busy" @click="reload"><RefreshCw :size="15" /></button>
      </div>
      <article v-for="group in groups" :key="group.id">
        <header class="row">
          <span class="symbol"><component :is="isLocal(group) ? HardDrive : Cloud" :size="17" /></span>
          <strong>{{ group.name }}</strong><small>{{ group.models.length }}</small>
          <button :aria-label="'为' + group.name + '添加模型'" :disabled="busy" @click="edit(null, group)"><Plus :size="14" />添加</button>
        </header>
        <div v-for="model in group.models" :key="model.id" class="row connection">
          <div class="copy">
            <strong>{{ model.name }}</strong>
            <small v-if="model.api_model && model.api_model !== model.name">{{ model.api_model }}</small>
            <small><i :class="{ ready:model.available }"></i>{{ model.available ? '配置就绪' : '未配置' }} · {{ model.source === 'custom' ? '个人' : '全局预置' }}</small>
          </div>
          <template v-if="model.source === 'custom'">
            <button :disabled="busy" :aria-label="'编辑'+model.name" title="编辑模型和密钥" @click="edit(model)"><Pencil :size="15" /></button>
            <button :disabled="busy" class="remove" :aria-label="'删除'+model.name" title="删除连接" @click="remove(model)"><Trash2 :size="15" /></button>
          </template>
          <button v-else-if="model.provider_type === 'cloud'" class="configure" :disabled="busy"
            :aria-label="'为' + model.name + '配置密钥'" @click="edit(null, group, model)"><KeyRound :size="14" />配置密钥</button>
          <button v-if="model.available || model.source === 'custom'" :disabled="busy || !model.available" :aria-label="'使用'+model.name" title="在对话中使用" @click="$emit('use-model', model)">使用<ArrowUpRight :size="14" /></button>
        </div>
      </article>
      <p v-if="!groups.length && !failure">{{ busy ? '正在读取模型…' : '没有匹配的模型，试试添加模型连接。' }}</p>
    </template>
  </div>
</template>

<script setup>
import { computed, inject, onMounted, ref } from 'vue'
import { ArrowLeft, ArrowUpRight, Cloud, HardDrive, KeyRound, Pencil, Plus, RefreshCw, Search, Trash2 } from 'lucide-vue-next'
import api from '../api'
import { groupProviders, personalConnection } from '../utils/agent-management.js'

const emit = defineEmits(['use-model'])
const { refresh } = inject('modelSettings')
const preset = ref(false)
const models = ref([]), query = ref(''), form = ref(null)
const busy = ref(false), failure = ref(false), message = ref('')
const groups = computed(() => {
  const q = query.value.toLowerCase()
  return groupProviders(models.value.filter(m => [m.name, m.provider, m.api_model].some(text => text?.toLowerCase().includes(q))))
})
const isLocal = group => group.models.every(m => m.provider_type === 'local')
const path = id => '/chat/models/' + encodeURIComponent(id)
async function run(fn) {
  if (busy.value) return
  busy.value = true
  failure.value = false
  message.value = ''
  try { await fn() }
  catch (e) {
    failure.value = true
    const detail = e.response?.data?.detail
    message.value = typeof detail === 'string' ? detail : '无法完成操作，请检查配置后重试。'
  } finally { busy.value = false }
}
async function load() { models.value = (await api.get('/chat/models')).models }
function reload() { return run(load) }
onMounted(reload)
function cancel() { form.value = null; message.value = '' }
function edit(model, group, template) {
  run(async () => {
    preset.value = !!template
    const local = group && isLocal(group)
    const saved = model ? await api.get(path(model.id) + '/configuration') : {}
    form.value = {
      name: '', provider_name: group?.name || '', provider_type: local ? 'local' : 'cloud',
      base_url: '', model_name: '', requires_api_key: !local, temperature: 0, supports_vision: false,
      ...(template ? personalConnection(template) : {}), ...saved, api_key: '',
    }
  })
}
function changeType() {
  const local = form.value.provider_type === 'local'
  form.value.requires_api_key = !local
  form.value.api_key = ''
  if (local && !form.value.id) {
    form.value.provider_name ||= 'Ollama'
    form.value.base_url ||= 'http://host.docker.internal:11434/v1'
  }
}
function save(event) {
  const use = event.submitter?.value === 'use'
  run(async () => {
    const { id, has_api_key, ...data } = form.value
    if (!data.requires_api_key) data.api_key = ''
    const saved = id ? await api.put(path(id), data) : await api.post('/chat/models', data)
    cancel()
    query.value = ''
    refresh()
    if (use && saved.available) return emit('use-model', saved)
    await load()
    message.value = '模型连接已保存'
  })
}
function remove(model) {
  if (!confirm('删除「' + model.name + '」的模型连接和已保存密钥？')) return
  run(async () => {
    await api.delete(path(model.id))
    refresh()
    await load()
    message.value = '模型连接已删除'
  })
}
</script>

<style scoped>
.provider-center { color:var(--gray-900); font-size:13px; }
.row, button, .search, footer, .check { display:flex; align-items:center; gap:8px; }
.title { justify-content:space-between; margin-bottom:10px; }
h2 { font:600 18px/1.5 var(--font-sans); margin:0; }
button, input, select { font:inherit; color:inherit; background:var(--raised); border:1px solid var(--gray-150); border-radius:7px; padding:7px 10px; }
button { cursor:pointer; flex:none; justify-content:center; gap:5px; white-space:nowrap; transition:background .14s; }
button:hover { background:var(--gray-50); }
button.accent { background:#087b8e; color:white; border-color:transparent; }
button.accent:hover { background:#076c7d; }
button:disabled { cursor:default; opacity:.5; }
p,small { margin:0; color:var(--gray-600); line-height:1.7; }
small { font-size:12px; }
p[role=status] { color:var(--green); padding:8px 0; }
p.failure[role=status],.remove:hover { color:var(--color-error-700); }
.filters { margin:18px 0; }
.search { flex:1; min-width:0; border:1px solid var(--gray-150); border-radius:7px; padding-inline:10px; color:var(--gray-500); }
.search input { width:100%; min-width:0; padding:7px 0; color:var(--gray-900); background:none; border:none; outline:none; }
.search:focus-within, fieldset input:focus, select:focus { outline:1px solid var(--accent); }
article { border:1px solid var(--gray-150); border-radius:11px; margin-bottom:14px; }
header { padding:10px 14px; background:var(--gray-25); border-radius:11px 11px 0 0; }
.symbol { display:grid; place-items:center; height:28px; width:28px; border-radius:8px; background:var(--accent-soft); color:var(--accent); flex:none; }
header button { margin-left:auto; }
strong { font-size:14px; font-weight:560; overflow-wrap:anywhere; }
.connection { border-top:1px solid var(--gray-100); padding:12px 14px; gap:2px; }
article button { color:var(--gray-600); border:none; background:transparent; padding:7px; }
article button.configure { color:var(--accent); }
article button:hover { background:var(--gray-100); color:var(--gray-950); }
.copy { display:grid; flex:1; min-width:0; overflow-wrap:anywhere; gap:2px; }
.copy strong { font-size:13px; }
i { display:inline-block; width:6px; height:6px; background:var(--gray-400); border-radius:50%; vertical-align:middle; margin-right:6px; }
i.ready { background:var(--green); }
fieldset { padding:0; margin:20px 0; min-width:0; border:none; display:grid; gap:17px; }
.pair { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; align-items:end; }
fieldset label { color:var(--gray-700); min-width:0; }
fieldset input:not([type=checkbox]), select { width:100%; margin-top:7px; color:var(--gray-950); }
.check { min-height:30px; }
input[type=checkbox] { accent-color:var(--accent); }
footer { justify-content:flex-end; border-top:1px solid var(--gray-100); padding-top:16px; }
@media (max-width:680px) {
  .pair { grid-template-columns:minmax(0,1fr); }
  .connection, header { padding:10px; }
  article button { padding:6px; }
}
</style>
