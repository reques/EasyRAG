<template>
  <dialog ref="dialog" aria-label="设置" aria-modal="true" @close="$emit('close')" @click.self="dialog.close()">
    <div class="center">
      <nav aria-label="设置分类">
        <button class="close" aria-label="关闭设置" @click="dialog.close()"><X :size="18" /></button>
        <button v-for="[id, icon, label] in tabs" :key="id" :aria-current="id === tab ? 'page' : undefined"
          :disabled="busy" @click="open(id)"><component :is="icon" :size="18" />{{ label }}</button>
      </nav>
      <section ref="body" :aria-busy="busy">
        <div v-if="notice" role="status" :class="['notice', { error }]">{{ notice }}</div>
        <p v-if="!me"><button v-if="error" @click="open('profile')">重新加载</button><span v-else>正在加载设置…</span></p>
        <template v-else-if="tab === 'profile'">
          <h2>账户设置</h2>
          <form class="card" @submit.prevent="saveProfile">
            <div class="line"><strong>{{ me.username }}</strong><small>{{ me.admin ? '管理员' : '个人账户' }}</small></div>
            <label>显示名称<input v-model.trim="profile.display_name" maxlength="128" /></label>
            <label>邮箱<input type="email" v-model.trim="profile.email" maxlength="256" autocomplete="email" /></label>
            <details><summary>修改密码</summary>
              <label>当前密码<input type="password" v-model="profile.current_password" autocomplete="current-password" /></label>
              <label>新密码<input type="password" v-model="profile.password" minlength="8" placeholder="至少 8 个字符" autocomplete="new-password" /></label>
            </details>
            <button class="primary" :disabled="busy">保存更改</button>
          </form>
          <details class="card">
            <summary>个人访问令牌</summary>
          <p>在请求头中使用 Authorization: Bearer &lt;密钥&gt;。密钥可代表你访问业务接口，请妥善保管。</p>
          <form class="card" @submit.prevent="createKey">
            <label>密钥名称<input required v-model.trim="name" placeholder="例如，本地开发" maxlength="80" /></label>
            <button class="primary" :disabled="busy || !name">创建密钥</button>
          </form>
          <div v-if="secret" class="card">
            <div class="line"><strong>密钥仅显示一次，请立即复制</strong><button @click="copyKey">复制</button></div>
            <code>{{ secret }}</code>
          </div>
          <div v-for="key in keys" :key="key.id" class="card line">
            <div><strong>{{ key.name }}</strong><p>{{ key.prefix }}… · {{ new Date(key.created_at).toLocaleDateString() }}</p></div>
            <button class="danger" :disabled="busy" @click="revoke(key)">撤销</button>
          </div>
          <p v-if="!keys.length && !busy">还没有个人访问令牌。</p>
          </details>
        </template>
        <template v-else-if="tab === 'keys'">
          <ModelProviders @use-model="$emit('use-model', $event)" />
        </template>
        <template v-else-if="tab === 'general'">
          <h2>基本设置</h2>
          <div class="card">
            <div class="line"><strong>外观主题</strong><ThemeSwitch /></div>
            <label>发送消息<select v-model="sendKey" @change="saveShortcut">
              <option value="enter">Enter 发送，Shift + Enter 换行</option>
              <option value="modifier">Ctrl / ⌘ + Enter 发送，Enter 换行</option>
            </select></label>
            <p>这些偏好保存在当前浏览器中。</p>
          </div>
        </template>
        <template v-else-if="tab === 'ocr'">
          <h2>默认 OCR 方法</h2>
          <div class="card">
            <label>默认 OCR 解析引擎
              <select :disabled="!me.admin || busy || !engine" :value="engine" @change="changeEngine">
                <option v-for="(title, value) in engines" :key="value" :value="value">{{ title }}</option>
              </select>
            </label>
            <p v-if="engine === 'official'">此引擎会将待识别文件上传到 MinerU 官方云。</p>
            <p v-if="!me.admin">系统默认设置适用于知识库图片、PDF 和非视觉模型的图片问答。仅管理员可修改。</p>
            <button v-if="config.OCR_ENGINE?.source === 'database'" :disabled="busy" @click="patch('OCR_ENGINE','')">恢复环境默认值</button>
          </div>
          <template v-if="!me.admin">
            <h2>OCR 服务</h2>
            <div class="card" v-for="[key,title,description] in providers" :key="key">
              <div class="line"><strong>{{ title }}</strong><small>管理员配置</small></div>
              <p>{{ description }}</p>
            </div>
          </template>
          <template v-else>
            <h2>OCR 服务配置</h2>
            <p>仅展示需要配置的服务。保存空值会清除数据库配置，并读取对应环境变量。</p>
            <form class="card" v-for="[key,title,description,label] in providers" :key="key" @submit.prevent="patch(key,draft)">
              <div class="line">
                <div><strong>{{ title }}</strong><p>{{ description }}</p></div>
                <button v-if="editing !== key" type="button" :disabled="busy" @click.prevent="editProvider(key)">编辑</button>
                <div class="actions" v-else>
                  <button type="button" @click="editing = ''">取消</button>
                  <button class="primary" :disabled="busy">保存</button>
                </div>
              </div>
              <label>{{ label }}
                <input v-if="editing === key" v-model.trim="draft" :type="key === 'MINERU_API_KEY' ? 'password' : 'url'"
                  autocomplete="off" maxlength="2048" placeholder="留空保存可恢复环境变量" />
                <input v-else disabled :value="config[key]?.source === 'database' ? config[key].value || '已在数据库中配置' : ''"
                  :placeholder="config[key]?.configured ? '已通过 ' + envName(key) + ' 配置' : '读取 ' + key" />
              </label>
            </form>
          </template>
        </template>
        <template v-else-if="tab === 'users'">
          <h2>用户管理</h2>
          <input type="search" placeholder="搜索用户名或邮箱" aria-label="搜索用户" v-model.trim="query" />
          <form v-for="u in members" :key="u.id" class="card" @submit.prevent="saveUser(u)">
            <div class="line"><strong>{{ u.username }}</strong><small>{{ u.email }}</small></div>
            <div class="fields">
              <label>部门<select v-model="u.department_id"><option :value="null">未分配</option>
                <option v-for="d in org.departments" :key="d.id" :value="d.id" :disabled="!d.active">{{ d.name }}</option>
              </select></label>
              <label>角色<select v-model="u.role" :disabled="me.id === u.id || u.protected">
                <option value="user">用户</option><option value="admin">管理员</option><option value="viewer">访客</option>
              </select></label>
            </div>
            <div class="line"><label><input type="checkbox" v-model="u.active" :disabled="me.id === u.id || u.protected" /> 启用账户</label>
              <button :disabled="busy">保存</button></div>
          </form>
        </template>
        <template v-else-if="tab === 'teams'">
          <h2>部门管理</h2>
          <form v-for="d in [newTeam, ...org.departments]" :key="d.id || 'new'" class="card" @submit.prevent="saveTeam(d)">
            <strong>{{ d.id ? d.name : '新建部门' }}</strong>
            <div class="fields">
              <label>部门名称<input v-model.trim="d.name" required maxlength="128" /></label>
              <label>说明<input v-model="d.description" maxlength="512" /></label>
            </div>
            <div class="line"><label><input type="checkbox" v-model="d.active" /> 允许分配成员</label>
              <button :disabled="busy">{{ d.id ? '保存' : '创建部门' }}</button></div>
          </form>
        </template>
        <template v-else-if="tab === 'env'">
          <h2>环境变量</h2>
          <p>仅展示允许查看的运行配置。凭据和服务地址仅显示配置状态。修改部署环境后需重启服务。</p>
          <div class="card"><div class="line variable" v-for="(value,key) in env" :key="key"><code>{{ key }}</code>{{ value }}</div></div>
        </template>
      </section>
    </div>
  </dialog>
</template>

<script setup>
import { computed, ref, onMounted } from 'vue'
import { X, CircleUserRound, KeyRound, Settings, ScanText, UserRound, UsersRound, SquareTerminal } from 'lucide-vue-next'
import api from '../api'
import { useAuthStore } from '../stores/auth'
import ModelProviders from './ModelProviders.vue'
import ThemeSwitch from './ThemeSwitch.vue'

const props = defineProps({ initialTab: { type: String, default: 'profile' } })
defineEmits(['close','use-model'])
const auth = useAuthStore()
const dialog = ref(), body = ref(), tab = ref('profile')
const busy = ref(false), notice = ref(''), error = ref(false)
const me = ref(null), profile = ref({})
const keys = ref([]), name = ref(''), secret = ref('')
const config = ref({}), engine = ref(''), editing = ref(''), draft = ref('')
const org = ref({users: [], departments: []}), env = ref({}), query = ref('')
const newTeam = ref({active:true})
const sendKey = ref(localStorage.getItem('easyrag.sendKey') || 'enter')
const members = computed(() => org.value.users.filter(u =>
  [u.username,u.email].some(v => v?.toLowerCase().includes(query.value.toLowerCase()))))
const tabs = computed(() => [
  ['profile',CircleUserRound,'账户设置'], ['keys',KeyRound,'API Keys'], ['general',Settings,'基本设置'],
  ['ocr',ScanText,'OCR 配置'], ['users',UserRound,'用户管理'], ['teams',UsersRound,'部门管理'],
  ['env',SquareTerminal,'环境变量'],
].slice(0, me.value?.admin ? 7 : 4))
const engines = {rapidocr:'RapidOCR (ONNX)', mineru:'MinerU 服务', official:'MinerU Official', paddlex:'PP-Structure-V3'}
const providers = [
  ['MINERU_API_URI','MinerU 服务','配置自托管 MinerU 服务地址。','服务地址'],
  ['MINERU_API_KEY','MinerU Official','配置 MinerU 官方云服务凭证。','API Key'],
  ['PADDLEX_URI','PP-Structure-V3 服务','配置自托管 PaddleX 服务地址。','服务地址'],
]
function envName(key) { return key === 'MINERU_API_URI' ? 'MINERU_API_URI 或 MINERU_API_URL' : key }
async function run(fn, success = '') {
  if (busy.value) return
  busy.value = true
  error.value = false
  notice.value = ''
  try {
    await fn()
    notice.value = success
  } catch (e) {
    error.value = true
    const detail = e.response?.data?.detail
    notice.value = typeof detail === 'string' ? detail : '操作失败，请检查输入或稍后重试'
  } finally { busy.value = false }
}
const loadOrg = async () => { org.value = await api.get('/settings/organization') }
const loadKeys = async () => { keys.value = await api.get('/settings/keys') }
function applyConfig(data) { config.value = data; engine.value = data.OCR_ENGINE.value }
function open(id) {
  if (busy.value) return
  editing.value = secret.value = draft.value = ''
  tab.value = id
  body.value.scrollTop = 0
  run(async () => {
    if (id === 'profile' || !me.value) {
      me.value = await api.get('/settings/me')
      profile.value = {display_name: me.value.display_name || '', email: me.value.email || ''}
    }
    if (id === 'profile') await loadKeys()
    if (id === 'ocr') {
      if (me.value.admin) applyConfig(await api.get('/settings/ocr'))
      else engine.value = (await api.get('/settings/engine')).engine
    }
    if (id === 'users' || id === 'teams') await loadOrg()
    if (id === 'env') env.value = await api.get('/settings/environment')
  })
}
onMounted(() => { dialog.value.showModal(); open(props.initialTab) })

function saveProfile() {
  run(async () => {
    me.value = await api.put('/settings/me', profile.value)
    profile.value.password = profile.value.current_password = ''
    auth.user.display_name = me.value.display_name
    localStorage.setItem('user', JSON.stringify(auth.user))
  }, '账户设置已保存')
}
function saveShortcut() {
  localStorage.setItem('easyrag.sendKey', sendKey.value)
}
function createKey() {
  run(async () => {
    secret.value = (await api.post('/settings/keys', {name: name.value})).key
    name.value = ''
    await loadKeys()
  })
}
function copyKey() { run(() => navigator.clipboard.writeText(secret.value), '已复制') }
function revoke(key) {
  if (confirm('撤销后，使用该密钥的应用将立即失去访问权限。确认撤销？')) run(async () => {
    await api.delete('/settings/keys/' + key.id)
    secret.value = ''
    await loadKeys()
  }, '密钥已撤销')
}
function editProvider(key) {
  editing.value = key
  draft.value = config.value[key]?.source === 'database' ? config.value[key].value : ''
}
function changeEngine(event) {
  const value = event.target.value
  event.target.value = engine.value
  if (value === 'official' && !confirm('将全局默认引擎切换为官方云后，新识别的文件和图片会发送至 MinerU。确认切换？')) return
  patch('OCR_ENGINE', value)
}
function patch(key,value) {
  if (!value && !confirm('将清除该项数据库配置，恢复部署环境的设置。确认继续？')) return
  run(async () => {
    applyConfig(await api.patch('/settings/ocr', {[key]:value}))
    draft.value = editing.value = ''
  }, '配置已保存，下次解析时生效')
}
function saveUser(user) {
  run(() => api.put('/settings/users/' + user.id, {department_id:user.department_id,role:user.role,active:user.active}), '用户设置已保存')
}
function saveTeam(team) {
  run(async () => {
    const data = {name:team.name, description:team.description || '', active:team.active}
    if (team.id) await api.put('/settings/departments/' + team.id, data)
    else await api.post('/settings/departments', data)
    newTeam.value = {active:true}
    await loadOrg()
  }, '部门已保存')
}
</script>

<style scoped>
dialog { margin:auto; padding:0; width:min(980px,94vw); height:min(720px,84dvh); max-height:94dvh; border:1px solid var(--gray-150); border-radius:14px; background:var(--raised); color:var(--gray-900); box-shadow:0 18px 80px #0003; font-size:14px; }
dialog::backdrop { background:rgb(0 0 0 / .62); }
.center { display:grid; grid-template-columns:176px minmax(0,1fr); height:100%; }
nav { background:var(--gray-25); padding:12px 10px; border-right:1px solid var(--gray-100); overflow:auto; }
button { font:inherit; border:1px solid var(--gray-150); background:transparent; color:inherit; border-radius:6px; padding:5px 11px; cursor:pointer; transition:background .16s; white-space:nowrap; }
button:hover { background:var(--gray-50); }
button:disabled { opacity:.68; cursor:default; }
button:focus-visible, summary:focus-visible { outline:2px solid var(--accent); }
nav button { display:flex; align-items:center; gap:10px; width:100%; height:37px; border:0; border-radius:8px; color:var(--gray-700); margin-bottom:6px; }
nav button[aria-current] { color:var(--accent); background:var(--gray-100); font-weight:550; }
nav .close { width:auto; margin-bottom:8px; }
section { overflow:auto; min-width:0; padding:28px 18px; overscroll-behavior:contain; }
h2 { font-size:17px; font-weight:580; margin:0 0 13px; }
.card + h2 { margin-top:18px; }
p,small { color:var(--gray-600); line-height:1.65; font-size:13px; margin:5px 0 0; }
.card { padding:16px; border:1px solid var(--gray-100); border-radius:10px; display:grid; gap:16px; margin:12px 0; min-width:0; grid-template-columns:minmax(0,1fr); overflow-wrap:anywhere; }
.line, .actions, .fields { display:flex; align-items:center; justify-content:space-between; gap:10px; }
.fields label { flex:1; min-width:0; }
label { font-weight:520; display:block; font-size:13px; color:var(--gray-700); }
input:not([type=checkbox]), select { display:block; margin-top:8px; width:100%; min-width:0; border:1px solid var(--gray-150); background:var(--raised); color:var(--gray-950); font:400 13px/1.5 var(--font-sans); border-radius:6px; padding:6px 10px; height:34px; }
input:focus,select:focus { outline:1px solid var(--accent); }
input[type=checkbox] { accent-color:var(--accent); }
input:disabled,select:disabled { background:var(--gray-50); color:var(--gray-600); opacity:1; }
input::placeholder { color:var(--gray-500); }
strong { font-weight:570; }
.primary { background:#087b8e; color:white; border-color:transparent; justify-self:end; }
.primary:hover { background:#076c7d; }
.notice { position:sticky; top:0; z-index:1; padding:9px 12px; margin-bottom:12px; background:var(--green-tile); color:var(--green); border-radius:6px; }
.error { background:var(--color-error-50); }
.danger,.error { color:var(--color-error-700); }
summary { cursor:pointer; }
details label { margin-top:14px; }
code { font-size:12px; overflow-wrap:anywhere; }
.variable { font-size:13px; }
@media (max-width:720px) {
  .center { grid-template-columns:1fr; grid-template-rows:auto minmax(0,1fr); }
  nav { display:flex; overflow-x:auto; border-bottom:1px solid var(--gray-150); padding:7px; }
  nav button,nav .close { width:auto; margin:0; flex-shrink:0; gap:6px; }
  nav .close { position:sticky; left:0; background:var(--gray-25); }
  section { padding:18px 12px; }
  .card { padding:12px; }
  .line { flex-wrap:wrap; }
}
</style>
