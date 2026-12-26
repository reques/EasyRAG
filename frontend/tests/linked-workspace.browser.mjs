// Run from frontend with puppeteer-core and local Chrome. No requests reach the backend.
import assert from 'node:assert/strict'
import { createServer } from 'vite'
import puppeteer from 'puppeteer-core'

const server = await createServer({ server: { host: '127.0.0.1', port: 5197 } })
let browser
try {
  await server.listen()
  browser = await puppeteer.launch({
    executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true,
  })
  const page = await browser.newPage()
  const errors = []
  page.on('pageerror', e => errors.push(e.message))
  page.on('console', msg => { if (msg.text().includes('[Vue warn]')) errors.push(msg.text()) })
  page.setDefaultTimeout(6000)
  await page.setViewport({ width: 1366, height: 900 })
  await page.evaluateOnNewDocument(() => localStorage.setItem('token', 'fixture'))
  const id = '11111111-2222-4333-8444-555555555555'
  const session = { id, title: '历史问题', has_messages: true }
  const doc = { id: 'file', filename: '服务说明.md', file_type: 'md', status: 'completed', created_at: '2026-06-01' }
  const source = { title: doc.filename, file_id: doc.id, knowledge_base_id: 'kb', citation: 'K1', excerpt: '响应时间为 4 小时。', cited: true }
  let rawAvailable = true
  const facts = []
  const responses = {
    '/agents': { agents: [], tools: [] },
    '/chat/models': { models: [{ id: 'model', available: true, name: 'Model' }] },
    '/chat/skills': { skills: [{ id: 'skill', name: '学术检索' }] },
    '/chat/conversations': [session], '/chat/workspaces': [], '/chat/workspace-sections': [],
    ['/chat/conversations/' + id]: session,
    ['/chat/conversations/' + id + '/history']: { messages: [
      { role: 'user', content: '响应时间多久？' },
      { role: 'assistant', content: '4 小时 [K1]。代码 `[K1]` [K8]', meta: { sources: [source], trace_id: 'tr' } },
    ] },
    ['/chat/conversations/' + id + '/traces']: { traces: [{ id: 'tr', events: [
      { id: 't', type: 'tool_call', status: 'error', metadata: { tool: 'docs__read' }, input: '参数', output: '不可用' },
    ] }] },
    '/memory/facts': facts, '/memory/episodes': [],
    '/knowledge/bases': [{ id: 'kb', name: '公司资料' }],
    '/knowledge/bases/kb/files': [doc],
    '/knowledge/bases/kb/files/file/preview': { ...doc, text_content: '服务承诺\n'.repeat(60) + source.excerpt + '\n附件\n'.repeat(40) },
    '/knowledge/bases/kb/retrieval/test': { query: '服务时间？', total: 1, results: [
      { rank: 1, file_id: 'file', source: doc.filename, score: 0.96, content: source.excerpt }] },
    '/mcp/overview': { can_manage: false, servers: [{ server_id: 'docs', running: true, tools: [{ name: 'read' }] }] },
  }
  await page.setRequestInterception(true)
  page.on('request', req => {
    const path = new URL(req.url()).pathname
    if (!path.startsWith('/api/')) return req.continue()
    const key = path.replace('/api/v1', '')
    if (key.startsWith('/mcp/') && key !== '/mcp/overview') errors.push(key)
    if (key.endsWith('/files/file/raw')) {
      if (!rawAvailable) return req.respond({ status: 503, body: '' })
      return req.respond({ status: 200, contentType: 'application/pdf', body: '%PDF-1.4\n%%EOF' })
    }
    let data = responses[key] || {}
    if (key === '/memory/facts' && req.method() === 'POST') {
      data = { id: 'fact', ...JSON.parse(req.postData()) }
      facts.push(data)
    }
    req.respond({ status: 200, contentType: 'application/json', body: JSON.stringify(data) })
  })
  const show = selector => page.waitForSelector(selector, { visible: true })
  const gone = selector => page.waitForSelector(selector, { hidden: true })
  const click = async selector => { await show(selector); await page.click(selector) }
  const input = '.chat-input textarea'
  const visit = async (path, selector) => {
    await click('.nav-pages a[href="' + path + '"]')
    await show(selector)
    await gone('.page-enter-active')
  }
  await page.goto(server.resolvedUrls.local[0] + '?session=' + id)
  await show('.message-text [data-cite]')
  assert.equal(await page.$$eval('[data-cite]', nodes => nodes.length), 1)
  await page.hover('[data-cite]')
  await show('.citation-hint')
  await click('[data-cite]')
  await show('.task-panel mark')
  await gone('.task-panel-drawer-enter-active')
  assert.equal(await page.$eval('mark', node => node.textContent), source.excerpt)
  assert.ok(await page.$eval('.preview-text-wrap', el => el.scrollTop > 0))
  await page.$eval('mark', el => {
    const range = document.createRange()
    range.selectNodeContents(el)
    window.getSelection().removeAllRanges()
    window.getSelection().addRange(range)
    el.dispatchEvent(new MouseEvent('mouseup', { bubbles: true }))
  })
  await click('.file-dialog footer button:nth-of-type(2)')
  await gone('.file-dialog')
  assert.match(await page.$eval(input, el => el.value), /请解释.*\n> 响应时间/)
  await show('.kb-scope .clear')
  await click('.save-fact')
  await page.$eval('.fact-editor textarea', el => {
    el.value = '偏好简洁回复'
    el.dispatchEvent(new Event('input', { bubbles: true }))
  })
  await click('dialog .ui-button--primary')
  await gone('dialog')
  assert.equal(facts[0].source_conversation_id, id)
  await click('.trace-service')
  await show('.mcp-card.targeted li.targeted')
  assert.equal(await page.$('.mcp-card-footer'), null)
  await click('.tool-origin a')
  await show('.save-fact')
  await visit('/memory', '.memory-origin')
  await click('.memory-origin')
  await show('[data-cite]')
  assert.equal(new URL(page.url()).searchParams.get('session'), id)
  await visit('/knowledge', '.kbw-library-card')
  await click('.kbw-library-card')
  await click('[title="文件操作"]')
  await click('.file-menu button:nth-of-type(2)')
  await show('.kb-scope .clear')
  await page.waitForFunction(() => document.querySelector('.kb-scope .trigger').title.includes('服务说明'))
  await page.evaluate(async () => {
    const { default: api } = await import('/src/api/index.js')
    api.streamChat = async (_, body, emit) => {
      window.requestBody = JSON.parse(JSON.stringify(body))
      emit({ type: 'done', content: '完成' })
    }
  })
  await page.type(input, '请概括')
  await click('.btn-send:enabled')
  await page.waitForFunction(() => window.requestBody)
  assert.deepEqual(await page.evaluate(() => window.requestBody.knowledge_scope), { mode: 'selected', base_id: 'kb', file_id: 'file' })
  await click('.kb-scope .clear')
  await page.type(input, '@')
  await show('.composer-picker .files')
  await page.keyboard.press('ArrowRight')
  await page.keyboard.type('服务')
  await page.waitForFunction(() => document.querySelector('.composer-picker .choices')?.textContent.includes('服务说明'))
  await page.keyboard.press('Enter')
  await show('.kb-scope .clear')
  await page.type(input, '@')
  await page.keyboard.press('Tab')
  await page.waitForFunction(() => document.querySelector('.composer-picker .choices')?.textContent.includes('偏好简洁回复'))
  await page.keyboard.press('Enter')
  await page.type(input, '/学术')
  await show('.composer-picker .choices')
  await page.keyboard.press('Enter')
  await show('.selected-skill-chip')
  assert.match(await page.$eval(input, el => el.value), /偏好简洁回复/)
  await visit('/knowledge', '.ui-tabs')
  await click('.ui-tabs button:nth-child(2)')
  await page.type('.kbw-query-card textarea', '服务时间？')
  await click('.kbw-query-card .ui-button--primary')
  await click('.hit-actions button:first-child')
  await show('dialog mark')
  await page.keyboard.press('Escape')
  await click('.hit-actions button:last-child')
  await show(input)
  await page.waitForFunction(() => document.querySelector('.chat-input textarea').value.includes('服务时间？'))
  // Reopen the conversation on a phone with a PDF reference.
  source.title = '手册.pdf'
  source.page_start = 3
  const preview = responses['/knowledge/bases/kb/files/file/preview']
  Object.assign(preview, { file_type: 'pdf', filename: source.title })
  await page.setViewport({ width: 390, height: 844, isMobile: true, hasTouch: true })
  await page.goto(server.resolvedUrls.local[0] + '?session=' + id)
  await click('[data-cite]')
  await show('.task-panel[aria-modal=true] iframe')
  await gone('.task-panel-drawer-enter-active')
  assert.match(await page.$eval('.preview-frame', n => n.src), /#page=3$/)
  await page.tap('.pdf-toggle')
  await show('.task-panel mark')
  assert.ok(await page.$eval('.file-dialog', el => el.scrollWidth <= el.clientWidth))
  await page.tap('.pdf-toggle')
  await show('.preview-frame')
  await page.tap('.preview-header [aria-label="关闭文件预览"]')
  await gone('.task-panel')
  rawAvailable = false
  await page.tap('[data-cite]')
  await show('.task-panel .preview-note')
  await show('.task-panel mark')
  assert.deepEqual(errors, [])
  console.log('Passed citation, selection, scoped question, memory handoff, MCP read-only, @ / picker retrieval, mobile PDF and text fallback.')
} finally {
  await browser?.close()
  await server.close()
}
