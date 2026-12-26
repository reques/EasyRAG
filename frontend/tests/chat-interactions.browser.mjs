// Run with local Chrome and puppeteer-core. All API calls are isolated.
import assert from 'node:assert/strict'
import { createServer } from 'vite'
import puppeteer from 'puppeteer-core'

const server = await createServer({ server: { host: '127.0.0.1', port: 5199 } })
let browser
try {
  await server.listen()
  browser = await puppeteer.launch({
    executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true,
  })
  const page = await browser.newPage()
  const errors = []
  page.on('pageerror', err => errors.push(err.message))
  page.on('console', msg => { if (msg.text().includes('[Vue warn]')) errors.push(msg.text()) })
  page.setDefaultTimeout(8000)
  await page.setViewport({ width: 1366, height: 900 })
  await page.evaluateOnNewDocument(() => localStorage.setItem('token', 'ui-fixture'))
  const responses = {
    '/chat/models': { models: [{ id: 'demo', name: 'Demo', available: true }] },
    '/agents': { agents: [], tools: [] },
    '/chat/conversations': [{ id: 'saved', title: '已有会话', has_messages: true }],
    '/chat/conversations/saved/history': { messages: [] }, '/chat/workspaces': [], '/chat/workspace-sections': [],
    '/memory/facts': [], '/memory/episodes': [], '/knowledge/bases': [],
  }
  await page.setRequestInterception(true)
  page.on('request', req => {
    const { pathname } = new URL(req.url())
    if (!pathname.startsWith('/api/')) return req.continue()
    const path = pathname.replace('/api/v1', '')
    return req.respond({ contentType: 'application/json', body: JSON.stringify(responses[path] || {}) })
  })
  const visible = selector => page.waitForSelector(selector, { visible: true })
  const gone = selector => page.waitForSelector(selector, { hidden: true })
  const textarea = '.chat-input textarea'
  const gap = () => page.$eval('.chat-messages', el => el.scrollHeight - el.clientHeight - el.scrollTop)
  const top = () => page.$eval('.chat-messages', el => el.scrollTop)
  const settle = () => page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))
  const emit = event => page.evaluate(e => window.emitChat(e), event)
  const finish = () => page.evaluate(() => {
    window.emitChat({ type: 'done', elapsed_seconds: 2 })
    window.finishChat()
  })
  await page.goto(server.resolvedUrls.local[0])
  await visible('.sidebar-collapse')
  await visible('.workspace-conversation-link[title^="已有会话"]')
  await page.click('.workspace-conversation-link[title^="已有会话"]', { clickCount: 2 })
  await visible('#workspace-name')
  assert.equal(await page.$eval('#workspace-name', el => el.value), '已有会话')
  await page.keyboard.press('Escape')
  await gone('.workspace-dialog')
  await page.click('.compose-entry')
  await page.click('.sidebar-collapse')
  await visible('.sidebar-expand')
  await page.reload()
  await visible('.sidebar-expand')
  await page.click('.sidebar-expand')
  await visible('.starter-grid')
  await page.focus(textarea)
  await page.keyboard.down('Control')
  await page.keyboard.press('b')
  await visible('.sidebar-expand')
  await page.keyboard.press('b')
  await page.keyboard.up('Control')
  await visible('.sidebar-collapse')
  await page.evaluate(async () => {
    const { default: api } = await import('/src/api/index.js')
    api.streamChat = (url, body, cb) => new Promise(resolve => {
      window.lastRequest = body
      window.emitChat = cb
      window.finishChat = resolve
    })
  })
  const singleLine = await page.$eval(textarea, el => el.offsetHeight)
  await page.$eval(textarea, el => {
    el.value = '换行测试\n'.repeat(20)
    el.dispatchEvent(new Event('input', { bubbles: true }))
  })
  await page.waitForFunction(height => document.querySelector('.chat-input textarea').offsetHeight > height, {}, singleLine)
  await page.click('.starter-grid button:nth-child(3)')
  await page.waitForFunction(height => document.querySelector('.chat-input textarea').offsetHeight === height, {}, singleLine)
  assert.equal(await page.$eval('.deep-research-toggle', el => el.ariaPressed), 'true')
  await visible('.btn-send:enabled')
  await page.$eval(textarea, el => el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', isComposing: true, bubbles: true })))
  assert.equal(await page.evaluate(() => window.lastRequest), undefined)
  await page.evaluate(() => {
    const transfer = new DataTransfer()
    transfer.items.add(new File(['not an image'], 'note.txt', { type: 'text/plain' }))
    window.drag = type => document.querySelector('.chat-main').dispatchEvent(new DragEvent(type, { dataTransfer: transfer, bubbles: true }))
    window.drag('dragover')
  })
  await visible('.chat-drop')
  await page.evaluate(() => window.drag('drop'))
  await visible('.image-attach-error')
  await page.evaluate(() => {
    const transfer = new DataTransfer()
    transfer.items.add(new File(['<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"/>'], 'demo.svg', { type: 'image/svg+xml' }))
    document.querySelector('.chat-main').dispatchEvent(new DragEvent('drop', { dataTransfer: transfer, bubbles: true }))
  })
  await visible('.image-attach-preview')
  await page.click('.image-attach-remove')
  await page.evaluate(() => {
    const composer = document.querySelector('.chat-input-inner')
    const animate = composer.animate.bind(composer)
    composer.animate = (frames, opts) => {
      window.firstOffset = frames[0].transform
      return animate(frames, opts)
    }
  })
  await page.click('.btn-send')
  await visible('.btn-stop')
  assert.equal(await page.evaluate(() => window.lastRequest.deep_research), true)
  assert.match(await page.evaluate(() => window.firstOffset), /, -[1-9]\d{2}/)
  await emit({ type: 'agent_event', event: { id: 'calc', type: 'tool_call', status: 'running', metadata: { tool: 'calculator', tool_call_id: '1' } } })
  await visible('.trace-flow .status-running')
  assert.equal(await page.$('.message-text.typing'), null)
  await emit({ type: 'agent_event', event: { id: 'result', type: 'tool_result', status: 'completed', output: '4', metadata: { tool: 'calculator', tool_call_id: '1', elapsed_ms: 123 } } })
  await visible('.trace-flow .trace-success')
  const delta = { type: 'delta', content: '这是一段持续生成的内容。\n\n'.repeat(65) }
  await emit(delta)
  await settle()
  assert.ok(await gap() < 4)
  await page.$eval('.chat-messages', el => { el.scrollTop = 300 })
  await visible('.jump-latest')
  const reading = await top()
  await emit(delta)
  await settle()
  assert.equal(await top(), reading)
  await page.click('.nav-pages a[href="/memory"]')
  await visible('.memory-page')
  await emit(delta)
  await page.click('.nav-pages a[href="/"]')
  await visible('.jump-latest')
  await gone('.page-enter-active')
  assert.equal(await top(), reading)
  await page.click('.jump-latest')
  await gone('.jump-latest')
  await emit(delta)
  await settle()
  assert.ok(await gap() < 4)
  await finish()
  await gone('.btn-stop')
  await gone('.trace-flow')
  assert.match(await page.$eval('.trace-toggle', el => el.textContent), /已完成 1 步.*2 秒/)
  await page.click('.trace-toggle')
  await visible('.trace-flow')
  await page.click('.trace-toggle')
  await page.type(textarea, '检查旧版进度')
  await page.click('.btn-send')
  await visible('.btn-stop')
  await emit({ type: 'status', step: 'retrieve', detail: '搜索资料' })
  await visible('.process-log')
  await emit(delta)
  await settle()
  await page.$eval('.chat-messages', el => { el.scrollTop = 450 })
  await visible('.jump-latest')
  const previous = await top()
  await emit({ type: 'status', step: 'generate', detail: '撰写回答' })
  await emit(delta)
  await finish()
  await gone('.btn-stop')
  await settle()
  assert.equal(await top(), previous)
  await page.click('.jump-latest')
  await gone('.jump-latest')
  await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'reduce' }])
  await page.setViewport({ width: 390, height: 844 })
  await page.type(textarea, '再次测试')
  await page.click('.btn-send')
  await visible('.btn-stop')
  await emit({ type: 'agent_event', event: { id: 'error', type: 'tool_call', status: 'error', output: '工具不可用', metadata: { tool: 'web_search' } } })
  await finish()
  await visible('.trace-flow .status-error .trace-operation-details')
  assert.equal(await page.$eval('.chat-main', el => el.scrollWidth <= el.clientWidth), true)
  assert.deepEqual(errors, [])
  console.log('Passed sidebar persistence, research, IME, image drops, stream following, reading position and trace states.')
} finally {
  await browser?.close()
  await server.close()
}
