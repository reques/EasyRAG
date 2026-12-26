// Run from frontend using puppeteer-core and Chrome. All API responses are local fixtures.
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
  page.on('pageerror', e => errors.push(e.message))
  page.on('console', m => { if (m.text().includes('[Vue warn]')) errors.push(m.text()) })
  page.setDefaultTimeout(8500)
  await page.setViewport({ width: 1366, height: 900 })
  await page.evaluateOnNewDocument(() => {
    localStorage.setItem('token', 'fixture')
    localStorage.setItem('user', JSON.stringify({ user_id: 'test' }))
  })
  const doc = { id: 'file', status: 'completed', filename: '制度.txt', file_type: 'txt' }
  const entity = { name: '服务团队', entity_type: '组织', source_file: doc.filename, source_chunks: '制度.txt#2' }
  const hit = { rank: 1, source: doc.filename, file_id: 'file', content: '服务团队负责维护。', chunk_index: 2 }
  const docs = [doc]
  const run = { id: 'build-id', status: 'running', processed_chunks: 3, total_chunks: 10 }
  const fixtures = {
    '/chat/conversations': [], '/chat/workspaces': [], '/chat/workspace-sections': [],
    '/evaluation/runs': [], '/evaluation/metric-catalog': [], '/evaluation/datasets': [],
    '/evaluation/benchmarks': [{ id: 'bench', name: '基础检索', status: 'active', metrics: {} }],
    '/evaluation/benchmarks/bench/runs': { id: 'run', status: 'completed' },
    '/chat/skills': { skills: [] }, '/chat/models': { models: [{ id: 'model', name: 'Model', available: true }] }, '/agents': { agents: [] },
    '/memory/facts': [], '/memory/episodes': [],
    '/knowledge/bases': [{ id: 'kb', name: '公共资料' }, { id: 'other', name: '第二个库' }],
    '/knowledge/bases/other/files': [],
    '/knowledge/bases/kb/files': docs,
    '/knowledge/bases/kb/files/file/preview': { ...doc, text_content: hit.content },
    '/knowledge/bases/kb/retrieval/test': { query: '谁负责维护', total: 11, results: [
      ...Array.from({ length: 10 }, (_, i) => ({ ...hit, rank: i + 2, content: '一般规定', chunk_index: i + 3 })),
      hit,
    ] },
    '/knowledge/bases/kb/graph': { entities: [{ ...entity, source_file: '别处.txt' }, entity], relations: [] },
    '/knowledge/bases/kb/graph/neighbors': { neighbors: [], total: 0 },
    '/knowledge/bases/kb/graph/build': { run_id: run.id },
    '/knowledge/bases/kb/graph/status': { run },
  }
  let uploads = 0
  await page.setRequestInterception(true)
  page.on('request', req => {
    const path = new URL(req.url()).pathname
    if (!path.startsWith('/api/')) return req.continue()
    const key = path.replace('/api/v1', '')
    let data = fixtures[key] || {}
    if (key.endsWith('/upload')) {
      if (key !== '/knowledge/bases/kb/upload') errors.push('wrong upload destination')
      if (!uploads++) return req.respond({ status: 503, body: '' })
      data = { file_id: 'new' }
      docs.push({ id: 'new', filename: '新增.txt', status: 'processing', progress: 63, progress_message: '向量化中' })
    }
    req.respond({ status: 200, contentType: 'application/json', body: JSON.stringify(data) })
  })
  const show = selector => page.waitForSelector(selector, { visible: true })
  const gone = selector => page.waitForSelector(selector, { hidden: true })
  const click = async selector => { await show(selector); await page.click(selector) }
  const command = async term => {
    await page.keyboard.down('Control')
    await page.keyboard.press('k')
    await page.keyboard.up('Control')
    await show('dialog .switch-input')
    await page.type('.switch-input input', term)
    await page.waitForFunction(term => document.querySelector('.switch-option')?.textContent.includes(term), {}, term)
    await page.keyboard.press('Enter')
    await gone('.switch-input')
  }
  await page.goto(server.resolvedUrls.local[0] + 'knowledge')
  await click('[aria-label="列表视图"]')
  await page.focus('.pane-handle')
  await page.keyboard.press('ArrowRight')
  await page.waitForFunction(() => localStorage.getItem('easyrag.sidebarWidth') === '270')
  await page.reload()
  await show('.kbw-library-grid.as-list')
  assert.equal(await page.$eval('.sidebar', el => el.offsetWidth), 270)
  await command('制度.txt')
  await show('.file-dialog')
  await page.keyboard.press('Escape')
  await gone('.file-dialog')
  await click('[title="上传文件"]')
  await page.$eval('dialog input[type=file]', input => {
    const transfer = new DataTransfer()
    transfer.items.add(new File(['数据'], '新增.txt'))
    input.files = transfer.files
    input.dispatchEvent(new Event('change', { bubbles: true }))
  })
  await click('dialog .ui-button--primary')
  await show('.kbw-selected-file.is-failed')
  await page.keyboard.press('Escape')
  await gone('dialog')
  await command('第二个库')
  await page.waitForFunction(() => location.search.includes('other'))
  await command('任务中心')
  await click('.job-center .retry')
  await page.waitForFunction(() => document.querySelector('.job-center')?.textContent.includes('63%'))
  assert.equal(uploads, 2)
  await page.keyboard.press('Escape')
  await gone('dialog')
  await click('.nav-pages a[href="/memory"]')
  await show('.memory-page')
  await page.goto(server.resolvedUrls.local[0] + 'knowledge?kb=kb&tab=files')
  await show('.kb-header')
  await click('.app-topbar .task-trigger')
  await page.waitForFunction(() => document.querySelector('.job-center')?.textContent.includes('向量化中'))
  docs[1].status = 'completed'
  await show('.job-list .done')
  await page.keyboard.press('Escape')
  await gone('dialog')
  await page.waitForFunction(() => document.querySelector('.kb-files-page').textContent.includes('新增.txt'))
  await command('公共资料')
  await gone('.page-enter-active')
  await click('.ui-tabs button:nth-child(2)')
  await page.type('.kbw-query-card textarea', '谁负责维护')
  await click('.kbw-query-card .ui-button--primary')
  await show('.graph-passage button')
  const previousY = await page.$eval('.graph-passage button', el => {
    el.scrollIntoView({ block: 'center' })
    return document.querySelector('.kbw-detail-scroll').scrollTop
  })
  assert.ok(previousY > 0)
  await click('.graph-passage button')
  await show('.kbw-graph-stage canvas')
  await show('.entity-snippet')
  assert.match(await page.$eval('.kbw-node-source', el => el.textContent), /制度.txt/)
  await click('.entity-snippet')
  await show('.file-dialog mark')
  await page.keyboard.press('Escape')
  await gone('dialog')
  await click('.entity-evidence .hit-actions button:last-child')
  await show('.graph-passage button')
  assert.equal(await page.$eval('.kbw-detail-scroll', el => el.scrollTop), previousY)
  await click('.ui-tabs button:nth-child(3)')
  await click('.build-graph')
  await click('dialog .ui-button--primary')
  await gone('dialog')
  await click('.app-topbar .task-trigger')
  await page.waitForFunction(() => document.querySelector('.job-center')?.textContent.includes('30%'))
  run.status = 'completed'
  await gone('.job-list .running')
  await click('.job-center .clear')
  await gone('.job-list article')
  await page.keyboard.press('Escape')
  await gone('dialog')
  await click('.ui-tabs button:nth-child(4)')
  await click('.kb-evaluation-nav button:last-child')
  await click('[title="运行基准"]')
  await click('.app-topbar .task-trigger')
  await show('.job-list .done')
  assert.match(await page.$eval('.job-list', el => el.textContent), /基础检索/)
  await page.keyboard.press('Escape')
  await gone('dialog')
  await command('恢复默认侧栏布局')
  await page.waitForFunction(() => document.querySelector('.sidebar').offsetWidth === 258)
  for (const width of [1366, 390]) {
    await page.setViewport({ width, height: 844, hasTouch: width === 390, isMobile: width === 390 })
    await show('.kb-actions button:last-child')
    assert.ok(await page.evaluate(() => document.querySelector('.kb-actions button:last-child').getBoundingClientRect().right
      <= document.querySelector('.app-topbar-meta').getBoundingClientRect().left))
  }
  await click('.app-topbar .task-trigger')
  assert.ok(await page.$eval('.job-center', el => el.scrollWidth <= el.clientWidth))
  await page.keyboard.press('Escape')
  await gone('dialog')
  await page.setViewport({ width: 1366, height: 900 })
  await show('.kb-header')
  await command('新建会话')
  await show('.chat-input textarea')
  await gone('.page-enter-active')
  await page.evaluate(async () => {
    const { default: api } = await import('/src/api/index.js')
    api.streamChat = async (url, body, emit, options) => {
      options.onStream({ conversationId: '11111111-2222-4333-8444-555555555555', streamId: 'agent-1' })
      await new Promise(resolve => { window.finishAgent = resolve })
      emit({ type: 'done', content: '已完成' })
    }
  })
  await page.type('.chat-input textarea', '测试')
  await click('.btn-send:enabled')
  await click('.app-topbar .task-trigger.busy')
  await show('.job-list .running')
  await page.evaluate(() => window.finishAgent())
  await page.waitForFunction(() => document.querySelector('.job-center')?.textContent.includes('回答已生成'))
  assert.deepEqual(errors, [])
  console.log('Passed command search, sidebar persistence, retry isolation, task recovery, entity linkage and graph build.')
} finally {
  await browser?.close()
  await server.close()
}
