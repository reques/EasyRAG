// Run from frontend with puppeteer-core and a local Chrome installation.
import assert from 'node:assert/strict'
import { createServer } from 'vite'
import puppeteer from 'puppeteer-core'

const server = await createServer({ server: { host: '127.0.0.1', port: 5198 } })
let browser
try {
  await server.listen()
  browser = await puppeteer.launch({
    executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true,
  })
  const page = await browser.newPage()
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  page.on('console', msg => {
    if (msg.text().includes('[Vue warn]')) errors.push(msg.text())
  })
  page.setDefaultTimeout(8000)
  await page.setViewport({ width: 1366, height: 900 })
  await page.evaluateOnNewDocument(() => localStorage.setItem('token', 'ui-fixture'))
  let deletes = 0
  const responses = {
    '/agents': { agents: [], tools: [] },
    '/chat/models': { models: [] },
    '/observability/overview': { models: [], tools: [], total_tokens: 0, success_rate: 0 },
    '/observability/traces': { items: [], total: 0 },
    '/evaluation/runs': [],
    '/chat/conversations': [],
    '/chat/workspaces': [],
    '/chat/workspace-sections': [],
    '/memory/facts': [{ id: 'fact', fact: '简洁回答' }],
    '/memory/episodes': [],
    '/knowledge/bases': [{ id: 'kb', name: '团队资料', description: '项目资料与常见问题' }],
    '/knowledge/bases/kb/files': [],
    '/knowledge/bases/kb/graph': {
      entities: [{ name: '团队', entity_type: '组织', source_file: '示例.txt' }],
      relations: [],
    },
    '/mcp/overview': { can_manage: false, servers: [] },
  }
  await page.setRequestInterception(true)
  page.on('request', req => {
    const { pathname } = new URL(req.url())
    if (!pathname.startsWith('/api/')) return req.continue()
    const path = pathname.replace('/api/v1', '')
    if (path === '/mcp/servers') errors.push('Read-only user requested server configuration')
    let data = responses[path] || {}
    let status = 200
    if (path === '/chat/workspaces' && req.method() === 'POST') {
      data = { id: 'workspace', ...JSON.parse(req.postData()) }
      responses[path].push(data)
    }
    if (req.method() === 'DELETE') {
      deletes++
      if (deletes === 1) {
        status = 409
        data = { detail: '稍后重试' }
      }
    }
    if (req.method() === 'PATCH') data = { id: 'fact', ...JSON.parse(req.postData()) }
    return req.respond({ status, contentType: 'application/json', body: JSON.stringify(data) })
  })
  const visible = selector => page.waitForSelector(selector, { visible: true })
  const gone = selector => page.waitForSelector(selector, { hidden: true })
  const navigate = async (path, selector) => {
    if (page.viewport().width < 760) await page.click('.sidebar-toggle')
    await page.click('.nav-pages a[href="' + path + '"]')
    await visible(selector)
    await gone('.page-enter-active')
    assert.equal(await page.$$eval('.main-content > *', nodes => nodes.length), 1)
  }

  await page.goto(server.resolvedUrls.local[0] + 'memory')
  await visible('.memory-card')
  await page.click('[aria-label="新建工作区"]')
  await visible('.workspace-dialog input')
  await page.keyboard.press('Escape')
  await gone('.workspace-dialog')
  await page.click('.sidebar-tool[aria-label="设置"]')
  await visible('dialog[aria-label="设置"]')
  await page.keyboard.press('Escape')
  await gone('dialog')
  await page.click('.app-topbar [aria-label="深色主题"]')
  assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), 'dark')
  await page.click('[title="编辑记忆"]')
  await page.type('.memory-card textarea', '，分点说明')
  await page.click('.memory-card .ui-button--primary')
  await visible('.ui-toast')
  await page.click('[aria-label="关闭通知"]')
  await gone('.ui-toast')
  await page.click('[title="删除记忆"]')
  await visible('dialog:modal')
  assert.equal(await page.evaluate(() => document.activeElement.textContent.trim()), '取消')
  await page.keyboard.press('Escape')
  await gone('dialog')
  assert.equal(deletes, 0)
  await page.click('[title="删除记忆"]')
  await page.click('dialog .ui-button--danger')
  await visible('dialog [role="alert"]')
  assert.match(await page.$eval('dialog', el => el.textContent), /稍后重试/)
  await page.click('dialog .ui-button--danger')
  await gone('dialog')
  assert.equal(deletes, 2)

  await page.evaluate(() => {
    document.addEventListener('transitionstart', event => {
      if (event.target.matches('.page-enter-active')) document.body.dataset.transitioned = 'true'
    })
  })
  await navigate('/knowledge', '.kbw-library-card')
  assert.equal(await page.evaluate(() => document.body.dataset.transitioned), 'true')
  await page.type('.kbw-catalog-section input', '不存在')
  await visible('.kbw-catalog-section .ui-state')
  await page.click('.ui-search button')
  await visible('.kbw-library-card')
  await page.click('.kbw-page-header .ui-button')
  const submit = '.kbw-modal footer .ui-button--primary'
  assert.equal(await page.$eval(submit, el => el.disabled), true)
  assert.equal(await page.evaluate(() => document.activeElement.matches('.kbw-modal input')), true)
  await page.type('.kbw-modal input', '知识库')
  assert.equal(await page.$eval(submit, el => el.disabled), false)
  await page.click('.kbw-modal footer .ui-button--secondary')
  await page.click('[aria-label="列表视图"]')
  await visible('.kbw-library-grid.as-list')
  await page.click('.kbw-library-card')
  await visible('.ui-tabs-indicator')
  await page.click('[title="上传文件"]')
  await visible('dialog .kbw-dropzone')
  await page.$eval('dialog input[type="file"][multiple]', el => {
    const transfer = new DataTransfer()
    for (const name of ['团队资料.txt', '更新.md']) transfer.items.add(new File(['测试'], name))
    el.files = transfer.files
    el.dispatchEvent(new Event('change', { bubbles: true }))
  })
  await visible('.kbw-selected-count')
  assert.equal(await page.$$eval('dialog .kbw-selected-file', files => files.length), 2)
  await page.click('.kbw-file-remove')
  assert.equal(await page.$$eval('dialog .kbw-selected-file', files => files.length), 1)
  await page.keyboard.press('Escape')
  await gone('dialog')
  const indicatorX = () => page.$eval('.ui-tabs-indicator', el => el.getBoundingClientRect().x)
  const initialX = await indicatorX()
  await page.click('.ui-tabs button:nth-child(2)')
  await visible('.kbw-query-card')
  assert.equal(await page.$eval('.kbw-query-card', el => el.scrollWidth <= el.clientWidth), true)
  await page.waitForFunction(x => document.querySelector('.ui-tabs-indicator').getBoundingClientRect().x > x, {}, initialX)
  const graphRequested = () => page.evaluate(() =>
    performance.getEntriesByType('resource').some(entry => entry.name.includes('/utils/knowledge-graph.js')))
  assert.equal(await graphRequested(), false)
  await page.click('.ui-tabs button:nth-child(3)')
  await visible('.kbw-graph-stage canvas')
  assert.equal(await graphRequested(), true)
  await page.click('[aria-label="返回知识库列表"]')
  await visible('.kbw-library-card')
  await navigate('/mcp', '.mcp-section .ui-state')
  await visible('.mcp-readonly-notice')
  assert.equal(await page.$('.mcp-header .ui-button--primary'), null)
  await navigate('/', '.chat-input textarea')
  await page.type('.chat-input textarea', '保留草稿')
  await navigate('/memory', '.memory-page')
  await navigate('/', '.chat-input textarea')
  assert.equal(await page.$eval('.chat-input textarea', el => el.value), '保留草稿')

  await navigate('/agents', '.agents-page')
  await navigate('/observability', '.ob-page')

  // Navigate again before the previous leave transition completes.
  await page.click('.nav-pages a[href="/knowledge"]')
  await page.click('.nav-pages a[href="/mcp"]')
  await page.click('.nav-pages a[href="/memory"]')
  await visible('.memory-page')
  await gone('.page-enter-active')
  assert.equal(await page.$$eval('.main-content > *', nodes => nodes.length), 1)

  await page.click('[aria-label="新建工作区"]')
  await page.type('#workspace-name', '研发组')
  await page.click('.workspace-dialog .ui-button--primary')
  await gone('.workspace-dialog')
  await visible('.chat-input textarea')
  await page.waitForFunction(() => document.querySelector('.session-workspace-name')?.textContent.includes('研发组'))
  await gone('.page-enter-active')
  await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'reduce' }])
  await page.setViewport({ width: 390, height: 844 })
  await navigate('/mcp', '.mcp-section .ui-state')
  assert.equal(await page.$eval('.mcp-header .ui-button', el => getComputedStyle(el).transitionDuration), '0s')
  assert.equal(await page.$eval('.mcp-page', el => el.scrollWidth <= el.clientWidth), true)
  await navigate('/knowledge', '.kbw-library-card')
  assert.equal(await page.$eval('.kbw-catalog-scroll', el => el.scrollWidth <= el.clientWidth), true)
  await page.click('.kbw-library-card')
  await visible('.ui-tabs-indicator')
  assert.equal(await page.$eval('.kb-header', el => el.scrollWidth <= el.clientWidth), true)
  await page.click('[title="上传文件"]')
  await visible('dialog .kbw-dropzone')
  assert.equal(await page.$eval('dialog', el => el.scrollWidth <= el.clientWidth), true)
  await page.keyboard.press('Escape')
  await gone('dialog')
  await navigate('/memory', '.memory-page')
  assert.equal(await page.$eval('.memory-page', el => el.scrollWidth <= el.clientWidth), true)
  await page.goto(server.resolvedUrls.local[0] + 'tests/mcp-console.html')
  await visible('.mcp-card')
  await page.click('[aria-label="删除服务"]')
  await visible('dialog:modal')
  await page.keyboard.press('Escape')
  await gone('dialog')
  assert.equal(deletes, 2)
  assert.deepEqual(errors, [])
  console.log('Passed workspace creation, themes, navigation, drafts, multi-file selection, graph, MCP access, retry and mobile reduced motion.')
} finally {
  await browser?.close()
  await server.close()
}
