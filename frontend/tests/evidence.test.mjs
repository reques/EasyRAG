import test from 'node:test'
import assert from 'node:assert/strict'
import { excerptRange, quotePrompt } from '../src/utils/evidence.js'

test('highlight survives whitespace and excerpt ellipses, never guessing duplicate locations', () => {
  const text = '📄 要求\n响应 时间 4 小时。'
  const match = excerptRange(text, '…响应时间 4小时…')
  assert.equal(text.slice(...match), '响应 时间 4 小时')
  assert.equal(excerptRange(text + text, '响应时间'), null)
  assert.equal(excerptRange(text, '并不存在'), null)
  assert.equal(excerptRange(text, '…'), null)
})

test('quoted lines stay distinct from the follow-up draft', () => {
  assert.equal(quotePrompt('explain', '服务.md', '甲\n乙'), '请解释《服务.md》中的片段：\n> 甲\n> 乙\n\n')
  assert.equal(quotePrompt('summarize', '服务.md', ''), '请总结《服务.md》的主要内容。')
})
