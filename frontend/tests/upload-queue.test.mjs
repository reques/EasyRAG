import test from 'node:test'
import assert from 'node:assert/strict'
import { createUploadQueue, uploadErrorMessage } from '../src/utils/upload-queue.js'

test('limits active transfers and continues after a rejected upload', async () => {
  const enqueue = createUploadQueue(3)
  let active = 0
  let peak = 0
  const finished = []
  const tasks = Array.from({ length: 25 }, (_, index) => enqueue(async () => {
    active++
    peak = Math.max(peak, active)
    await new Promise(resolve => setTimeout(resolve, 2))
    active--
    finished.push(index)
    if (index === 1) throw new Error('failed')
    return index
  }))
  const results = await Promise.allSettled(tasks)
  assert.equal(peak, 3)
  assert.equal(finished.length, 25)
  assert.equal(results.filter(result => result.status === 'rejected').length, 1)
})

test('explains 413 responses and preserves server details', () => {
  assert.match(uploadErrorMessage({ response: { status: 413, data: '<html>' } }), /64 MiB/)
  assert.equal(uploadErrorMessage({ response: { status: 400, data: { detail: '文件无效' } } }), '文件无效')
})
