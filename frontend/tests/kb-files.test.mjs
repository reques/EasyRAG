import assert from 'node:assert/strict'
import test from 'node:test'
import { filterFiles, fileExtension } from '../src/utils/kb-files.js'

const files = [
  { filename: '资料10.PDF', id: 'abc', status: 'failed', char_count: 2, created_at: '2026-10-01T08:00:00+08:00' },
  { filename: '资料2.pdf', id: 'def', status: 'completed', char_count: 11, created_at: '2026-10-01T01:00:00Z' },
]

test('search matches filename or ID and combines with status', () => {
  assert.deepEqual(filterFiles(files, ' pDf ', 'completed'), [files[1]])
  assert.deepEqual(filterFiles(files, 'ABC', ''), [files[0]])
  assert.deepEqual(filterFiles(files, 'abc', 'completed'), [])
})
test('name and count sort numerically without mutating the source', () => {
  assert.equal(filterFiles(files, '', '', 'filename', 'ascending')[0].id, 'def')
  assert.equal(filterFiles(files, '', '', 'char_count', 'descending')[0].id, 'def')
  assert.equal(files[0].id, 'abc')
})
test('upload time compares instants including zone offsets', () => {
  assert.equal(filterFiles(files, '', '', 'created_at', 'ascending')[0].id, 'abc')
})
test('extension icons handle uppercase names and missing suffixes', () => {
  assert.equal(fileExtension(files[0]), 'pdf')
  assert.equal(fileExtension({ filename: 'README', file_type: 'TXT' }), 'txt')
  assert.equal(fileExtension({}), 'file')
})
