/** Limit concurrent network transfers while indexing continues independently. */
export function createUploadQueue(limit = 3) {
  if (!Number.isInteger(limit) || limit < 1) throw new RangeError('Invalid upload concurrency')
  let active = 0
  const waiting = []
  const advance = () => {
    while (active < limit && waiting.length) {
      const { task, resolve, reject } = waiting.shift()
      active += 1
      Promise.resolve().then(task).then(resolve, reject).finally(() => {
        active -= 1
        advance()
      })
    }
  }
  return (task) => new Promise((resolve, reject) => {
    waiting.push({ task, resolve, reject })
    advance()
  })
}

export function uploadErrorMessage(error) {
  if (error?.response?.status === 413) return '文件过大，上传请求不能超过 64 MiB。'
  const detail = error?.response?.data?.detail
  return typeof detail === 'string' && detail ? detail : '上传失败，请稍后重试。'
}
