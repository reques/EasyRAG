export function stageLabel(stage) {
  return {
    queued: '等待处理',
    parsing: '文档解析',
    chunking: '内容分块',
    indexing: '向量索引',
    graph: '知识图谱抽取',
    completed: '处理完成',
    failed: '处理失败',
  }[stage] || '准备处理'
}

export function parserLabel(file) {
  if (file?.parser_name === 'mineru') return 'MinerU'
  if (file?.parser_name === 'local') return '本地解析器'
  return file?.parser_name || '未记录'
}

export function parserDetails(file) {
  if (!file?.parser_name) return '该文件尚未记录解析器信息'
  return [
    `解析器：${parserLabel(file)}`,
    file.parser_version ? `版本：${file.parser_version}` : '',
    file.parser_backend ? `后端：${file.parser_backend}` : '',
    file.parse_method ? `方式：${file.parse_method}` : '',
    file.parser_task_id ? `任务 ID：${file.parser_task_id}` : '',
    file.parser_warnings ? `警告：${file.parser_warnings}` : '',
  ].filter(Boolean).join('\n')
}


const byName = new Intl.Collator('zh-CN', { numeric: true, sensitivity: 'base' })

export function filterFiles(files, query, status, sortKey, direction) {
  const term = query.trim().toLowerCase()
  const rows = files.filter(file =>
    (!status || file.status === status) &&
    (!term || [file.filename, file.id].some(v => String(v || '').toLowerCase().includes(term)))
  )
  if (!sortKey) return rows
  const read = sortKey === 'created_at' ? file => Date.parse(file.created_at) || 0
    : sortKey === 'char_count' ? file => Number(file.char_count || 0)
    : file => file[sortKey] || ''
  return rows.sort((a, b) => {
    const left = read(a)
    const right = read(b)
    const delta = typeof left === 'number' ? left - right : byName.compare(left, right)
    return direction === 'descending' ? -delta : delta
  })
}

export function fileExtension(file) {
  const ext = file.filename?.split('.').pop()
  return (file.filename?.includes('.') && ext ? ext : file.file_type || 'file').toLowerCase()
}
