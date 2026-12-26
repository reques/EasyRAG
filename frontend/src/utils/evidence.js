// Match text despite line wrapping, but never guess between duplicate passages.
export function excerptRange(text, excerpt) {
  if (!text || !excerpt?.trim()) return null
  const needle = excerpt.replace(/^(?:…|\.\.\.)|(?:…|\.\.\.)$/g, '').replace(/\s/g, '')
  if (!needle) return null
  const compact = text.replace(/\s/g, '')
  const start = compact.indexOf(needle)
  if (start < 0 || compact.indexOf(needle, start + 1) !== -1) return null
  let index = 0, from = 0
  for (let i = 0; i < text.length; i++) {
    if (/\s/.test(text[i])) continue
    if (index === start) from = i
    if (++index === start + needle.length) return [from, i + 1]
  }
  return null
}

export function quotePrompt(action, title, quote) {
  const passage = quote?.trim()
  const prefix = { quote: '引用', explain: '请解释', summarize: '请总结' }[action]
  return prefix + '《' + title + '》' + (passage
    ? '中的片段：\n> ' + passage.replace(/\n/g, '\n> ') + '\n\n'
    : '的主要内容。')
}
