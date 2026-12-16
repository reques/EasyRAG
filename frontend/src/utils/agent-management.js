export function groupProviders(models) {
  const groups = new Map()
  for (const model of models || []) {
    const name = String(model.provider || '其他供应商').trim() || '其他供应商'
    const key = name.toLocaleLowerCase()
    if (!groups.has(key)) groups.set(key, { id: key, name, models: [] })
    groups.get(key).models.push(model)
  }
  return [...groups.values()]
}

// Public defaults only. Deployment-specific endpoints and keys stay on the server.
const providerDefaults = {
  'minimax-m2.7': 'https://api.minimaxi.com/v1',
  'deepseek-v4-flash': 'https://api.deepseek.com',
  'qwen3.6-flash': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
  'glm-5.2': 'https://open.bigmodel.cn/api/paas/v4',
}

export function personalConnection(model) {
  return {
    name: model.name + ' · 个人',
    model_name: model.api_model,
    provider_name: model.provider,
    base_url: providerDefaults[model.id] || '',
    supports_vision: !!model.supports_vision,
  }
}

export function filterAgents(agents, query, kind) {
  const text = String(query || '').trim().toLocaleLowerCase()
  return (agents || []).filter(agent => agent.kind === kind && (!text ||
    [agent.name, agent.slug, agent.description].some(value => String(value || '').toLocaleLowerCase().includes(text))))
}
