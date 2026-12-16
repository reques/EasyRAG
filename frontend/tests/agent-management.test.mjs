import test from 'node:test'
import assert from 'node:assert/strict'
import { filterAgents, groupProviders, personalConnection } from '../src/utils/agent-management.js'

test('provider grouping keeps built-in and personal model identities', () => {
  const models = [{id:'global',provider:'DeepSeek',source:'builtin'}, {id:'custom:one',provider:'deepseek',source:'custom'}, {id:'local',provider:'Ollama'}]
  const grouped = groupProviders(models)
  assert.equal(grouped.length,2)
  assert.deepEqual(grouped[0].models.map(m => m.id),['global','custom:one'])
  assert.equal(models.length,3)
})
test('provider presets create an independent personal connection with public fields only', () => {
  const preset = {
    id: 'deepseek-v4-flash', provider: 'DeepSeek', name: 'Flash', api_model: 'deepseek-flash',
    api_key: 'private', base_url: 'https://private.invalid', supports_vision: true,
  }
  const draft = personalConnection(preset)
  assert.deepEqual(draft, {
    name: 'Flash · 个人', provider_name: 'DeepSeek', model_name: 'deepseek-flash',
    base_url: 'https://api.deepseek.com', supports_vision: true,
  })
  assert.equal(personalConnection({...preset, id:'unknown'}).base_url, '')
})

test('agent search respects main/child sections and finds names and descriptions', () => {
  const items = [{id:'one',kind:'main',name:'研究助手',slug:'research',description:'资料核验'}, {id:'two',kind:'subagent',name:'Research child',slug:'child',description:'计算'}]
  assert.deepEqual(filterAgents(items,' RESEARCH ','main').map(a => a.id),['one'])
  assert.deepEqual(filterAgents(items,'计算','subagent').map(a => a.id),['two'])
  assert.equal(filterAgents(items,'missing','main').length,0)
})
