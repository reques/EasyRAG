<template>
  <p class="graph-passage"><template v-for="(part, i) in parts" :key="i"><button
    v-if="part.entity" type="button" :title="'在图谱中定位 · ' + part.text"
    @click="$emit('focus', part.entity)">{{ part.text }}</button><template v-else>{{ part.text }}</template></template></p>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({ hit: Object, entities: Array })
defineEmits(['focus'])
const parts = computed(() => {
  const text = props.hit.content || '该分块没有可展示的正文。'
  const names = new Map()
  for (const entity of props.entities) {
    if (entity.source_file && entity.source_file === props.hit.source && entity.name && text.includes(entity.name)) {
      names.set(entity.name, entity)
    }
  }
  // Prefer the longest matching name. Keep even untrusted document text as text nodes.
  const order = [...names.keys()].sort((a, b) => b.length - a.length)
  const result = []
  let start = 0
  for (let i = 0; i < text.length && order.length; i++) {
    const name = order.find(value => text.startsWith(value, i))
    if (!name) continue
    if (i > start) result.push({ text: text.slice(start, i) })
    result.push({ text: name, entity: names.get(name) })
    start = i + name.length
    i = start - 1
  }
  if (start < text.length) result.push({ text: text.slice(start) })
  return result
})
</script>
<style scoped>
.graph-passage button { display:inline; font:inherit; color:inherit; padding:0; border:0; border-bottom:1px dotted var(--accent); background:none; border-radius:3px; transition:background var(--motion-fast),color var(--motion-fast); }
.graph-passage:is(:hover,:focus-within) button { color:var(--accent); background:var(--accent-soft); }
.graph-passage button:is(:hover,:focus-visible) { background:var(--accent); color:var(--surface); }
</style>
