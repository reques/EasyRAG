<template>
  <div class="ui-search">
    <Search :size="15" aria-hidden="true" />
    <input ref="input" v-model="query" type="search" :placeholder="placeholder" :aria-label="label || placeholder" />
    <button v-if="query" type="button" aria-label="清空搜索" @click="clear"><X :size="14" /></button>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import { Search, X } from 'lucide-vue-next'

defineProps({ label: String, placeholder: { type: String, required: true } })
const query = defineModel({ type: String, required: true })
const input = ref(null)

function clear() {
  query.value = ''
  input.value.focus()
}
</script>

<style scoped>
.ui-search {
  display: flex;
  align-items: center;
  gap: var(--space-2);
  width: min(260px, 100%);
  min-width: 0;
  height: var(--control-height);
  padding-inline: 10px;
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  background: var(--surface);
  color: var(--gray-500);
  transition: border-color var(--motion-fast), box-shadow var(--motion-fast);
}
.ui-search:focus-within { border-color: var(--accent); box-shadow: var(--focus-ring); }
input {
  min-width: 0;
  flex: 1;
  border: 0;
  outline: 0;
  background: transparent;
  color: var(--foreground);
  font-size: var(--text-control);
}
input::-webkit-search-cancel-button { display: none; }
button {
  display: grid;
  place-items: center;
  border: 0;
  border-radius: var(--radius-sm);
  background: transparent;
  color: var(--gray-600);
  padding: 3px;
}
button:hover { background: var(--gray-50); }
@media (max-width: 760px) {
  .ui-search { width: 100%; }
}
</style>
