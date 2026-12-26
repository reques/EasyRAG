<template>
  <nav ref="bar" class="ui-tabs">
    <button v-for="item in items" :key="item.id" type="button"
      :aria-current="active === item.id ? 'page' : undefined"
      @click="$emit('select', item.id)">
      <component v-if="item.icon" :is="item.icon" :size="16" />
      {{ item.label }}
      <small v-if="item.badge">{{ item.badge }}</small>
    </button>
    <span v-if="indicator" class="ui-tabs-indicator" :style="indicator" aria-hidden="true"></span>
  </nav>
</template>

<script setup>
import { onActivated, ref, watch } from 'vue'
import { useResizeObserver } from '@vueuse/core'

const props = defineProps({
  items: { type: Array, required: true },
  active: { type: String, required: true },
})
defineEmits(['select'])
const bar = ref(null)
const indicator = ref(null)

function align() {
  const el = bar.value
  const selected = el?.querySelector('[aria-current]')
  if (!selected?.offsetWidth) return
  indicator.value = {
    width: selected.offsetWidth + 'px',
    transform: 'translateX(' + selected.offsetLeft + 'px)',
  }
  if (selected.offsetLeft < el.scrollLeft) el.scrollLeft = selected.offsetLeft
  else if (selected.offsetLeft + selected.offsetWidth > el.scrollLeft + el.clientWidth) {
    el.scrollLeft = selected.offsetLeft + selected.offsetWidth - el.clientWidth
  }
}

watch([() => props.active, () => props.items], align, { flush: 'post' })
useResizeObserver(bar, align)
onActivated(align)
</script>

<style scoped>
.ui-tabs {
  position: relative;
  display: flex;
  gap: 3px;
  min-width: 0;
  isolation: isolate;
  overflow-x: auto;
}
button {
  padding: 9px 13px;
  border-radius: var(--radius-full);
  display: inline-flex;
  align-items: center;
  gap: 7px;
  flex: none;
  border: 0;
  background: transparent;
  color: var(--gray-600);
  font-size: var(--text-control);
  font-weight: 550;
  transition: color var(--motion-fast);
}
button:hover { color: var(--foreground); }
button:focus-visible { outline-offset: -3px; }
button[aria-current] { color: var(--main-700); }
small {
  padding: 1px 4px;
  border-radius: 4px;
  background: var(--gray-50);
  color: var(--gray-600);
  font-size: 10px;
}
.ui-tabs-indicator {
  position: absolute;
  top: 0;
  z-index: -1;
  left: 0;
  height: 100%;
  background: var(--gray-50);
  border-radius: var(--radius-full);
  pointer-events: none;
  transition: transform var(--motion-dialog) var(--ease-out), width var(--motion-normal) var(--ease-out);
}
@media (max-width: 760px) {
  button { padding-inline: clamp(6px, 2vw, 12px); font-size: 12px; }
  small { display: none; }
}
</style>
