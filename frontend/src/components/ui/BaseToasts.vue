<template>
  <Teleport to="body">
    <TransitionGroup name="toast" tag="div" class="ui-toasts" aria-live="polite">
      <div v-for="item in notices" :key="item.id" :class="['ui-toast', item.tone]">
        <CircleAlert v-if="item.tone === 'error'" :size="16" />
        <Info v-else-if="item.tone === 'info'" :size="16" />
        <CheckCircle2 v-else :size="16" />
        <span>{{ item.text }}</span>
        <button type="button" aria-label="关闭通知" @click="$emit('dismiss', item.id)"><X :size="14" /></button>
      </div>
    </TransitionGroup>
  </Teleport>
</template>

<script setup>
import { CheckCircle2, CircleAlert, Info, X } from 'lucide-vue-next'
defineProps({ notices: { type: Array, required: true } })
defineEmits(['dismiss'])
</script>

<style scoped>
.ui-toasts {
  position: fixed;
  right: var(--space-4);
  bottom: max(var(--space-4), env(safe-area-inset-bottom));
  z-index: 3000;
  display: grid;
  justify-items: end;
  gap: var(--space-2);
  max-width: min(410px, calc(100vw - 32px));
  pointer-events: none;
}
.ui-toast {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr) auto;
  align-items: center;
  gap: var(--space-2);
  padding: 10px 10px 10px 14px;
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  background: var(--surface);
  box-shadow: var(--shadow-deep);
  color: var(--gray-800);
  font-size: var(--text-control);
  overflow-wrap: anywhere;
  pointer-events: auto;
}
.ui-toast > svg { color: var(--success); }
.error > svg { color: var(--danger); }
.info > svg { color: var(--color-info-700); }
button {
  display: grid;
  place-items: center;
  width: 24px;
  height: 24px;
  color: var(--gray-600);
  background: transparent;
  border: none;
  border-radius: var(--radius-sm);
}
button:hover { background: var(--gray-50); }
.toast-enter-active, .toast-leave-active, .toast-move {
  transition: opacity var(--motion-fast), transform var(--motion-dialog) var(--ease-out);
}
.toast-enter-from, .toast-leave-to { opacity: 0; transform: translateY(8px); }
</style>
