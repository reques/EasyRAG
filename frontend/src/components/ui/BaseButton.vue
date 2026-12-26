<template>
  <button
    :type="type"
    :class="['ui-button', 'ui-button--' + variant]"
    :disabled="disabled || loading"
    :aria-busy="loading || undefined"
  >
    <LoaderCircle v-if="loading" class="spin" :size="15" aria-hidden="true" />
    <slot v-else name="icon" />
    <slot />
  </button>
</template>

<script setup>
import { LoaderCircle } from 'lucide-vue-next'

defineProps({
  type: { type: String, default: 'button' },
  variant: { type: String, default: 'secondary' },
  disabled: Boolean,
  loading: Boolean,
})
</script>

<style scoped>
.ui-button {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  min-height: var(--control-height);
  padding: 6px var(--space-3);
  border: 1px solid var(--gray-200);
  border-radius: var(--radius-md);
  background: var(--surface);
  color: var(--gray-700);
  font-size: var(--text-control);
  line-height: 1.4;
  font-weight: 550;
  white-space: nowrap;
  transition: background-color var(--motion-fast), border-color var(--motion-fast),
    color var(--motion-fast), box-shadow var(--motion-normal), scale var(--motion-press) var(--ease-out);
}
.ui-button--primary, .ui-button--danger {
  border-color: transparent;
  color: var(--surface);
  background: var(--foreground);
  box-shadow: 0 2px 5px var(--shadow-1);
}
.ui-button--danger { background: var(--color-error-700); }
.ui-button--destructive { color: var(--color-error-700); }
@media (hover: hover) {
  .ui-button--secondary:enabled:hover {
    color: var(--main-700);
    background: var(--main-30);
    border-color: var(--main-200);
  }
  .ui-button--primary:enabled:hover { background: var(--gray-800); }
  .ui-button--danger:enabled:hover { background: var(--color-error-600); }
  .ui-button--destructive:enabled:hover {
    background: var(--color-error-50);
    border-color: var(--color-error-500);
  }
}
.ui-button:enabled:active { scale: .97; box-shadow: none; }
.ui-button:disabled { opacity: .5; cursor: not-allowed; box-shadow: none; }
.ui-button[aria-busy] { cursor: progress; opacity: .8; }
</style>
