<template>
  <div class="ui-state" :class="{ 'is-error': error, 'is-compact': compact }" :role="error ? 'alert' : 'status'">
    <span class="ui-state-icon" aria-hidden="true">
      <LoaderCircle v-if="loading" class="spin" :size="21" />
      <CircleAlert v-else-if="error" :size="21" />
      <component v-else :is="icon" :size="21" />
    </span>
    <strong>{{ title }}</strong>
    <p v-if="description">{{ description }}</p>
    <div v-if="$slots.default" class="ui-state-actions"><slot /></div>
  </div>
</template>

<script setup>
import { CircleAlert, LoaderCircle } from 'lucide-vue-next'

defineProps({
  icon: [Object, Function],
  title: { type: String, required: true },
  description: String,
  loading: Boolean,
  error: Boolean,
  compact: Boolean,
})
</script>

<style scoped>
.ui-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  gap: var(--space-2);
  padding: var(--space-6);
  min-height: 260px;
  color: var(--gray-600);
}
.ui-state.is-compact { min-height: 180px; }
.ui-state-icon {
  display: grid;
  place-items: center;
  width: 44px;
  height: 44px;
  margin-bottom: var(--space-1);
  border-radius: var(--radius-lg);
  background: var(--main-30);
  color: var(--main-700);
}
.ui-state strong { color: var(--gray-900); font-size: var(--text-body); }
.ui-state p { max-width: 460px; text-wrap: balance; font-size: var(--text-control); overflow-wrap: anywhere; }
.is-error .ui-state-icon { color: var(--color-error-700); background: var(--color-error-50); }
.ui-state-actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: var(--space-2);
  margin-top: var(--space-2);
}
</style>
