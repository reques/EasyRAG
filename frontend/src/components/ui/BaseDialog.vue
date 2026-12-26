<template>
  <dialog ref="dialog" class="ui-dialog" :class="{ danger }" :aria-labelledby="titleId" :aria-describedby="bodyId"
    @cancel.prevent="cancel" @click.self="cancel">
    <div class="ui-dialog-content">
      <header>
        <span v-if="icon"><component :is="icon" :size="18" /></span>
        <div>
          <h3 :id="titleId">{{ title }}</h3>
          <p v-if="$slots.description"><slot name="description" /></p>
        </div>
        <button type="button" aria-label="关闭" :disabled="locked" @click="cancel"><X :size="17" /></button>
      </header>
      <div :id="bodyId" class="ui-dialog-body"><slot /></div>
      <footer v-if="$slots.actions"><slot name="actions" /></footer>
    </div>
  </dialog>
</template>

<script setup>
import { onActivated, onBeforeUnmount, onDeactivated, onMounted, ref, useId } from 'vue'
import { X } from 'lucide-vue-next'

const props = defineProps({
  title: { type: String, required: true },
  icon: [Object, Function],
  danger: Boolean,
  locked: Boolean,
})
const emit = defineEmits(['cancel'])
const titleId = useId()
const bodyId = useId()
const dialog = ref(null)

function open() {
  if (dialog.value?.isConnected && !dialog.value.open) dialog.value.showModal()
}
function cancel() {
  if (!props.locked) emit('cancel')
}

onMounted(open)
onActivated(open)
onDeactivated(() => dialog.value?.close())
onBeforeUnmount(() => dialog.value?.close())
</script>

<style scoped>
.ui-dialog {
  margin: auto;
  width: min(470px, calc(100% - 32px));
  max-height: 90dvh;
  border: 0;
  border-radius: var(--radius-lg);
  color: var(--foreground);
  background: var(--surface);
  box-shadow: var(--shadow-deep);
}
.ui-dialog::backdrop { background: var(--scrim); }
.ui-dialog-content { padding: var(--space-6); }
header, footer { display: flex; align-items: center; gap: var(--space-2); }
header span, header button {
  display: grid;
  place-items: center;
  width: 32px;
  height: 32px;
  border-radius: var(--radius-md);
}
header span { color: var(--main-700); background: var(--main-30); flex-shrink: 0; }
.danger { width: min(424px, calc(100% - 32px)); }
.danger header span { color: var(--danger); background: var(--color-error-50); }
header p { color: var(--gray-600); font-size: var(--text-caption); overflow-wrap: anywhere; }
header button { margin-left: auto; background: transparent; border: 0; color: var(--gray-600); }
header button:hover { background: var(--gray-50); }
h3 { font-size: 17px; }
.ui-dialog-body { margin-top: var(--space-4); color: var(--gray-700); font-size: 14px; overflow-wrap: anywhere; }
footer { flex-wrap: wrap; margin-top: var(--space-6); justify-content: flex-end; }
</style>
