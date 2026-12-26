<template>
  <BaseDialog :title="title" :icon="Trash2" danger :locked="busy" @cancel="$emit('cancel')">
    <slot />
    <p v-if="error" role="alert">{{ error }}</p>
    <template #actions>
      <BaseButton autofocus :disabled="busy" @click="$emit('cancel')">取消</BaseButton>
      <BaseButton variant="danger" :loading="busy" @click="submit">
        {{ busy ? '删除中…' : '确认删除' }}
      </BaseButton>
    </template>
  </BaseDialog>
</template>

<script setup>
import { ref } from 'vue'
import { Trash2 } from 'lucide-vue-next'
import BaseButton from './BaseButton.vue'
import BaseDialog from './BaseDialog.vue'

const props = defineProps({
  title: { type: String, required: true },
  action: { type: Function, required: true },
})
defineEmits(['cancel'])
const busy = ref(false)
const error = ref('')

// 由调用方在成功后关闭，失败时保留上下文，允许重试。
async function submit() {
  if (busy.value) return
  busy.value = true
  error.value = ''
  try {
    await props.action()
  } catch (err) {
    const detail = err.response?.data?.detail
    error.value = '删除失败，' + (typeof detail === 'string' ? detail : err.message || '请稍后重试。')
  } finally {
    busy.value = false
  }
}
</script>

<style scoped>
p { margin-top: var(--space-3); color: var(--danger); font-size: var(--text-control); }
</style>
