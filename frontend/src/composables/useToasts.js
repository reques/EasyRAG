import { onBeforeUnmount, ref } from 'vue'

export const notifyKey = Symbol('notify')

export function useToasts() {
  const notices = ref([])
  const timers = new Map()
  let sequence = 0

  function dismiss(id) {
    clearTimeout(timers.get(id))
    timers.delete(id)
    notices.value = notices.value.filter(item => item.id !== id)
  }

  function notify(text, tone = 'success') {
    const id = ++sequence
    if (notices.value.length >= 3) dismiss(notices.value[0].id)
    notices.value.push({ id, text, tone })
    timers.set(id, setTimeout(() => dismiss(id), tone === 'error' ? 6000 : 3600))
  }

  onBeforeUnmount(() => {
    for (const timer of timers.values()) clearTimeout(timer)
    timers.clear()
  })
  return { notices, notify, dismiss }
}
