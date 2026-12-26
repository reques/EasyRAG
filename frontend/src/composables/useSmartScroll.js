import { nextTick, onActivated, onDeactivated, ref, watch } from 'vue'
import { useResizeObserver } from '@vueuse/core'

// KeepAlive detaches the scroller while the stream can still be receiving events.
export function useSmartScroll(container, column, preview) {
  const following = ref(true)
  let active = true
  let position = 0

  function onScroll() {
    const el = container.value
    if (!active || !el?.clientHeight || preview.value) return
    const gap = el.scrollHeight - el.clientHeight - el.scrollTop
    if (gap <= 4) following.value = true
    else if (el.scrollTop < position) following.value = false
    else if (el.scrollTop > position && gap < 32) following.value = true
    position = el.scrollTop
  }

  function align() {
    const el = container.value
    if (!active || !el?.clientHeight || preview.value) return
    if (following.value) el.scrollTop = el.scrollHeight
    position = el.scrollTop
    if (el.scrollHeight - el.clientHeight - position <= 4) following.value = true
  }

  // Opening a long step must not push its heading above the viewport.
  function inspectStep() {
    following.value = false
    nextTick(align)
  }

  function jumpToLatest() {
    following.value = true
    nextTick(align)
  }

  // Respond to rendered size, including images, wrapped lines and panel resizing.
  useResizeObserver([container, column], align)
  watch(preview, align, { flush: 'post' })
  onDeactivated(() => { active = false })
  onActivated(() => {
    active = true
    if (!following.value && container.value) container.value.scrollTop = position
    align()
  })

  return { following, onScroll, jumpToLatest, inspectStep }
}
