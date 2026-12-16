import { ref, readonly } from 'vue'

const root = document.documentElement
const selection = ref(root.dataset.theme)
export const theme = readonly(selection)

function apply(value) {
  selection.value = value === 'light' ? 'light' : 'dark'
  root.dataset.theme = selection.value
  root.style.colorScheme = selection.value
}

export function selectTheme(value) {
  apply(value)
  try { localStorage.setItem('easyrag.theme', selection.value) }
  catch { /* Private browsing may only allow an in-memory preference. */ }
}

window.addEventListener('storage', event => {
  if (event.key === 'easyrag.theme' || event.key === null) apply(event.newValue)
})
