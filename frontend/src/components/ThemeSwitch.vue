<template>
  <div class="theme-switch" role="group" aria-label="切换主题">
    <button v-for="item in options" :key="item.id" type="button"
      :aria-pressed="theme === item.id" :title="item.name" :aria-label="item.name"
      @click="selectTheme(item.id)">
      <component :is="item.icon" :size="15" />
    </button>
  </div>
</template>

<script setup>
import { Sun, Moon } from 'lucide-vue-next'
import { theme, selectTheme } from '../utils/theme'

const options = [
  { id: 'light', name: '浅色主题', icon: Sun },
  { id: 'dark', name: '深色主题', icon: Moon },
]
</script>

<style scoped>
.theme-switch {
  display: inline-flex;
  position: relative;
  isolation: isolate;
  padding: 2px;
  background: var(--gray-50);
  border: 1px solid var(--gray-150);
  border-radius: 999px;
}
.theme-switch::before {
  content: "";
  position: absolute;
  inset: 2px auto 2px 2px;
  width: calc(50% - 2px);
  background: var(--raised);
  box-shadow: inset 0 0 0 1px var(--gray-150), var(--shadow-card);
  border-radius: inherit;
  transition: transform .22s var(--ease-out);
  z-index: -1;
}
.theme-switch:has(button:last-child[aria-pressed=true])::before { transform: translateX(100%); }
button {
  width: 30px;
  height: 25px;
  background: transparent;
  border: none;
  display: grid;
  place-items: center;
  color: var(--gray-500);
  border-radius: inherit;
}
button:hover, button[aria-pressed=true] { color: var(--foreground); }
@media (pointer: coarse) { button { height: 32px; width: 36px; } }
</style>
