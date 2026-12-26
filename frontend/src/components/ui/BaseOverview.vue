<template>
  <section class="ui-overview" :aria-busy="loading">
    <article v-for="item in items" :key="item.label">
      <span><component :is="item.icon" :size="15" aria-hidden="true" /></span>
      <div>
        <small>{{ item.label }}</small>
        <strong v-if="!loading || item.fixed">{{ item.value }}</strong>
        <i v-else aria-hidden="true"></i>
      </div>
    </article>
  </section>
</template>

<script setup>
defineProps({ items: { type: Array, required: true }, loading: Boolean })
</script>

<style scoped>
article, article > div { display: flex; align-items: center; gap: 7px; }
span { display: grid; place-items: center; width: 25px; height: 25px; background: var(--blue-tile); color: var(--accent); border-radius: 6px; }
article:nth-child(2) span { background: var(--green-tile); color: var(--green); }
article:nth-child(3) span { background: var(--orange-tile); color: var(--orange); }
article:nth-child(4) span { background: var(--lilac-tile); color: var(--lilac); }
small { color: var(--gray-600); font-size: var(--text-caption); }
strong { color: var(--foreground); font-size: 14px; font-weight: 600; font-variant-numeric: tabular-nums; }
i {
  height: 1.25em;
  width: 2em;
  border-radius: var(--radius-sm);
  background: var(--gray-50);
  animation: pulse 1.2s ease-in-out infinite alternate;
}
@keyframes pulse { to { opacity: .4; } }
@media (max-width: 380px) {
  span { display: none; }
}
</style>
