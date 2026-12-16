<template>
  <main class="auth-page">
    <section class="auth-content">
      <div class="auth-brand"><img src="/mark.svg" width="29" height="29" alt="" /> EasyRAG<ThemeSwitch /></div>
      <div class="auth-card">
        <h1>{{ title }}</h1>
        <slot />
      </div>
    </section>
    <aside class="auth-art" aria-label="EasyRAG 知识工作空间">
      <div>
        <h2>让知识，有问必答。</h2>
        <p>在同一个工作空间里，检索文档、追溯来源、开展研究。</p>
      </div>
      <svg viewBox="0 0 540 360" fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <defs>
          <linearGradient id="pane" x1="0" y1="0" x2=".9" y2="1">
            <stop stop-color="var(--gray-100)" />
            <stop offset="1" stop-color="var(--gray-10)" />
          </linearGradient>
          <path id="sheet" d="M103 92 255 16q15-7 30 0l152 76q15 8 0 16l-152 76q-15 7-30 0l-152-76q-15-8 0-16Z" />
        </defs>
        <g stroke="var(--gray-200)" stroke-dasharray="4 6">
          <path d="M15 140 412 339M525 140 128 339M15 260 500 18M525 260 40 18"/>
          <path d="M95 102v149M445 102v149M270 10v318"/>
        </g>
        <g class="sheets" fill="url(#pane)" stroke="var(--gray-300)" stroke-width="1.5">
          <use href="#sheet" y="145" />
          <use href="#sheet" y="75" stroke="var(--accent)" fill="var(--accent-soft)" />
          <use href="#sheet" />
        </g>
        <g transform="translate(270 102) scale(1 .57) rotate(45)" stroke="var(--accent)" stroke-width="7">
          <rect x="-62" y="-62" width="124" height="124" rx="23" />
          <path d="M-30-25H30M-30 0H30M-30 25H5"/>
        </g>
        <g fill="var(--accent)"><circle cx="96" cy="236" r="4"/><circle cx="445" cy="221" r="4"/><circle cx="270" cy="263" r="4"/></g>
      </svg>
    </aside>
  </main>
</template>

<script setup>
import ThemeSwitch from './ThemeSwitch.vue'

defineProps({ title: { type: String, required: true } })
</script>

<style>
.auth-page {
  height: 100%;
  display: grid;
  grid-template-columns: 1fr 1fr;
  padding: 16px;
  overflow-y: auto;
}
.auth-content { padding: 16px clamp(26px, 4vw, 72px); display: flex; flex-direction: column; }
.auth-brand { display: flex; align-items: center; gap: 9px; font: 700 22px var(--font-display); letter-spacing: -.04em; }
.auth-brand .theme-switch { margin-left: auto; }
.auth-card { width: min(100%, 360px); margin: auto; padding: 48px 0 68px; animation: appear .25s var(--ease-out); }
.auth-card h1 { color: var(--foreground); font-size: 27px; margin-bottom: 26px; letter-spacing: -.035em; }
.auth-form label { display: block; margin-bottom: 16px; font-size: 13px; font-weight: 550; }
.auth-form input {
  display: block;
  background: var(--gray-10);
  width: 100%;
  height: 44px;
  margin-top: 7px;
  border-radius: 8px;
  border: 1px solid var(--gray-200);
  box-shadow: var(--shadow-card);
  padding: 0 13px;
  font-size: 14px;
}
.auth-form input:hover { border-color: var(--gray-300); }
.auth-form input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); outline: 0; }
.auth-form .btn-primary { margin-top: 8px; height: 44px; font-weight: 600; }
.auth-error, .auth-success { font-size: 13px; padding: 9px 12px; margin-bottom: 8px; border-radius: 6px; }
.auth-error { color: var(--danger); background: var(--color-error-50); }
.auth-success { color: var(--success); background: var(--color-success-50); }
.auth-footer { margin-top: 22px; text-align: center; font-size: 13px; color: var(--gray-600); }
.auth-footer a { color: var(--gray-950); font-weight: 600; text-decoration: underline; text-underline-offset: 3px; }
.auth-art {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: clamp(24px, 7vh, 86px);
  padding: 40px;
  text-align: center;
  border-radius: 16px;
  border: 1px solid var(--gray-150);
  background-color: var(--gray-10);
  background-image: radial-gradient(var(--gray-150) .8px, transparent .8px);
  background-size: 21px 21px;
  color: var(--foreground);
}
.auth-art svg { width: min(92%, 580px); }
.auth-art h2 { font-size: clamp(26px, 2.5vw, 40px); letter-spacing: -.045em; }
.auth-art p { color: var(--gray-600); margin-top: 10px; font-size: 14px; }
.sheets use { transition: transform .4s var(--ease-out); }
.auth-art:hover .sheets use:first-child { transform: translateY(8px); }
.auth-art:hover .sheets use:last-child { transform: translateY(-8px); }
@media (max-width: 840px) {
  .auth-page { display: flex; justify-content: center; }
  .auth-content { width: min(440px, 100%); padding-inline: 10px; }
  .auth-art { display: none; }
}
</style>
