<template>
  <AuthLayout title="欢迎回来">
    <form @submit.prevent="handleLogin" class="auth-form">
      <label>
        <span>用户名</span>
        <input v-model="form.username" autocomplete="username" placeholder="请输入用户名" required autofocus />
      </label>
      <label>
        <span>密码</span>
        <input v-model="form.password" type="password" autocomplete="current-password" placeholder="请输入密码" required />
      </label>
      <p v-if="error" role="alert" class="auth-error">{{ error }}</p>
      <BaseButton type="submit" variant="primary" class="btn-primary" :loading="loading">
        {{ loading ? '登录中…' : '登录 EasyRAG' }}
      </BaseButton>
    </form>
    <p class="auth-footer">
      还没有账户？<router-link to="/register">立即注册</router-link>
    </p>
  </AuthLayout>
</template>

<script setup>
import BaseButton from '../components/ui/BaseButton.vue'
import { ref, reactive } from 'vue'
import { useRouter } from 'vue-router'
import AuthLayout from '../components/AuthLayout.vue'
import { useAuthStore } from '../stores/auth'

const router = useRouter()
const auth = useAuthStore()
const form = reactive({ username: '', password: '' })
const loading = ref(false)
const error = ref('')

async function handleLogin() {
  error.value = ''
  loading.value = true
  try {
    await auth.login({ username: form.username, password: form.password })
    router.push('/')
  } catch (e) {
    error.value = e.response?.data?.detail || '登录失败，请检查用户名和密码'
  } finally {
    loading.value = false
  }
}
</script>
