import axios from 'axios'
import { streamChat } from './chat-stream.js'

const http = axios.create({
  baseURL: '/api/v1',
  timeout: 120000,
})

// 自动附加 JWT token
http.interceptors.request.use((config) => {
  const token = localStorage.getItem('token')
  if (token) {
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})

// 401 自动跳转登录
http.interceptors.response.use(
  (res) => res,
  (err) => {
    if (err.response?.status === 401) {
      localStorage.removeItem('token')
      localStorage.removeItem('user')
      window.location.href = '/login'
    }
    return Promise.reject(err)
  },
)

export default {
  get: (url, params, signal) => http.get(url, { params, signal }).then((r) => r.data),
  post: (url, data) => http.post(url, data).then((r) => r.data),
  put: (url, data) => http.put(url, data).then((r) => r.data),
  patch: (url, data) => http.patch(url, data).then((r) => r.data),
  delete: (url) => http.delete(url).then((r) => r.data),
  upload: (url, formData, onUploadProgress) =>
    http.post(url, formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      ...(onUploadProgress ? { onUploadProgress } : {}),
    }).then((r) => r.data),
  // 获取二进制数据（PDF/图片），返回 { data: Blob, contentType: string }
  getBlob: (url, signal) =>
    http.get(url, { responseType: 'blob', signal }).then((r) => ({
      data: r.data,
      contentType: r.headers['content-type'] || 'application/octet-stream',
    })),

  // AbortSignal detaches the reader; POST /chat/streams/:id/cancel stops work.
  streamChat,
}
