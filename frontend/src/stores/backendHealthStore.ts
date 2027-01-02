import { reactive } from 'vue'
import { getBackendRuntimeHealth, type BackendRuntimeHealth } from '../api/backendHealthApi'

const HEALTH_CHECK_THROTTLE_MS = 2000
const HEALTH_POLL_INTERVAL_MS = 15_000

export const backendHealthStore = reactive({
  backendRuntimeHealth: null as BackendRuntimeHealth | null,
})

let healthTimer: ReturnType<typeof setInterval> | null = null
let healthListenersAttached = false
let lastHealthCheckAtMs = 0

export async function checkBackendHealthOnce(force = false): Promise<void> {
  const now = Date.now()
  if (!force && lastHealthCheckAtMs > 0 && now - lastHealthCheckAtMs < HEALTH_CHECK_THROTTLE_MS) {
    return
  }
  lastHealthCheckAtMs = now
  try {
    backendHealthStore.backendRuntimeHealth = await getBackendRuntimeHealth()
  } catch {
    // 瞬时网络抖动或后端重启窗口内静默降级，不阻断页面交互
  }
}

function handleBackendHealthFocus(): void {
  void checkBackendHealthOnce()
}

function handleBackendHealthVisibilityChange(): void {
  if (typeof document !== 'undefined' && !document.hidden) {
    void checkBackendHealthOnce()
  }
}

export function startBackendHealthChecks(): void {
  void checkBackendHealthOnce(true)
  if (healthTimer === null) {
    healthTimer = setInterval(() => {
      void checkBackendHealthOnce(true)
    }, HEALTH_POLL_INTERVAL_MS)
  }
  if (!healthListenersAttached) {
    if (typeof window !== 'undefined') {
      window.addEventListener('focus', handleBackendHealthFocus)
    }
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', handleBackendHealthVisibilityChange)
    }
    healthListenersAttached = true
  }
}

export function stopBackendHealthChecks(): void {
  if (healthTimer !== null) {
    clearInterval(healthTimer)
    healthTimer = null
  }
  if (healthListenersAttached) {
    if (typeof window !== 'undefined') {
      window.removeEventListener('focus', handleBackendHealthFocus)
    }
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', handleBackendHealthVisibilityChange)
    }
    healthListenersAttached = false
  }
  lastHealthCheckAtMs = 0
}
