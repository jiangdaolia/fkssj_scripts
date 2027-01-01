export function deepClone<T>(val: T): T {
  return JSON.parse(JSON.stringify(val)) as T
}

export function formatLocalDateTime(
  tsMs: number | null | undefined,
  emptyFallback = '--'
): string {
  if (typeof tsMs !== 'number' || !Number.isFinite(tsMs) || tsMs <= 0) {
    return emptyFallback
  }
  return new Date(tsMs).toLocaleString('zh-CN', { hour12: false })
}

function resolveBrowserStorage<T extends Partial<Storage>>(
  storage: T | null | undefined
): T | Storage | null {
  if (storage !== undefined) {
    return storage
  }
  return typeof globalThis.localStorage !== 'undefined' ? globalThis.localStorage : null
}

export function readLocalStorageItem(
  key: string,
  storage?: Pick<Storage, 'getItem'> | null
): string | null {
  const store = resolveBrowserStorage(storage)
  if (!store || typeof store.getItem !== 'function') {
    return null
  }
  try {
    return store.getItem(key)
  } catch {
    return null
  }
}

export function writeLocalStorageItem(
  key: string,
  value: string,
  storage?: Pick<Storage, 'setItem'> | null
): boolean {
  const store = resolveBrowserStorage(storage)
  if (!store || typeof store.setItem !== 'function') {
    return false
  }
  try {
    store.setItem(key, value)
    return true
  } catch {
    return false
  }
}
