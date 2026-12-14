import { parseJsonOrThrow } from './httpClient'

export interface BackendRuntimeHealth {
  pid: number
  startedAtMs: number
  bootGitHead: string | null
  currentGitHead: string | null
  bootCodeMtimeMs?: number | null
  bootFrontendDistMtimeMs?: number | null
  stale: boolean
  reasons: string[]
  staleSummary: string
  restartCommand: string
}

export async function getBackendRuntimeHealth(): Promise<BackendRuntimeHealth> {
  const response = await fetch('/api/health', { cache: 'no-store' })
  const data = await parseJsonOrThrow<{ runtime: BackendRuntimeHealth }>(response, {
    requireData: true,
  })
  return data.runtime
}
