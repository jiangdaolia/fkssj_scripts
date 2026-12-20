import type { CapabilityStatus, EngineType } from '../types/console'
import type {
  CardPreferences,
  EvtHistoryDirection,
  EvtHistoryResponse,
  EvtStatePayload,
  WaveLogsResponse,
} from '../types/logDrawer'
import { CursorExpiredError, parseJsonOrThrow } from './httpClient'

export { CursorExpiredError }

export interface GetEvtStateParams {
  id: number
  stateVersion?: number | null
  chatCursor?: string | null
}

export interface GetEvtHistoryParams {
  id: number
  direction?: EvtHistoryDirection
  limit?: number
  cursor?: string | null
  module?: string | null
}

export interface GetWaveLogsParams {
  id: number
  direction?: EvtHistoryDirection
  limit?: number
  cursor?: string | null
  module?: string | null
  issuesOnly?: boolean
}

export interface AccountCapabilitiesPayload {
  accountId?: number
  engineType: EngineType
  capabilities: Record<string, CapabilityStatus>
  logCards?: Record<string, CapabilityStatus>
}

export function createRuntimeLogsApi(fetcher: typeof fetch = globalThis.fetch) {
  return {
    async getEvtState(params: GetEvtStateParams): Promise<EvtStatePayload> {
      const qs = new URLSearchParams({ id: String(params.id) })
      if (typeof params.stateVersion === 'number') {
        qs.set('stateVersion', String(params.stateVersion))
      }
      if (params.chatCursor) {
        qs.set('chatCursor', params.chatCursor)
      }
      const resp = await fetcher(`/api/game-accounts/evt-state?${qs.toString()}`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<EvtStatePayload>(resp)
    },

    async getEvtHistory(params: GetEvtHistoryParams): Promise<EvtHistoryResponse> {
      const qs = new URLSearchParams({
        id: String(params.id),
        direction: params.direction ?? 'older',
        limit: String(params.limit ?? 200),
      })
      if (params.cursor) {
        qs.set('cursor', params.cursor)
      }
      if (params.module) {
        qs.set('module', params.module)
      }
      const resp = await fetcher(`/api/game-accounts/evt-history?${qs.toString()}`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<EvtHistoryResponse>(resp, {
        treatGoneAsCursorExpired: Boolean(params.cursor),
      })
    },

    async getWaveLogs(params: GetWaveLogsParams): Promise<WaveLogsResponse> {
      const qs = new URLSearchParams({
        id: String(params.id),
        direction: params.direction ?? 'older',
        limit: String(params.limit ?? 50),
      })
      if (params.cursor) {
        qs.set('cursor', params.cursor)
      }
      if (params.module) {
        qs.set('module', params.module)
      }
      if (params.issuesOnly) {
        qs.set('issuesOnly', 'true')
      }
      const resp = await fetcher(`/api/game-accounts/wave-logs?${qs.toString()}`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<WaveLogsResponse>(resp, {
        treatGoneAsCursorExpired: Boolean(params.cursor),
      })
    },

    async getCapabilities(accountId: number): Promise<AccountCapabilitiesPayload> {
      const resp = await fetcher(`/api/game-accounts/${accountId}/capabilities`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      const raw = await parseJsonOrThrow<Record<string, any>>(resp)
      const cards = (raw.logCards ?? raw.capabilities ?? {}) as Record<string, CapabilityStatus>
      return {
        accountId: raw.accountId ?? accountId,
        engineType: (raw.engineType ?? 'mock') as EngineType,
        capabilities: cards,
        logCards: cards,
      }
    },

    async getCardPrefs(accountId: number): Promise<CardPreferences> {
      const resp = await fetcher(`/api/game-accounts/${accountId}/card-prefs`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<CardPreferences>(resp)
    },

    async saveCardPrefs(accountId: number, prefs: CardPreferences): Promise<CardPreferences> {
      const resp = await fetcher(`/api/game-accounts/${accountId}/card-prefs`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(prefs),
      })
      return parseJsonOrThrow<CardPreferences>(resp)
    },
  }
}

export type RuntimeLogsApi = ReturnType<typeof createRuntimeLogsApi>

/**
 * 执行游标分页或增量历史查询；当遇到 HTTP 410 Gone（跨 epoch 或已被 72h/10000 条 GC 清理）时，
 * 自动剥离失效游标并回退拉取最新头页（direction='older' 无 cursor）。
 */
export async function fetchEvtHistoryWithGoneFallback(
  api: Pick<RuntimeLogsApi, 'getEvtHistory'>,
  params: GetEvtHistoryParams
): Promise<{ response: EvtHistoryResponse; resetByGone: boolean }> {
  try {
    const response = await api.getEvtHistory(params)
    return { response, resetByGone: false }
  } catch (err) {
    if (err instanceof CursorExpiredError && params.cursor) {
      const freshResponse = await api.getEvtHistory({
        id: params.id,
        direction: 'older',
        limit: params.limit ?? 200,
        module: params.module ?? null,
      })
      return { response: freshResponse, resetByGone: true }
    }
    throw err
  }
}

export async function fetchWaveLogsWithGoneFallback(
  api: Pick<RuntimeLogsApi, 'getWaveLogs'>,
  params: GetWaveLogsParams
): Promise<{ response: WaveLogsResponse; resetByGone: boolean }> {
  try {
    const response = await api.getWaveLogs(params)
    return { response, resetByGone: false }
  } catch (err) {
    if (err instanceof CursorExpiredError && params.cursor) {
      const freshResponse = await api.getWaveLogs({
        id: params.id,
        direction: 'older',
        limit: params.limit ?? 50,
        module: params.module ?? null,
        issuesOnly: params.issuesOnly ?? false,
      })
      return { response: freshResponse, resetByGone: true }
    }
    throw err
  }
}

export const runtimeLogsApi = createRuntimeLogsApi()

const SAFE_SNAPSHOT_FILENAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.(png|webp|jpg|jpeg)$/i

/**
 * 将事件 `meta.snapshotPath` 规范化为受限只读脱敏截图预览 URL。
 * 严格拦截路径穿越（`..`）、跨角色路径与非法扩展名，不合法时返回 null。
 */
export function buildRuntimeSnapshotArtifactUrl(
  accountId: number | null | undefined,
  snapshotPath: unknown
): string | null {
  if (typeof accountId !== 'number' || !Number.isInteger(accountId) || accountId <= 0) {
    return null
  }
  if (typeof snapshotPath !== 'string') {
    return null
  }
  const trimmed = snapshotPath.trim()
  if (!trimmed || trimmed.includes('..') || trimmed.includes('\\') || trimmed.includes('\0')) {
    return null
  }

  let filename = trimmed
  const apiPrefixMatch = trimmed.match(/^\/api\/runtime-artifacts\/snapshots\/(\d+)\/([^/]+)$/)
  if (apiPrefixMatch) {
    if (Number(apiPrefixMatch[1]) !== accountId) return null
    filename = apiPrefixMatch[2]
  } else {
    const relPrefixMatch = trimmed.match(/^(?:runtime-artifacts\/)?snapshots\/(\d+)\/([^/]+)$/)
    if (relPrefixMatch) {
      if (Number(relPrefixMatch[1]) !== accountId) return null
      filename = relPrefixMatch[2]
    } else if (trimmed.includes('/')) {
      const acctRelMatch = trimmed.match(/^(\d+)\/([^/]+)$/)
      if (!acctRelMatch || Number(acctRelMatch[1]) !== accountId) return null
      filename = acctRelMatch[2]
    }
  }

  if (!SAFE_SNAPSHOT_FILENAME_RE.test(filename)) {
    return null
  }
  return `/api/runtime-artifacts/snapshots/${accountId}/${encodeURIComponent(filename)}`
}
