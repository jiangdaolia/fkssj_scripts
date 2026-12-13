import type { CapabilityStatus, EngineType } from '../types/console'
import type {
  CardPreferences,
  EvtHistoryDirection,
  EvtHistoryResponse,
  EvtStatePayload,
} from '../types/logDrawer'

interface ApiEnvelope<T> {
  code: number
  success?: boolean
  msg?: string
  detail?: string | Array<{ msg?: string }>
  data: T
}

export class CursorExpiredError extends Error {
  readonly status: number

  constructor(message: string, status = 410) {
    super(message)
    this.name = 'CursorExpiredError'
    this.status = status
  }
}

async function parseJsonOrThrow<T>(
  resp: Response,
  options: { treatGoneAsCursorExpired?: boolean } = {}
): Promise<T> {
  const body = (await resp.json().catch(() => ({}))) as Partial<ApiEnvelope<T>>
  if (!resp.ok || body.success === false) {
    let message = `HTTP ${resp.status}`
    if (typeof body.detail === 'string') {
      message = body.detail
    } else if (Array.isArray(body.detail) && body.detail[0]?.msg) {
      message = body.detail[0].msg
    } else if (typeof body.msg === 'string') {
      message = body.msg
    }
    if (options.treatGoneAsCursorExpired && (resp.status === 410 || resp.status === 400)) {
      throw new CursorExpiredError(message, resp.status)
    }
    throw new Error(message)
  }
  return body.data as T
}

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

export const runtimeLogsApi = createRuntimeLogsApi()
