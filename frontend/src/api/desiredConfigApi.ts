import type {
  AccountCapabilitiesPayload,
  AccountConfigResponse,
  CatalogPayload,
  ConfigRevisionDetailResponse,
  ConfigRevisionsListResponse,
} from '../types/desiredConfig'

interface ApiEnvelope<T> {
  code: number
  success?: boolean
  msg?: string
  detail?: string | Array<{ msg?: string }>
  data: T
}

async function parseJsonOrThrow<T>(resp: Response): Promise<T> {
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
    throw new Error(message)
  }
  return body.data as T
}

const REVISION_SOURCE_LABELS: Record<string, string> = {
  init: '初始创建',
  manual_save: '手动保存',
  rollback: '历史回滚',
  share_import: '分享导入',
  copy_from: '跨角色复制',
}

export function formatRevisionSourceLabel(source: string): string {
  return REVISION_SOURCE_LABELS[source] || source
}

export function createDesiredConfigApi(fetcher: typeof fetch = globalThis.fetch) {
  return {
    async getOptions(accountId?: number): Promise<CatalogPayload> {
      const qs = typeof accountId === 'number' ? `?accountId=${accountId}` : ''
      const resp = await fetcher(`/api/game-config/options${qs}`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<CatalogPayload>(resp)
    },

    async getAccountCapabilities(accountId: number): Promise<AccountCapabilitiesPayload> {
      const resp = await fetcher(`/api/game-accounts/${accountId}/capabilities`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<AccountCapabilitiesPayload>(resp)
    },

    async getAccountConfig(accountId: number): Promise<AccountConfigResponse> {
      const resp = await fetcher(`/api/game-accounts/${accountId}/config`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<AccountConfigResponse>(resp)
    },

    async saveAccountConfig(
      accountId: number,
      desiredConfig: Record<string, any>,
      options?: { source?: string; note?: string }
    ): Promise<AccountConfigResponse> {
      const resp = await fetcher(`/api/game-accounts/${accountId}/config`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({
          desiredConfig,
          source: options?.source ?? 'manual_save',
          note: options?.note ?? '',
        }),
      })
      return parseJsonOrThrow<AccountConfigResponse>(resp)
    },

    async listConfigRevisions(accountId: number): Promise<ConfigRevisionsListResponse> {
      const resp = await fetcher(`/api/game-accounts/${accountId}/config/revisions`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<ConfigRevisionsListResponse>(resp)
    },

    async getConfigRevisionDetail(
      accountId: number,
      revision: number
    ): Promise<ConfigRevisionDetailResponse> {
      const resp = await fetcher(`/api/game-accounts/${accountId}/config/revisions/${revision}`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<ConfigRevisionDetailResponse>(resp)
    },

    async rollbackAccountConfig(
      accountId: number,
      revision: number,
      note = ''
    ): Promise<AccountConfigResponse> {
      const resp = await fetcher(`/api/game-accounts/${accountId}/config/rollback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({ revision, note }),
      })
      return parseJsonOrThrow<AccountConfigResponse>(resp)
    },
  }
}

export const desiredConfigApi = createDesiredConfigApi()
