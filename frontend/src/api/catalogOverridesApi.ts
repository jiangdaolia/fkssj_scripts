import type { CatalogPayload } from '../types/desiredConfig'

export interface CatalogOptionOverrideEntry {
  value: string | number
  label?: string
  disabled?: boolean
  [extraKey: string]: any
}

export interface CatalogOverridesDocument {
  options: Record<string, CatalogOptionOverrideEntry[]>
  dynamicSubCatalogs: Record<string, any>
}

export interface CatalogOverridesStats {
  optionGroupCount: number
  subCatalogCount: number
  overriddenOptionEntries: number
  overriddenSubCatalogs: string[]
}

export interface CatalogOverridesResponse {
  overrides: CatalogOverridesDocument
  stats: CatalogOverridesStats
  catalog: CatalogPayload
}

export interface RuntimeEvtStatePayload {
  protocol?: number
  revision?: number
  epoch?: string
  online?: boolean
  runStatus?: string
  roleCard?: Record<string, any>
  roleEntities?: Record<string, any> | null
  modules?: Record<string, any>
}

interface ApiEnvelope<T> {
  code: number
  success?: boolean
  msg?: string
  detail?: string | Array<{ msg?: string }>
  data: T
}

async function parseEnvelope<T>(resp: Response): Promise<T> {
  const body = (await resp.json().catch(() => ({}))) as Partial<ApiEnvelope<T>>
  if (!resp.ok || body.success === false) {
    let errMsg = `HTTP ${resp.status}`
    if (typeof body.detail === 'string') {
      errMsg = body.detail
    } else if (Array.isArray(body.detail) && body.detail[0]?.msg) {
      errMsg = body.detail[0].msg
    } else if (typeof body.msg === 'string') {
      errMsg = body.msg
    }
    throw new Error(errMsg)
  }
  return body.data as T
}

export function createCatalogOverridesApi(fetcher: typeof fetch = globalThis.fetch) {
  return {
    async getOverrides(): Promise<CatalogOverridesResponse> {
      const resp = await fetcher('/api/console/options-overrides', {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      return parseEnvelope<CatalogOverridesResponse>(resp)
    },

    async putOverrides(doc: Partial<CatalogOverridesDocument>): Promise<CatalogOverridesResponse> {
      const resp = await fetcher('/api/console/options-overrides', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({
          options: doc.options || {},
          dynamicSubCatalogs: doc.dynamicSubCatalogs || {},
        }),
      })
      return parseEnvelope<CatalogOverridesResponse>(resp)
    },

    async patchOverrides(
      patch: Partial<CatalogOverridesDocument>
    ): Promise<CatalogOverridesResponse> {
      const resp = await fetcher('/api/console/options-overrides', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(patch),
      })
      return parseEnvelope<CatalogOverridesResponse>(resp)
    },

    async getAccountRuntimeSnapshot(accountId: number): Promise<RuntimeEvtStatePayload | null> {
      const resp = await fetcher(`/api/game-accounts/evt-state?id=${accountId}`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      if (!resp.ok) return null
      return parseEnvelope<RuntimeEvtStatePayload>(resp).catch(() => null)
    },
  }
}

export const catalogOverridesApi = createCatalogOverridesApi()
