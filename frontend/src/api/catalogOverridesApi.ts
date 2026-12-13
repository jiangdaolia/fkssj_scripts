import type { CatalogPayload } from '../types/desiredConfig'
import { parseJsonOrThrow } from './httpClient'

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

export function createCatalogOverridesApi(fetcher: typeof fetch = globalThis.fetch) {
  return {
    async getOverrides(): Promise<CatalogOverridesResponse> {
      const resp = await fetcher('/api/console/options-overrides', {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<CatalogOverridesResponse>(resp)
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
      return parseJsonOrThrow<CatalogOverridesResponse>(resp)
    },

    async patchOverrides(
      patch: Partial<CatalogOverridesDocument>
    ): Promise<CatalogOverridesResponse> {
      const resp = await fetcher('/api/console/options-overrides', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(patch),
      })
      return parseJsonOrThrow<CatalogOverridesResponse>(resp)
    },

    async getAccountRuntimeSnapshot(accountId: number): Promise<RuntimeEvtStatePayload | null> {
      const resp = await fetcher(`/api/game-accounts/evt-state?id=${accountId}`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      if (!resp.ok) return null
      return parseJsonOrThrow<RuntimeEvtStatePayload>(resp).catch(() => null)
    },
  }
}

export const catalogOverridesApi = createCatalogOverridesApi()
