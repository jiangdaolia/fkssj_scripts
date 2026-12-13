import type { WorldMapConfigData } from '../types/worldMap'
import { parseJsonOrThrow } from './httpClient'

export interface GetWorldMapParams {
  scenarioId?: number | null
  accountId?: number | null
  forceRefresh?: boolean
}

export function createWorldMapApi(fetcher: typeof fetch = globalThis.fetch) {
  const cache = new Map<string, WorldMapConfigData>()

  return {
    async getWorldMap(params: GetWorldMapParams = {}): Promise<WorldMapConfigData> {
      const qs = new URLSearchParams()
      if (typeof params.scenarioId === 'number' && params.scenarioId > 0) {
        qs.set('scenarioId', String(params.scenarioId))
      }
      if (typeof params.accountId === 'number' && params.accountId > 0) {
        qs.set('accountId', String(params.accountId))
      }
      const cacheKey = qs.toString() || 'default'
      if (!params.forceRefresh && cache.has(cacheKey)) {
        return cache.get(cacheKey)!
      }

      const url = qs.toString()
        ? `/api/game-config/world-map?${qs.toString()}`
        : '/api/game-config/world-map'
      const resp = await fetcher(url, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      const data = await parseJsonOrThrow<WorldMapConfigData>(resp, { requireData: true })
      cache.set(cacheKey, data)
      return data
    },

    clearCache(): void {
      cache.clear()
    },
  }
}

export type WorldMapApi = ReturnType<typeof createWorldMapApi>

export const worldMapApi = createWorldMapApi()
