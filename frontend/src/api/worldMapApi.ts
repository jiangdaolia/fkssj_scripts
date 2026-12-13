import type { WorldMapConfigData } from '../types/worldMap'

interface ApiEnvelope<T> {
  code: number
  success?: boolean
  msg?: string
  detail?: string | Array<{ msg?: string }>
  data: T
}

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
      const body = (await resp.json().catch(() => ({}))) as Partial<
        ApiEnvelope<WorldMapConfigData>
      >
      if (!resp.ok || body.success === false || !body.data) {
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
      cache.set(cacheKey, body.data)
      return body.data
    },

    clearCache(): void {
      cache.clear()
    },
  }
}

export type WorldMapApi = ReturnType<typeof createWorldMapApi>

export const worldMapApi = createWorldMapApi()
