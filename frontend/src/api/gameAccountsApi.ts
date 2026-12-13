import type { PlayerRecordItem, RoleMutationPayload, RoleProfile } from '../types/console'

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

export function createGameAccountsApi(fetcher: typeof fetch = globalThis.fetch) {
  return {
    async listAccounts(): Promise<RoleProfile[]> {
      const resp = await fetcher('/api/game-accounts/list', {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<RoleProfile[]>(resp)
    },

    async getPlayerRecords(ids: ReadonlyArray<number>): Promise<PlayerRecordItem[]> {
      const uniqueIds = Array.from(new Set(ids.filter((n) => Number.isInteger(n) && n > 0))).slice(
        0,
        100
      )
      if (uniqueIds.length === 0) return []
      const resp = await fetcher(
        `/api/game-accounts/player_records?ids=${uniqueIds.join(',')}`,
        {
          method: 'GET',
          headers: { Accept: 'application/json' },
        }
      )
      const data = await parseJsonOrThrow<{ results: PlayerRecordItem[] }>(resp)
      return data.results ?? []
    },

    async createAccount(payload: RoleMutationPayload): Promise<RoleProfile> {
      const resp = await fetcher('/api/game-accounts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(payload),
      })
      return parseJsonOrThrow<RoleProfile>(resp)
    },

    async updateAccount(id: number, payload: Partial<RoleMutationPayload>): Promise<RoleProfile> {
      const resp = await fetcher(`/api/game-accounts/${id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(payload),
      })
      return parseJsonOrThrow<RoleProfile>(resp)
    },

    async reorderAccounts(orderedIds: number[]): Promise<RoleProfile[]> {
      const resp = await fetcher('/api/game-accounts/reorder', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({ orderedIds }),
      })
      return parseJsonOrThrow<RoleProfile[]>(resp)
    },

    async startAccount(id: number): Promise<RoleProfile> {
      const resp = await fetcher(`/api/game-accounts/${id}/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({}),
      })
      return parseJsonOrThrow<RoleProfile>(resp)
    },

    async stopAccount(id: number): Promise<RoleProfile> {
      const resp = await fetcher(`/api/game-accounts/${id}/stop`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({}),
      })
      return parseJsonOrThrow<RoleProfile>(resp)
    },

    async deleteAccount(id: number): Promise<{ deletedId: number }> {
      const resp = await fetcher(`/api/game-accounts/${id}`, {
        method: 'DELETE',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<{ deletedId: number }>(resp)
    },
  }
}

export const gameAccountsApi = createGameAccountsApi()
