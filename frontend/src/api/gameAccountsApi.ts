import type { PlayerRecordItem, RoleMutationPayload, RoleProfile } from '../types/console'
import type {
  ClearTaskDegradationResponse,
  SetTaskPausedResponse,
  TriggerTaskResponse,
} from '../types/logDrawer'
import { parseJsonOrThrow } from './httpClient'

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

    async pauseAccount(id: number): Promise<RoleProfile> {
      const resp = await fetcher(`/api/game-accounts/${id}/pause`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({}),
      })
      return parseJsonOrThrow<RoleProfile>(resp)
    },

    async resumeAccount(id: number): Promise<RoleProfile> {
      const resp = await fetcher(`/api/game-accounts/${id}/resume`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({}),
      })
      return parseJsonOrThrow<RoleProfile>(resp)
    },

    async setTaskPaused(
      accountId: number,
      targetId: string,
      paused: boolean
    ): Promise<SetTaskPausedResponse> {
      const resp = await fetcher(`/api/game-accounts/${accountId}/tasks/pause`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({ targetId, paused }),
      })
      return parseJsonOrThrow<SetTaskPausedResponse>(resp)
    },

    async clearTaskDegradation(
      accountId: number,
      taskId: string
    ): Promise<ClearTaskDegradationResponse> {
      const resp = await fetcher(`/api/game-accounts/${accountId}/tasks/clear-degradation`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({ taskId }),
      })
      return parseJsonOrThrow<ClearTaskDegradationResponse>(resp)
    },

    async triggerTaskNow(
      accountId: number,
      taskId: string
    ): Promise<TriggerTaskResponse> {
      const resp = await fetcher(`/api/game-accounts/${accountId}/tasks/trigger`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({ taskId }),
      })
      return parseJsonOrThrow<TriggerTaskResponse>(resp)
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
