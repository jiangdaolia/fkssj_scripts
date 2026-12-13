import type {
  BatchRegisterRedeemResult,
  RedeemCodeEntry,
  RedeemCodePoolResponse,
} from '../types/console'
import { parseJsonOrThrow } from './httpClient'

export interface BatchRegisterRedeemPayload {
  codes?: string[]
  rawText?: string
  code?: string
  note?: string
  enabled?: boolean
}

export interface UpdateRedeemCodePayload {
  note?: string
  enabled?: boolean
  reactivate?: boolean
}

export function createRedeemCodesApi(fetcher: typeof fetch = globalThis.fetch) {
  return {
    async listRedeemCodes(): Promise<RedeemCodePoolResponse> {
      const resp = await fetcher('/api/console/redeem-codes', {
        method: 'GET',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<RedeemCodePoolResponse>(resp)
    },

    async batchRegisterRedeemCodes(
      payload: BatchRegisterRedeemPayload
    ): Promise<BatchRegisterRedeemResult> {
      const resp = await fetcher('/api/console/redeem-codes', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(payload),
      })
      return parseJsonOrThrow<BatchRegisterRedeemResult>(resp)
    },

    async updateRedeemCode(
      codeId: number,
      payload: UpdateRedeemCodePayload
    ): Promise<RedeemCodeEntry> {
      const resp = await fetcher(`/api/console/redeem-codes/${codeId}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(payload),
      })
      return parseJsonOrThrow<RedeemCodeEntry>(resp)
    },

    async retryAccountRedeemCode(codeId: number, accountId: number): Promise<RedeemCodeEntry> {
      const resp = await fetcher(`/api/console/redeem-codes/${codeId}/accounts/${accountId}/retry`, {
        method: 'POST',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<RedeemCodeEntry>(resp)
    },

    async deleteRedeemCode(codeId: number): Promise<{ deletedId: number }> {
      const resp = await fetcher(`/api/console/redeem-codes/${codeId}`, {
        method: 'DELETE',
        headers: { Accept: 'application/json' },
      })
      return parseJsonOrThrow<{ deletedId: number }>(resp)
    },
  }
}

export const redeemCodesApi = createRedeemCodesApi()
