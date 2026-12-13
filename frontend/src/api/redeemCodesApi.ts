import type {
  BatchRegisterRedeemResult,
  RedeemCodeEntry,
  RedeemCodePoolResponse,
} from '../types/console'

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
