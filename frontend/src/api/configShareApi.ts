import type {
  BatchPatchExecuteResponse,
  BatchPatchPreviewResponse,
  ShareExportResponse,
  SharePreviewResponse,
} from '../engine/shareDomain'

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

export interface ExportShareRequest {
  accountId?: number
  desiredConfig?: Record<string, any>
  tabs?: string[]
}

export interface PreviewShareRequest {
  targetAccountId?: number
  currentConfig?: Record<string, any>
  shareText?: string
  jsonPayload?: Record<string, any>
  sourceAccountId?: number
  tabs?: string[]
  mergeMode?: 'tabs_replace' | 'patch'
}

export interface BatchPatchRequest {
  targetAccountIds: number[]
  shareText?: string
  jsonPayload?: Record<string, any>
  sourceAccountId?: number
  sourceConfig?: Record<string, any>
  tabs?: string[]
  mergeMode?: 'tabs_replace' | 'patch'
  source?: 'share_import' | 'copy_from'
  note?: string
}

export function createConfigShareApi(fetcher: typeof fetch = globalThis.fetch) {
  return {
    async exportShare(payload: ExportShareRequest): Promise<ShareExportResponse> {
      const resp = await fetcher('/api/console/share/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(payload),
      })
      return parseJsonOrThrow<ShareExportResponse>(resp)
    },

    async previewShare(payload: PreviewShareRequest): Promise<SharePreviewResponse> {
      const resp = await fetcher('/api/console/share/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(payload),
      })
      return parseJsonOrThrow<SharePreviewResponse>(resp)
    },

    async previewBatchPatch(payload: BatchPatchRequest): Promise<BatchPatchPreviewResponse> {
      const resp = await fetcher('/api/console/batch-patch/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(payload),
      })
      return parseJsonOrThrow<BatchPatchPreviewResponse>(resp)
    },

    async executeBatchPatch(payload: BatchPatchRequest): Promise<BatchPatchExecuteResponse> {
      const resp = await fetcher('/api/console/batch-patch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(payload),
      })
      return parseJsonOrThrow<BatchPatchExecuteResponse>(resp)
    },
  }
}

export const configShareApi = createConfigShareApi()
