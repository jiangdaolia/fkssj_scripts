import type {
  BatchPatchExecuteResponse,
  BatchPatchPreviewResponse,
  ShareExportResponse,
  SharePreviewResponse,
} from '../engine/shareDomain'
import { parseJsonOrThrow } from './httpClient'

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
}

export interface BatchPatchRequest {
  targetAccountIds: number[]
  shareText?: string
  jsonPayload?: Record<string, any>
  sourceAccountId?: number
  sourceConfig?: Record<string, any>
  tabs?: string[]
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
