import rawShareSchema from '@assets/share-schema.json'
import type { UnknownCatalogRef } from '../types/desiredConfig'

export interface ShareSectionDefinition {
  key: string
  label: string
  paths: string[]
}

export interface ShareDiffChange {
  path: string
  label: string
  oldValue: unknown
  newValue: unknown
  oldText: string
  newText: string
  isResetToDefault: boolean
}

export interface ShareDiffGroup {
  tabKey: string
  tabLabel: string
  sectionLabel: string
  changes: ShareDiffChange[]
}

export interface ShareExportResponse {
  shareCode: string
  codeLength: number
  byteLength: number
  schemaVersion: number
  tabs: string[]
  delta: Record<string, any>
  jsonPayload: Record<string, any>
  strippedPaths: string[]
}

export interface SharePreviewResponse {
  format: 'fkssj1' | 'json' | 'copy_from'
  schemaVersion: number
  tabs: string[]
  mergeMode: 'tabs_replace' | 'patch'
  changeCount: number
  groups: ShareDiffGroup[]
  strippedPaths: string[]
  ignoredPaths: string[]
  expandedPaths: string[]
  unknownCatalogRefs: UnknownCatalogRef[]
  mergedConfig: Record<string, any>
}

export interface BatchPatchPreviewItem {
  accountId: number
  nickname: string
  currentRevision: number
  status: 'ready' | 'conflict' | 'not_found'
  changeCount: number
  groups: ShareDiffGroup[]
  unknownCatalogRefs: UnknownCatalogRef[]
  error: string
}

export interface BatchPatchPreviewResponse {
  format: 'fkssj1' | 'json' | 'copy_from'
  schemaVersion: number
  tabs: string[]
  mergeMode: 'tabs_replace' | 'patch'
  sourceNickname?: string | null
  strippedPaths: string[]
  ignoredPaths: string[]
  summary: {
    total: number
    readyCount: number
    conflictCount: number
    unchangedCount: number
  }
  results: BatchPatchPreviewItem[]
}

export interface BatchPatchExecuteItem {
  accountId: number
  nickname: string
  success: boolean
  previousRevision: number
  configRevision: number
  changeCount: number
  unknownCatalogRefs: UnknownCatalogRef[]
  notifiedEngine: boolean
  error: string
}

export interface BatchPatchExecuteResponse {
  format: 'fkssj1' | 'json' | 'copy_from'
  schemaVersion: number
  tabs: string[]
  source: 'share_import' | 'copy_from'
  mergeMode: 'tabs_replace' | 'patch'
  strippedPaths: string[]
  ignoredPaths: string[]
  summary: {
    total: number
    successCount: number
    failedCount: number
  }
  results: BatchPatchExecuteItem[]
}

export const SHARE_SECTION_DEFINITIONS: ShareSectionDefinition[] = (
  ((rawShareSchema as any).sections || []) as ShareSectionDefinition[]
).map((sec) => ({
  key: String(sec.key),
  label: String(sec.label),
  paths: Array.isArray(sec.paths) ? sec.paths.map(String) : [],
}))

export const ALL_SHARE_TAB_KEYS: string[] = SHARE_SECTION_DEFINITIONS.map((s) => s.key)

const TAB_LABEL_MAP = new Map<string, string>(
  SHARE_SECTION_DEFINITIONS.map((s) => [s.key, s.label])
)

const FKSSJ1_EXTRACT_RE = /fkssj1\.([A-Za-z0-9_-]+)/

export function getShareTabLabel(tabKey: string): string {
  return TAB_LABEL_MAP.get(tabKey) || tabKey
}

export function extractFkssj1TokenFromText(rawText: string): string | null {
  if (!rawText) return null
  const m = rawText.match(FKSSJ1_EXTRACT_RE)
  return m ? `fkssj1.${m[1]}` : null
}

export function detectShareInputKind(rawText: string): 'fkssj1' | 'json' | 'empty' | 'unknown' {
  const trimmed = (rawText || '').trim()
  if (!trimmed) return 'empty'
  if (extractFkssj1TokenFromText(trimmed)) return 'fkssj1'
  if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
    try {
      const parsed = JSON.parse(trimmed)
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        return 'json'
      }
    } catch {
      return 'unknown'
    }
  }
  return 'unknown'
}

export function buildFriendlyShareCopyText(
  shareCode: string,
  tabKeys: string[],
  roleNickname?: string
): string {
  const labels =
    tabKeys.length >= SHARE_SECTION_DEFINITIONS.length
      ? '全部九大玩法'
      : tabKeys.map(getShareTabLabel).join('、')
  const rolePrefix = roleNickname ? `「${roleNickname}」` : ''
  return `疯狂水世界${rolePrefix}期望配置分享（范围：${labels}，纯离线永久有效）：\n${shareCode}`
}

export function buildJsonExportFilename(roleNickname: string, tabKeys: string[]): string {
  const safeName = (roleNickname || 'role').replace(/[\\/:*?"<>|\s]+/g, '_').slice(0, 32)
  const scopePart =
    tabKeys.length >= SHARE_SECTION_DEFINITIONS.length ? 'all-tabs' : tabKeys.join('-')
  return `fkssj-config-${safeName}-${scopePart}.json`
}

export function applySharePreviewToDraft(
  _currentDraft: Record<string, any>,
  preview: SharePreviewResponse
): {
  nextDraft: Record<string, any>
  unknownCatalogRefs: UnknownCatalogRef[]
} {
  return {
    nextDraft: JSON.parse(JSON.stringify(preview.mergedConfig)) as Record<string, any>,
    unknownCatalogRefs: Array.isArray(preview.unknownCatalogRefs)
      ? preview.unknownCatalogRefs.map((ref) => ({ ...ref }))
      : [],
  }
}

export function summarizeBatchPreview(preview: BatchPatchPreviewResponse): {
  readyAccountIds: number[]
  conflictItems: BatchPatchPreviewItem[]
  totalChanges: number
} {
  const readyAccountIds: number[] = []
  const conflictItems: BatchPatchPreviewItem[] = []
  let totalChanges = 0

  for (const item of preview.results) {
    if (item.status === 'ready') {
      readyAccountIds.push(item.accountId)
      totalChanges += item.changeCount
    } else {
      conflictItems.push(item)
    }
  }

  return { readyAccountIds, conflictItems, totalChanges }
}

export function summarizeBatchExecute(result: BatchPatchExecuteResponse): {
  notifiedCount: number
  failedAccountIds: number[]
  failedItems: BatchPatchExecuteItem[]
} {
  let notifiedCount = 0
  const failedAccountIds: number[] = []
  const failedItems: BatchPatchExecuteItem[] = []

  for (const item of result.results) {
    if (item.success) {
      if (item.notifiedEngine) notifiedCount += 1
    } else {
      failedAccountIds.push(item.accountId)
      failedItems.push(item)
    }
  }

  return { notifiedCount, failedAccountIds, failedItems }
}
