import { computed, reactive } from 'vue'
import { message } from 'ant-design-vue'
import { desiredConfigApi } from '../api/desiredConfigApi'
import { buildFallbackAccountCapabilities } from '../engine/capabilities'
import {
  DEFAULT_SEED_CATALOG,
  SCHEMA_TABS,
  cloneDefaultDesiredConfig,
} from '../engine/schemaEngine'
import { applySharePreviewToDraft, type SharePreviewResponse } from '../engine/shareDomain'
import type { RoleProfile } from '../types/console'
import type {
  AccountCapabilitiesPayload,
  CatalogPayload,
  ConfigRevisionEntry,
  UnknownCatalogRef,
} from '../types/desiredConfig'
import { consoleStore } from './consoleStore'

export const desiredConfigStore = reactive({
  activeAccountId: null as number | null,
  activeTabKey: SCHEMA_TABS[0]?.key || 'island',
  loading: false,
  saving: false,
  revisionsLoading: false,
  configRevision: 1,
  savedSnapshotJson: '',
  configDraft: cloneDefaultDesiredConfig(),
  catalog: DEFAULT_SEED_CATALOG as CatalogPayload,
  capabilities: null as AccountCapabilitiesPayload | null,
  revisions: [] as ConfigRevisionEntry[],
  unknownCatalogRefs: [] as UnknownCatalogRef[],
  highlightedFieldPath: '',
  dirtyTick: 0,
})

export const currentConfigRole = computed<RoleProfile | null>(() => {
  if (desiredConfigStore.activeAccountId === null) return null
  return consoleStore.roles.find((r) => r.id === desiredConfigStore.activeAccountId) || null
})

export const isConfigDraftDirty = computed<boolean>(() => {
  // 读取 dirtyTick 以追踪草稿树原地深层修改
  void desiredConfigStore.dirtyTick
  if (!desiredConfigStore.savedSnapshotJson) return false
  return JSON.stringify(desiredConfigStore.configDraft) !== desiredConfigStore.savedSnapshotJson
})

export function notifyDraftMutated(): void {
  desiredConfigStore.dirtyTick += 1
}

export function applySharePreviewToCurrentDraft(preview: SharePreviewResponse): void {
  const { nextDraft, unknownCatalogRefs } = applySharePreviewToDraft(
    desiredConfigStore.configDraft,
    preview
  )
  desiredConfigStore.configDraft = nextDraft
  desiredConfigStore.unknownCatalogRefs = unknownCatalogRefs
  notifyDraftMutated()
}

function syncRoleRevisionInConsoleStore(accountId: number, nextRevision: number): void {
  const role = consoleStore.roles.find((r) => r.id === accountId)
  if (role) {
    role.configRevision = nextRevision
  }
}

export async function openConfigCenterForAccount(accountId: number): Promise<void> {
  desiredConfigStore.activeAccountId = accountId
  desiredConfigStore.loading = true
  desiredConfigStore.highlightedFieldPath = ''

  const role = consoleStore.roles.find((r) => r.id === accountId)
  const fallbackEngine = role?.engineBinding.engineType || 'mock'
  desiredConfigStore.capabilities = buildFallbackAccountCapabilities(fallbackEngine)

  try {
    const [cfgResp, capResp, optResp] = await Promise.all([
      desiredConfigApi.getAccountConfig(accountId),
      desiredConfigApi
        .getAccountCapabilities(accountId)
        .catch(() => buildFallbackAccountCapabilities(fallbackEngine)),
      desiredConfigApi.getOptions(accountId).catch(() => DEFAULT_SEED_CATALOG),
    ])

    desiredConfigStore.configRevision = cfgResp.configRevision
    desiredConfigStore.configDraft = JSON.parse(JSON.stringify(cfgResp.desiredConfig))
    desiredConfigStore.savedSnapshotJson = JSON.stringify(desiredConfigStore.configDraft)
    desiredConfigStore.capabilities = capResp
    desiredConfigStore.catalog = optResp
    desiredConfigStore.unknownCatalogRefs = cfgResp.unknownCatalogRefs || []
    desiredConfigStore.dirtyTick = 0
    syncRoleRevisionInConsoleStore(accountId, cfgResp.configRevision)
  } catch (err) {
    const msg = err instanceof Error ? err.message : '加载角色期望配置失败'
    message.error(msg)
  } finally {
    desiredConfigStore.loading = false
  }
}

export function closeConfigCenterImmediate(): void {
  desiredConfigStore.activeAccountId = null
  desiredConfigStore.highlightedFieldPath = ''
}

export async function saveCurrentDesiredConfig(
  source = 'manual_save',
  note = ''
): Promise<boolean> {
  const accountId = desiredConfigStore.activeAccountId
  if (accountId === null) return false

  desiredConfigStore.saving = true
  try {
    const saved = await desiredConfigApi.saveAccountConfig(
      accountId,
      desiredConfigStore.configDraft,
      { source, note }
    )
    desiredConfigStore.configRevision = saved.configRevision
    desiredConfigStore.configDraft = JSON.parse(JSON.stringify(saved.desiredConfig))
    desiredConfigStore.savedSnapshotJson = JSON.stringify(desiredConfigStore.configDraft)
    desiredConfigStore.unknownCatalogRefs = saved.unknownCatalogRefs || []
    desiredConfigStore.dirtyTick = 0
    syncRoleRevisionInConsoleStore(accountId, saved.configRevision)

    const role = currentConfigRole.value
    const hotNote = role?.isStarted ? '，已热通知运行中执行引擎' : ''
    message.success(`期望配置已保存（修订 #v${saved.configRevision}${hotNote}）`)
    return true
  } catch (err) {
    const msg = err instanceof Error ? err.message : '保存期望配置校验未通过'
    message.error(msg)
    return false
  } finally {
    desiredConfigStore.saving = false
  }
}

export async function loadAccountRevisions(): Promise<void> {
  const accountId = desiredConfigStore.activeAccountId
  if (accountId === null) return
  desiredConfigStore.revisionsLoading = true
  try {
    const resp = await desiredConfigApi.listConfigRevisions(accountId)
    desiredConfigStore.revisions = resp.revisions
    desiredConfigStore.configRevision = resp.currentRevision
  } catch (err) {
    message.error(err instanceof Error ? err.message : '读取修订历史失败')
  } finally {
    desiredConfigStore.revisionsLoading = false
  }
}

export async function rollbackAccountToRevision(targetRevision: number): Promise<boolean> {
  const accountId = desiredConfigStore.activeAccountId
  if (accountId === null) return false

  desiredConfigStore.saving = true
  try {
    const resp = await desiredConfigApi.rollbackAccountConfig(accountId, targetRevision)
    desiredConfigStore.configRevision = resp.configRevision
    desiredConfigStore.configDraft = JSON.parse(JSON.stringify(resp.desiredConfig))
    desiredConfigStore.savedSnapshotJson = JSON.stringify(desiredConfigStore.configDraft)
    desiredConfigStore.unknownCatalogRefs = resp.unknownCatalogRefs || []
    desiredConfigStore.dirtyTick = 0
    syncRoleRevisionInConsoleStore(accountId, resp.configRevision)
    await loadAccountRevisions()

    const role = currentConfigRole.value
    const hotNote = role?.isStarted ? '，已热通知运行中执行引擎' : ''
    message.success(
      `已回滚至 #v${targetRevision}（生成新修订 #v${resp.configRevision}${hotNote}）`
    )
    return true
  } catch (err) {
    message.error(err instanceof Error ? err.message : '回滚历史版本失败')
    return false
  } finally {
    desiredConfigStore.saving = false
  }
}
