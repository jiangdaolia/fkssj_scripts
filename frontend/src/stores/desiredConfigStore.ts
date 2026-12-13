import { computed, reactive } from 'vue'
import { message } from 'ant-design-vue'
import {
  catalogOverridesApi,
  type CatalogOverridesDocument,
  type CatalogOverridesStats,
} from '../api/catalogOverridesApi'
import { desiredConfigApi } from '../api/desiredConfigApi'
import { buildFallbackAccountCapabilities } from '../engine/capabilities'
import {
  type SnapshotSubEditorContext,
  buildQuickRegisterOverridePatch,
  collectDraftUnknownCatalogRefs,
  extractSnapshotSubEditorContext,
} from '../engine/catalogOverridesDomain'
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
  catalogDrawerOpen: false,
  catalogOverridesLoading: false,
  catalogOverridesSaving: false,
  catalogOverrides: {
    options: {},
    dynamicSubCatalogs: {},
  } as CatalogOverridesDocument,
  catalogOverridesStats: {
    optionGroupCount: 82,
    subCatalogCount: 6,
    overriddenOptionEntries: 0,
    overriddenSubCatalogs: [],
  } as CatalogOverridesStats,
  runtimeSnapshotContext: {
    online: false,
    roleEntities: null,
    onlineUltraTrialRaidId: null,
  } as SnapshotSubEditorContext,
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

/**
 * 实时针对当前内存草稿与最新热合并词典推导未收录开放游戏实体引用：
 * - 草稿编辑产生新未知 ID 时即时展示 `未收录 (<原始ID>)` 胶囊；
 * - 一键登记入本地词典热合并后无需先保存单角色配置，警示胶囊当场自动消退。
 */
export const liveUnknownCatalogRefs = computed<UnknownCatalogRef[]>(() => {
  void desiredConfigStore.dirtyTick
  return collectDraftUnknownCatalogRefs(desiredConfigStore.configDraft, desiredConfigStore.catalog)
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

export async function refreshActiveAccountRuntimeSnapshot(
  targetAccountId?: number
): Promise<SnapshotSubEditorContext> {
  const accountId = targetAccountId ?? desiredConfigStore.activeAccountId
  if (accountId === null) {
    return desiredConfigStore.runtimeSnapshotContext
  }
  const snap = await catalogOverridesApi.getAccountRuntimeSnapshot(accountId)
  const ctx = extractSnapshotSubEditorContext(snap)
  if (desiredConfigStore.activeAccountId === accountId) {
    desiredConfigStore.runtimeSnapshotContext = ctx
  }
  return ctx
}

export async function openConfigCenterForAccount(accountId: number): Promise<void> {
  desiredConfigStore.activeAccountId = accountId
  desiredConfigStore.loading = true
  desiredConfigStore.highlightedFieldPath = ''

  const role = consoleStore.roles.find((r) => r.id === accountId)
  const fallbackEngine = role?.engineBinding.engineType || 'mock'
  desiredConfigStore.capabilities = buildFallbackAccountCapabilities(fallbackEngine)

  try {
    const [cfgResp, capResp, optResp, snapResp] = await Promise.all([
      desiredConfigApi.getAccountConfig(accountId),
      desiredConfigApi
        .getAccountCapabilities(accountId)
        .catch(() => buildFallbackAccountCapabilities(fallbackEngine)),
      desiredConfigApi.getOptions(accountId).catch(() => DEFAULT_SEED_CATALOG),
      catalogOverridesApi.getAccountRuntimeSnapshot(accountId).catch(() => null),
    ])

    desiredConfigStore.configRevision = cfgResp.configRevision
    desiredConfigStore.configDraft = JSON.parse(JSON.stringify(cfgResp.desiredConfig))
    desiredConfigStore.savedSnapshotJson = JSON.stringify(desiredConfigStore.configDraft)
    desiredConfigStore.capabilities = capResp
    desiredConfigStore.catalog = optResp
    desiredConfigStore.unknownCatalogRefs = cfgResp.unknownCatalogRefs || []
    desiredConfigStore.runtimeSnapshotContext = extractSnapshotSubEditorContext(snapResp)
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

export async function loadCatalogOverrides(): Promise<void> {
  desiredConfigStore.catalogOverridesLoading = true
  try {
    const resp = await catalogOverridesApi.getOverrides()
    desiredConfigStore.catalogOverrides = resp.overrides
    desiredConfigStore.catalogOverridesStats = resp.stats
    desiredConfigStore.catalog = resp.catalog
  } catch (err) {
    message.error(err instanceof Error ? err.message : '读取本地候选词典覆写失败')
  } finally {
    desiredConfigStore.catalogOverridesLoading = false
  }
}

export async function saveCatalogOverridesDocument(
  doc: Partial<CatalogOverridesDocument>
): Promise<boolean> {
  desiredConfigStore.catalogOverridesSaving = true
  try {
    const resp = await catalogOverridesApi.putOverrides(doc)
    desiredConfigStore.catalogOverrides = resp.overrides
    desiredConfigStore.catalogOverridesStats = resp.stats
    desiredConfigStore.catalog = resp.catalog
    message.success('本地候选词典扩展已保存并免重启全局热生效（不占用单角色配置修订环）')
    return true
  } catch (err) {
    message.error(err instanceof Error ? err.message : '保存候选词典覆写失败')
    return false
  } finally {
    desiredConfigStore.catalogOverridesSaving = false
  }
}

export async function patchCatalogOverridesDocument(
  patch: Partial<CatalogOverridesDocument>,
  successText = '已登记到本地候选词典并全局即时热生效'
): Promise<boolean> {
  desiredConfigStore.catalogOverridesSaving = true
  try {
    const resp = await catalogOverridesApi.patchOverrides(patch)
    desiredConfigStore.catalogOverrides = resp.overrides
    desiredConfigStore.catalogOverridesStats = resp.stats
    desiredConfigStore.catalog = resp.catalog
    message.success(successText)
    return true
  } catch (err) {
    message.error(err instanceof Error ? err.message : '登记本地候选词典失败')
    return false
  } finally {
    desiredConfigStore.catalogOverridesSaving = false
  }
}

export async function quickRegisterUnknownCatalogRef(
  ref: UnknownCatalogRef,
  displayName?: string
): Promise<boolean> {
  const mapScenarioId = Number(desiredConfigStore.configDraft?.world?.cityWar?.mapScenarioId || 1)
  const patch = buildQuickRegisterOverridePatch(ref, displayName, { mapScenarioId })
  const finalLabel = (displayName ?? '').trim() || String(ref.value)
  return patchCatalogOverridesDocument(
    patch,
    `已将「${finalLabel} (${ref.value})」登记到本地词典并即时热生效`
  )
}
