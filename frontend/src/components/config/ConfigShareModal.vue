<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { message } from 'ant-design-vue'
import { configShareApi } from '../../api/configShareApi'
import {
  buildHumanReadableShareDiff,
  formatHumanCatalogKeyLabel,
} from '../../engine/configDisplayDomain'
import {
  ALL_SHARE_TAB_KEYS,
  SHARE_SECTION_DEFINITIONS,
  buildFriendlyShareCopyText,
  buildJsonExportFilename,
  detectShareInputKind,
  getShareTabLabel,
  summarizeBatchExecute,
  summarizeBatchPreview,
  type BatchPatchExecuteResponse,
  type BatchPatchPreviewItem,
  type BatchPatchPreviewResponse,
  type ShareExportResponse,
  type SharePreviewResponse,
} from '../../engine/shareDomain'
import { consoleStore, loadRoles } from '../../stores/consoleStore'
import {
  applySharePreviewToCurrentDraft,
  currentConfigRole,
  desiredConfigStore,
  openConfigCenterForAccount,
} from '../../stores/desiredConfigStore'

const props = withDefaults(
  defineProps<{
    open: boolean
    mode?: 'full' | 'batch-only'
    initialTab?: 'export' | 'import' | 'batch'
    initialTargetIds?: number[]
  }>(),
  {
    mode: 'full',
    initialTab: 'export',
    initialTargetIds: () => [],
  }
)

const emit = defineEmits<{
  (e: 'update:open', val: boolean): void
}>()

const activePane = ref<'export' | 'import' | 'batch'>(
  props.mode === 'batch-only' ? 'batch' : props.initialTab
)

// ==================== Tab 1: 导出 ====================
const exportTabs = ref<string[]>([...ALL_SHARE_TAB_KEYS])
const exporting = ref(false)
const exportResult = ref<ShareExportResponse | null>(null)

// ==================== Tab 2: 单角色预览入草稿 ====================
const importSourceType = ref<'text' | 'role'>('text')
const importText = ref('')
const importSourceRoleId = ref<number | undefined>(undefined)
const importFilterTabs = ref<string[]>([])
const previewLoading = ref(false)
const singlePreview = ref<SharePreviewResponse | null>(null)

// ==================== Tab 3: 跨角色复制 & 多角色隔离批量 patch ====================
const batchSourceType = ref<'copy_role' | 'share_text'>('copy_role')
const batchSourceRoleId = ref<number | undefined>(undefined)
const batchUseCurrentDraft = ref(false)
const batchShareText = ref('')
const batchTabs = ref<string[]>([...ALL_SHARE_TAB_KEYS])
const batchTargetIds = ref<number[]>([])
const batchPreviewLoading = ref(false)
const batchExecLoading = ref(false)
const batchPreview = ref<BatchPatchPreviewResponse | null>(null)
const batchExecResult = ref<BatchPatchExecuteResponse | null>(null)
const expandedBatchAccountIds = ref<Set<number>>(new Set())

const currentRoleName = computed(() => currentConfigRole.value?.nickname || '当前角色')

const otherRolesForSingleImport = computed(() =>
  consoleStore.roles.filter((r) => r.id !== desiredConfigStore.activeAccountId)
)

const selectableBatchTargets = computed(() => {
  if (batchSourceType.value === 'copy_role' && batchSourceRoleId.value) {
    return consoleStore.roles.filter((r) => r.id !== batchSourceRoleId.value)
  }
  return consoleStore.roles
})

const importInputKind = computed(() => detectShareInputKind(importText.value))
const batchInputKind = computed(() => detectShareInputKind(batchShareText.value))

const singlePreviewDiffView = computed(() =>
  buildHumanReadableShareDiff(singlePreview.value?.groups)
)

const batchPreviewSummary = computed(() =>
  batchPreview.value ? summarizeBatchPreview(batchPreview.value) : null
)
const batchExecSummary = computed(() =>
  batchExecResult.value ? summarizeBatchExecute(batchExecResult.value) : null
)

function getBatchItemDiffView(item: BatchPatchPreviewItem) {
  return buildHumanReadableShareDiff(item.groups)
}

watch(
  () => props.open,
  (isOpen) => {
    if (!isOpen) return
    activePane.value = props.mode === 'batch-only' ? 'batch' : props.initialTab
    exportResult.value = null
    singlePreview.value = null
    batchPreview.value = null
    batchExecResult.value = null
    expandedBatchAccountIds.value = new Set()

    if (desiredConfigStore.activeAccountId !== null) {
      batchSourceRoleId.value = desiredConfigStore.activeAccountId
      batchUseCurrentDraft.value = true
    } else if (consoleStore.roles.length > 0) {
      batchSourceRoleId.value = consoleStore.roles[0]?.id
      batchUseCurrentDraft.value = false
    }

    if (props.initialTargetIds && props.initialTargetIds.length > 0) {
      batchTargetIds.value = [...props.initialTargetIds]
    } else if (consoleStore.selectedRoleIds.length > 0) {
      batchTargetIds.value = [...consoleStore.selectedRoleIds]
    } else {
      batchTargetIds.value = selectableBatchTargets.value.map((r) => r.id)
    }
  }
)

watch(batchSourceRoleId, (newSrcId) => {
  if (batchSourceType.value === 'copy_role' && newSrcId) {
    batchTargetIds.value = batchTargetIds.value.filter((id) => id !== newSrcId)
  }
  batchPreview.value = null
  batchExecResult.value = null
})

function closeModal() {
  emit('update:open', false)
}

async function copyTextToClipboard(text: string, successHint: string) {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text)
      message.success(successHint)
      return
    }
  } catch {
    // fallback below
  }
  const ta = document.createElement('textarea')
  ta.value = text
  ta.style.position = 'fixed'
  ta.style.opacity = '0'
  document.body.appendChild(ta)
  ta.select()
  document.execCommand('copy')
  document.body.removeChild(ta)
  message.success(successHint)
}

function readJsonFileInput(event: Event, onLoaded: (content: string) => void) {
  const input = event.target as HTMLInputElement | null
  const file = input?.files?.[0]
  if (!file) return
  const reader = new FileReader()
  reader.onload = () => {
    const text = typeof reader.result === 'string' ? reader.result : ''
    onLoaded(text)
    if (input) input.value = ''
  }
  reader.onerror = () => {
    message.error('读取 JSON 文件失败')
  }
  reader.readAsText(file, 'utf-8')
}

// ==================== Tab 1 导出操作 ====================
function selectExportAllTabs() {
  exportTabs.value = [...ALL_SHARE_TAB_KEYS]
}

function selectExportCurrentTabOnly() {
  const cur = desiredConfigStore.activeTabKey
  if (cur && ALL_SHARE_TAB_KEYS.includes(cur)) {
    exportTabs.value = [cur]
  }
}

async function handleGenerateExport() {
  if (exportTabs.value.length === 0) {
    message.warning('请至少勾选 1 个玩法页签')
    return
  }
  exporting.value = true
  try {
    exportResult.value = await configShareApi.exportShare({
      accountId: desiredConfigStore.activeAccountId ?? undefined,
      desiredConfig: desiredConfigStore.configDraft,
      tabs: exportTabs.value,
    })
    message.success('已生成离线配置分享码与可读 JSON（已剥离私有代理与引擎绑定）')
  } catch (err) {
    message.error(err instanceof Error ? err.message : '生成分享码失败')
  } finally {
    exporting.value = false
  }
}

function handleDownloadExportJson() {
  if (!exportResult.value) return
  const filename = buildJsonExportFilename(currentRoleName.value, exportResult.value.tabs)
  const jsonText = JSON.stringify(exportResult.value.jsonPayload, null, 2)
  const blob = new Blob([jsonText], { type: 'application/json;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
  message.success(`已导出可读 JSON：${filename}`)
}

// ==================== Tab 2 单角色预览入草稿 ====================
async function handleSinglePreview() {
  previewLoading.value = true
  singlePreview.value = null
  try {
    if (importSourceType.value === 'role') {
      if (!importSourceRoleId.value) {
        message.warning('请选择要作为模板的源角色档案')
        return
      }
      singlePreview.value = await configShareApi.previewShare({
        currentConfig: desiredConfigStore.configDraft,
        sourceAccountId: importSourceRoleId.value,
        tabs: importFilterTabs.value.length > 0 ? importFilterTabs.value : undefined,
      })
    } else {
      if (!importText.value.trim()) {
        message.warning('请粘贴 fkssj1. 配置分享码或上传 JSON 文件')
        return
      }
      singlePreview.value = await configShareApi.previewShare({
        currentConfig: desiredConfigStore.configDraft,
        shareText: importText.value,
        tabs: importFilterTabs.value.length > 0 ? importFilterTabs.value : undefined,
      })
    }
  } catch (err) {
    message.error(err instanceof Error ? err.message : '解析分享配置失败')
  } finally {
    previewLoading.value = false
  }
}

function handleConfirmApplyToDraft() {
  if (!singlePreview.value) return
  applySharePreviewToCurrentDraft(singlePreview.value)
  message.success(
    `已将 ${singlePreview.value.changeCount} 项配置变更写入当前页面草稿，请确认后点击顶栏「保存」正式落盘`
  )
  closeModal()
}

// ==================== Tab 3 跨角色复制 & 批量 patch ====================
function buildBatchRequestPayload() {
  const base = {
    targetAccountIds: [...batchTargetIds.value],
    tabs: batchTabs.value.length > 0 ? [...batchTabs.value] : undefined,
  }
  if (batchSourceType.value === 'copy_role') {
    if (
      batchUseCurrentDraft.value &&
      desiredConfigStore.activeAccountId !== null &&
      batchSourceRoleId.value === desiredConfigStore.activeAccountId
    ) {
      return {
        ...base,
        sourceAccountId: batchSourceRoleId.value,
        sourceConfig: desiredConfigStore.configDraft,
        source: 'copy_from' as const,
      }
    }
    return {
      ...base,
      sourceAccountId: batchSourceRoleId.value,
      source: 'copy_from' as const,
    }
  }
  return {
    ...base,
    shareText: batchShareText.value,
    source: 'share_import' as const,
  }
}

async function handleBatchPreview() {
  if (batchTargetIds.value.length === 0) {
    message.warning('请至少勾选 1 个目标角色档案')
    return
  }
  if (batchSourceType.value === 'copy_role' && !batchSourceRoleId.value) {
    message.warning('请选择源角色档案')
    return
  }
  if (batchSourceType.value === 'share_text' && !batchShareText.value.trim()) {
    message.warning('请粘贴 fkssj1. 配置分享码或上传 JSON 文件')
    return
  }
  if (batchSourceType.value === 'copy_role' && batchTabs.value.length === 0) {
    message.warning('请至少勾选 1 个要复制的玩法页签')
    return
  }

  batchPreviewLoading.value = true
  batchPreview.value = null
  batchExecResult.value = null
  try {
    batchPreview.value = await configShareApi.previewBatchPatch(buildBatchRequestPayload())
  } catch (err) {
    message.error(err instanceof Error ? err.message : '批量冲突预检失败')
  } finally {
    batchPreviewLoading.value = false
  }
}

async function handleBatchExecute() {
  if (batchTargetIds.value.length === 0) {
    message.warning('请至少勾选 1 个目标角色档案')
    return
  }
  batchExecLoading.value = true
  try {
    const res = await configShareApi.executeBatchPatch(buildBatchRequestPayload())
    batchExecResult.value = res
    await loadRoles()

    // 若当前配置中心打开的角色在本次批量成功更新列表中，同步重新加载其配置
    if (
      desiredConfigStore.activeAccountId !== null &&
      res.results.some((r) => r.success && r.accountId === desiredConfigStore.activeAccountId)
    ) {
      await openConfigCenterForAccount(desiredConfigStore.activeAccountId)
    }

    if (res.summary.failedCount === 0) {
      message.success(`已成功批量更新 ${res.summary.successCount} 个角色配置`)
    } else {
      message.warning(
        `批量执行完成：成功 ${res.summary.successCount} 个，隔离失败/冲突 ${res.summary.failedCount} 个（失败角色保持原配置不变）`
      )
    }
  } catch (err) {
    message.error(err instanceof Error ? err.message : '批量应用配置失败')
  } finally {
    batchExecLoading.value = false
  }
}

function selectFailedTargetsOnly() {
  if (!batchExecSummary.value) return
  batchTargetIds.value = [...batchExecSummary.value.failedAccountIds]
  batchPreview.value = null
  batchExecResult.value = null
}

function toggleBatchAccountExpand(accountId: number) {
  const next = new Set(expandedBatchAccountIds.value)
  if (next.has(accountId)) next.delete(accountId)
  else next.add(accountId)
  expandedBatchAccountIds.value = next
}
</script>

<template>
  <a-modal
    :open="open"
    :width="880"
    :footer="null"
    destroy-on-close
    @cancel="closeModal"
  >
    <template #title>
      <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap">
        <span>
          {{
            mode === 'batch-only'
              ? '跨角色复制与多角色隔离批量导入'
              : `配置分享码 (fkssj1.) · JSON 导入导出 · 跨角色批量同步`
          }}
        </span>
        <a-tag color="blue">纯离线永久不过期 · 自动剔除私有代理与引擎绑定</a-tag>
      </div>
    </template>

    <a-tabs v-model:activeKey="activePane">
      <!-- ==================== Tab 1: 导出 ==================== -->
      <a-tab-pane v-if="mode === 'full'" key="export" tab="导出分享码 / JSON">
        <div class="share-pane-stack">
          <a-alert
            type="info"
            show-icon
            message="支持勾选 1~9 个玩法页签生成紧凑 fkssj1. 配置分享码或可读 JSON 文件，导出时自动剔除角色私有代理配置与本机运行引擎绑定。"
          />

          <div class="share-card">
            <div class="share-card-head">
              <strong>选择导出玩法页签（已选 {{ exportTabs.length }} / 9）</strong>
              <div style="display: flex; gap: 6px">
                <a-button size="small" @click="selectExportAllTabs">全选 9 页签</a-button>
                <a-button size="small" @click="selectExportCurrentTabOnly">仅当前页签</a-button>
                <a-button size="small" @click="exportTabs = []">清空</a-button>
              </div>
            </div>
            <a-checkbox-group v-model:value="exportTabs" class="share-tabs-checkboxes">
              <a-checkbox
                v-for="sec in SHARE_SECTION_DEFINITIONS"
                :key="sec.key"
                :value="sec.key"
              >
                {{ sec.label }}
              </a-checkbox>
            </a-checkbox-group>

            <div style="margin-top: 12px; display: flex; gap: 8px; align-items: center">
              <a-button
                type="primary"
                :loading="exporting"
                :disabled="exportTabs.length === 0"
                style="background: var(--ss-accent-btn); border-color: var(--ss-accent-btn)"
                @click="handleGenerateExport"
              >
                生成 fkssj1. 分享码与 JSON
              </a-button>
              <span style="font-size: 12px; color: #64748b">
                基于当前编辑区内存草稿导出（无需先保存）
              </span>
            </div>
          </div>

          <div v-if="exportResult" class="share-card">
            <div class="share-card-head">
              <strong>
                已生成配置分享码（{{ exportResult.codeLength }} 字符 · 原始差异
                {{ exportResult.byteLength }} 字节）
              </strong>
              <div style="display: flex; gap: 6px; flex-wrap: wrap">
                <a-button
                  size="small"
                  type="primary"
                  @click="copyTextToClipboard(exportResult.shareCode, '已复制 fkssj1. 纯分享码')"
                >
                  复制纯分享码
                </a-button>
                <a-button
                  size="small"
                  @click="
                    copyTextToClipboard(
                      buildFriendlyShareCopyText(
                        exportResult.shareCode,
                        exportResult.tabs,
                        currentRoleName
                      ),
                      '已复制带说明分享文本'
                    )
                  "
                >
                  复制带说明文本
                </a-button>
                <a-button size="small" @click="handleDownloadExportJson">
                  下载可读 JSON 文件
                </a-button>
              </div>
            </div>

            <a-textarea
              :value="exportResult.shareCode"
              :rows="4"
              readonly
              style="font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px"
            />

            <div
              v-if="exportResult.strippedPaths.length > 0"
              :data-stripped-paths="exportResult.strippedPaths.join(',')"
              style="margin-top: 8px; font-size: 12px; color: #64748b"
            >
              已自动剔除 {{ exportResult.strippedPaths.length }} 项私有代理或本机引擎绑定配置
            </div>
          </div>
        </div>
      </a-tab-pane>

      <!-- ==================== Tab 2: 单角色预览入草稿 ==================== -->
      <a-tab-pane v-if="mode === 'full'" key="import" tab="单角色导入预览（入草稿）">
        <div class="share-pane-stack">
          <a-alert
            type="info"
            show-icon
            message="粘贴含前后缀说明文字的 fkssj1. 分享码、上传 JSON 文件或从其他角色档案导入；确认后仅写入当前页面内存草稿，点击顶栏「保存」后才正式落盘。"
          />

          <div class="share-card">
            <div class="share-card-head">
              <a-radio-group v-model:value="importSourceType" button-style="solid" size="small">
                <a-radio-button value="text">粘贴分享码 / JSON 文件</a-radio-button>
                <a-radio-button value="role">从其他角色档案读取</a-radio-button>
              </a-radio-group>

              <label v-if="importSourceType === 'text'" class="share-file-upload-btn">
                上传 .json 文件
                <input
                  type="file"
                  accept=".json,application/json,text/plain"
                  style="display: none"
                  @change="(e) => readJsonFileInput(e, (t) => (importText = t))"
                />
              </label>
            </div>

            <template v-if="importSourceType === 'text'">
              <a-textarea
                v-model:value="importText"
                :rows="4"
                placeholder="直接粘贴带说明文字的 fkssj1. 配置分享码，或完整/局部 JSON 配置内容..."
              />
              <div style="margin-top: 6px; font-size: 12px; color: #5b7083">
                识别状态：
                <a-tag v-if="importInputKind === 'fkssj1'" color="green">
                  已检测到 fkssj1. 离线分享码
                </a-tag>
                <a-tag v-else-if="importInputKind === 'json'" color="blue">
                  已检测到标准 JSON 配置
                </a-tag>
                <a-tag v-else-if="importInputKind === 'empty'" color="default">待输入</a-tag>
                <a-tag v-else color="orange">未识别为标准格式（提交后由后端权威校验）</a-tag>
              </div>
            </template>

            <template v-else>
              <a-select
                v-model:value="importSourceRoleId"
                placeholder="选择同控制台另一份角色档案作为模板来源"
                style="width: 100%"
                :options="
                  otherRolesForSingleImport.map((r) => ({
                    value: r.id,
                    label: `${r.nickname} (${r.serverName || '未填区服'} · 修订 #v${r.configRevision})`,
                  }))
                "
              />
            </template>

            <div style="margin-top: 10px">
              <div style="font-size: 12.5px; color: #475569; margin-bottom: 4px">
                可选：限定导入页签子集（留空则按分享码自身页签范围或全部 9 页签）
              </div>
              <a-checkbox-group v-model:value="importFilterTabs" class="share-tabs-checkboxes">
                <a-checkbox
                  v-for="sec in SHARE_SECTION_DEFINITIONS"
                  :key="sec.key"
                  :value="sec.key"
                >
                  {{ sec.label }}
                </a-checkbox>
              </a-checkbox-group>
            </div>

            <div style="margin-top: 12px">
              <a-button
                type="primary"
                :loading="previewLoading"
                style="background: var(--ss-accent-btn); border-color: var(--ss-accent-btn)"
                @click="handleSinglePreview"
              >
                解析并预览字段级差异
              </a-button>
            </div>
          </div>

          <!-- 单角色分组差异预览结果 -->
          <div v-if="singlePreview" class="share-card">
            <div class="share-card-head">
              <div>
                <strong>
                  差异预览：共 {{ singlePreview.changeCount }} 项变更（作用域：{{
                    singlePreview.tabs.map(getShareTabLabel).join('、')
                  }}）
                </strong>
              </div>
              <a-button
                type="primary"
                style="background: #3f8f6b; border-color: #3f8f6b"
                @click="handleConfirmApplyToDraft"
              >
                确认写入当前页面草稿
              </a-button>
            </div>

            <a-alert
              v-if="singlePreview.strippedPaths.length > 0"
              type="info"
              show-icon
              style="margin-bottom: 8px"
              :message="`已自动剔除 ${singlePreview.strippedPaths.length} 项私有代理或本机引擎绑定配置（保留本角色原有设置）`"
            />
            <a-alert
              v-if="singlePreview.unknownCatalogRefs.length > 0"
              type="warning"
              show-icon
              style="margin-bottom: 8px"
              :message="`检测到 ${singlePreview.unknownCatalogRefs.length} 项本地候选词典未收录实体编号（已原样无损保留）：${singlePreview.unknownCatalogRefs
                .map((r) => `${r.value}（${formatHumanCatalogKeyLabel(r.catalogKey)}）`)
                .join('、')}`"
            />
            <a-alert
              v-if="singlePreview.ignoredPaths.length > 0"
              type="warning"
              show-icon
              style="margin-bottom: 8px"
              :message="`已自动忽略 ${singlePreview.ignoredPaths.length} 项不在本次导入范围或不受支持的底层配置`"
            />

            <div
              v-if="singlePreview.changeCount === 0"
              style="padding: 12px; color: #64748b; text-align: center"
            >
              所选页签范围内配置与当前草稿完全一致，无字段差异。
            </div>

            <div v-else class="diff-groups-scroll">
              <div
                v-for="grp in singlePreviewDiffView.visibleGroups"
                :key="`${grp.tabKey}::${grp.sectionLabel}`"
                class="diff-group-box"
              >
                <div class="diff-group-title">
                  {{ grp.tabLabel }} › {{ grp.sectionLabel }}（{{ grp.changes.length }} 项）
                </div>
                <div
                  v-for="ch in grp.changes"
                  :key="ch.path"
                  class="diff-row"
                  :data-field-path="ch.path"
                >
                  <div class="diff-label">
                    <span>{{ ch.breadcrumb }}</span>
                    <a-tag v-if="ch.isResetToDefault" color="cyan" style="margin: 0">
                      复位默认
                    </a-tag>
                  </div>
                  <div class="diff-values">
                    <span class="diff-old">{{ ch.oldText }}</span>
                    <span class="diff-arrow">→</span>
                    <span class="diff-new">{{ ch.newText }}</span>
                  </div>
                </div>
              </div>

              <div
                v-if="singlePreviewDiffView.compatChangeCount > 0"
                class="diff-group-box diff-compat-box"
                :data-compat-count="singlePreviewDiffView.compatChangeCount"
              >
                <div class="diff-row">
                  <div class="diff-label">
                    <strong>
                      底层兼容配置变更（共 {{ singlePreviewDiffView.compatChangeCount }} 项）
                    </strong>
                  </div>
                  <span class="diff-compat-note">由系统自动同步维护，无需手动调整</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </a-tab-pane>

      <!-- ==================== Tab 3: 跨角色复制 & 多角色隔离批量 patch ==================== -->
      <a-tab-pane key="batch" tab="跨角色复制 / 批量应用">
        <div class="share-pane-stack">
          <a-alert
            type="info"
            show-icon
            message="先执行逐角色冲突预检；批量应用时按角色逐个独立校验并原子递增修订号、写入修订历史与热通知运行中引擎，存在冲突的角色自动隔离并保持原配置不变。"
          />

          <div class="share-card">
            <div class="share-card-head">
              <a-radio-group v-model:value="batchSourceType" button-style="solid" size="small">
                <a-radio-button value="copy_role">同控制台跨角色复制</a-radio-button>
                <a-radio-button value="share_text">批量应用分享码 / JSON</a-radio-button>
              </a-radio-group>

              <label v-if="batchSourceType === 'share_text'" class="share-file-upload-btn">
                上传 .json 文件
                <input
                  type="file"
                  accept=".json,application/json,text/plain"
                  style="display: none"
                  @change="(e) => readJsonFileInput(e, (t) => (batchShareText = t))"
                />
              </label>
            </div>

            <template v-if="batchSourceType === 'copy_role'">
              <div style="display: flex; gap: 10px; align-items: center; flex-wrap: wrap">
                <a-select
                  v-model:value="batchSourceRoleId"
                  placeholder="选择源角色档案"
                  style="min-width: 280px; flex: 1"
                  :options="
                    consoleStore.roles.map((r) => ({
                      value: r.id,
                      label: `${r.nickname} (${r.serverName || '未填区服'} · #v${r.configRevision})`,
                    }))
                  "
                />
                <a-checkbox
                  v-if="
                    desiredConfigStore.activeAccountId !== null &&
                    batchSourceRoleId === desiredConfigStore.activeAccountId
                  "
                  v-model:checked="batchUseCurrentDraft"
                >
                  使用当前页面未保存草稿
                </a-checkbox>
              </div>
            </template>

            <template v-else>
              <a-textarea
                v-model:value="batchShareText"
                :rows="3"
                placeholder="粘贴含前后缀说明文字的 fkssj1. 分享码，或标准/局部补丁 JSON..."
              />
              <div
                style="
                  margin-top: 6px;
                  display: flex;
                  justify-content: space-between;
                  align-items: center;
                  flex-wrap: wrap;
                  gap: 8px;
                "
              >
                <span style="font-size: 12px; color: #5b7083">
                  识别状态：
                  <a-tag v-if="batchInputKind === 'fkssj1'" color="green">fkssj1. 分享码</a-tag>
                  <a-tag v-else-if="batchInputKind === 'json'" color="blue">JSON 配置</a-tag>
                  <a-tag v-else color="default">待输入</a-tag>
                </span>
                <span style="font-size: 12px; color: #64748b">
                  合并规则：先将所选页签重置为默认配置，再叠加导入差异（未选页签保持原样）
                </span>
              </div>
            </template>

            <div style="margin-top: 10px">
              <div class="share-card-head" style="margin-bottom: 4px">
                <span style="font-size: 12.5px; color: #475569">
                  生效玩法页签范围（{{ batchTabs.length }} / 9）
                </span>
                <div style="display: flex; gap: 6px">
                  <a-button size="small" @click="batchTabs = [...ALL_SHARE_TAB_KEYS]">
                    全选
                  </a-button>
                  <a-button size="small" @click="batchTabs = []">清空</a-button>
                </div>
              </div>
              <a-checkbox-group v-model:value="batchTabs" class="share-tabs-checkboxes">
                <a-checkbox
                  v-for="sec in SHARE_SECTION_DEFINITIONS"
                  :key="sec.key"
                  :value="sec.key"
                >
                  {{ sec.label }}
                </a-checkbox>
              </a-checkbox-group>
            </div>

            <div style="margin-top: 12px">
              <div class="share-card-head" style="margin-bottom: 4px">
                <strong>
                  目标角色档案（已选 {{ batchTargetIds.length }} /
                  {{ selectableBatchTargets.length }}）
                </strong>
                <div style="display: flex; gap: 6px">
                  <a-button
                    size="small"
                    @click="batchTargetIds = selectableBatchTargets.map((r) => r.id)"
                  >
                    全选目标
                  </a-button>
                  <a-button size="small" @click="batchTargetIds = []">清空目标</a-button>
                </div>
              </div>
              <a-checkbox-group v-model:value="batchTargetIds" class="share-tabs-checkboxes">
                <a-checkbox
                  v-for="role in selectableBatchTargets"
                  :key="role.id"
                  :value="role.id"
                >
                  {{ role.nickname }}
                  <span style="font-size: 12px; color: #64748b">
                    ({{ role.serverName || '未填区服' }} · #v{{ role.configRevision
                    }}{{ role.isStarted ? ' · 运行中' : '' }})
                  </span>
                </a-checkbox>
              </a-checkbox-group>
            </div>

            <div style="margin-top: 12px; display: flex; gap: 8px; flex-wrap: wrap">
              <a-button
                :loading="batchPreviewLoading"
                :disabled="batchTargetIds.length === 0"
                @click="handleBatchPreview"
              >
                1. 逐角色冲突预检
              </a-button>
              <a-button
                type="primary"
                :loading="batchExecLoading"
                :disabled="batchTargetIds.length === 0"
                style="background: var(--ss-accent-btn); border-color: var(--ss-accent-btn)"
                @click="handleBatchExecute"
              >
                2. 确认批量落盘（冲突角色自动隔离）
              </a-button>
            </div>
          </div>

          <!-- 批量预检摘要 -->
          <div v-if="batchPreview" class="share-card">
            <div class="share-card-head">
              <strong>
                逐角色预检摘要：总计 {{ batchPreview.summary.total }} · 就绪
                {{ batchPreview.summary.readyCount }} · 冲突
                {{ batchPreview.summary.conflictCount }}（合计
                {{ batchPreviewSummary?.totalChanges || 0 }} 项变更）
              </strong>
              <span style="font-size: 12px; color: #64748b">
                页签：{{ batchPreview.tabs.map(getShareTabLabel).join('、') }}
              </span>
            </div>

            <div class="batch-result-list">
              <div
                v-for="item in batchPreview.results"
                :key="item.accountId"
                class="batch-role-row"
                :class="`st-${item.status}`"
              >
                <div class="batch-role-head">
                  <div>
                    <strong>{{ item.nickname }}</strong>
                    <span style="font-size: 12px; color: #64748b; margin-left: 6px">
                      当前 #v{{ item.currentRevision }}
                    </span>
                  </div>
                  <div style="display: flex; align-items: center; gap: 6px">
                    <a-tag v-if="item.status === 'ready'" color="green">
                      校验通过 · {{ item.changeCount }} 项变更
                    </a-tag>
                    <a-tag v-else color="red">校验冲突（将隔离保留原配置）</a-tag>
                    <a-button
                      v-if="item.groups.length > 0"
                      size="small"
                      type="link"
                      @click="toggleBatchAccountExpand(item.accountId)"
                    >
                      {{ expandedBatchAccountIds.has(item.accountId) ? '收起差异' : '查看差异' }}
                    </a-button>
                  </div>
                </div>
                <div v-if="item.error" class="batch-error-text">冲突原因：{{ item.error }}</div>
                <div
                  v-if="item.unknownCatalogRefs.length > 0"
                  style="font-size: 12px; color: #b45309; margin-top: 4px"
                >
                  含 {{ item.unknownCatalogRefs.length }} 项未收录实体 ID（将原样保留）
                </div>
                <div
                  v-if="expandedBatchAccountIds.has(item.accountId) && item.groups.length > 0"
                  class="diff-groups-scroll"
                  style="margin-top: 8px; max-height: 180px"
                >
                  <div
                    v-for="grp in getBatchItemDiffView(item).visibleGroups"
                    :key="`${item.accountId}-${grp.tabKey}-${grp.sectionLabel}`"
                    class="diff-group-box"
                  >
                    <div class="diff-group-title">{{ grp.tabLabel }} › {{ grp.sectionLabel }}</div>
                    <div
                      v-for="ch in grp.changes"
                      :key="ch.path"
                      class="diff-row"
                      :data-field-path="ch.path"
                    >
                      <span class="diff-label">{{ ch.breadcrumb }}</span>
                      <div class="diff-values">
                        <span class="diff-old">{{ ch.oldText }}</span>
                        <span class="diff-arrow">→</span>
                        <span class="diff-new">{{ ch.newText }}</span>
                      </div>
                    </div>
                  </div>
                  <div
                    v-if="getBatchItemDiffView(item).compatChangeCount > 0"
                    class="diff-group-box diff-compat-box"
                    :data-compat-count="getBatchItemDiffView(item).compatChangeCount"
                  >
                    <div class="diff-row">
                      <span class="diff-label">
                        <strong>
                          底层兼容配置变更（共 {{ getBatchItemDiffView(item).compatChangeCount }} 项）
                        </strong>
                      </span>
                      <span class="diff-compat-note">由系统自动同步维护，无需手动调整</span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <!-- 批量执行结果 -->
          <div v-if="batchExecResult" class="share-card">
            <div class="share-card-head">
              <strong>
                批量执行结果：成功 {{ batchExecResult.summary.successCount }} · 失败/隔离
                {{ batchExecResult.summary.failedCount }}（热通知运行中引擎
                {{ batchExecSummary?.notifiedCount || 0 }} 个）
              </strong>
              <a-button
                v-if="batchExecSummary && batchExecSummary.failedAccountIds.length > 0"
                size="small"
                danger
                @click="selectFailedTargetsOnly"
              >
                仅勾选失败项以重试 ({{ batchExecSummary.failedAccountIds.length }})
              </a-button>
            </div>

            <div class="batch-result-list">
              <div
                v-for="res in batchExecResult.results"
                :key="res.accountId"
                class="batch-role-row"
                :class="res.success ? 'st-ready' : 'st-conflict'"
              >
                <div class="batch-role-head">
                  <strong>{{ res.nickname }}</strong>
                  <div style="display: flex; align-items: center; gap: 6px; flex-wrap: wrap">
                    <a-tag v-if="res.success" color="green">
                      已落盘 #v{{ res.previousRevision }} → #v{{ res.configRevision }}
                    </a-tag>
                    <a-tag v-else color="red">
                      已隔离保留原配置 (#v{{ res.configRevision }})
                    </a-tag>
                    <a-tag v-if="res.notifiedEngine" color="blue">已热通知运行中引擎</a-tag>
                  </div>
                </div>
                <div v-if="res.error" class="batch-error-text">失败原因：{{ res.error }}</div>
              </div>
            </div>
          </div>
        </div>
      </a-tab-pane>
    </a-tabs>
  </a-modal>
</template>

<style scoped>
.share-pane-stack {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.share-card {
  background: #f9fcfe;
  border: 1px solid #d5e5f0;
  border-radius: 10px;
  padding: 12px 14px;
}

.share-card-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 8px;
}

.share-tabs-checkboxes {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 14px;
}

.share-file-upload-btn {
  display: inline-flex;
  align-items: center;
  padding: 3px 10px;
  border-radius: 6px;
  border: 1px dashed #69a0c2;
  background: #edf6fb;
  color: #1f5c85;
  font-size: 12.5px;
  cursor: pointer;
}

.share-file-upload-btn:hover {
  background: #dfeff9;
}

.diff-groups-scroll {
  max-height: 300px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.diff-group-box {
  background: #fff;
  border: 1px solid #dce9f2;
  border-radius: 8px;
  padding: 8px 10px;
}

.diff-group-title {
  font-size: 13px;
  font-weight: 600;
  color: #1f5378;
  margin-bottom: 6px;
  padding-bottom: 4px;
  border-bottom: 1px solid #edf3f8;
}

.diff-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  padding: 4px 0;
  font-size: 12.5px;
  border-bottom: 1px dashed #f1f5f9;
  flex-wrap: wrap;
}

.diff-row:last-child {
  border-bottom: none;
}

.diff-label {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: #263d4b;
  flex-wrap: wrap;
}

.diff-compat-box {
  background: #f8fafc;
  border-style: dashed;
}

.diff-compat-note {
  font-size: 12px;
  color: #64748b;
}

.diff-values {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.diff-old {
  color: #991b1b;
  background: #fef2f2;
  padding: 1px 6px;
  border-radius: 4px;
  text-decoration: line-through;
}

.diff-arrow {
  color: #64748b;
}

.diff-new {
  color: #166534;
  background: #ecfdf5;
  padding: 1px 6px;
  border-radius: 4px;
  font-weight: 500;
}

.batch-result-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
  max-height: 280px;
  overflow-y: auto;
}

.batch-role-row {
  border: 1px solid #d7e5ef;
  border-radius: 8px;
  padding: 8px 10px;
  background: #fff;
}

.batch-role-row.st-conflict,
.batch-role-row.st-not_found {
  border-color: #fecaca;
  background: #fffafa;
}

.batch-role-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.batch-error-text {
  margin-top: 4px;
  font-size: 12.5px;
  color: #b91c1c;
}
</style>
