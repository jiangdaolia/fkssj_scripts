<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref } from 'vue'
import { Modal } from 'ant-design-vue'
import CityWarFleetOrdersSlot from '../components/config/CityWarFleetOrdersSlot.vue'
import CapabilityBadge from '../components/config/CapabilityBadge.vue'
import ConfigFieldControl from '../components/config/ConfigFieldControl.vue'
import ConfigRevisionsModal from '../components/config/ConfigRevisionsModal.vue'
import ConfigSearchModal from '../components/config/ConfigSearchModal.vue'
import ConfigShareModal from '../components/config/ConfigShareModal.vue'
import UnknownCatalogRefPills from '../components/config/UnknownCatalogRefPills.vue'
import { registerAllDedicatedSubEditors } from '../components/config/editors/registerDedicatedSubEditors'
import {
  getFieldCapability,
  getSectionProgress,
  getTabCapabilitySummary,
  isFieldImplementedOrPartial,
  loadOnlyImplementedFilter,
  saveOnlyImplementedFilter,
} from '../engine/capabilities'
import {
  SCHEMA_TABS,
  VISIBLE_SCHEMA_FIELD_COUNT,
  getByPath,
  isFieldVisible,
} from '../engine/schemaEngine'
import { consoleStore } from '../stores/consoleStore'
import {
  closeConfigCenterImmediate,
  currentConfigRole,
  desiredConfigStore,
  isConfigDraftDirty,
  liveUnknownCatalogRefs,
  notifyDraftMutated,
  openConfigCenterForAccount,
  saveCurrentDesiredConfig,
} from '../stores/desiredConfigStore'
import type { SchemaGroup, SearchHit } from '../types/desiredConfig'

registerAllDedicatedSubEditors()

const searchModalOpen = ref(false)
const revisionsModalOpen = ref(false)
const shareModalOpen = ref(false)
const onlyImplemented = ref<boolean>(loadOnlyImplementedFilter())
const collapsedGroups = ref<Set<string>>(new Set())
const expandedCollapseSubGroups = ref<Set<string>>(new Set())

const totalGroupCount = SCHEMA_TABS.reduce((acc, tab) => acc + tab.groups.length, 0)
const engineType = computed(() => currentConfigRole.value?.engineBinding.engineType || 'mock')

function setOnlyImplemented(next: boolean) {
  onlyImplemented.value = next
  saveOnlyImplementedFilter(next)
}

function groupHasImplementedFields(group: SchemaGroup): boolean {
  return group.fields.some(
    (f) =>
      !f.hidden &&
      isFieldImplementedOrPartial(
        getFieldCapability(desiredConfigStore.capabilities, f.path, engineType.value)
      )
  )
}

const activeTab = computed(
  () => SCHEMA_TABS.find((t) => t.key === desiredConfigStore.activeTabKey) || SCHEMA_TABS[0]
)

const allQuickJumpGroups = computed(() => {
  const list: Array<{ value: string; label: string }> = []
  for (const tab of SCHEMA_TABS) {
    for (const grp of tab.groups) {
      if (onlyImplemented.value && !groupHasImplementedFields(grp)) continue
      list.push({
        value: `${tab.key}::${grp.label}`,
        label: `${tab.label} › ${grp.label}`,
      })
    }
  }
  return list
})

const renderedGroups = computed(() => {
  // 订阅草稿变更计数以实时响应 when 条件联动
  void desiredConfigStore.dirtyTick
  const tab = activeTab.value
  return tab.groups
    .filter((group) => !onlyImplemented.value || groupHasImplementedFields(group))
    .map((group) => {
      const progress = getSectionProgress(
        desiredConfigStore.capabilities,
        tab.key,
        group.label,
        engineType.value
      )
      const visibleFields = group.fields.filter((f) => {
        if (!isFieldVisible(f, desiredConfigStore.configDraft)) return false
        if (!onlyImplemented.value) return true
        return isFieldImplementedOrPartial(
          getFieldCapability(desiredConfigStore.capabilities, f.path, engineType.value)
        )
      })
      const nonHiddenTotal = group.fields.filter((f) => !f.hidden).length
      const hiddenTotal = group.fields.filter((f) => Boolean(f.hidden)).length
      const sectionNote = group.fields.find((f) => f.sectionNote)?.sectionNote || ''
      return {
        label: group.label,
        key: `${tab.key}::${group.label}`,
        progress,
        sectionNote,
        visibleFields,
        nonHiddenTotal,
        hiddenTotal,
      }
    })
})

function confirmDiscardIfDirty(actionTitle: string, onProceed: () => void) {
  if (!isConfigDraftDirty.value) {
    onProceed()
    return
  }
  Modal.confirm({
    title: '存在尚未保存的期望配置草稿',
    content: `当前角色配置有未保存修改，确认放弃草稿改动并${actionTitle}吗？`,
    okText: '放弃改动并继续',
    okType: 'danger',
    cancelText: '留在当前页',
    onOk: onProceed,
  })
}

function handleBackToHome() {
  confirmDiscardIfDirty('返回首页角色总览', () => {
    closeConfigCenterImmediate()
  })
}

function handleSwitchRole(targetRoleId: number) {
  if (targetRoleId === desiredConfigStore.activeAccountId) return
  confirmDiscardIfDirty('切换至其他角色档案', () => {
    void openConfigCenterForAccount(targetRoleId)
  })
}

function toggleGroupCollapse(groupKey: string) {
  const next = new Set(collapsedGroups.value)
  if (next.has(groupKey)) next.delete(groupKey)
  else next.add(groupKey)
  collapsedGroups.value = next
}

function subCollapseKey(groupKey: string, subTitle: string): string {
  return `${groupKey}##${subTitle}`
}

function isSubCollapseOpen(groupKey: string, subTitle?: string): boolean {
  if (!subTitle) return true
  return expandedCollapseSubGroups.value.has(subCollapseKey(groupKey, subTitle))
}

function toggleSubCollapse(groupKey: string, subTitle: string) {
  const k = subCollapseKey(groupKey, subTitle)
  const next = new Set(expandedCollapseSubGroups.value)
  if (next.has(k)) next.delete(k)
  else next.add(k)
  expandedCollapseSubGroups.value = next
}

function expandAllGroups() {
  collapsedGroups.value = new Set()
  const allSubs = new Set<string>()
  for (const grp of renderedGroups.value) {
    for (const f of grp.visibleFields) {
      if (f.collapseGroup) {
        allSubs.add(subCollapseKey(grp.key, f.collapseGroup))
      }
    }
  }
  expandedCollapseSubGroups.value = allSubs
}

function collapseAllGroups() {
  const next = new Set<string>()
  for (const grp of renderedGroups.value) {
    next.add(grp.key)
  }
  collapsedGroups.value = next
}

function toDomSectionId(groupKey: string): string {
  let hash = 0
  for (let i = 0; i < groupKey.length; i++) {
    hash = (hash * 31 + groupKey.charCodeAt(i)) | 0
  }
  return `sec-${Math.abs(hash)}`
}

async function handleQuickModuleJump(groupKey: string) {
  const [tabKey] = groupKey.split('::')
  if (tabKey) desiredConfigStore.activeTabKey = tabKey
  const next = new Set(collapsedGroups.value)
  next.delete(groupKey)
  collapsedGroups.value = next
  await nextTick()
  const el = document.getElementById(toDomSectionId(groupKey))
  el?.scrollIntoView({ behavior: 'smooth', block: 'start' })
}

async function jumpToSearchHit(hit: SearchHit) {
  const hitStatus = getFieldCapability(
    desiredConfigStore.capabilities,
    hit.field.path,
    engineType.value
  )
  if (onlyImplemented.value && !isFieldImplementedOrPartial(hitStatus)) {
    setOnlyImplemented(false)
  }

  desiredConfigStore.activeTabKey = hit.tabKey
  const gKey = `${hit.tabKey}::${hit.sectionLabel}`
  const nextCollapsed = new Set(collapsedGroups.value)
  nextCollapsed.delete(gKey)
  collapsedGroups.value = nextCollapsed

  if (hit.field.collapseGroup) {
    const nextSubs = new Set(expandedCollapseSubGroups.value)
    nextSubs.add(subCollapseKey(gKey, hit.field.collapseGroup))
    expandedCollapseSubGroups.value = nextSubs
  }

  desiredConfigStore.highlightedFieldPath = hit.field.path
  await nextTick()
  const domId = `field-${hit.field.path.replace(/[^a-zA-Z0-9_-]/g, '_')}`
  const el = document.getElementById(domId) || document.getElementById(toDomSectionId(gKey))
  el?.scrollIntoView({ behavior: 'smooth', block: 'center' })

  window.setTimeout(() => {
    if (desiredConfigStore.highlightedFieldPath === hit.field.path) {
      desiredConfigStore.highlightedFieldPath = ''
    }
  }, 3200)
}

function handleUnlockAndJump(hit: SearchHit) {
  notifyDraftMutated()
  void jumpToSearchHit(hit)
}

function onGlobalKeydown(e: KeyboardEvent) {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault()
    searchModalOpen.value = true
  }
}

function onBeforeUnload(e: BeforeUnloadEvent) {
  if (isConfigDraftDirty.value) {
    e.preventDefault()
    e.returnValue = ''
  }
}

onMounted(() => {
  window.addEventListener('keydown', onGlobalKeydown)
  window.addEventListener('beforeunload', onBeforeUnload)
})

onUnmounted(() => {
  window.removeEventListener('keydown', onGlobalKeydown)
  window.removeEventListener('beforeunload', onBeforeUnload)
})
</script>

<template>
  <div class="config-surface">
    <!-- 配置中心顶栏：返回按钮 + 角色档案快速切换下拉框 + 引擎标识 + 历史修订 + 原子保存 -->
    <header class="config-topbar">
      <div class="ct-left">
        <button
          type="button"
          class="ct-back-btn"
          title="返回首页角色档案总览"
          @click="handleBackToHome"
        >
          ‹ 返回首页
        </button>

        <a-select
          :value="desiredConfigStore.activeAccountId ?? undefined"
          style="min-width: 220px"
          :options="
            consoleStore.roles.map((r) => ({
              value: r.id,
              label: `${r.nickname} (${r.serverName || '未填区服'} · ${
                r.engineBinding.engineType === 'wechat_vision' ? '真实引擎' : '模拟运行'
              })`,
            }))
          "
          @change="(rid: any) => handleSwitchRole(Number(rid))"
        />

        <span
          class="ss-engine-badge"
          :class="{ real: engineType === 'wechat_vision' }"
        >
          {{ engineType === 'wechat_vision' ? '真实执行引擎' : '内置模拟运行' }}
        </span>
        <span v-if="engineType === 'mock'" class="ct-mock-hint">
          下方实现徽标按真实执行引擎进度显示
        </span>
      </div>

      <div class="config-center-title">九大玩法期望配置中心</div>

      <div class="ct-right">
        <span v-if="isConfigDraftDirty" class="dirty-pill">有未保存草稿</span>
        <a-button @click="desiredConfigStore.catalogDrawerOpen = true">
          词典扩展管理
        </a-button>
        <a-button @click="shareModalOpen = true">分享 / 批量同步</a-button>
        <a-button @click="revisionsModalOpen = true">
          历史修订 (#v{{ desiredConfigStore.configRevision }})
        </a-button>
        <a-button
          type="primary"
          :loading="desiredConfigStore.saving"
          style="background: var(--ss-accent-btn); border-color: var(--ss-accent-btn)"
          @click="saveCurrentDesiredConfig('manual_save')"
        >
          保 存
        </a-button>
      </div>
    </header>

    <!-- 九大玩法页签栏（每项附带顶栏聚合实现进度标识：已实现 / 部分实现 X/Y / 尚未实现） -->
    <nav class="config-tabs-bar" aria-label="九大玩法期望配置页签">
      <button
        v-for="tab in SCHEMA_TABS"
        :key="tab.key"
        type="button"
        class="config-tab-btn"
        :class="{ active: desiredConfigStore.activeTabKey === tab.key }"
        @click="desiredConfigStore.activeTabKey = tab.key"
      >
        <span>{{ tab.label }}</span>
        <CapabilityBadge
          :status="
            getTabCapabilitySummary(desiredConfigStore.capabilities, tab, engineType).status
          "
          :custom-label="
            getTabCapabilitySummary(desiredConfigStore.capabilities, tab, engineType).label
          "
          compact
        />
      </button>
    </nav>

    <!-- 配置表单主体 -->
    <div class="config-body-wrap">
      <a-spin :spinning="desiredConfigStore.loading">
        <!-- 未收录开放实体宽容保留提示与一键登记本地词典胶囊 -->
        <a-alert
          v-if="liveUnknownCatalogRefs.length > 0"
          type="warning"
          show-icon
          style="margin-bottom: 12px"
        >
          <template #message>
            <div>
              当前配置草稿包含 <b>{{ liveUnknownCatalogRefs.length }}</b> 处本地候选词典尚未收录的游戏实体 ID（保存时将原样无损保留，也可点击胶囊一键登记到本地词典并即时热生效）：
            </div>
            <UnknownCatalogRefPills :refs="liveUnknownCatalogRefs" />
          </template>
        </a-alert>

        <!-- 模块快速跳转与展开/收起/搜索工具栏 -->
        <div class="config-toolbar">
          <a-select
            show-search
            option-filter-prop="label"
            :placeholder="`快速跳转全量 ${SCHEMA_TABS.length} 页签 ${totalGroupCount} 个玩法分组（或按 ⌘K / Ctrl+K 搜索全部 ${VISIBLE_SCHEMA_FIELD_COUNT} 项字段）`"
            :options="allQuickJumpGroups"
            style="width: 100%"
            @select="(v: any) => handleQuickModuleJump(String(v))"
          />

          <div class="config-toolbar-actions">
            <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap">
              <a-button size="small" @click="expandAllGroups">全部展开</a-button>
              <a-button size="small" @click="collapseAllGroups">全部收起</a-button>
              <a-button size="small" type="dashed" @click="searchModalOpen = true">
                🔍 跨页签关键词检索 (⌘K / Ctrl+K)
              </a-button>
              <label class="only-impl-toggle">
                <a-switch
                  :checked="onlyImplemented"
                  size="small"
                  @change="(checked: any) => setOnlyImplemented(Boolean(checked))"
                />
                <span>仅看已实现</span>
              </label>
            </div>
            <span style="font-size: 12.5px; color: #5b7083">
              <template v-if="onlyImplemented">
                已开启「仅看已实现」：当前「{{ activeTab.label }}」显示
                {{ renderedGroups.length }} / {{ activeTab.groups.length }} 个分组
              </template>
              <template v-else>
                当前「{{ activeTab.label }}」页签共 {{ activeTab.groups.length }} 个分组 ·
                {{ activeTab.fieldCount - activeTab.hiddenCount }} 项可见配置（全量功能零隐藏）
              </template>
            </span>
          </div>
        </div>

        <!-- 分组卡片渲染（默认全量零隐藏；开启「仅看已实现」时仅显示含已实现/部分实现项的分组，空页签提供一键切回全量按钮） -->
        <div class="config-sections-container">
          <div
            v-if="onlyImplemented && renderedGroups.length === 0"
            class="only-impl-empty"
          >
            <div class="only-impl-empty-title">
              当前「{{ activeTab.label }}」页签暂无已实现配置项
            </div>
            <div class="only-impl-empty-desc">
              真实执行引擎尚未接入该页签下的自动化开关；您仍可切回全量配置提前编辑并保存（兼容配置分享码）。
            </div>
            <a-button type="primary" ghost size="small" @click="setOnlyImplemented(false)">
              显示全部配置
            </a-button>
          </div>

          <section
            v-for="group in renderedGroups"
            :key="group.key"
            :id="toDomSectionId(group.key)"
            class="config-section-block"
          >
            <div class="cs-header" @click="toggleGroupCollapse(group.key)">
              <div class="cs-header-left">
                <span class="cs-caret">{{ collapsedGroups.has(group.key) ? '▶' : '▼' }}</span>
                <strong class="cs-title">{{ group.label }}</strong>
                <span v-if="group.sectionNote" class="cs-unlock-note">
                  {{ group.sectionNote }}
                </span>
                <CapabilityBadge
                  :status="group.progress.status"
                  :custom-label="group.progress.label"
                  compact
                />
              </div>

              <span class="cs-count">
                <template v-if="group.nonHiddenTotal > 0">
                  显示 {{ group.visibleFields.length }} / {{ group.nonHiddenTotal }} 项
                </template>
                <template v-else>
                  兼容保留 {{ group.hiddenTotal }} 项内部配置
                </template>
              </span>
            </div>

            <div v-show="!collapsedGroups.has(group.key)" class="cs-fields">
              <div
                v-if="group.nonHiddenTotal === 0"
                style="padding: 10px 8px; font-size: 12.5px; color: #64748b"
              >
                该玩法分组包含 {{ group.hiddenTotal }} 项底层兼容存储字段（原网页默认隐藏交互控件，数据随期望配置完整持久化与回滚）。
              </div>

              <template v-for="(field, fIdx) in group.visibleFields" :key="field.path">
                <button
                  v-if="
                    field.collapseGroup &&
                    (fIdx === 0 ||
                      group.visibleFields[fIdx - 1]?.collapseGroup !== field.collapseGroup)
                  "
                  type="button"
                  class="cs-sub-divider"
                  @click="toggleSubCollapse(group.key, field.collapseGroup)"
                >
                  <span>
                    {{ isSubCollapseOpen(group.key, field.collapseGroup) ? '▼' : '▶' }}
                    {{ field.collapseGroup }}
                  </span>
                </button>

                <ConfigFieldControl
                  v-if="isSubCollapseOpen(group.key, field.collapseGroup)"
                  :field="field"
                  :config="desiredConfigStore.configDraft"
                  :catalog="desiredConfigStore.catalog"
                  :capabilities="desiredConfigStore.capabilities"
                  :unknown-catalog-refs="liveUnknownCatalogRefs"
                  :highlighted="desiredConfigStore.highlightedFieldPath === field.path"
                  @change="notifyDraftMutated"
                />
              </template>

              <!-- 城战三舰队有序战术指令编排子面板（为 #24 预留可插拔槽位并提供完整基础编辑） -->
              <CityWarFleetOrdersSlot
                v-if="
                  activeTab.key === 'cityWar' &&
                  group.label === '城战 · 舰队1' &&
                  getByPath(desiredConfigStore.configDraft, 'world.cityWar.fleets.0.enabled')
                "
                :fleet-index="0"
                :config="desiredConfigStore.configDraft"
                :catalog="desiredConfigStore.catalog"
                :capabilities="desiredConfigStore.capabilities"
                :unknown-catalog-refs="liveUnknownCatalogRefs"
                @change="notifyDraftMutated"
              />
              <CityWarFleetOrdersSlot
                v-if="
                  activeTab.key === 'cityWar' &&
                  group.label === '城战 · 舰队2' &&
                  getByPath(desiredConfigStore.configDraft, 'world.cityWar.fleets.1.enabled')
                "
                :fleet-index="1"
                :config="desiredConfigStore.configDraft"
                :catalog="desiredConfigStore.catalog"
                :capabilities="desiredConfigStore.capabilities"
                :unknown-catalog-refs="liveUnknownCatalogRefs"
                @change="notifyDraftMutated"
              />
              <CityWarFleetOrdersSlot
                v-if="
                  activeTab.key === 'cityWar' &&
                  group.label === '城战 · 舰队3' &&
                  getByPath(desiredConfigStore.configDraft, 'world.cityWar.fleets.2.enabled')
                "
                :fleet-index="2"
                :config="desiredConfigStore.configDraft"
                :catalog="desiredConfigStore.catalog"
                :capabilities="desiredConfigStore.capabilities"
                :unknown-catalog-refs="liveUnknownCatalogRefs"
                @change="notifyDraftMutated"
              />
            </div>
          </section>
        </div>
      </a-spin>
    </div>

    <!-- 右下悬浮跨页签搜索按钮 -->
    <button
      type="button"
      class="ss-fab-search"
      title="跨页签搜索设置项 (⌘K / Ctrl+K)"
      @click="searchModalOpen = true"
    >
      <span>🔍</span>
      <span>搜索 (⌘K)</span>
    </button>

    <!-- 跨页签 NFKC 搜索与一键前置解锁弹窗 -->
    <ConfigSearchModal
      v-model:open="searchModalOpen"
      :config="desiredConfigStore.configDraft"
      :catalog="desiredConfigStore.catalog"
      :capabilities="desiredConfigStore.capabilities"
      :dirty-tick="desiredConfigStore.dirtyTick"
      :only-implemented="onlyImplemented"
      @jump="jumpToSearchHit"
      @unlock-and-jump="handleUnlockAndJump"
    />

    <!-- 最近 20 版历史修订查看与一键回滚弹窗 -->
    <ConfigRevisionsModal v-model:open="revisionsModalOpen" />

    <!-- fkssj1. 配置分享码 / JSON 导入导出 / 跨角色批量同步弹窗 -->
    <ConfigShareModal v-model:open="shareModalOpen" mode="full" />
  </div>
</template>

<style scoped>
.config-surface {
  min-height: calc(100dvh - 56px);
  background: var(--ss-config-bg);
  padding-bottom: 72px;
}

.config-topbar {
  background: var(--ss-card);
  border-bottom: 1px solid var(--ss-border);
  padding: 10px 20px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  position: sticky;
  top: 56px;
  z-index: 35;
}

.ct-left,
.ct-right {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.ct-back-btn {
  border: 1px solid var(--ss-border);
  background: var(--ss-pill-bg);
  color: var(--ss-text);
  border-radius: 8px;
  padding: 4px 10px;
  font-size: 13.5px;
  cursor: pointer;
}

.ct-back-btn:hover {
  background: var(--ss-pill-hover);
}

.config-center-title {
  font-size: 16.5px;
  font-weight: 600;
  color: #35668c;
}

.dirty-pill {
  background: #fff7ed;
  border: 1px solid #fdba74;
  color: #c2410c;
  border-radius: 999px;
  padding: 2px 10px;
  font-size: 12px;
  font-weight: 500;
}

.config-tabs-bar {
  background: #f7fbfd;
  border-bottom: 1px solid var(--ss-border);
  padding: 8px 20px;
  display: flex;
  gap: 8px;
  overflow-x: auto;
}

.config-tab-btn {
  border: 1px solid #d5e3ed;
  background: #fff;
  border-radius: 10px;
  padding: 6px 12px;
  font-size: 14px;
  color: var(--ss-text);
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  white-space: nowrap;
  transition: all 0.16s ease;
}

.config-tab-btn:hover {
  border-color: var(--ss-accent);
  color: var(--ss-accent);
}

.config-tab-btn.active {
  background: #e6f2fa;
  border-color: var(--ss-accent);
  color: #195c85;
  font-weight: 600;
}

.config-body-wrap {
  max-width: 1220px;
  margin: 0 auto;
  padding: 16px 20px;
}

.config-toolbar {
  margin-bottom: 14px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.config-toolbar-actions {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.ct-mock-hint {
  font-size: 12px;
  color: #6b7f8c;
}

.only-impl-toggle {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  color: #263d4b;
  cursor: pointer;
  user-select: none;
  padding: 2px 8px;
  border-radius: 999px;
  border: 1px solid #d5e3ed;
  background: #fff;
}

.only-impl-empty {
  background: var(--ss-card);
  border: 1px dashed #c6dae8;
  border-radius: 12px;
  padding: 28px 20px;
  text-align: center;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
}

.only-impl-empty-title {
  font-size: 15px;
  font-weight: 600;
  color: #263d4b;
}

.only-impl-empty-desc {
  font-size: 13px;
  color: #64748b;
  max-width: 520px;
  line-height: 1.5;
}

.config-sections-container {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.config-section-block {
  background: var(--ss-card);
  border: 1px solid #d8e5ee;
  border-radius: 12px;
  padding: 6px 16px 10px;
  box-shadow: 0 2px 8px rgba(35, 78, 104, 0.04);
}

.cs-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 10px 4px;
  cursor: pointer;
  border-bottom: 1px solid #e7eff5;
  gap: 8px;
  flex-wrap: wrap;
}

.cs-header-left {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.cs-caret {
  font-size: 12px;
  color: #497b96;
}

.cs-title {
  font-size: 15.5px;
  color: #263d4b;
}

.cs-unlock-note {
  font-size: 12px;
  color: var(--ss-missing);
  font-weight: 500;
}

.cs-count {
  font-size: 12px;
  color: #7d92a1;
}

.cs-fields {
  padding-top: 6px;
}

.cs-sub-divider {
  width: 100%;
  text-align: left;
  cursor: pointer;
  margin: 10px 0 4px;
  padding: 6px 10px;
  border: 1px solid #cbe0ef;
  border-left: 3px solid var(--ss-accent);
  background: #edf6fb;
  border-radius: 6px;
  font-size: 13px;
  font-weight: 600;
  color: #1f5378;
}

.cs-sub-divider:hover {
  background: #e1eff8;
}

.ss-fab-search {
  position: fixed;
  right: 24px;
  bottom: calc(28px + env(safe-area-inset-bottom, 0px));
  z-index: 45;
  border: 1px solid #9cc4df;
  background: #fcfeff;
  color: #1c5f88;
  border-radius: 999px;
  padding: 9px 16px;
  font-size: 13.5px;
  font-weight: 600;
  box-shadow: 0 6px 18px rgba(35, 78, 104, 0.16);
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  transition: transform 0.16s ease, box-shadow 0.16s ease;
}

.ss-fab-search:hover {
  transform: translateY(-2px);
  box-shadow: 0 8px 22px rgba(35, 78, 104, 0.22);
}

@media (max-width: 768px) {
  .config-center-title {
    display: none;
  }
  .config-body-wrap {
    padding: 12px 10px;
  }
}
</style>
