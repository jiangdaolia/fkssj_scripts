<script setup lang="ts">
import { ref, computed, nextTick, onMounted, onUnmounted } from 'vue'
import {
  SCHEMA_TABS,
  isFieldVisible,
  getByPath,
  type SearchHit,
} from '../state/schemaEngine'
import {
  getSectionCapability,
  getTabCapabilitySummary,
} from '../state/capabilities'
import {
  consoleStore,
  currentRole,
  rollbackToRevision,
  saveCurrentConfigDraft,
  switchRoleInPlace,
} from '../state/consoleStore'
import CapabilityBadge from './CapabilityBadge.vue'
import ConfigFieldControl from './ConfigFieldControl.vue'
import CityWarFleetOrdersEditor from './CityWarFleetOrdersEditor.vue'
import ConfigSearchModal from './ConfigSearchModal.vue'
import ConfigShareModal from './ConfigShareModal.vue'

const searchModalOpen = ref(false)
const shareModalOpen = ref(false)
const revisionsModalOpen = ref(false)
const collapsedGroups = ref<Set<string>>(new Set())
const capabilityFilter = ref<'all' | 'connected' | 'unimplemented'>('all')

const engineType = computed(() => currentRole.value?.engineBinding.engineType || 'mock')

const activeTab = computed(
  () => SCHEMA_TABS.find((t) => t.key === consoleStore.configTabKey) || SCHEMA_TABS[0]
)

const allJumpModules = computed(() => {
  const opts: Array<{ value: string; label: string }> = []
  for (const t of SCHEMA_TABS) {
    for (const g of t.groups) {
      if (!g.fields.some((f) => !f.hidden)) continue
      opts.push({
        value: `${t.key}::${g.label}`,
        label: `${t.label} › ${g.label}`,
      })
    }
  }
  return opts
})

const renderedGroups = computed(() => {
  const tab = activeTab.value
  return tab.groups
    .map((group) => {
      const cap = getSectionCapability(engineType.value, tab.key, group.label)
      const visibleFields = group.fields.filter((f) =>
        isFieldVisible(f, consoleStore.configDraft)
      )
      const totalFields = group.fields.filter((f) => !f.hidden).length
      const sectionNote = group.fields.find((f) => f.sectionNote)?.sectionNote || ''
      return {
        label: group.label,
        key: `${tab.key}::${group.label}`,
        capability: cap,
        sectionNote,
        visibleFields,
        totalFields,
      }
    })
    .filter((g) => {
      if (g.totalFields === 0) return false
      if (capabilityFilter.value === 'connected' && g.capability !== 'connected') return false
      if (capabilityFilter.value === 'unimplemented' && g.capability !== 'unimplemented') return false
      return true
    })
})

function toggleGroupCollapse(groupKey: string) {
  const next = new Set(collapsedGroups.value)
  if (next.has(groupKey)) next.delete(groupKey)
  else next.add(groupKey)
  collapsedGroups.value = next
}

function expandAll() {
  collapsedGroups.value = new Set()
}

function collapseAll() {
  const next = new Set<string>()
  for (const g of renderedGroups.value) next.add(g.key)
  collapsedGroups.value = next
}

async function handleQuickModuleJump(val: string) {
  const [tabKey, groupLabel] = val.split('::')
  if (tabKey) consoleStore.configTabKey = tabKey
  const gKey = `${tabKey}::${groupLabel}`
  const next = new Set(collapsedGroups.value)
  next.delete(gKey)
  collapsedGroups.value = next
  await nextTick()
  const el = document.getElementById(`sec-${gKey.replace(/[^a-zA-Z0-9_-]/g, '_')}`)
  el?.scrollIntoView({ behavior: 'smooth', block: 'start' })
}

async function jumpToFieldHit(hit: SearchHit) {
  consoleStore.configTabKey = hit.field.tab
  const gKey = `${hit.field.tab}::${hit.field.section}`
  const next = new Set(collapsedGroups.value)
  next.delete(gKey)
  collapsedGroups.value = next
  consoleStore.highlightedFieldPath = hit.field.path
  await nextTick()
  const domId = `field-${hit.field.path.replace(/[^a-zA-Z0-9_-]/g, '_')}`
  const el = document.getElementById(domId) || document.getElementById(`sec-${gKey.replace(/[^a-zA-Z0-9_-]/g, '_')}`)
  el?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  window.setTimeout(() => {
    if (consoleStore.highlightedFieldPath === hit.field.path) {
      consoleStore.highlightedFieldPath = ''
    }
  }, 3200)
}

function markDirty() {
  consoleStore.configDirtyCount += 1
}

function applyImportedConfig(merged: Record<string, any>) {
  consoleStore.configDraft = merged
  consoleStore.configDirtyCount += 1
}

function onGlobalKeydown(e: KeyboardEvent) {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault()
    searchModalOpen.value = true
  }
}

onMounted(() => window.addEventListener('keydown', onGlobalKeydown))
onUnmounted(() => window.removeEventListener('keydown', onGlobalKeydown))
</script>

<template>
  <div class="config-surface">
    <!-- Top Bar matching screenshot 03 -->
    <header class="config-topbar">
      <div style="display: flex; align-items: center; gap: 10px">
        <button
          v-if="consoleStore.variant !== 'B'"
          type="button"
          style="border: none; background: transparent; font-size: 18px; cursor: pointer; color: #263d4b"
          title="返回角色档案总览"
          @click="consoleStore.activeView = 'home'"
        >
          ‹
        </button>

        <a-select
          :value="currentRole.id"
          size="small"
          style="min-width: 165px"
          :options="consoleStore.roles.map((r) => ({
            value: r.id,
            label: `${r.nickname} (${r.engineBinding.engineType === 'wechat_vision' ? '真实引擎' : 'Mock'})`,
          }))"
          @change="(rid: any) => switchRoleInPlace(Number(rid))"
        />

        <CapabilityBadge
          :status="engineType === 'wechat_vision' ? 'connected' : 'mock'"
          :custom-label="engineType === 'wechat_vision' ? '真实引擎绑定 · 分模块接入标识' : 'MockEngine 模拟模式'"
        />
      </div>

      <div class="config-center-title">游戏期望配置</div>

      <div style="display: flex; align-items: center; gap: 8px">
        <a-button size="small" @click="revisionsModalOpen = true">
          历史修订 (v{{ currentRole.configRevision }})
        </a-button>
        <a-button style="border-radius: 999px" @click="shareModalOpen = true">
          分享/导入
        </a-button>
        <a-button
          type="primary"
          style="background: #507aa4; border-color: #507aa4; border-radius: 8px"
          @click="saveCurrentConfigDraft('manual_save')"
        >
          保 存{{ consoleStore.configDirtyCount > 0 ? ` (${consoleStore.configDirtyCount})` : '' }}
        </a-button>
      </div>
    </header>

    <!-- 9 Gameplay Tabs Bar with Inline Aggregated Capability Badges -->
    <nav class="config-tabs-bar">
      <button
        v-for="tab in SCHEMA_TABS"
        :key="tab.key"
        type="button"
        class="config-tab-btn"
        :class="{ active: consoleStore.configTabKey === tab.key }"
        @click="consoleStore.configTabKey = tab.key"
      >
        <span>{{ tab.label }}</span>
        <CapabilityBadge
          :status="getTabCapabilitySummary(engineType, tab).status"
          :custom-label="getTabCapabilitySummary(engineType, tab).label"
          compact
        />
      </button>
    </nav>

    <!-- Main Body (Variant B adds Left Sticky Section Outline; Variant C renders 2-Column Masonry Grid) -->
    <div
      class="config-body-wrap"
      :class="{
        'vb-with-outline': consoleStore.variant === 'B',
      }"
    >
      <!-- Variant B Sticky Left Section Directory -->
      <aside v-if="consoleStore.variant === 'B'" class="vb-outline-rail">
        <div style="font-size: 12px; font-weight: 600; color: #497b96; margin-bottom: 8px">
          {{ activeTab.label }} · 分组导航 ({{ renderedGroups.length }})
        </div>
        <button
          v-for="grp in renderedGroups"
          :key="grp.key"
          type="button"
          class="vb-outline-item"
          @click="handleQuickModuleJump(grp.key)"
        >
          <span>{{ grp.label }}</span>
          <CapabilityBadge :status="grp.capability" compact />
        </button>
      </aside>

      <div class="config-main-col">
        <!-- Quick Jump Select + Expand/Collapse Toolbar matching screenshot 03 -->
        <div style="margin-bottom: 14px; display: flex; flex-direction: column; gap: 10px">
          <a-select
            show-search
            option-filter-prop="label"
            placeholder="搜索全部页签模块，选择后跳转（或点击右下角 🔍 搜索任意字段）"
            :options="allJumpModules"
            style="width: 100%"
            @select="(v: any) => handleQuickModuleJump(String(v))"
          />

          <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px">
            <div style="display: flex; gap: 8px; flex-wrap: wrap">
              <a-button size="small" @click="expandAll">全部展开</a-button>
              <a-button size="small" @click="collapseAll">全部收起</a-button>
              <a-button size="small" type="dashed" @click="searchModalOpen = true">
                🔍 跨页签关键词检索 (⌘K)
              </a-button>
            </div>

            <div style="display: flex; align-items: center; gap: 8px; font-size: 12.5px; color: #5b7083">
              <template v-if="engineType === 'wechat_vision'">
                <span>按接入状态筛选分组：</span>
                <a-radio-group v-model:value="capabilityFilter" size="small">
                  <a-radio-button value="all">全部</a-radio-button>
                  <a-radio-button value="connected">仅已接入</a-radio-button>
                  <a-radio-button value="unimplemented">待接入</a-radio-button>
                </a-radio-group>
              </template>
              <span>
                当前页签共 {{ activeTab.fieldCount - activeTab.hiddenCount }} 项声明式字段
              </span>
            </div>
          </div>
        </div>

        <!-- Section Groups -->
        <div
          class="config-sections-container"
          :class="{ 'vc-two-col-sections': consoleStore.variant === 'C' }"
        >
          <section
            v-for="group in renderedGroups"
            :key="group.key"
            :id="`sec-${group.key.replace(/[^a-zA-Z0-9_-]/g, '_')}`"
            class="config-section-block"
          >
            <div class="cs-header" @click="toggleGroupCollapse(group.key)">
              <div class="cs-header-left">
                <span class="cs-caret">{{ collapsedGroups.has(group.key) ? '▶' : '▼' }}</span>
                <strong class="cs-title">{{ group.label }}</strong>
                <span v-if="group.sectionNote" class="cs-unlock-note">{{ group.sectionNote }}</span>
                <CapabilityBadge :status="group.capability" compact />
              </div>
              <span class="cs-count">
                显示 {{ group.visibleFields.length }} / {{ group.totalFields }} 项
              </span>
            </div>

            <div v-show="!collapsedGroups.has(group.key)" class="cs-fields">
              <template v-for="(field, fIdx) in group.visibleFields" :key="field.path">
                <div
                  v-if="
                    field.collapseGroup &&
                    (fIdx === 0 || group.visibleFields[fIdx - 1]?.collapseGroup !== field.collapseGroup)
                  "
                  class="cs-sub-divider"
                >
                  {{ field.collapseGroup }}
                </div>

                <ConfigFieldControl
                  :field="field"
                  :config="consoleStore.configDraft"
                  :highlighted="consoleStore.highlightedFieldPath === field.path"
                  @change="markDirty"
                />
              </template>

              <!-- Visual Sub-Editor #4: CityWar 3-Fleet Ordered Instructions -->
              <CityWarFleetOrdersEditor
                v-if="
                  activeTab.key === 'cityWar' &&
                  group.label === '舰队1' &&
                  getByPath(consoleStore.configDraft, 'world.cityWar.fleets.0.enabled')
                "
                :fleet-index="0"
                :config="consoleStore.configDraft"
                @change="markDirty"
              />
              <CityWarFleetOrdersEditor
                v-if="
                  activeTab.key === 'cityWar' &&
                  group.label === '舰队2' &&
                  getByPath(consoleStore.configDraft, 'world.cityWar.fleets.1.enabled')
                "
                :fleet-index="1"
                :config="consoleStore.configDraft"
                @change="markDirty"
              />
              <CityWarFleetOrdersEditor
                v-if="
                  activeTab.key === 'cityWar' &&
                  group.label === '舰队3' &&
                  getByPath(consoleStore.configDraft, 'world.cityWar.fleets.2.enabled')
                "
                :fleet-index="2"
                :config="consoleStore.configDraft"
                @change="markDirty"
              />
            </div>
          </section>
        </div>
      </div>
    </div>

    <!-- Bottom-Right Floating Search Pill matching screenshot 03 & 12 -->
    <button type="button" class="ss-fab-search" @click="searchModalOpen = true">
      <span>🔍</span>
      <span>搜索</span>
    </button>

    <!-- Cross-Tab Search Modal -->
    <ConfigSearchModal
      v-model:open="searchModalOpen"
      :config="consoleStore.configDraft"
      :engine-type="engineType"
      @jump="jumpToFieldHit"
      @unlock-and-jump="(hit) => { markDirty(); jumpToFieldHit(hit); }"
    />

    <!-- Offline Share Code & Cross-Role Copy Modal -->
    <ConfigShareModal
      v-model:open="shareModalOpen"
      :config-draft="consoleStore.configDraft"
      @apply-import="applyImportedConfig"
    />

    <!-- 20-Revision Rollback Modal -->
    <a-modal
      v-model:open="revisionsModalOpen"
      :title="`${currentRole.nickname} · 最近 20 版期望配置回滚环`"
      :footer="null"
      :width="560"
    >
      <a-empty v-if="currentRole.revisions.length === 0" description="当前档案尚无历史修订快照，点击保存后自动记入回滚环" />
      <div style="display: flex; flex-direction: column; gap: 8px">
        <div
          v-for="rev in currentRole.revisions"
          :key="rev.revision"
          style="display: flex; justify-content: space-between; align-items: center; border: 1px solid #d7e4ee; border-radius: 8px; padding: 8px 12px"
        >
          <div>
            <strong>#v{{ rev.revision }}</strong>
            <a-tag size="small" color="blue" style="margin-left: 6px">{{ rev.source }}</a-tag>
            <div style="font-size: 12px; color: #64748b">{{ rev.savedAt }} · {{ rev.note }}</div>
          </div>
          <a-button
            size="small"
            @click="() => { rollbackToRevision(rev.revision); revisionsModalOpen = false; }"
          >
            回滚此版本
          </a-button>
        </div>
      </div>
    </a-modal>
  </div>
</template>

<style scoped>
.config-center-title {
  font-size: 18px;
  font-weight: 600;
  color: #3f6d94;
}

.config-body-wrap {
  max-width: 1220px;
  margin: 0 auto;
  padding: 16px 20px;
}

.config-body-wrap.vb-with-outline {
  max-width: 1420px;
  display: grid;
  grid-template-columns: 230px minmax(0, 1fr);
  gap: 16px;
  align-items: start;
}

.vb-outline-rail {
  position: sticky;
  top: 112px;
  background: #fcfeff;
  border: 1px solid #d5e3ed;
  border-radius: 12px;
  padding: 10px;
  max-height: calc(100dvh - 180px);
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.vb-outline-item {
  border: none;
  background: transparent;
  padding: 6px 8px;
  border-radius: 7px;
  text-align: left;
  font-size: 12.5px;
  color: #263d4b;
  cursor: pointer;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
}

.vb-outline-item:hover {
  background: #edf6fb;
}

.config-sections-container {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.config-sections-container.vc-two-col-sections {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 540px), 1fr));
  gap: 14px;
  align-items: start;
}

.config-section-block {
  background: #f8fafb;
  border: 1px solid #dce6ee;
  border-radius: 12px;
  padding: 6px 14px 10px;
}

.cs-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 10px 4px;
  cursor: pointer;
  border-bottom: 1px solid #e6edf3;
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
  font-size: 16px;
  color: #263d4b;
}

.cs-unlock-note {
  font-size: 12px;
  color: #cf1322;
  font-weight: 500;
}

.cs-count {
  font-size: 12px;
  color: #8296a6;
}

.cs-fields {
  padding-top: 6px;
}

.cs-sub-divider {
  margin: 10px 10px 4px;
  padding: 4px 10px;
  border-left: 3px solid #287eae;
  background: #eaf3f9;
  border-radius: 4px;
  font-size: 13px;
  font-weight: 600;
  color: #1f5378;
}

@media (max-width: 900px) {
  .config-body-wrap.vb-with-outline {
    grid-template-columns: 1fr;
  }
  .vb-outline-rail {
    display: none;
  }
  .config-center-title {
    display: none;
  }
}
</style>
