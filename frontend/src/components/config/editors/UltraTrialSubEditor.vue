<script setup lang="ts">
import { computed, ref } from 'vue'
import { getUnknownRefsForFieldPath } from '../../../engine/catalogOverridesDomain'
import { getByPath, setByPath } from '../../../engine/schemaEngine'
import {
  ULTRA_TRIAL_DIFFICULTIES,
  type UltraTrialAffixGroup,
  type UltraTrialDifficultyKey,
  type UltraTrialDifficultyPlan,
  buildUltraTrialDifficultyView,
  ensureUltraTrialDifficulties,
  moveUltraTrialGroupOrder,
  resetUltraTrialDifficultyStars,
  resolveUltraTrialStageContext,
  selectUltraTrialGroupStar,
} from '../../../engine/subEditors/ultraTrialDomain'
import { desiredConfigStore } from '../../../stores/desiredConfigStore'
import type { CatalogPayload, SchemaField, UnknownCatalogRef } from '../../../types/desiredConfig'
import UnknownCatalogRefPills from '../UnknownCatalogRefPills.vue'

const props = defineProps<{
  field?: SchemaField
  config: Record<string, any>
  catalog: CatalogPayload
  unknownCatalogRefs?: UnknownCatalogRef[]
}>()

const emit = defineEmits<{
  (e: 'change'): void
}>()

const activeDiffKey = ref<UltraTrialDifficultyKey>('0')
// 离线非持久化 13 关卡预览状态（绝不写回 desiredConfig）
const offlinePreviewRaidId = ref<number>(0)

const manualObj = computed<Record<string, any>>(
  () => getByPath(props.config, 'activity.ultraTrial.manual') || {}
)
const allDiffPlans = computed(() => ensureUltraTrialDifficulties(manualObj.value))
const activePlan = computed<UltraTrialDifficultyPlan>(() => allDiffPlans.value[activeDiffKey.value])

const stageCtx = computed(() =>
  resolveUltraTrialStageContext(
    props.catalog,
    desiredConfigStore.runtimeSnapshotContext.onlineUltraTrialRaidId,
    offlinePreviewRaidId.value
  )
)

const view = computed(() =>
  buildUltraTrialDifficultyView(
    activePlan.value,
    activeDiffKey.value,
    props.catalog,
    stageCtx.value
  )
)

const previewStageOptions = computed(() => [
  {
    value: 0,
    label: `全词条总览（完整 ${view.value.orderedGroups.length} 组）`,
  },
  ...stageCtx.value.stages.map((s) => ({
    value: s.raidId,
    label: `${s.name} (raidId #${s.raidId})`,
  })),
])

const fieldUnknownRefs = computed(() =>
  getUnknownRefsForFieldPath(
    props.unknownCatalogRefs || [],
    'activity.ultraTrial.manual.difficulties'
  )
)

function writeActiveDifficultyPlan(nextPlan: UltraTrialDifficultyPlan) {
  const merged = JSON.parse(JSON.stringify(allDiffPlans.value)) as Record<
    UltraTrialDifficultyKey,
    UltraTrialDifficultyPlan
  >
  merged[activeDiffKey.value] = nextPlan
  setByPath(props.config, 'activity.ultraTrial.manual.difficulties', merged)
  emit('change')
}

function handleSelectStar(group: UltraTrialAffixGroup, levelIdOrZero: number) {
  writeActiveDifficultyPlan(selectUltraTrialGroupStar(activePlan.value, group, levelIdOrZero))
}

function handleMoveGroup(groupId: number, delta: -1 | 1) {
  writeActiveDifficultyPlan(
    moveUltraTrialGroupOrder(activePlan.value, props.catalog, groupId, delta)
  )
}

function handleToggleIncremental(checked: boolean) {
  writeActiveDifficultyPlan({
    ...JSON.parse(JSON.stringify(activePlan.value)),
    incremental: Boolean(checked),
  })
}

function handleResetStarsKeepOrder() {
  writeActiveDifficultyPlan(resetUltraTrialDifficultyStars(activePlan.value))
}
</script>

<template>
  <div class="ut-editor-card">
    <!-- 顶栏：三档难度切换 + 在线锁关/离线 13 关预览 + 渐进开关 + 保留组序重置 + 实时总分 -->
    <div class="ut-top-bar">
      <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
        <a-radio-group v-model:value="activeDiffKey" button-style="solid" size="small">
          <a-radio-button
            v-for="d in ULTRA_TRIAL_DIFFICULTIES"
            :key="d.key"
            :value="d.key"
          >
            {{ d.label }} ({{ allDiffPlans[d.key].affixIds.length }})
          </a-radio-button>
        </a-radio-group>

        <!-- 在线按快照 raidId 锁关 vs 离线非持久化 13 关卡预览下拉框 -->
        <span v-if="stageCtx.isLockedBySnapshot" class="ut-lock-pill">
          🔒 在线快照已自动锁关：raidId #{{ stageCtx.effectiveRaidId }}
        </span>
        <div v-else style="display: inline-flex; align-items: center; gap: 4px">
          <span style="font-size: 12px; color: #497b96">离线预览关卡：</span>
          <a-select
            v-model:value="offlinePreviewRaidId"
            size="small"
            style="width: 225px"
            :options="previewStageOptions"
          />
        </div>

        <a-checkbox
          :checked="activePlan.incremental"
          @change="(e: any) => handleToggleIncremental(e.target.checked)"
        >
          <span style="font-size: 12px">渐进尝试 (incremental)</span>
        </a-checkbox>

        <a-button size="small" @click="handleResetStarsKeepOrder">
          重置当前难度星级（保留词条组顺序）
        </a-button>
      </div>

      <div class="ut-score-badge">
        <template v-if="view.totalScore !== null">
          有效总分：<b>{{ view.totalScore }}</b> 分（基础 {{ view.baseScore }}）
        </template>
        <template v-else>
          <span style="color: #cf1322">存在冲突词条</span>
        </template>
      </div>
    </div>

    <div v-if="view.inactiveSelectedCount > 0" class="ut-inactive-summary">
      ℹ️ 当前难度有 <b>{{ view.inactiveSelectedCount }}</b> 项已选词条不属于当前锁定/预览关卡可用范围，已自动跳过计分并原样保留在配置存档中。
    </div>

    <UnknownCatalogRefPills :refs="fieldUnknownRefs" />

    <!-- 全量 31 组（及本地扩展组）词条优先级与 0~5 星互斥单选列表 -->
    <div class="ut-groups-list">
      <div
        v-for="(row, idx) in view.orderedGroups"
        :key="row.group.id"
        class="ut-group-row"
        :class="{
          'is-selected': row.selectedLevelId > 0,
          'is-out-of-stage': !row.allowedInCurrentStage,
        }"
      >
        <div class="ut-group-left">
          <span class="ut-prio-num">#{{ idx + 1 }}</span>
          <div class="ut-prio-btns">
            <button
              type="button"
              class="ut-mini-btn"
              :disabled="idx === 0"
              title="词条组优先级上移"
              @click="handleMoveGroup(row.group.id, -1)"
            >
              ↑
            </button>
            <button
              type="button"
              class="ut-mini-btn"
              :disabled="idx === view.orderedGroups.length - 1"
              title="词条组优先级下移"
              @click="handleMoveGroup(row.group.id, 1)"
            >
              ↓
            </button>
          </div>
          <div>
            <div style="display: flex; align-items: center; gap: 6px; flex-wrap: wrap">
              <strong style="font-size: 13px; color: #263d4b">{{ row.group.name }}</strong>
              <span v-if="row.group.type" class="ut-type-tag">{{ row.group.type }}</span>
              <span
                v-if="!row.allowedInCurrentStage && row.selectedLevelId > 0"
                class="ut-nonstage-warn"
              >
                ⚠️ 非当关词条：不计入当前总分（原样保留存档）
              </span>
              <span
                v-else-if="!row.allowedInCurrentStage"
                class="ut-nonstage-muted"
              >
                非当关词条
              </span>
            </div>
          </div>
        </div>

        <!-- 0~5 星互斥单选 -->
        <div class="ut-stars-bar">
          <button
            type="button"
            class="ut-star-btn"
            :class="{ active: row.selectedLevelId === 0 }"
            @click="handleSelectStar(row.group, 0)"
          >
            0星
          </button>
          <a-tooltip
            v-for="lv in row.group.levels"
            :key="lv.id"
            :title="`${lv.effect || row.group.name} (词条ID #${lv.id})`"
          >
            <button
              type="button"
              class="ut-star-btn"
              :class="{ active: row.selectedLevelId === lv.id }"
              @click="handleSelectStar(row.group, lv.id)"
            >
              {{ lv.stars }}星 (+{{ lv.score }})
            </button>
          </a-tooltip>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.ut-editor-card {
  background: #f8fbfd;
  border: 1px solid #d5e3ed;
  border-radius: 10px;
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.ut-top-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.ut-lock-pill {
  background: #dcfce7;
  border: 1px solid #86efac;
  color: #166534;
  border-radius: 999px;
  padding: 2px 10px;
  font-size: 12px;
  font-weight: 600;
}

.ut-score-badge {
  background: #e0f2fe;
  border: 1px solid #7dd3fc;
  color: #0369a1;
  border-radius: 999px;
  padding: 4px 12px;
  font-size: 13px;
}

.ut-inactive-summary {
  background: #fffbeb;
  border: 1px solid #fde68a;
  color: #92400e;
  border-radius: 8px;
  padding: 6px 10px;
  font-size: 12px;
}

.ut-groups-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 460px;
  overflow-y: auto;
  padding-right: 4px;
}

.ut-group-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  background: #fff;
  border: 1px solid #e1ebf2;
  border-radius: 8px;
  padding: 7px 10px;
}

.ut-group-row.is-selected {
  border-color: #7cc0ea;
  background: #f4faff;
}

.ut-group-row.is-out-of-stage {
  opacity: 0.86;
}

.ut-group-left {
  display: flex;
  align-items: center;
  gap: 8px;
}

.ut-prio-num {
  font-size: 12px;
  font-weight: 700;
  color: #287eae;
  min-width: 26px;
}

.ut-prio-btns {
  display: flex;
  gap: 3px;
}

.ut-mini-btn {
  border: 1px solid #dbe5ee;
  background: #f8fafc;
  border-radius: 4px;
  cursor: pointer;
  font-size: 11px;
  padding: 0 5px;
}

.ut-mini-btn:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}

.ut-type-tag {
  background: #f1f5f9;
  color: #475569;
  border-radius: 4px;
  padding: 0 5px;
  font-size: 11px;
}

.ut-nonstage-warn {
  background: #ffedd5;
  color: #c2410c;
  border: 1px solid #fdba74;
  border-radius: 999px;
  padding: 0 8px;
  font-size: 11px;
  font-weight: 600;
}

.ut-nonstage-muted {
  color: #94a3b8;
  font-size: 11px;
}

.ut-stars-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}

.ut-star-btn {
  border: 1px solid #cbd5e1;
  background: #f8fafc;
  border-radius: 6px;
  font-size: 11.5px;
  padding: 3px 8px;
  cursor: pointer;
  transition: all 0.14s ease;
}

.ut-star-btn:hover {
  border-color: #287eae;
}

.ut-star-btn.active {
  background: #287eae;
  border-color: #287eae;
  color: #fff;
  font-weight: 600;
}
</style>
