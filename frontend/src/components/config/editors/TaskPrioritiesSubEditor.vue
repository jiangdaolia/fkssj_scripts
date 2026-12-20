<script setup lang="ts">
import { computed, ref } from 'vue'
import { getByPath, setByPath } from '../../../engine/schemaEngine'
import {
  TASK_PRIORITY_TIERS,
  moveTaskPriorityItem,
  moveTaskPriorityItemByDelta,
  resetTaskPrioritiesToDefault,
  resolveEffectiveTaskPriorityView,
  type PriorityTierKey,
  type ResolvedTaskPriorityItem,
  type TaskPrioritiesMap,
} from '../../../engine/subEditors/taskPrioritiesDomain'
import type { CatalogPayload, SchemaField, UnknownCatalogRef } from '../../../types/desiredConfig'

const props = defineProps<{
  field?: SchemaField
  config: Record<string, any>
  catalog: CatalogPayload
  unknownCatalogRefs?: UnknownCatalogRef[]
}>()

const emit = defineEmits<{
  (e: 'change'): void
}>()

const TIER_META: Record<
  PriorityTierKey,
  { title: string; subtitle: string; emptyHint: string; badgeClass: string }
> = {
  P0: {
    title: 'P0 · 强时效事件（最高）',
    subtitle: '可跨档软抢占低档任务并提前截断 5–10 分钟常规休眠',
    emptyHint: '当前留空（默认专留未来强时效定时玩法，或将高优任务拖入/调档至此）',
    badgeClass: 'tier-p0',
  },
  P1: {
    title: 'P1 · 核心消费与订单',
    subtitle: '订单与消费模块优先档（模块独立循环运行，缺料时覆盖登记模块需求表并按表礼让，不再跨模块提权）',
    emptyHint: '当前无 P1 任务',
    badgeClass: 'tier-p1',
  },
  P2: {
    title: 'P2 · 常规生产建筑排产',
    subtitle: '生产建筑按模块需求表优先级读表排产与闲时补库（移出 demandPriority 的活跃消费源亦落入此档末尾）',
    emptyHint: '当前无 P2 任务',
    badgeClass: 'tier-p2',
  },
  P3: {
    title: 'P3 · 农田、周期外围与低水位补采（最低）',
    subtitle: '农田补种、低频领奖、扫荡、漂浮物与工厂后置低水位补采（各模块独立循环，同窗撞车按此序执行）',
    emptyHint: '当前无 P3 任务',
    badgeClass: 'tier-p3',
  },
}

const fieldPath = computed(() => props.field?.path || 'basic.taskPriorities')
const rawPriorities = computed<TaskPrioritiesMap>(() => {
  const val = getByPath(props.config, fieldPath.value)
  return val && typeof val === 'object' && !Array.isArray(val) ? val : {}
})

const currentDemandPriority = computed<string[]>(() => {
  const dp = getByPath(props.config, 'island.factory.demandPriority')
  return Array.isArray(dp) ? dp.map(String) : []
})

const view = computed(() =>
  resolveEffectiveTaskPriorityView(rawPriorities.value, [], currentDemandPriority.value)
)

const draggingTaskId = ref<string | null>(null)
const dragOverTier = ref<PriorityTierKey | null>(null)

function commitPriorities(nextMap: TaskPrioritiesMap) {
  setByPath(props.config, fieldPath.value, nextMap)
  emit('change')
}

function handleMoveDelta(itemId: string, delta: -1 | 1) {
  commitPriorities(moveTaskPriorityItemByDelta(rawPriorities.value, itemId, delta))
}

function handleMoveToTier(itemId: string, targetTier: PriorityTierKey, targetIndex?: number) {
  commitPriorities(moveTaskPriorityItem(rawPriorities.value, itemId, targetTier, targetIndex))
}

function handleResetDefault() {
  commitPriorities(resetTaskPrioritiesToDefault())
}

function onDragStart(item: ResolvedTaskPriorityItem, event: DragEvent) {
  draggingTaskId.value = item.id
  if (event.dataTransfer) {
    event.dataTransfer.effectAllowed = 'move'
    event.dataTransfer.setData('text/plain', item.id)
  }
}

function onDragEnd() {
  draggingTaskId.value = null
  dragOverTier.value = null
}

function onDragLeaveTier(tier: PriorityTierKey) {
  if (dragOverTier.value === tier) {
    dragOverTier.value = null
  }
}

function onDropOnTier(targetTier: PriorityTierKey, event: DragEvent) {
  event.preventDefault()
  const taskId = draggingTaskId.value || event.dataTransfer?.getData('text/plain') || ''
  dragOverTier.value = null
  draggingTaskId.value = null
  if (!taskId) return
  handleMoveToTier(taskId, targetTier)
}

function onDropOnItem(targetTier: PriorityTierKey, targetIdx: number, event: DragEvent) {
  event.preventDefault()
  event.stopPropagation()
  const taskId = draggingTaskId.value || event.dataTransfer?.getData('text/plain') || ''
  dragOverTier.value = null
  draggingTaskId.value = null
  if (!taskId) return
  handleMoveToTier(taskId, targetTier, targetIdx)
}
</script>

<template>
  <div class="tp-editor-card">
    <div class="tp-header-bar">
      <div class="tp-status-info">
        <span class="tp-status-pill" :class="view.isDefault ? 'is-default' : 'is-custom'">
          {{ view.isDefault ? '默认档位（稀疏空对象 {}）' : '已自定义 4 档有序映射' }}
        </span>
        <span class="tp-sync-note">
          与「工厂 / 农田需求优先级（demandPriority）」实时双向同步，共同决定模块需求表读表与按表礼让顺位 · 贸易 3 泊位折叠为一项 · 3 项前置建账任务不入表
        </span>
      </div>
      <a-button
        size="small"
        :disabled="view.isDefault"
        @click="handleResetDefault"
      >
        一键恢复默认
      </a-button>
    </div>

    <div class="tp-tiers-grid">
      <div
        v-for="tier in TASK_PRIORITY_TIERS"
        :key="tier"
        class="tp-tier-lane"
        :class="{ 'is-drag-over': dragOverTier === tier }"
        @dragover.prevent="dragOverTier = tier"
        @dragleave="onDragLeaveTier(tier)"
        @drop="onDropOnTier(tier, $event)"
      >
        <div class="tp-tier-header">
          <div class="tp-tier-title-row">
            <span class="tp-tier-badge" :class="TIER_META[tier].badgeClass">{{ tier }}</span>
            <strong class="tp-tier-title">{{ TIER_META[tier].title }}</strong>
            <span class="tp-tier-count">{{ view.tiers[tier].length }} 项</span>
          </div>
          <div class="tp-tier-sub">{{ TIER_META[tier].subtitle }}</div>
        </div>

        <div v-if="view.tiers[tier].length === 0" class="tp-tier-empty">
          {{ TIER_META[tier].emptyHint }}
        </div>

        <div v-else class="tp-item-list">
          <div
            v-for="(item, idx) in view.tiers[tier]"
            :key="item.id"
            class="tp-item-row"
            :class="{
              'is-custom-tier': item.isCustomTier,
              'is-dragging': draggingTaskId === item.id,
            }"
            draggable="true"
            @dragstart="onDragStart(item, $event)"
            @dragover.prevent
            @drop="onDropOnItem(tier, idx, $event)"
            @dragend="onDragEnd"
          >
            <div class="tp-item-main">
              <span class="tp-drag-handle" title="拖拽跨档或档内排序">⋮⋮</span>
              <span class="tp-item-rank">#{{ idx + 1 }}</span>
              <span class="tp-item-label" :title="item.description || item.id">
                {{ item.label }}
              </span>
              <code class="tp-item-id">{{ item.id }}</code>

              <span v-if="item.isCustomTier" class="tp-tag tp-tag-custom">
                默认 {{ item.defaultTier }} → {{ item.tier }}
              </span>
              <span v-else-if="item.isAutoFilled" class="tp-tag tp-tag-autofill">
                新模块默认补位
              </span>
              <span v-if="item.demandSource && !item.removedFromDemandPriority" class="tp-tag tp-tag-sync">
                同步 demandPriority: {{ item.demandSource }}
              </span>
              <span v-else-if="item.removedFromDemandPriority" class="tp-tag tp-tag-demoted">
                已移出 demandPriority · 仅按表礼让消费
              </span>
            </div>

            <div class="tp-item-controls">
              <div class="tp-tier-pills">
                <button
                  v-for="tOpt in TASK_PRIORITY_TIERS"
                  :key="tOpt"
                  type="button"
                  class="tp-pill-btn"
                  :class="{ active: item.tier === tOpt }"
                  :disabled="item.tier === tOpt"
                  :title="`调至 ${tOpt}`"
                  @click="handleMoveToTier(item.id, tOpt)"
                >
                  {{ tOpt }}
                </button>
              </div>
              <button
                type="button"
                class="tp-arrow-btn"
                :disabled="idx === 0"
                title="档内上移"
                @click="handleMoveDelta(item.id, -1)"
              >
                ↑
              </button>
              <button
                type="button"
                class="tp-arrow-btn"
                :disabled="idx === view.tiers[tier].length - 1"
                title="档内下移"
                @click="handleMoveDelta(item.id, 1)"
              >
                ↓
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.tp-editor-card {
  width: 100%;
  border: 1px solid #d5e4ee;
  border-radius: 10px;
  background: #f9fcfe;
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.tp-header-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.tp-status-info {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.tp-status-pill {
  font-size: 12px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 999px;
}

.tp-status-pill.is-default {
  background: #e6f4f1;
  color: #1f6b5c;
}

.tp-status-pill.is-custom {
  background: #e6f0fa;
  color: #1e5b8f;
}

.tp-sync-note {
  font-size: 12px;
  color: #5b7083;
}

.tp-tiers-grid {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.tp-tier-lane {
  border: 1px solid #dce8f0;
  border-radius: 8px;
  background: #ffffff;
  padding: 8px 10px;
  transition: border-color 0.15s, background-color 0.15s;
}

.tp-tier-lane.is-drag-over {
  border-color: #2f7ea3;
  background: #f0f8fc;
}

.tp-tier-header {
  margin-bottom: 6px;
}

.tp-tier-title-row {
  display: flex;
  align-items: center;
  gap: 6px;
}

.tp-tier-badge {
  font-size: 11px;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 4px;
  color: #fff;
}

.tier-p0 {
  background: #c94a4a;
}

.tier-p1 {
  background: #2f7ea3;
}

.tier-p2 {
  background: #3d8b74;
}

.tier-p3 {
  background: #738896;
}

.tp-tier-title {
  font-size: 13px;
  color: #243b4a;
}

.tp-tier-count {
  font-size: 11.5px;
  color: #708696;
  margin-left: auto;
}

.tp-tier-sub {
  font-size: 11.5px;
  color: #6c8191;
  margin-top: 2px;
}

.tp-tier-empty {
  font-size: 12px;
  color: #8296a5;
  background: #f6fafc;
  border: 1px dashed #cfe0eb;
  border-radius: 6px;
  padding: 8px 10px;
}

.tp-item-list {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.tp-item-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  padding: 6px 8px;
  border: 1px solid #e3edf3;
  border-radius: 6px;
  background: #fbfdfe;
  cursor: grab;
}

.tp-item-row.is-custom-tier {
  border-color: #b7d7ea;
  background: #f2f9fd;
}

.tp-item-row.is-dragging {
  opacity: 0.55;
}

.tp-item-main {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  min-width: 0;
}

.tp-drag-handle {
  color: #93a7b5;
  font-size: 12px;
  user-select: none;
}

.tp-item-rank {
  font-size: 11.5px;
  font-weight: 600;
  color: #5b7487;
  min-width: 22px;
}

.tp-item-label {
  font-size: 13px;
  font-weight: 500;
  color: #1f3645;
}

.tp-item-id {
  font-size: 11px;
  color: #687f8f;
  background: #eef4f8;
  padding: 1px 5px;
  border-radius: 4px;
}

.tp-tag {
  font-size: 11px;
  padding: 1px 6px;
  border-radius: 4px;
}

.tp-tag-custom {
  background: #e1f0fb;
  color: #1c5a8a;
}

.tp-tag-autofill {
  background: #eef5e9;
  color: #366c2b;
}

.tp-tag-sync {
  background: #e9f5f3;
  color: #226a5e;
}

.tp-tag-demoted {
  background: #fdf1e6;
  color: #9a5718;
}

.tp-item-controls {
  display: flex;
  align-items: center;
  gap: 4px;
}

.tp-tier-pills {
  display: inline-flex;
  gap: 2px;
  margin-right: 4px;
}

.tp-pill-btn {
  border: 1px solid #cddde8;
  background: #fff;
  color: #3d5667;
  font-size: 11px;
  padding: 1px 6px;
  border-radius: 4px;
  cursor: pointer;
}

.tp-pill-btn.active {
  background: #2f7ea3;
  border-color: #2f7ea3;
  color: #fff;
  cursor: default;
}

.tp-arrow-btn {
  border: 1px solid #cddde8;
  background: #fff;
  color: #355061;
  font-size: 12px;
  width: 24px;
  height: 22px;
  border-radius: 4px;
  cursor: pointer;
}

.tp-arrow-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}
</style>
