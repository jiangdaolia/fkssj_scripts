<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { message } from 'ant-design-vue'
import { getByPath, setByPath } from '../../../engine/schemaEngine'
import {
  applyMinuteRangeMutation,
  decodeHostingTimeToViewModel,
  toggleHostingHourPreservingMinuteBoundaries,
  validateAndNormalizeHostingTimeText,
} from '../../../engine/subEditors/hostingTimeDomain'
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

const fieldPath = computed(() => props.field?.path || 'basic.hostingTime')
const committedRaw = computed<string>(() => String(getByPath(props.config, fieldPath.value) ?? ''))

const textDraft = ref<string>(committedRaw.value)
const localError = ref<string>('')
const segStartInput = ref('08:30')
const segEndInput = ref('12:00')

watch(committedRaw, (nextVal) => {
  textDraft.value = nextVal
  localError.value = ''
})

const vm = computed(() => decodeHostingTimeToViewModel(committedRaw.value))
const rowMorningHours = computed(() => vm.value.hours.slice(0, 12))
const rowAfternoonHours = computed(() => vm.value.hours.slice(12, 24))

function writeNormalizedValue(nextSerialized: string) {
  localError.value = ''
  textDraft.value = nextSerialized
  setByPath(props.config, fieldPath.value, nextSerialized)
  emit('change')
}

function handleClickHour(hour: number) {
  const res = toggleHostingHourPreservingMinuteBoundaries(committedRaw.value, hour)
  if (!res.ok) {
    localError.value = res.error || '至少需保留 1 分钟托管时段'
    message.warning(localError.value)
    return
  }
  writeNormalizedValue(res.serialized ?? '')
}

function handleApplyTextDraft() {
  if (textDraft.value === '') {
    writeNormalizedValue('')
    return
  }
  const res = validateAndNormalizeHostingTimeText(textDraft.value)
  if (!res.ok) {
    localError.value = res.error || '托管时间段格式无效'
    return
  }
  writeNormalizedValue(res.serialized ?? '')
}

function handleRestoreFullDay() {
  writeNormalizedValue('')
}

function handleMutateMinuteSegment(mode: 'add' | 'remove') {
  const res = applyMinuteRangeMutation(
    committedRaw.value,
    segStartInput.value,
    segEndInput.value,
    mode
  )
  if (!res.ok) {
    localError.value = res.error || '时段调整未通过校验'
    message.warning(localError.value)
    return
  }
  writeNormalizedValue(res.serialized ?? '')
}

function handleRemoveExistingSegment(segStart: string, segEnd: string) {
  const res = applyMinuteRangeMutation(committedRaw.value, segStart, segEnd, 'remove')
  if (!res.ok) {
    localError.value = res.error || '禁止移除最后一段导致 0 分钟全空掩码'
    message.warning(localError.value)
    return
  }
  writeNormalizedValue(res.serialized ?? '')
}
</script>

<template>
  <div class="ht-editor-card">
    <!-- 24 小时双行三态网格（0..11 与 12..23） -->
    <div class="ht-grid-section">
      <div class="ht-row-label">00:00 – 12:00（点击切换整点 60 分钟，不破坏相邻小时的分钟级边界）</div>
      <div class="ht-hours-row">
        <button
          v-for="cell in rowMorningHours"
          :key="cell.hour"
          type="button"
          class="ht-hour-cell"
          :class="`is-${cell.state}`"
          :title="`${String(cell.hour).padStart(2, '0')}:00 - ${String(cell.hour + 1).padStart(2, '0')}:00（活跃 ${cell.activeMinutes}/60 分钟）`"
          @click="handleClickHour(cell.hour)"
        >
          <span class="ht-h-num">{{ String(cell.hour).padStart(2, '0') }}</span>
          <span v-if="cell.state === 'partial'" class="ht-h-min">{{ cell.activeMinutes }}m</span>
        </button>
      </div>

      <div class="ht-row-label" style="margin-top: 8px">12:00 – 24:00（北京时间 Asia/Shanghai）</div>
      <div class="ht-hours-row">
        <button
          v-for="cell in rowAfternoonHours"
          :key="cell.hour"
          type="button"
          class="ht-hour-cell"
          :class="`is-${cell.state}`"
          :title="`${String(cell.hour).padStart(2, '0')}:00 - ${String(cell.hour + 1).padStart(2, '0')}:00（活跃 ${cell.activeMinutes}/60 分钟）`"
          @click="handleClickHour(cell.hour)"
        >
          <span class="ht-h-num">{{ String(cell.hour).padStart(2, '0') }}</span>
          <span v-if="cell.state === 'partial'" class="ht-h-min">{{ cell.activeMinutes }}m</span>
        </button>
      </div>
    </div>

    <!-- 归并时段可视化胶囊栏 -->
    <div class="ht-segments-bar">
      <span style="font-size: 12px; color: #497b96; font-weight: 600">当前生效时段：</span>
      <a-tag v-if="vm.isFullDay" color="blue">全天 24 小时托管（1440 分钟 · 序列化为空串 ""）</a-tag>
      <template v-else>
        <span v-for="seg in vm.segments" :key="seg.text" class="ht-seg-pill">
          <strong>{{ seg.text }}</strong>
          <span v-if="seg.crossMidnight" class="ht-cross-badge">跨午夜</span>
          <span class="ht-seg-mins">{{ seg.minutes }}m</span>
          <button
            type="button"
            class="ht-seg-del"
            title="剔除此时间段"
            @click="handleRemoveExistingSegment(seg.start, seg.end)"
          >
            ×
          </button>
        </span>
      </template>
    </div>

    <!-- 分钟级时段增删工具与文本直编 -->
    <div class="ht-tools-row">
      <div style="display: flex; align-items: center; gap: 6px; flex-wrap: wrap">
        <span style="font-size: 12px; color: #497b96">分钟级微调：</span>
        <a-input v-model:value="segStartInput" size="small" style="width: 78px" placeholder="08:30" />
        <span style="font-size: 12px">至</span>
        <a-input v-model:value="segEndInput" size="small" style="width: 78px" placeholder="12:15" />
        <a-button size="small" @click="handleMutateMinuteSegment('add')">+ 合并加入</a-button>
        <a-button size="small" @click="handleMutateMinuteSegment('remove')">- 剔除区间</a-button>
      </div>

      <div style="display: flex; gap: 6px; flex: 1; min-width: 260px; flex-wrap: wrap">
        <a-input
          v-model:value="textDraft"
          size="small"
          placeholder="留空表示全天；多段逗号分隔如 08:30-12:00,22:00-02:00"
          style="flex: 1; min-width: 200px"
          @blur="handleApplyTextDraft"
          @press-enter="handleApplyTextDraft"
        />
        <a-button size="small" @click="handleApplyTextDraft">应用文本</a-button>
        <a-button size="small" @click="handleRestoreFullDay">恢复全天</a-button>
      </div>
    </div>

    <!-- 0 分钟全空或格式非法就地硬拦截错误提示 -->
    <div v-if="localError || !vm.valid" class="ht-error-banner">
      ⛔ {{ localError || vm.error }}
    </div>

    <div class="ht-legend-note">
      合计活跃 <b>{{ (vm.activeMinutes / 60).toFixed(2) }}</b> 小时（{{ vm.activeMinutes }} / 1440 分钟）·
      图例：<span class="lg-box full" /> 全选(60m)
      <span class="lg-box partial" /> 部分分钟(1~59m)
      <span class="lg-box empty" /> 未选(0m，自动进入「托管休息」在线待命)。首尾在 00:00 相接时自动归并为单段跨午夜。
    </div>
  </div>
</template>

<style scoped>
.ht-editor-card {
  background: #f8fbfd;
  border: 1px solid #d5e3ed;
  border-radius: 10px;
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.ht-row-label {
  font-size: 11.5px;
  color: #5b7688;
  margin-bottom: 4px;
}

.ht-hours-row {
  display: grid;
  grid-template-columns: repeat(12, minmax(0, 1fr));
  gap: 6px;
}

.ht-hour-cell {
  height: 38px;
  border-radius: 7px;
  border: 1px solid #cbd5e1;
  background: #fff;
  color: #64748b;
  cursor: pointer;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  line-height: 1.1;
  transition: all 0.14s ease;
}

.ht-hour-cell:hover {
  border-color: #287eae;
}

.ht-hour-cell.is-full {
  background: #cfe5f5;
  border-color: #5b94c2;
  color: #144970;
  font-weight: 700;
}

.ht-hour-cell.is-partial {
  background: repeating-linear-gradient(
    -45deg,
    #dff0fc,
    #dff0fc 5px,
    #ffffff 5px,
    #ffffff 10px
  );
  border-color: #5b94c2;
  color: #144970;
  font-weight: 700;
}

.ht-h-num {
  font-size: 12.5px;
}

.ht-h-min {
  font-size: 10px;
  color: #0369a1;
}

.ht-segments-bar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  padding: 6px 8px;
  background: #fff;
  border: 1px solid #e1ebf2;
  border-radius: 8px;
}

.ht-seg-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  background: #edf6fb;
  border: 1px solid #bcd7ea;
  border-radius: 6px;
  padding: 2px 7px;
  font-size: 12px;
  color: #1e4b6b;
}

.ht-cross-badge {
  background: #dbeafe;
  color: #1d4ed8;
  border-radius: 4px;
  padding: 0 4px;
  font-size: 10.5px;
}

.ht-seg-mins {
  font-size: 11px;
  color: #64748b;
}

.ht-seg-del {
  border: none;
  background: transparent;
  color: #b91c1c;
  cursor: pointer;
  font-size: 13px;
  padding: 0 2px;
}

.ht-tools-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}

.ht-error-banner {
  background: #fef2f2;
  border: 1px solid #fca5a5;
  color: #b91c1c;
  border-radius: 6px;
  padding: 5px 10px;
  font-size: 12px;
  font-weight: 600;
}

.ht-legend-note {
  font-size: 12px;
  color: #64748b;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}

.lg-box {
  display: inline-block;
  width: 12px;
  height: 12px;
  border-radius: 3px;
  border: 1px solid #699ec8;
  vertical-align: middle;
}

.lg-box.full {
  background: #cfe5f5;
}

.lg-box.partial {
  background: repeating-linear-gradient(-45deg, #dff0fc, #dff0fc 3px, #fff 3px, #fff 6px);
}

.lg-box.empty {
  background: #fff;
  border-color: #cbd5e1;
}

@media (max-width: 640px) {
  .ht-hours-row {
    grid-template-columns: repeat(6, minmax(0, 1fr));
  }
}
</style>
