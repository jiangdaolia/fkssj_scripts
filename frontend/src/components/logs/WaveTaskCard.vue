<script setup lang="ts">
import { ref } from 'vue'
import {
  DETAIL_GROUP_INLINE_LIMIT,
  formatDetailGroupInline,
  formatDurationMs,
} from '../../engine/waveLogDomain'
import type { WaveTaskItem } from '../../types/logDrawer'

const props = defineProps<{
  task: WaveTaskItem
  highlighted?: boolean
}>()

const expandedGroups = ref<Record<number, boolean>>({})

function toggleGroup(idx: number): void {
  expandedGroups.value = {
    ...expandedGroups.value,
    [idx]: !expandedGroups.value[idx],
  }
}
</script>

<template>
  <div class="wc-task-item" :class="{ highlighted: Boolean(props.highlighted) }">
    <div class="wc-task-top">
      <div class="wc-task-title-line">
        <span class="wc-mod-label">[{{ props.task.module }}]</span>
        <strong class="wc-task-name">{{ props.task.displayName }}</strong>
      </div>
      <span class="wc-task-dur">{{ formatDurationMs(props.task.durationMs) }}</span>
    </div>
    <div class="wc-task-summary">
      {{ props.task.summary || props.task.title }}
    </div>

    <div v-if="(props.task.detailGroups || []).length > 0" class="wc-detail-groups">
      <div
        v-for="(grp, gIdx) in props.task.detailGroups"
        :key="gIdx"
        class="wc-detail-group-line"
      >
        <span>{{ formatDetailGroupInline(grp, Boolean(expandedGroups[gIdx])).text }}</span>
        <button
          v-if="grp.items.length > DETAIL_GROUP_INLINE_LIMIT"
          type="button"
          class="wc-detail-toggle"
          @click="toggleGroup(gIdx)"
        >
          {{ expandedGroups[gIdx] ? '收起' : '展开全部' }}
        </button>
      </div>
    </div>

    <div v-if="(props.task.gains || []).length > 0" class="wc-chips">
      <span v-for="(g, gIdx) in props.task.gains" :key="gIdx" class="wc-gain">
        +{{ g.name }}×{{ g.count }}
      </span>
    </div>
    <div v-if="(props.task.kv || []).length > 0" class="wc-chips">
      <span v-for="(kv, kIdx) in props.task.kv" :key="kIdx" class="wc-kv">
        {{ kv.label }}: {{ kv.value }}
      </span>
    </div>
  </div>
</template>

<style scoped>
.wc-task-item {
  background: #ffffff;
  border: 1px solid #e3eef5;
  border-radius: 7px;
  padding: 5px 8px;
}

.wc-task-item.highlighted {
  border-color: #287eae;
  background: #f0f8fd;
}

.wc-task-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
}

.wc-task-title-line {
  display: flex;
  align-items: center;
  gap: 4px;
  min-width: 0;
}

.wc-mod-label {
  color: #1f567c;
  font-weight: 600;
  font-size: 11.5px;
  flex-shrink: 0;
}

.wc-task-name {
  color: #213a4a;
  font-size: 12px;
}

.wc-task-dur {
  font-size: 11px;
  color: #5c7689;
  font-variant-numeric: tabular-nums;
  flex-shrink: 0;
  margin-left: auto;
}

.wc-task-summary {
  color: #4f6677;
  font-size: 11.5px;
  margin-top: 2px;
  word-break: break-word;
}

.wc-detail-groups {
  margin-top: 4px;
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 4px 6px;
  border-radius: 5px;
  background: #f3f9fc;
  font-size: 11px;
  color: #32556d;
}

.wc-detail-group-line {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 6px;
  line-height: 1.45;
}

.wc-detail-toggle {
  border: none;
  background: transparent;
  padding: 0;
  color: #287eae;
  font-size: 11px;
  cursor: pointer;
  text-decoration: underline;
}

.wc-chips {
  margin-top: 4px;
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}

.wc-gain {
  font-size: 11px;
  background: #eaf8f0;
  color: #1f6f4a;
  padding: 1px 6px;
  border-radius: 5px;
}

.wc-kv {
  font-size: 11px;
  background: #eef4f8;
  color: #466075;
  padding: 1px 6px;
  border-radius: 5px;
}
</style>
