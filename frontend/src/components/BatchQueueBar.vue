<script setup lang="ts">
import { computed } from 'vue'
import { summarizeBatchQueueCounts } from '../engine/batchQueueDomain'
import {
  cancelBatchQueueRemaining,
  consoleStore,
  dismissBatchQueueSummary,
  runBatchRoleAction,
  toggleSelectAllRoles,
} from '../stores/consoleStore'
import type { BatchActionType } from '../types/console'

const emit = defineEmits<{
  (e: 'open-redeem'): void
  (e: 'open-batch-share'): void
}>()

const q = computed(() => consoleStore.batchQueue)
const counts = computed(() => summarizeBatchQueueCounts(q.value.items))

const totalRoleCount = computed(() => consoleStore.roles.length)
const selectedCount = computed(() => consoleStore.selectedRoleIds.length)
const allSelected = computed(
  () => totalRoleCount.value > 0 && selectedCount.value === totalRoleCount.value
)
const indeterminate = computed(
  () => selectedCount.value > 0 && selectedCount.value < totalRoleCount.value
)
const hasSelection = computed(() => selectedCount.value > 0)

const actionTitle = computed(() => {
  if (q.value.action === 'start') return '串行批量启动队列'
  if (q.value.action === 'stop') return '串行批量停止队列'
  return '串行批量重启队列'
})

const progressPercent = computed(() => {
  if (q.value.totalCount === 0) return 0
  return Math.round((q.value.doneCount / q.value.totalCount) * 100)
})

function handleBatchTrigger(action: BatchActionType) {
  void runBatchRoleAction(action, hasSelection.value)
}

function scopeLabel(base: string): string {
  return hasSelection.value ? `${base}选中 (${selectedCount.value})` : `${base}全部`
}
</script>

<template>
  <section v-if="totalRoleCount > 0" class="ss-batch-toolbar" aria-label="批量角色操作栏">
    <div class="ss-batch-toolbar-row">
      <div class="ss-batch-left">
        <a-checkbox
          :checked="allSelected"
          :indeterminate="indeterminate"
          :disabled="q.running"
          @change="(e: any) => toggleSelectAllRoles(Boolean(e?.target?.checked))"
        >
          <span style="color: #263d4b; font-weight: 500">
            {{ hasSelection ? `已选 ${selectedCount} / ${totalRoleCount} 角色` : `全选角色 (${totalRoleCount})` }}
          </span>
        </a-checkbox>
        <a-button
          v-if="hasSelection"
          type="link"
          size="small"
          :disabled="q.running"
          style="padding: 0 4px"
          @click="toggleSelectAllRoles(false)"
        >
          清空勾选
        </a-button>
      </div>

      <div class="ss-batch-right">
        <a-button
          size="small"
          type="primary"
          :disabled="q.running"
          style="background: #3f8f6b; border-color: #3f8f6b"
          @click="handleBatchTrigger('start')"
        >
          ▶ {{ scopeLabel('启动') }}
        </a-button>
        <a-button
          size="small"
          danger
          :disabled="q.running"
          @click="handleBatchTrigger('stop')"
        >
          ■ {{ scopeLabel('停止') }}
        </a-button>
        <a-button
          size="small"
          :disabled="q.running"
          @click="handleBatchTrigger('restart')"
        >
          ↻ {{ scopeLabel('重启') }}
        </a-button>
        <a-button size="small" :disabled="q.running" @click="emit('open-batch-share')">
          批量配置同步
        </a-button>
        <a-button size="small" @click="emit('open-redeem')">
          游戏兑换码 ({{ consoleStore.redeemCodes.length }})
        </a-button>
      </div>
    </div>

    <div v-if="q.visible" class="batch-queue-card">
      <div class="bq-head">
        <div class="bq-title-area">
          <span class="bq-badge" :class="{ running: q.running }">
            {{ q.running ? '串行执行中' : '队列已完成' }}
          </span>
          <strong>{{ actionTitle }}</strong>
          <span class="bq-progress-text">
            进度 {{ q.doneCount }} / {{ q.totalCount }}
            <template v-if="q.running && q.currentLabel">
              · 当前处理：<b>{{ q.currentLabel }}</b>
            </template>
          </span>
        </div>

        <div class="bq-actions">
          <span class="bq-counter ok">成功 {{ counts.success }}</span>
          <span class="bq-counter skip">跳过 {{ counts.skipped }}</span>
          <span class="bq-counter err">失败 {{ counts.failed }}</span>
          <span class="bq-counter cancel">已取消 {{ counts.cancelled }}</span>

          <a-button
            v-if="q.running"
            size="small"
            danger
            :disabled="q.cancelRequested"
            @click="cancelBatchQueueRemaining"
          >
            {{ q.cancelRequested ? '正在收尾当前项...' : '取消剩余未提交项' }}
          </a-button>
          <a-button v-else size="small" @click="dismissBatchQueueSummary">
            收起汇总
          </a-button>
        </div>
      </div>

      <a-progress
        :percent="progressPercent"
        :status="q.running ? 'active' : counts.failed > 0 ? 'exception' : 'normal'"
        stroke-color="#287eae"
        size="small"
        style="margin: 6px 0 8px"
      />

      <div class="bq-items">
        <div
          v-for="item in q.items"
          :key="item.id"
          class="bq-item-pill"
          :class="`st-${item.status}`"
        >
          <span class="bq-item-name">{{ item.label }}</span>
          <span class="bq-item-reason">{{ item.reason }}</span>
        </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
.ss-batch-toolbar {
  margin-bottom: 14px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.ss-batch-toolbar-row {
  background: var(--ss-card);
  border: 1px solid var(--ss-border);
  border-radius: 12px;
  padding: 10px 16px;
  box-shadow: var(--ss-card-shadow);
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
}

.ss-batch-left,
.ss-batch-right {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.batch-queue-card {
  background: #fcfeff;
  border: 1px solid #b9d4e5;
  border-left: 4px solid #287eae;
  border-radius: 14px;
  padding: 12px 16px;
  box-shadow: 0 6px 20px rgba(35, 78, 104, 0.08);
}

.bq-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
}

.bq-title-area {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 14px;
}

.bq-badge {
  padding: 2px 8px;
  border-radius: 6px;
  font-size: 12px;
  background: #e2e8f0;
  color: #475569;
  font-weight: 500;
}

.bq-badge.running {
  background: #e0f2fe;
  color: #0369a1;
}

.bq-progress-text {
  color: #497b96;
  font-size: 13px;
}

.bq-actions {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}

.bq-counter {
  font-size: 12px;
  padding: 2px 8px;
  border-radius: 999px;
}

.bq-counter.ok {
  background: #dcfce7;
  color: #166534;
}

.bq-counter.skip {
  background: #f1f5f9;
  color: #475569;
}

.bq-counter.err {
  background: #fee2e2;
  color: #991b1b;
}

.bq-counter.cancel {
  background: #fef3c7;
  color: #92400e;
}

.bq-items {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.bq-item-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 8px;
  font-size: 12.5px;
  background: #f4f8fb;
  border: 1px solid #dce8f0;
}

.bq-item-pill.st-running {
  background: #e0f2fe;
  border-color: #7dd3fc;
}

.bq-item-pill.st-success {
  background: #ecfdf5;
  border-color: #a7f3d0;
}

.bq-item-pill.st-failed {
  background: #fef2f2;
  border-color: #fecaca;
}

.bq-item-pill.st-cancelled {
  background: #fffbeb;
  border-color: #fde68a;
}

.bq-item-name {
  font-weight: 600;
  color: #263d4b;
}

.bq-item-reason {
  color: #5b7384;
}
</style>
