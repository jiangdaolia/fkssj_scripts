<script setup lang="ts">
import { computed } from 'vue'
import { consoleStore, cancelBatchQueueRemaining } from '../state/consoleStore'

const q = computed(() => consoleStore.batchQueue)

const actionTitle = computed(() => {
  if (q.value.action === 'start') return '批量启动队列'
  if (q.value.action === 'stop') return '批量停止队列'
  return '批量停止再启动队列'
})

const percent = computed(() => {
  if (q.value.totalCount === 0) return 0
  return Math.round((q.value.doneCount / q.value.totalCount) * 100)
})

const counts = computed(() => {
  let success = 0
  let skipped = 0
  let failed = 0
  let cancelled = 0
  for (const item of q.value.items) {
    if (item.status === 'success') success++
    else if (item.status === 'skipped') skipped++
    else if (item.status === 'failed') failed++
    else if (item.status === 'cancelled') cancelled++
  }
  return { success, skipped, failed, cancelled }
})
</script>

<template>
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
        <span v-if="counts.failed > 0" class="bq-counter err">失败 {{ counts.failed }}</span>
        <span v-if="counts.cancelled > 0" class="bq-counter cancel">已取消 {{ counts.cancelled }}</span>

        <a-button
          v-if="q.running"
          size="small"
          danger
          :disabled="q.cancelRequested"
          @click="cancelBatchQueueRemaining"
        >
          {{ q.cancelRequested ? '正在收尾当前项...' : '取消剩余未执行项' }}
        </a-button>
        <a-button
          v-else
          size="small"
          @click="consoleStore.batchQueue.visible = false"
        >
          收起汇总
        </a-button>
      </div>
    </div>

    <a-progress
      :percent="percent"
      :status="q.running ? 'active' : 'normal'"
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
</template>

<style scoped>
.batch-queue-card {
  background: #fcfeff;
  border: 1px solid #b9d4e5;
  border-left: 4px solid #287eae;
  border-radius: 14px;
  padding: 12px 16px;
  margin-bottom: 16px;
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
  gap: 8px;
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
