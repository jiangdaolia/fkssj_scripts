<script setup lang="ts">
import { computed, ref } from 'vue'
import { buildRuntimeSnapshotArtifactUrl } from '../../api/runtimeLogsApi'
import { formatDurationMs, formatIssueCategoryLabel } from '../../engine/waveLogDomain'
import type { WaveIssueItem } from '../../types/logDrawer'

const props = defineProps<{
  issue: WaveIssueItem
  accountId: number | null
  highlighted?: boolean
  taskDurationMs?: number | null
}>()

const snapshotExpanded = ref(false)

const snapshotUrl = computed(() =>
  buildRuntimeSnapshotArtifactUrl(props.accountId, props.issue.snapshotPath)
)
</script>

<template>
  <div
    class="wc-issue-item"
    :class="{
      'sev-error': props.issue.severity === 'error',
      highlighted: Boolean(props.highlighted),
    }"
  >
    <div class="wc-issue-top">
      <span class="wc-issue-tag" :class="props.issue.severity === 'error' ? 'err' : 'warn'">
        {{ formatIssueCategoryLabel(props.issue.category) }}
      </span>
      <span class="wc-mod-label">[{{ props.issue.module }}]</span>
      <span v-if="props.taskDurationMs && props.taskDurationMs > 0" class="wc-task-dur">
        {{ formatDurationMs(props.taskDurationMs) }}
      </span>
    </div>
    <div class="wc-issue-title">{{ props.issue.title }}</div>
    <div v-if="props.issue.detail" class="wc-issue-detail">{{ props.issue.detail }}</div>

    <div v-if="snapshotUrl" class="wc-snapshot-box">
      <div class="wc-snapshot-actions">
        <button
          type="button"
          class="wc-snapshot-toggle"
          @click="snapshotExpanded = !snapshotExpanded"
        >
          {{ snapshotExpanded ? '收起脱敏现场截图' : '查看脱敏现场截图' }}
        </button>
        <a
          :href="snapshotUrl"
          target="_blank"
          rel="noopener noreferrer"
          class="wc-snapshot-link"
        >
          新窗口打开
        </a>
      </div>
      <img
        v-if="snapshotExpanded"
        :src="snapshotUrl"
        :alt="`${props.issue.title} 脱敏现场截图`"
        class="wc-snapshot-img"
        loading="lazy"
      />
    </div>
  </div>
</template>

<style scoped>
.wc-issue-item {
  background: #fff8eb;
  border: 1px solid #f6d598;
  border-radius: 7px;
  padding: 6px 8px;
}

.wc-issue-item.sev-error {
  background: #fef2f2;
  border-color: #f8b4b4;
}

.wc-issue-item.highlighted {
  box-shadow: 0 0 0 1.5px #287eae;
}

.wc-issue-top {
  display: flex;
  align-items: center;
  gap: 5px;
  font-size: 11px;
}

.wc-issue-tag {
  font-weight: 600;
  padding: 0 5px;
  border-radius: 4px;
}

.wc-issue-tag.warn {
  background: #fde68a;
  color: #92400e;
}

.wc-issue-tag.err {
  background: #fecaca;
  color: #991b1b;
}

.wc-mod-label {
  color: #1f567c;
  font-weight: 600;
  font-size: 11.5px;
  flex-shrink: 0;
}

.wc-task-dur {
  font-size: 11px;
  color: #5c7689;
  font-variant-numeric: tabular-nums;
  flex-shrink: 0;
  margin-left: auto;
}

.wc-issue-title {
  font-weight: 600;
  color: #7c2d12;
  margin-top: 2px;
}

.wc-issue-item.sev-error .wc-issue-title {
  color: #991b1b;
}

.wc-issue-detail {
  color: #78350f;
  font-size: 11.5px;
  margin-top: 2px;
  word-break: break-word;
}

.wc-issue-item.sev-error .wc-issue-detail {
  color: #991b1b;
}

.wc-snapshot-box {
  margin-top: 5px;
  padding-top: 4px;
  border-top: 1px dashed rgba(180, 120, 40, 0.3);
}

.wc-snapshot-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

.wc-snapshot-toggle {
  border: 1px solid #c5dae8;
  background: #f0f7fc;
  color: #1f668c;
  border-radius: 6px;
  padding: 1px 7px;
  font-size: 11px;
  cursor: pointer;
}

.wc-snapshot-toggle:hover {
  background: #e2f1fa;
}

.wc-snapshot-link {
  font-size: 11px;
  color: #497b96;
  text-decoration: underline;
}

.wc-snapshot-img {
  display: block;
  margin-top: 5px;
  max-width: 100%;
  max-height: 280px;
  border-radius: 6px;
  border: 1px solid #d5e3ed;
  background: #f8fbfd;
  object-fit: contain;
}
</style>
