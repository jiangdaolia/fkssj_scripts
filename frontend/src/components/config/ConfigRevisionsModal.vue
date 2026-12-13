<script setup lang="ts">
import { ref, watch } from 'vue'
import { Modal } from 'ant-design-vue'
import { desiredConfigApi, formatRevisionSourceLabel } from '../../api/desiredConfigApi'
import {
  currentConfigRole,
  desiredConfigStore,
  isConfigDraftDirty,
  loadAccountRevisions,
  rollbackAccountToRevision,
} from '../../stores/desiredConfigStore'
import type { ConfigRevisionDetailResponse } from '../../types/desiredConfig'

const props = defineProps<{
  open: boolean
}>()

const emit = defineEmits<{
  (e: 'update:open', val: boolean): void
}>()

const previewDetail = ref<ConfigRevisionDetailResponse | null>(null)
const previewLoading = ref(false)

watch(
  () => props.open,
  (isOpen) => {
    if (isOpen) {
      previewDetail.value = null
      void loadAccountRevisions()
    }
  }
)

function formatTimestamp(ms: number): string {
  if (!ms) return '--'
  return new Date(ms).toLocaleString('zh-CN', { hour12: false })
}

async function handleInspectRevision(revision: number) {
  const aid = desiredConfigStore.activeAccountId
  if (aid === null) return
  if (previewDetail.value?.revision === revision) {
    previewDetail.value = null
    return
  }
  previewLoading.value = true
  try {
    previewDetail.value = await desiredConfigApi.getConfigRevisionDetail(aid, revision)
  } finally {
    previewLoading.value = false
  }
}

function handleRollback(targetRevision: number) {
  const doRollback = async () => {
    const ok = await rollbackAccountToRevision(targetRevision)
    if (ok) {
      previewDetail.value = null
      emit('update:open', false)
    }
  }

  if (isConfigDraftDirty.value) {
    Modal.confirm({
      title: '确认覆盖未保存草稿并回滚？',
      content: `当前页面存在尚未保存的草稿改动，回滚至历史版本 #v${targetRevision} 将放弃当前草稿并立即生成新修订落盘。`,
      okText: '确认回滚',
      cancelText: '取消',
      onOk: doRollback,
    })
  } else {
    void doRollback()
  }
}
</script>

<template>
  <a-modal
    :open="props.open"
    :title="`${currentConfigRole?.nickname || '当前角色'} · 最近 20 版期望配置回滚环 (当前 #v${desiredConfigStore.configRevision})`"
    :width="640"
    :footer="null"
    @cancel="emit('update:open', false)"
  >
    <div style="font-size: 12.5px; color: #64748b; margin-bottom: 10px">
      单角色自动保留最近 20 个历史版本（超出自动裁剪最旧记录）。点击回滚将原子递增修订号并热通知运行中的执行引擎。
    </div>

    <a-spin :spinning="desiredConfigStore.revisionsLoading">
      <a-empty
        v-if="desiredConfigStore.revisions.length === 0"
        description="暂无历史修订记录"
      />

      <div class="rev-list">
        <div
          v-for="rev in desiredConfigStore.revisions"
          :key="rev.revision"
          class="rev-card"
          :class="{ current: rev.revision === desiredConfigStore.configRevision }"
        >
          <div class="rev-row">
            <div>
              <div style="display: flex; align-items: center; gap: 6px; flex-wrap: wrap">
                <strong style="font-size: 14.5px; color: #263d4b">#v{{ rev.revision }}</strong>
                <a-tag color="blue" style="margin: 0">
                  {{ formatRevisionSourceLabel(rev.source) }}
                </a-tag>
                <a-tag
                  v-if="rev.revision === desiredConfigStore.configRevision"
                  color="green"
                  style="margin: 0"
                >
                  当前生效版本
                </a-tag>
              </div>
              <div style="font-size: 12px; color: #64748b; margin-top: 3px">
                {{ formatTimestamp(rev.createdAt) }}
                <template v-if="rev.note"> · {{ rev.note }}</template>
              </div>
            </div>

            <div style="display: flex; gap: 6px">
              <a-button size="small" @click="handleInspectRevision(rev.revision)">
                {{ previewDetail?.revision === rev.revision ? '收起快照' : '查看快照' }}
              </a-button>
              <a-button
                size="small"
                type="primary"
                ghost
                :loading="desiredConfigStore.saving"
                @click="handleRollback(rev.revision)"
              >
                回滚至此版本
              </a-button>
            </div>
          </div>

          <div v-if="previewDetail?.revision === rev.revision" class="rev-preview">
            <a-spin :spinning="previewLoading">
              <pre>{{ JSON.stringify(previewDetail.desiredConfig, null, 2) }}</pre>
            </a-spin>
          </div>
        </div>
      </div>
    </a-spin>
  </a-modal>
</template>

<style scoped>
.rev-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
  max-height: 460px;
  overflow-y: auto;
}

.rev-card {
  border: 1px solid #d7e4ee;
  border-radius: 10px;
  padding: 10px 12px;
  background: #fcfeff;
}

.rev-card.current {
  border-color: #82b8dc;
  background: #f3f9fd;
}

.rev-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.rev-preview {
  margin-top: 8px;
  background: #0f172a;
  color: #e2e8f0;
  border-radius: 8px;
  padding: 8px 10px;
  max-height: 220px;
  overflow: auto;
  font-size: 11.5px;
}

.rev-preview pre {
  margin: 0;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
</style>
