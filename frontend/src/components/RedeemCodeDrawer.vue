<script setup lang="ts">
import { computed, reactive, ref, watch } from 'vue'
import { message } from 'ant-design-vue'
import {
  deriveRedeemLedgerBadge,
  previewBatchRedeemCodeInput,
} from '../engine/roleLifecycleDomain'
import {
  consoleStore,
  loadRedeemCodes,
  patchRedeemCodeItem,
  registerBatchRedeemCodes,
  removeRedeemCodeItem,
  retrySingleRoleRedeem,
} from '../stores/consoleStore'
import type { RedeemCodeEntry } from '../types/console'

const props = defineProps<{
  open: boolean
}>()

const emit = defineEmits<{
  (e: 'update:open', val: boolean): void
}>()

const rawCodesInput = ref('')
const noteInput = ref('')
const enabledOnCreate = ref(true)
const submitting = ref(false)
const editingNoteCodeId = ref<number | null>(null)
const noteDrafts = reactive<Record<number, string>>({})
const busyKey = ref<string | null>(null)

const inputPreview = computed(() =>
  previewBatchRedeemCodeInput(
    rawCodesInput.value,
    consoleStore.redeemCodes.map((c) => c.code)
  )
)

watch(
  () => props.open,
  (isOpen) => {
    if (isOpen) {
      void loadRedeemCodes()
    }
  }
)

function formatTime(tsMs: number): string {
  if (!tsMs) return '--'
  return new Date(tsMs).toLocaleString('zh-CN', { hour12: false })
}

async function handleBatchSubmit() {
  if (!rawCodesInput.value.trim()) {
    message.warning('请输入至少一个游戏兑换码')
    return
  }
  submitting.value = true
  try {
    const res = await registerBatchRedeemCodes({
      rawText: rawCodesInput.value,
      note: noteInput.value.trim(),
      enabled: enabledOnCreate.value,
    })
    rawCodesInput.value = ''
    noteInput.value = ''
    if (res.createdCount > 0 && res.duplicateCount > 0) {
      message.success(
        `成功登记 ${res.createdCount} 个新兑换码（自动忽略 ${res.duplicateCount} 个大小写重复项）`
      )
    } else if (res.createdCount > 0) {
      message.success(`成功登记 ${res.createdCount} 个游戏兑换码`)
    } else {
      message.info(`输入的 ${res.duplicateCount} 个口令均已存在于全局池中（保留原始字面量）`)
    }
  } catch (err) {
    message.error(err instanceof Error ? err.message : '批量登记游戏兑换码失败')
  } finally {
    submitting.value = false
  }
}

function beginEditNote(entry: RedeemCodeEntry) {
  noteDrafts[entry.id] = entry.note
  editingNoteCodeId.value = entry.id
}

async function saveEditedNote(entry: RedeemCodeEntry) {
  const nextNote = (noteDrafts[entry.id] ?? '').trim()
  busyKey.value = `note-${entry.id}`
  try {
    await patchRedeemCodeItem(entry.id, { note: nextNote })
    editingNoteCodeId.value = null
    message.success(`已更新口令 ${entry.code} 的备注`)
  } catch (err) {
    message.error(err instanceof Error ? err.message : '更新备注失败')
  } finally {
    busyKey.value = null
  }
}

async function handleToggleEnabled(entry: RedeemCodeEntry, nextEnabled: boolean) {
  busyKey.value = `enable-${entry.id}`
  try {
    await patchRedeemCodeItem(entry.id, { enabled: nextEnabled })
    message.success(nextEnabled ? `已启用口令 ${entry.code}` : `已停用口令 ${entry.code}`)
  } catch (err) {
    message.error(err instanceof Error ? err.message : '切换启用状态失败')
  } finally {
    busyKey.value = null
  }
}

async function handleReactivate(entry: RedeemCodeEntry) {
  busyKey.value = `reactivate-${entry.id}`
  try {
    await patchRedeemCodeItem(entry.id, { reactivate: true })
    message.success(`已手动重新激活 ${entry.code}，原过期跳过角色已重置回待领取`)
  } catch (err) {
    message.error(err instanceof Error ? err.message : '重新激活失败')
  } finally {
    busyKey.value = null
  }
}

async function handleRetrySingleAccount(codeId: number, accountId: number, nickname: string) {
  busyKey.value = `retry-${codeId}-${accountId}`
  try {
    await retrySingleRoleRedeem(codeId, accountId)
    message.success(`已将角色「${nickname}」独立重置回待领取 (pending)`)
  } catch (err) {
    message.error(err instanceof Error ? err.message : '单角色重试失败')
  } finally {
    busyKey.value = null
  }
}

async function handleDeleteCode(entry: RedeemCodeEntry) {
  busyKey.value = `del-${entry.id}`
  try {
    await removeRedeemCodeItem(entry.id)
    message.success(`已移除游戏兑换码 ${entry.code}`)
  } catch (err) {
    message.error(err instanceof Error ? err.message : '删除游戏兑换码失败')
  } finally {
    busyKey.value = null
  }
}
</script>

<template>
  <a-drawer
    :open="props.open"
    title="全局游戏兑换码池与五态分角色台账"
    placement="right"
    :width="760"
    @close="emit('update:open', false)"
  >
    <a-alert
      type="info"
      show-icon
      message="在此统一批量登记官方发放的游戏礼包口令（支持多行或逗号/分号分隔，自动去除首尾空白、大小写不敏感去重并保留原始大小写字面量）。任一角色收到游戏明确返回「已过期 / 不存在」时将自动触发全局过期熔断。"
      style="margin-bottom: 14px"
    />

    <!-- 批量录入卡片 -->
    <div class="rc-form-box">
      <a-textarea
        v-model:value="rawCodesInput"
        :rows="3"
        placeholder="批量粘贴游戏兑换码（每行一个，或用逗号/分号分隔，如 Water2026VIP、SEASALT888；模拟模式下以 EXPIRED_ 开头可演示全局过期熔断）"
      />

      <div
        v-if="rawCodesInput.trim()"
        style="font-size: 12px; color: #497b96; margin-top: 6px; display: flex; gap: 12px; flex-wrap: wrap"
      >
        <span>待新增有效口令：<b>{{ inputPreview.uniqueNewCodes.length }}</b> 个</span>
        <span v-if="inputPreview.inBatchDuplicates.length > 0">
          同批大小写重复自动合并：<b>{{ inputPreview.inBatchDuplicates.length }}</b> 个
        </span>
        <span v-if="inputPreview.alreadyRegisteredDuplicates.length > 0">
          已在全局池中自动跳过：<b>{{ inputPreview.alreadyRegisteredDuplicates.length }}</b> 个
        </span>
      </div>

      <div class="rc-form-actions">
        <a-input
          v-model:value="noteInput"
          placeholder="可选批次备注（如：周末官方直播礼包）"
          style="flex: 1; min-width: 200px"
        />
        <label style="display: inline-flex; align-items: center; gap: 6px; font-size: 13px; color: #263d4b">
          <span>录入后立即启用</span>
          <a-switch v-model:checked="enabledOnCreate" size="small" />
        </label>
        <a-button type="primary" :loading="submitting" @click="handleBatchSubmit">
          批量登记口令
        </a-button>
      </div>
    </div>

    <div
      v-if="consoleStore.ineligibleRedeemAccounts.length > 0"
      style="font-size: 12px; color: #64748b; margin-bottom: 12px"
    >
      未开启自动兑奖（<code>welfare.redeemCode = false</code>）的角色暂不纳入台账：
      {{ consoleStore.ineligibleRedeemAccounts.map((a) => a.nickname).join('、') }}
    </div>

    <!-- 兑换码列表与分角色五态台账 -->
    <a-spin :spinning="consoleStore.redeemLoading">
      <div v-if="consoleStore.redeemCodes.length === 0" class="rc-empty">
        当前全局池暂无游戏兑换码，请在上方批量粘贴登记。
      </div>

      <div v-else class="rc-list">
        <article
          v-for="entry in consoleStore.redeemCodes"
          :key="entry.id"
          class="rc-card"
          :class="{ expired: entry.globalStatus === 'expired', disabled: !entry.enabled }"
        >
          <div class="rc-card-head">
            <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
              <code class="rc-code-literal">{{ entry.code }}</code>
              <a-tag :color="entry.globalStatus === 'active' ? 'green' : 'red'" style="margin: 0">
                {{ entry.globalStatus === 'active' ? '全局有效' : '全局已过期熔断' }}
              </a-tag>
              <a-tag v-if="!entry.enabled" color="default" style="margin: 0">已停用</a-tag>
              <span style="font-size: 12px; color: #7c909e">
                登记于 {{ formatTime(entry.createdAt) }}
              </span>
            </div>

            <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
              <label style="display: inline-flex; align-items: center; gap: 5px; font-size: 12.5px">
                <span style="color: #497b96">{{ entry.enabled ? '启用中' : '已停用' }}</span>
                <a-switch
                  :checked="entry.enabled"
                  size="small"
                  :loading="busyKey === `enable-${entry.id}`"
                  @change="(checked: any) => handleToggleEnabled(entry, Boolean(checked))"
                />
              </label>

              <a-button
                v-if="entry.globalStatus === 'expired'"
                size="small"
                type="primary"
                ghost
                :loading="busyKey === `reactivate-${entry.id}`"
                @click="handleReactivate(entry)"
              >
                手动重新激活
              </a-button>

              <a-popconfirm
                title="确认从全局池删除该游戏兑换码及其分角色核销记录？"
                ok-text="删除"
                cancel-text="取消"
                @confirm="handleDeleteCode(entry)"
              >
                <a-button
                  size="small"
                  danger
                  type="text"
                  :loading="busyKey === `del-${entry.id}`"
                >
                  删除
                </a-button>
              </a-popconfirm>
            </div>
          </div>

          <!-- 备注查看与行内编辑 -->
          <div class="rc-note-row">
            <template v-if="editingNoteCodeId === entry.id">
              <a-input
                v-model:value="noteDrafts[entry.id]"
                size="small"
                placeholder="输入备注说明"
                style="max-width: 340px"
                @press-enter="saveEditedNote(entry)"
              />
              <a-button
                size="small"
                type="primary"
                :loading="busyKey === `note-${entry.id}`"
                @click="saveEditedNote(entry)"
              >
                保存
              </a-button>
              <a-button size="small" @click="editingNoteCodeId = null">取消</a-button>
            </template>
            <template v-else>
              <span style="color: #5b7384">
                备注：{{ entry.note || '（无备注）' }}
              </span>
              <a-button type="link" size="small" style="padding: 0 4px" @click="beginEditNote(entry)">
                编辑备注
              </a-button>
            </template>
          </div>

          <!-- 分角色五态台账明细 -->
          <div class="rc-ledger-grid">
            <div v-if="entry.ledger.length === 0" style="font-size: 12px; color: #94a3b8">
              暂无开启自动兑奖的角色档案
            </div>
            <div
              v-for="row in entry.ledger"
              :key="row.accountId"
              class="rc-ledger-pill"
              :title="row.message || deriveRedeemLedgerBadge(row.status).label"
            >
              <span class="rc-role-name">
                {{ row.nickname }}
                <small v-if="row.serverName" style="color: #7c909e">({{ row.serverName }})</small>
              </span>
              <span
                class="rc-status-tag"
                :style="{
                  color: deriveRedeemLedgerBadge(row.status).color,
                  backgroundColor: deriveRedeemLedgerBadge(row.status).bgColor,
                }"
              >
                {{ deriveRedeemLedgerBadge(row.status).label }}
              </span>
              <span v-if="row.message" class="rc-row-msg">{{ row.message }}</span>
              <a-button
                v-if="
                  deriveRedeemLedgerBadge(row.status).canRetry && entry.globalStatus === 'active'
                "
                size="small"
                type="link"
                style="padding: 0 2px; height: 20px; font-size: 12px"
                :loading="busyKey === `retry-${entry.id}-${row.accountId}`"
                @click="handleRetrySingleAccount(entry.id, row.accountId, row.nickname)"
              >
                重置待领
              </a-button>
            </div>
          </div>
        </article>
      </div>
    </a-spin>
  </a-drawer>
</template>

<style scoped>
.rc-form-box {
  background: #f5fafd;
  border: 1px solid var(--ss-border);
  border-radius: 12px;
  padding: 12px;
  margin-bottom: 14px;
}

.rc-form-actions {
  margin-top: 10px;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}

.rc-empty {
  text-align: center;
  padding: 36px 16px;
  color: #657c8a;
  background: #f8fbfd;
  border: 1px dashed var(--ss-border);
  border-radius: 12px;
}

.rc-list {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.rc-card {
  background: #fcfeff;
  border: 1px solid var(--ss-border);
  border-radius: 12px;
  padding: 12px 14px;
}

.rc-card.expired {
  border-color: #fecaca;
  background: #fffdfd;
}

.rc-card.disabled {
  opacity: 0.82;
}

.rc-card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}

.rc-code-literal {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 14.5px;
  font-weight: 600;
  color: #1e3a5f;
  background: #edf6fb;
  padding: 2px 8px;
  border-radius: 6px;
}

.rc-note-row {
  margin-top: 6px;
  font-size: 12.5px;
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.rc-ledger-grid {
  margin-top: 10px;
  padding-top: 8px;
  border-top: 1px dashed #e2edf4;
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.rc-ledger-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 9px;
  border-radius: 8px;
  background: #f4f8fb;
  border: 1px solid #dfeaf2;
  font-size: 12px;
  max-width: 100%;
}

.rc-role-name {
  font-weight: 500;
  color: #263d4b;
}

.rc-status-tag {
  padding: 1px 7px;
  border-radius: 999px;
  font-weight: 600;
  font-size: 11.5px;
}

.rc-row-msg {
  color: #64748b;
  max-width: 180px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
</style>
