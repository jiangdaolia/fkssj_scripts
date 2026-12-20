<script setup lang="ts">
import { computed, onUnmounted, reactive, ref, watch } from 'vue'
import { message } from 'ant-design-vue'
import {
  createDeleteGuardState,
  formatDeleteConfirmButtonText,
  getStaticSchemaOverview,
  tickDeleteGuardState,
} from '../engine/roleProfileDomain'
import { removeRoleProfile, saveRoleFromDraft } from '../stores/consoleStore'
import type { DeleteGuardState, EngineType, RoleFormDraft, RoleProfile } from '../types/console'

const props = defineProps<{
  open: boolean
  editingRole: RoleProfile | null
  deletingRole: RoleProfile | null
  deleteOpen: boolean
}>()

const emit = defineEmits<{
  (e: 'update:open', val: boolean): void
  (e: 'update:deleteOpen', val: boolean): void
}>()

const submitting = ref(false)
const deleting = ref(false)
const schemaFieldCount = getStaticSchemaOverview().fieldCount

const form = reactive<RoleFormDraft>({
  id: undefined,
  nickname: '',
  channel: '微信小游戏',
  serverName: '110服',
  serverNo: '',
  accountCode: '',
  sortOrder: null,
  engineType: 'mock' as EngineType,
  windowTitle: 'WeChat.app · 疯狂水世界',
  note: '',
})

const channelOptions = [
  { value: '微信小游戏' },
  { value: '抖音小游戏' },
  { value: '本地自定义窗口' },
]

watch(
  () => props.open,
  (isOpen) => {
    if (!isOpen) return
    if (props.editingRole) {
      form.id = props.editingRole.id
      form.nickname = props.editingRole.nickname
      form.channel = props.editingRole.channel
      form.serverName = props.editingRole.serverName
      form.serverNo = props.editingRole.serverNo || ''
      form.accountCode = props.editingRole.accountCode
      form.sortOrder = props.editingRole.sortOrder
      form.engineType = props.editingRole.engineBinding.engineType
      form.windowTitle =
        props.editingRole.engineBinding.windowTitle || 'WeChat.app · 疯狂水世界'
      form.note = props.editingRole.engineBinding.note || ''
    } else {
      form.id = undefined
      form.nickname = ''
      form.channel = '微信小游戏'
      form.serverName = '110服'
      form.serverNo = ''
      form.accountCode = ''
      form.sortOrder = null
      form.engineType = 'mock'
      form.windowTitle = 'WeChat.app · 疯狂水世界'
      form.note = ''
    }
  }
)

async function handleSubmit() {
  submitting.value = true
  try {
    await saveRoleFromDraft(form)
    emit('update:open', false)
  } catch (err) {
    message.error(err instanceof Error ? err.message : '保存角色档案失败')
  } finally {
    submitting.value = false
  }
}

const deleteGuard = ref<DeleteGuardState>({
  roleId: 0,
  requiresCountdown: false,
  remainingSeconds: 0,
  canConfirm: false,
})

let countdownTimer: number | null = null

function clearCountdownTimer() {
  if (countdownTimer !== null) {
    window.clearInterval(countdownTimer)
    countdownTimer = null
  }
}

watch(
  [() => props.deleteOpen, () => props.deletingRole?.id],
  ([isOpen, roleId]) => {
    clearCountdownTimer()
    const role = props.deletingRole
    if (!isOpen || !roleId || !role) return
    deleteGuard.value = createDeleteGuardState(role)
    if (deleteGuard.value.requiresCountdown) {
      countdownTimer = window.setInterval(() => {
        deleteGuard.value = tickDeleteGuardState(deleteGuard.value)
        if (deleteGuard.value.canConfirm) {
          clearCountdownTimer()
        }
      }, 1000)
    }
  }
)

onUnmounted(clearCountdownTimer)

const deleteButtonLabel = computed(() => formatDeleteConfirmButtonText(deleteGuard.value))

async function confirmDelete() {
  if (!props.deletingRole || !deleteGuard.value.canConfirm) return
  deleting.value = true
  try {
    await removeRoleProfile(props.deletingRole.id)
    emit('update:deleteOpen', false)
  } catch (err) {
    message.error(err instanceof Error ? err.message : '删除角色档案失败')
  } finally {
    deleting.value = false
  }
}
</script>

<template>
  <a-modal
    :open="props.open"
    :title="form.id ? `编辑角色档案 · ${form.nickname}` : '新建本地角色档案'"
    ok-text="保存角色档案"
    cancel-text="取消"
    :confirm-loading="submitting"
    :width="540"
    @ok="handleSubmit"
    @cancel="emit('update:open', false)"
  >
    <a-alert
      type="info"
      show-icon
      :message="`本地免登录角色档案：运行引擎绑定信息独立保存，不影响角色的九大玩法期望配置；新建角色自动初始化全部 ${schemaFieldCount} 项默认配置（修订号 #v1）。`"
      style="margin-bottom: 16px"
    />

    <a-form layout="vertical">
      <a-row :gutter="12">
        <a-col :span="14">
          <a-form-item label="角色展示名称" required>
            <a-input v-model:value="form.nickname" placeholder="例如：深海开拓者_一号" />
          </a-form-item>
        </a-col>
        <a-col :span="10">
          <a-form-item label="所属区服">
            <a-input v-model:value="form.serverName" placeholder="例如：110服" />
          </a-form-item>
        </a-col>
      </a-row>

      <a-row :gutter="12">
        <a-col :span="10">
          <a-form-item label="渠道标识" required>
            <a-auto-complete
              v-model:value="form.channel"
              :options="channelOptions"
              placeholder="微信小游戏"
            />
          </a-form-item>
        </a-col>
        <a-col :span="8">
          <a-form-item label="本地档案代号（可选）">
            <a-input v-model:value="form.accountCode" placeholder="自动生成" />
          </a-form-item>
        </a-col>
        <a-col :span="6">
          <a-form-item label="排序权重">
            <a-input-number
              v-model:value="form.sortOrder"
              style="width: 100%"
              placeholder="末尾追加"
            />
          </a-form-item>
        </a-col>
      </a-row>

      <a-form-item label="运行引擎绑定（独立于玩法期望配置）">
        <a-radio-group
          v-model:value="form.engineType"
          style="display: flex; flex-direction: column; gap: 10px"
        >
          <a-radio value="mock">
            <strong>内置模拟运行（演示模式）</strong>
            <div style="font-size: 12px; color: #64748b; margin-left: 24px">
              确定性驱动全量 25 类状态卡片与事件流；未开发真实脚本模块标注「尚未实现（当前为模拟数据）」。
            </div>
          </a-radio>
          <a-radio value="wechat_vision">
            <strong>真实执行引擎（本机视觉自动化）</strong>
            <div style="font-size: 12px; color: #64748b; margin-left: 24px">
              操作本机游戏窗口执行已实现模块；未落地模块保留卡片展示「尚未实现」空态，绝不混入模拟数据。
            </div>
          </a-radio>
        </a-radio-group>
      </a-form-item>

      <a-row v-if="form.engineType === 'wechat_vision'" :gutter="12">
        <a-col :span="14">
          <a-form-item label="本机窗口定位标识（可选）">
            <a-input v-model:value="form.windowTitle" placeholder="WeChat.app · 疯狂水世界" />
          </a-form-item>
        </a-col>
        <a-col :span="10">
          <a-form-item label="窗口备注（可选）">
            <a-input v-model:value="form.note" placeholder="例如：副屏左上" />
          </a-form-item>
        </a-col>
      </a-row>
    </a-form>
  </a-modal>

  <a-modal
    :open="props.deleteOpen"
    :title="
      deleteGuard.requiresCountdown
        ? '删除运行中角色档案（20 秒安全倒计时保护）'
        : '确认删除本地角色档案'
    "
    :width="470"
    @cancel="emit('update:deleteOpen', false)"
  >
    <p style="margin-bottom: 12px">
      即将彻底删除本地角色档案
      <strong>
        「{{ props.deletingRole?.nickname }}
        <template v-if="props.deletingRole?.serverName">
          ({{ props.deletingRole?.serverName }})
        </template>」
      </strong>。
    </p>
    <a-alert
      :type="deleteGuard.requiresCountdown ? 'error' : 'warning'"
      show-icon
      :message="
        deleteGuard.requiresCountdown
          ? `该角色当前处于运行/待命态，须等待 ${deleteGuard.remainingSeconds} 秒安全倒计时结束后方可提交；系统将先同步停止执行引擎，再一并清理全部关联记录。`
          : '确认后将一并清理该角色的期望配置（含历史修订）、运行快照、事件历史与兑换台账，不会留下残留数据。'
      "
    />
    <template #footer>
      <a-button @click="emit('update:deleteOpen', false)">取消</a-button>
      <a-button
        type="primary"
        danger
        :loading="deleting"
        :disabled="!deleteGuard.canConfirm"
        @click="confirmDelete"
      >
        {{ deleteButtonLabel }}
      </a-button>
    </template>
  </a-modal>
</template>
