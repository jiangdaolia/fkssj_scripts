<script setup lang="ts">
import { reactive, watch, ref, onUnmounted } from 'vue'
import type { EngineType, RoleProfile } from '../types/console'
import { createOrUpdateRole, deleteRoleProfile } from '../state/consoleStore'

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

const form = reactive({
  id: undefined as number | undefined,
  nickname: '',
  accountCode: '',
  channel: '微信小游戏' as '微信小游戏' | '抖音小游戏' | '本地自定义窗口',
  serverName: '110服',
  engineType: 'mock' as EngineType,
  windowTitle: 'WeChat.app · 疯狂水世界',
})

watch(
  () => props.open,
  (isOpen) => {
    if (!isOpen) return
    if (props.editingRole) {
      form.id = props.editingRole.id
      form.nickname = props.editingRole.nickname
      form.accountCode = props.editingRole.accountCode
      form.channel = props.editingRole.channel
      form.serverName = props.editingRole.serverName
      form.engineType = props.editingRole.engineBinding.engineType
      form.windowTitle = props.editingRole.engineBinding.windowTitle || 'WeChat.app · 疯狂水世界'
    } else {
      form.id = undefined
      form.nickname = ''
      form.accountCode = ''
      form.channel = '微信小游戏'
      form.serverName = '112服'
      form.engineType = 'mock'
      form.windowTitle = 'WeChat.app · 疯狂水世界'
    }
  }
)

function handleSubmit() {
  createOrUpdateRole({
    id: form.id,
    nickname: form.nickname || '深海新船长',
    accountCode: form.accountCode || `local_${Date.now().toString().slice(-4)}`,
    channel: form.channel,
    serverName: form.serverName || '112服',
    engineType: form.engineType,
    windowTitle: form.engineType === 'wechat_vision' ? form.windowTitle : undefined,
  })
  emit('update:open', false)
}

const countdown = ref(20)
let timer: number | null = null

function clearTimer() {
  if (timer !== null) {
    window.clearInterval(timer)
    timer = null
  }
}

watch(
  () => props.deleteOpen,
  (isOpen) => {
    clearTimer()
    if (isOpen) {
      countdown.value = 20
      timer = window.setInterval(() => {
        if (countdown.value > 0) {
          countdown.value -= 1
        } else {
          clearTimer()
        }
      }, 1000)
    }
  }
)

onUnmounted(clearTimer)

async function confirmDelete() {
  if (!props.deletingRole) return
  await deleteRoleProfile(props.deletingRole.id)
  emit('update:deleteOpen', false)
}
</script>

<template>
  <a-modal
    :open="props.open"
    :title="form.id ? `编辑本地角色档案 · ${form.nickname}` : '新建本地角色档案（免外部扫码鉴权）'"
    ok-text="保存角色档案"
    cancel-text="取消"
    :width="520"
    @ok="handleSubmit"
    @cancel="emit('update:open', false)"
  >
    <a-alert
      type="info"
      show-icon
      message="本地自包含档案：无需商业配额或第三方账号登录；执行引擎绑定元数据（engine_binding）独立存储于期望配置树之外，分享配置时绝不外泄。"
      style="margin-bottom: 16px"
    />

    <a-form layout="vertical">
      <a-row :gutter="12">
        <a-col :span="14">
          <a-form-item label="角色展示名称 (nickname)" required>
            <a-input v-model:value="form.nickname" placeholder="例如：深海开拓者_二号" />
          </a-form-item>
        </a-col>
        <a-col :span="10">
          <a-form-item label="所属区服 (serverName)" required>
            <a-input v-model:value="form.serverName" placeholder="例如：112服" />
          </a-form-item>
        </a-col>
      </a-row>

      <a-row :gutter="12">
        <a-col :span="12">
          <a-form-item label="渠道标识 (纯本地标签)">
            <a-select v-model:value="form.channel">
              <a-select-option value="微信小游戏">微信小游戏</a-select-option>
              <a-select-option value="抖音小游戏">抖音小游戏</a-select-option>
              <a-select-option value="本地自定义窗口">本地自定义窗口</a-select-option>
            </a-select>
          </a-form-item>
        </a-col>
        <a-col :span="12">
          <a-form-item label="本地档案代号">
            <a-input v-model:value="form.accountCode" placeholder="例如：local_profile_05" />
          </a-form-item>
        </a-col>
      </a-row>

      <a-form-item label="执行引擎绑定 (engine_binding · 外置于期望配置树)">
        <a-radio-group v-model:value="form.engineType" style="display: flex; flex-direction: column; gap: 8px">
          <a-radio value="mock">
            <strong>内置 MockEngine（确定性模拟运行器）</strong>
            <div style="font-size: 12px; color: #64748b; margin-left: 24px">
              全量驱动 25 类状态卡、9 世界子面板与 4 频道聊天，标识为「Mock 演示」。
            </div>
          </a-radio>
          <a-radio value="wechat_vision">
            <strong>WeChatVisionEngine（macOS 微信小游戏视觉引擎）</strong>
            <div style="font-size: 12px; color: #64748b; margin-left: 24px">
              基地日常/免费福利显示「已接入真实引擎」，未实现玩法严格显示「待接入执行」且零 Mock 数据混入。
            </div>
          </a-radio>
        </a-radio-group>
      </a-form-item>

      <a-form-item v-if="form.engineType === 'wechat_vision'" label="目标游戏窗口标识">
        <a-input v-model:value="form.windowTitle" placeholder="WeChat.app · 疯狂水世界" />
      </a-form-item>
    </a-form>
  </a-modal>

  <a-modal
    :open="props.deleteOpen"
    title="安全删除角色档案（20 秒保护确认）"
    :width="460"
    @cancel="emit('update:deleteOpen', false)"
  >
    <p style="margin-bottom: 10px">
      即将彻底删除本地角色档案
      <strong>「{{ props.deletingRole?.nickname }} ({{ props.deletingRole?.serverName }})」</strong>。
    </p>
    <a-alert
      type="warning"
      show-icon
      message="若该角色处于运行中，确认删除时将先同步停机，再在单次事务中级联清除期望配置（含 20 版历史修订）、运行快照、事件历史与兑换台账。"
    />
    <template #footer>
      <a-button v-if="countdown > 0" size="small" type="link" @click="countdown = 0">
        跳过倒计时 (原型验收快捷)
      </a-button>
      <a-button @click="emit('update:deleteOpen', false)">取消</a-button>
      <a-button type="primary" danger :disabled="countdown > 0" @click="confirmDelete">
        {{ countdown > 0 ? `确认级联删除 (${countdown}s)` : '确认级联删除' }}
      </a-button>
    </template>
  </a-modal>
</template>
