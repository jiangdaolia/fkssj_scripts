<script setup lang="ts">
import { ref } from 'vue'
import { message } from 'ant-design-vue'
import { consoleStore } from '../state/consoleStore'

const props = defineProps<{
  open: boolean
}>()

const emit = defineEmits<{
  (e: 'update:open', val: boolean): void
}>()

const newCode = ref('')
const newNote = ref('')

function addRedeemCode() {
  const code = newCode.value.trim()
  if (!code) return
  const dup = consoleStore.redeemCodes.find((c) => c.code.toLowerCase() === code.toLowerCase())
  if (dup) {
    message.warning(`游戏兑换码 ${dup.code} 已存在于全局池中（大小写不敏感去重）`)
    return
  }
  const isExpiredSim = code.toUpperCase().startsWith('EXPIRED_')
  const ledger: Record<number, 'pending' | 'redeemed' | 'skipped_expired' | 'failed'> = {}
  for (const r of consoleStore.roles) {
    ledger[r.id] = isExpiredSim ? 'skipped_expired' : r.isStarted ? 'redeemed' : 'pending'
  }
  consoleStore.redeemCodes.unshift({
    code,
    note: newNote.value.trim() || (isExpiredSim ? '触发全局过期熔断模拟' : '本地录入官方礼包口令'),
    status: isExpiredSim ? 'expired' : 'active',
    createdAt: new Date().toLocaleTimeString('zh-CN', { hour12: false }),
    ledger,
  })
  newCode.value = ''
  newNote.value = ''
  if (isExpiredSim) {
    message.warning(`口令 ${code} 返回「已过期」，已触发全局过期熔断并跳过其余角色无效点击`)
  } else {
    message.success(`已登记游戏兑换码 ${code}，开启自动兑换的运行中角色已入账`)
  }
}

function reactivateCode(code: string) {
  const target = consoleStore.redeemCodes.find((c) => c.code === code)
  if (!target) return
  target.status = 'active'
  for (const r of consoleStore.roles) {
    if (target.ledger[r.id] === 'skipped_expired' || target.ledger[r.id] === 'failed') {
      target.ledger[r.id] = 'pending'
    }
  }
  message.success(`已重新激活 ${code} 并将未兑角色重置为待领取 (pending)`)
}
</script>

<template>
  <a-modal
    :open="props.open"
    title="全局游戏兑换码池与分角色核销台账"
    :width="720"
    :footer="null"
    @cancel="emit('update:open', false)"
  >
    <a-alert
      type="info"
      show-icon
      message="游戏官方发放的礼包口令在此统一登记（非商业充值卡密）。输入以 EXPIRED_ 开头的口令可现场演示「单角色探知过期 → 全局熔断跳过其余角色」。"
      style="margin-bottom: 14px"
    />

    <div style="display: flex; gap: 8px; margin-bottom: 16px; flex-wrap: wrap">
      <a-input
        v-model:value="newCode"
        placeholder="输入游戏礼包兑换码（如 WATER666 或 EXPIRED_TEST）"
        style="flex: 1; min-width: 220px"
        @press-enter="addRedeemCode"
      />
      <a-input
        v-model:value="newNote"
        placeholder="可选备注（如：周末直播礼包）"
        style="width: 210px"
        @press-enter="addRedeemCode"
      />
      <a-button type="primary" @click="addRedeemCode">登记并下发</a-button>
    </div>

    <div style="display: flex; flex-direction: column; gap: 10px; max-height: 420px; overflow-y: auto">
      <div
        v-for="entry in consoleStore.redeemCodes"
        :key="entry.code"
        style="border: 1px solid #d3e3ed; border-radius: 10px; padding: 10px 14px; background: #f9fcfe"
      >
        <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px">
          <div>
            <strong style="font-family: monospace; font-size: 14.5px; color: #263d4b">
              {{ entry.code }}
            </strong>
            <a-tag :color="entry.status === 'active' ? 'green' : 'red'" style="margin-left: 8px">
              {{ entry.status === 'active' ? '有效待兑' : '全局已过期熔断' }}
            </a-tag>
            <span style="font-size: 12px; color: #64748b">{{ entry.note }} · {{ entry.createdAt }}</span>
          </div>
          <a-button
            v-if="entry.status === 'expired'"
            size="small"
            @click="reactivateCode(entry.code)"
          >
            人工重新激活
          </a-button>
        </div>

        <div style="display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px">
          <span
            v-for="role in consoleStore.roles"
            :key="role.id"
            style="font-size: 12px; padding: 2px 8px; border-radius: 6px; background: #eef4f8; color: #334e68"
          >
            {{ role.nickname }}：
            <b v-if="entry.ledger[role.id] === 'redeemed'" style="color: #15803d">已兑换</b>
            <b v-else-if="entry.ledger[role.id] === 'skipped_expired'" style="color: #b91c1c">过期跳过</b>
            <b v-else style="color: #0369a1">待领取</b>
          </span>
        </div>
      </div>
    </div>
  </a-modal>
</template>
