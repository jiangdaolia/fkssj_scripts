<script setup lang="ts">
import { ref, computed } from 'vue'
import type { RoleProfile } from '../types/console'
import {
  consoleStore,
  moveRoleOrder,
  openConfigForRole,
  openLogsForRole,
  runBatchQueue,
  startSingleRole,
  stopSingleRole,
} from '../state/consoleStore'
import BatchQueueBar from './BatchQueueBar.vue'
import CapabilityBadge from './CapabilityBadge.vue'

const emit = defineEmits<{
  (e: 'create-role'): void
  (e: 'edit-role', role: RoleProfile): void
  (e: 'delete-role', role: RoleProfile): void
  (e: 'open-redeem'): void
}>()

const batchPopoverOpen = ref(false)

const statsOverview = computed(() => {
  const total = consoleStore.roles.length
  const running = consoleStore.roles.filter((r) => r.runStatus === 'running').length
  const resting = consoleStore.roles.filter((r) => r.runStatus === 'resting').length
  const stopped = consoleStore.roles.filter((r) => !r.isStarted).length
  return { total, running, resting, stopped }
})

function statusDotClass(role: RoleProfile): string {
  if (role.runStatus === 'starting' || role.runStatus === 'stopping') return 'syncing'
  if (role.runStatus === 'running') return 'running'
  if (role.runStatus === 'resting') return 'resting'
  return 'stopped'
}

function statusLabel(role: RoleProfile): string {
  if (role.runStatus === 'starting') return '启动同步中...'
  if (role.runStatus === 'stopping') return '停止收尾中...'
  if (role.runStatus === 'running') return '托管运行中'
  if (role.runStatus === 'resting') return '托管休息中'
  return '已停止 · 离线快照保留'
}

function triggerBatch(action: 'start' | 'stop' | 'restart', subsetIds?: number[]) {
  batchPopoverOpen.value = false
  runBatchQueue(action, subsetIds)
}

function toggleCheckedRole(id: number, checked: boolean) {
  if (checked) {
    if (!consoleStore.checkedRoleIds.includes(id)) consoleStore.checkedRoleIds.push(id)
  } else {
    consoleStore.checkedRoleIds = consoleStore.checkedRoleIds.filter((x) => x !== id)
  }
}
</script>

<template>
  <div class="accounts-container">
    <!-- Top Serial Cancellable Batch Queue Progress Bar -->
    <BatchQueueBar />

    <!-- Variant C Exclusive: High-Density Multi-Role Command Table -->
    <div v-if="consoleStore.variant === 'C'" class="vc-command-deck">
      <div class="vc-deck-toolbar">
        <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap">
          <strong style="font-size: 15px; color: #1e4b6e">总控调度台</strong>
          <span class="ss-stat-chip">总档案 <b>{{ statsOverview.total }}</b></span>
          <span class="ss-stat-chip green">运行中 <b>{{ statsOverview.running }}</b></span>
          <span class="ss-stat-chip amber">托管休息 <b>{{ statsOverview.resting }}</b></span>
          <span class="ss-stat-chip">已停止 <b>{{ statsOverview.stopped }}</b></span>
        </div>
        <div style="display: flex; gap: 8px; flex-wrap: wrap">
          <a-button
            size="small"
            type="primary"
            :disabled="consoleStore.checkedRoleIds.length === 0"
            @click="triggerBatch('start', consoleStore.checkedRoleIds)"
          >
            批量启动所选 ({{ consoleStore.checkedRoleIds.length }})
          </a-button>
          <a-button
            size="small"
            danger
            :disabled="consoleStore.checkedRoleIds.length === 0"
            @click="triggerBatch('stop', consoleStore.checkedRoleIds)"
          >
            批量停止所选 ({{ consoleStore.checkedRoleIds.length }})
          </a-button>
          <a-button
            size="small"
            :disabled="consoleStore.checkedRoleIds.length === 0"
            @click="triggerBatch('restart', consoleStore.checkedRoleIds)"
          >
            停止再启动所选
          </a-button>
          <a-button size="small" @click="emit('open-redeem')">游戏兑换码池</a-button>
          <a-button size="small" type="dashed" @click="emit('create-role')">+ 新建本地角色</a-button>
        </div>
      </div>

      <div style="overflow-x: auto">
        <table class="vc-table">
          <thead>
            <tr>
              <th style="width: 38px">
                <a-checkbox
                  :checked="consoleStore.checkedRoleIds.length === consoleStore.roles.length"
                  @change="(e: any) => (consoleStore.checkedRoleIds = e.target.checked ? consoleStore.roles.map((r) => r.id) : [])"
                />
              </th>
              <th>角色档案 / 区服</th>
              <th>执行引擎绑定</th>
              <th>运行态</th>
              <th>等级 / 战力 / 钻石</th>
              <th>日常关键进度</th>
              <th style="text-align: right">单角色控制</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="role in consoleStore.roles" :key="role.id">
              <td>
                <a-checkbox
                  :checked="consoleStore.checkedRoleIds.includes(role.id)"
                  @change="(e: any) => toggleCheckedRole(role.id, e.target.checked)"
                />
              </td>
              <td>
                <strong>{{ role.nickname }}</strong>
                <span style="font-size: 12px; color: #64748b; margin-left: 6px">
                  {{ role.serverName }} · {{ role.channel }}
                </span>
              </td>
              <td>
                <CapabilityBadge
                  :status="role.engineBinding.engineType === 'wechat_vision' ? 'connected' : 'mock'"
                  :custom-label="role.engineBinding.engineType === 'wechat_vision' ? 'WeChat 视觉引擎' : 'MockEngine 模拟'"
                  compact
                />
              </td>
              <td>
                <span style="display: inline-flex; align-items: center; gap: 6px; font-size: 13px">
                  <span class="status-dot" :class="statusDotClass(role)" />
                  {{ statusLabel(role) }}
                </span>
              </td>
              <td style="font-size: 12.5px">
                Lv.{{ role.roleCard.level }} · <b>{{ role.roleCard.powerText }}</b> · 钻 {{ role.roleCard.diamondText }}
              </td>
              <td style="font-size: 12px; color: #497b96">
                货轮 {{ role.roleCard.cargoRemainingText }} · BOSS {{ role.roleCard.worldBossText }} · 互助 {{ role.roleCard.guildAidTimes }}
              </td>
              <td style="text-align: right">
                <div style="display: inline-flex; gap: 6px">
                  <a-button
                    size="small"
                    :disabled="role.isStarted || role.runStatus === 'starting'"
                    @click="startSingleRole(role.id)"
                  >
                    启动
                  </a-button>
                  <a-button
                    size="small"
                    danger
                    :disabled="!role.isStarted || role.runStatus === 'stopping'"
                    @click="stopSingleRole(role.id)"
                  >
                    停止
                  </a-button>
                  <a-button size="small" type="primary" ghost @click="openLogsForRole(role.id)">
                    查看日志
                  </a-button>
                  <a-button size="small" type="primary" @click="openConfigForRole(role.id)">
                    修改配置
                  </a-button>
                  <a-dropdown trigger="click">
                    <a-button size="small">⋮</a-button>
                    <template #overlay>
                      <a-menu>
                        <a-menu-item @click="emit('edit-role', role)">编辑角色与引擎绑定</a-menu-item>
                        <a-menu-item danger @click="emit('delete-role', role)">删除角色档案 (20s保护)</a-menu-item>
                      </a-menu>
                    </template>
                  </a-dropdown>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Variant A (1:1 Reference Card Grid) & Variant B (Detail Grid) -->
    <div v-else>
      <div class="accounts-grid">
        <div
          v-for="(role, idx) in consoleStore.roles"
          :key="role.id"
          class="role-card"
          :class="{ 'is-selected': role.id === consoleStore.selectedRoleId }"
        >
          <div>
            <!-- Card Title Row matching screenshot 01 -->
            <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px">
              <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
                <strong style="font-size: 16.5px; color: #263d4b">{{ role.nickname }}</strong>
                <CapabilityBadge
                  :status="role.engineBinding.engineType === 'wechat_vision' ? 'connected' : 'mock'"
                  :custom-label="role.engineBinding.engineType === 'wechat_vision' ? '真实视觉引擎' : 'Mock 模拟器'"
                  compact
                />
              </div>

              <div style="display: flex; align-items: center; gap: 6px">
                <strong style="font-size: 13.5px; color: #263d4b">{{ role.serverName }}</strong>
                <a-dropdown trigger="click">
                  <button
                    type="button"
                    style="border: none; background: transparent; cursor: pointer; font-size: 18px; color: #497b96; padding: 0 4px"
                    title="角色档案操作菜单"
                  >
                    ⋮
                  </button>
                  <template #overlay>
                    <a-menu>
                      <a-menu-item @click="emit('edit-role', role)">编辑档案与引擎绑定</a-menu-item>
                      <a-menu-item :disabled="idx === 0" @click="moveRoleOrder(role.id, -1)">卡片前移</a-menu-item>
                      <a-menu-item :disabled="idx === consoleStore.roles.length - 1" @click="moveRoleOrder(role.id, 1)">
                        卡片后移
                      </a-menu-item>
                      <a-menu-divider />
                      <a-menu-item danger @click="emit('delete-role', role)">
                        安全删除档案 (20s倒计时)
                      </a-menu-item>
                    </a-menu>
                  </template>
                </a-dropdown>
              </div>
            </div>

            <!-- Account & Channel Subtitle -->
            <div style="font-size: 12.5px; color: #6c8190; margin-top: 4px; display: flex; justify-content: space-between; flex-wrap: wrap">
              <span>角色档案: {{ role.accountCode }} · {{ role.channel }}</span>
              <span
                :style="{
                  color:
                    role.runStatus === 'resting'
                      ? '#b45309'
                      : role.runStatus === 'running'
                        ? '#15803d'
                        : '#64748b',
                  fontWeight: 500,
                }"
              >
                {{ statusLabel(role) }}
              </span>
            </div>

            <!-- 3-Column Stats Detail Grid matching screenshot 01 -->
            <div class="role-stats-grid">
              <div class="role-stat-cell">等级：<strong>{{ role.roleCard.level }}</strong></div>
              <div class="role-stat-cell">战力：<strong>{{ role.roleCard.powerText }}</strong></div>
              <div class="role-stat-cell">钻石：<strong>{{ role.roleCard.diamondText }}</strong></div>

              <div class="role-stat-cell">金币：<strong>{{ role.roleCard.goldText }}</strong></div>
              <div class="role-stat-cell">联盟：<strong>{{ role.roleCard.guildName }}</strong></div>
              <div class="role-stat-cell">竞技场排名：<strong>{{ role.roleCard.arenaRank }}</strong></div>

              <div class="role-stat-cell">积分赛排名：<strong>{{ role.roleCard.leagueRankText }}</strong></div>
              <div class="role-stat-cell">积分赛积分：<strong>{{ role.roleCard.leagueScoreText }}</strong></div>
              <div class="role-stat-cell">段位：<strong>{{ role.roleCard.leagueDanText }}</strong></div>

              <div class="role-stat-cell">搁浅货轮：<strong>{{ role.roleCard.cargoRemainingText }}</strong></div>
              <div class="role-stat-cell">世界BOSS：<strong>{{ role.roleCard.worldBossText }}</strong></div>
              <div class="role-stat-cell">联盟互助：<strong>{{ role.roleCard.guildAidTimes }}</strong></div>

              <div class="role-stat-cell">联盟募兵：<strong>{{ role.roleCard.guildOrderTimes }}</strong></div>
              <div class="role-stat-cell">当前赛季：<strong>{{ role.roleCard.season }}</strong></div>
              <div class="role-stat-cell">赛季状态：<strong>{{ role.roleCard.seasonRemainingText }}</strong></div>
            </div>

            <div style="font-size: 12.5px; color: #4f6677; margin-bottom: 4px">
              硅矿与说明：<strong style="font-weight: 500; color: #263d4b">{{ role.roleCard.chipMineText }}</strong>
            </div>
            <div style="display: flex; justify-content: space-between; font-size: 12px; color: #7c909e">
              <span>{{ role.syncHint || `配置修订 #v${role.configRevision}` }}</span>
              <span>快照同步：{{ role.roleCard.updatedAtText }}</span>
            </div>
          </div>

          <!-- 4-Button Action Grid matching screenshot 01 -->
          <div class="role-actions-bar">
            <span class="status-dot" :class="statusDotClass(role)" :title="statusLabel(role)" />
            <button
              type="button"
              class="ss-btn-action ss-btn-start"
              :disabled="role.isStarted || role.runStatus === 'starting'"
              @click="startSingleRole(role.id)"
            >
              启 动
            </button>
            <button
              type="button"
              class="ss-btn-action ss-btn-danger"
              :disabled="!role.isStarted || role.runStatus === 'stopping'"
              @click="stopSingleRole(role.id)"
            >
              停 止
            </button>
            <button
              type="button"
              class="ss-btn-action ss-btn-primary"
              @click="openLogsForRole(role.id)"
            >
              查看日志
            </button>
            <button
              type="button"
              class="ss-btn-action ss-btn-primary"
              @click="openConfigForRole(role.id)"
            >
              修改配置
            </button>
          </div>
        </div>

        <!-- Dashed Add Local Role Card matching screenshot 01 -->
        <div class="role-add-card" @click="emit('create-role')">
          <div style="font-size: 40px; line-height: 1; font-weight: 300">+</div>
          <div style="font-size: 16px; font-weight: 500">添加本地角色档案</div>
          <div style="font-size: 12px; opacity: 0.78">免外部扫码鉴权 · 支持绑定 Mock 或真实视觉引擎</div>
        </div>
      </div>

      <!-- Bottom-Left Floating Batch Menu matching screenshot 01 & 02 (commercial quota stripped) -->
      <div v-if="consoleStore.variant === 'A'" class="ss-fab-batch">
        <div v-if="batchPopoverOpen" class="ss-batch-popover">
          <button type="button" class="ss-batch-menu-item" @click="triggerBatch('restart')">
            <span style="color: #2f9e66">▶</span>
            <span>停止再启动全部</span>
          </button>
          <button type="button" class="ss-batch-menu-item" @click="triggerBatch('start')">
            <span style="color: #2f9e66">▶</span>
            <span>启动全部</span>
          </button>
          <button type="button" class="ss-batch-menu-item" @click="triggerBatch('stop')">
            <span style="color: #c95653">■</span>
            <span>停止全部</span>
          </button>
        </div>

        <button
          type="button"
          class="ss-fab-btn"
          title="队列式批量启停控制"
          @click="batchPopoverOpen = !batchPopoverOpen"
        >
          <span style="font-size: 13px">▶</span>
          <span>批量</span>
        </button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.vc-command-deck {
  background: #fcfeff;
  border: 1px solid var(--ss-border);
  border-radius: 16px;
  padding: 16px 18px;
  box-shadow: var(--ss-card-shadow);
}

.vc-deck-toolbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 14px;
}

.vc-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13.5px;
}

.vc-table th {
  text-align: left;
  padding: 9px 10px;
  background: #eef5fa;
  color: #497b96;
  font-weight: 600;
  border-bottom: 1px solid #d5e3ed;
}

.vc-table td {
  padding: 10px;
  border-bottom: 1px solid #edf2f7;
  vertical-align: middle;
}
</style>
