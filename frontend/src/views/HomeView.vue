<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import BatchQueueBar from '../components/BatchQueueBar.vue'
import ConfigShareModal from '../components/config/ConfigShareModal.vue'
import {
  canPauseRole,
  canResumeRole,
  deriveRoleStatusPresentation,
  getStartupRemainingSeconds,
  getStaticSchemaOverview,
  isStartupGraceWaiting,
} from '../engine/roleProfileDomain'
import { formatHomeSchedulerBrief } from '../engine/schedulerOverviewDomain'
import {
  consoleStore,
  extendFastPollWindow,
  moveRoleOrder,
  pauseSingleRole,
  pollPlayerRecordsOnce,
  resumeSingleRole,
  startSingleRole,
  stopSingleRole,
  toggleRoleSelection,
} from '../stores/consoleStore'
import type { RoleProfile } from '../types/console'

const emit = defineEmits<{
  (e: 'create-role'): void
  (e: 'edit-role', role: RoleProfile): void
  (e: 'delete-role', role: RoleProfile): void
  (e: 'open-config', role: RoleProfile): void
  (e: 'open-redeem'): void
  (e: 'open-logs', role: RoleProfile): void
}>()

const batchShareOpen = ref(false)
const schemaFieldCount = getStaticSchemaOverview().fieldCount
const startupClockMs = ref(Date.now())
const effectiveNowMs = computed(() => startupClockMs.value + consoleStore.serverClockOffsetMs)
const roleCards = computed(() => consoleStore.roles.map((role) => ({
  role,
  status: deriveRoleStatusPresentation(role, effectiveNowMs.value),
  startupSeconds: getStartupRemainingSeconds(role, effectiveNowMs.value),
  startupGraceWaiting: isStartupGraceWaiting(role),
  schedulerBrief: formatHomeSchedulerBrief(role, effectiveNowMs.value),
})))

let startupTimer: ReturnType<typeof setTimeout> | undefined
let activeStartupDeadlines = new Map<number, number>()
const reconciledStartupDeadlines = new Set<string>()

function updateStartupClock() {
  clearTimeout(startupTimer)
  startupTimer = undefined
  startupClockMs.value = Date.now()
  const nowMs = effectiveNowMs.value
  const nextDeadlines = new Map<number, number>()
  let nextTickMs = 250
  let needsReconcile = false

  for (const role of consoleStore.roles) {
    const deadline = role.startupReadyAtMs
    if (deadline == null) continue
    if (getStartupRemainingSeconds(role, nowMs) !== null) {
      nextDeadlines.set(role.id, deadline)
      nextTickMs = Math.min(nextTickMs, deadline - nowMs)
    } else if (nowMs >= deadline && activeStartupDeadlines.get(role.id) === deadline) {
      const key = `${role.id}:${deadline}`
      if (!reconciledStartupDeadlines.has(key)) {
        reconciledStartupDeadlines.add(key)
        needsReconcile = true
      }
    }
  }
  activeStartupDeadlines = nextDeadlines
  if (nextDeadlines.size > 0) startupTimer = setTimeout(updateStartupClock, nextTickMs)
  if (needsReconcile) {
    extendFastPollWindow()
    void pollPlayerRecordsOnce(true)
  }
}

watch(
  [
    () => consoleStore.serverClockOffsetMs,
    () => consoleStore.roles.map(({ id, isStarted, runStatus, startupReadyAtMs, startupGraceWaiting }) =>
      [id, isStarted, runStatus, startupReadyAtMs, startupGraceWaiting]),
  ],
  updateStartupClock,
  { immediate: true }
)
onBeforeUnmount(() => clearTimeout(startupTimer))

function isBusy(id: number): boolean {
  return consoleStore.busyRoleIds.includes(id) || consoleStore.batchQueue.running
}

function isRoleSelected(id: number): boolean {
  return consoleStore.selectedRoleIds.includes(id)
}
</script>

<template>
  <main class="accounts-container">
    <BatchQueueBar
      @open-redeem="emit('open-redeem')"
      @open-batch-share="batchShareOpen = true"
    />
    <a-spin :spinning="consoleStore.loading">
      <div class="accounts-grid">
        <article
          v-for="({ role, status, startupSeconds, startupGraceWaiting, schedulerBrief }, idx) in roleCards"
          :key="role.id"
          class="role-card"
        >
          <div>
            <!-- 标题行：勾选框 + 展示名称 + 极简引擎绑定标识 + 所属区服 + 操作菜单 -->
            <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px">
              <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
                <a-checkbox
                  :checked="isRoleSelected(role.id)"
                  :disabled="consoleStore.batchQueue.running"
                  @change="(e: any) => toggleRoleSelection(role.id, Boolean(e?.target?.checked))"
                />
                <strong style="font-size: 16.5px; color: #263d4b">{{ role.nickname }}</strong>
                <span
                  class="ss-engine-badge"
                  :class="{ real: role.engineBinding.engineType === 'wechat_vision' }"
                  :title="status.engineCapabilityNote"
                >
                  {{ status.engineBadgeText }}
                </span>
              </div>

              <div style="display: flex; align-items: center; gap: 6px">
                <strong style="font-size: 13.5px; color: #263d4b">
                  {{ role.serverName || '未填区服' }}
                </strong>
                <a-dropdown trigger="click">
                  <button
                    type="button"
                    style="
                      border: none;
                      background: transparent;
                      cursor: pointer;
                      font-size: 18px;
                      color: #497b96;
                      padding: 0 4px;
                    "
                    title="角色档案操作菜单"
                  >
                    ⋮
                  </button>
                  <template #overlay>
                    <a-menu>
                      <a-menu-item @click="emit('edit-role', role)">
                        编辑角色档案与引擎绑定
                      </a-menu-item>
                      <a-menu-item :disabled="idx === 0" @click="moveRoleOrder(role.id, -1)">
                        卡片前移
                      </a-menu-item>
                      <a-menu-item
                        :disabled="idx === consoleStore.roles.length - 1"
                        @click="moveRoleOrder(role.id, 1)"
                      >
                        卡片后移
                      </a-menu-item>
                      <a-menu-divider />
                      <a-menu-item danger @click="emit('delete-role', role)">
                        {{
                          role.isStarted
                            ? '删除角色档案（运行中 20s 保护）'
                            : '删除角色档案'
                        }}
                      </a-menu-item>
                    </a-menu>
                  </template>
                </a-dropdown>
              </div>
            </div>

            <!-- 副标题：档案代号 · 渠道标识 · 运行状态 -->
            <div
              style="
                font-size: 12.5px;
                color: #6c8190;
                margin-top: 4px;
                display: flex;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 6px;
              "
            >
              <span>
                角色档案: {{ role.accountCode }} · {{ role.channel }} · 权重 #{{ role.sortOrder }}
              </span>
              <span
                :style="{
                  color: status.statusColor,
                  fontWeight: 500,
                }"
              >
                {{ status.statusText }}
              </span>
            </div>

            <div
              v-if="startupSeconds !== null || startupGraceWaiting"
              style="
                font-size: 12px;
                color: #0369a1;
                background: #f0f9ff;
                border: 1px solid #bae6fd;
                border-radius: 6px;
                padding: 4px 8px;
                margin-top: 6px;
              "
            >
              {{
                startupSeconds !== null
                  ? '请松开键鼠，无需手动切窗或移入鼠标，缓冲结束后将自动接管。'
                  : '检测到键鼠活动，请松开键鼠，无需手动切窗或移入鼠标，静默 3 秒后将自动接管。'
              }}
            </div>

            <!-- 3 列 15 项角色卡片摘要栅格（1:1 对应参考站首页卡片结构） -->
            <div class="role-stats-grid">
              <div class="role-stat-cell">
                等级：<strong>{{ role.roleCard.level }}</strong>
              </div>
              <div class="role-stat-cell">
                战力：<strong>{{ role.roleCard.powerText }}</strong>
              </div>
              <div class="role-stat-cell">
                钻石：<strong>{{ role.roleCard.diamondText }}</strong>
              </div>

              <div class="role-stat-cell">
                金币：<strong>{{ role.roleCard.goldText }}</strong>
              </div>
              <div class="role-stat-cell">
                联盟：<strong>{{ role.roleCard.guildName }}</strong>
              </div>
              <div class="role-stat-cell">
                竞技场排名：<strong>{{ role.roleCard.arenaRank }}</strong>
              </div>

              <div class="role-stat-cell">
                积分赛排名：<strong>{{ role.roleCard.leagueRankText }}</strong>
              </div>
              <div class="role-stat-cell">
                积分赛积分：<strong>{{ role.roleCard.leagueScoreText }}</strong>
              </div>
              <div class="role-stat-cell">
                段位：<strong>{{ role.roleCard.leagueDanText }}</strong>
              </div>

              <div class="role-stat-cell">
                贸易港口：<strong>{{ role.roleCard.cargoRemainingText }}</strong>
              </div>
              <div class="role-stat-cell">
                世界BOSS：<strong>{{ role.roleCard.worldBossText }}</strong>
              </div>
              <div class="role-stat-cell">
                联盟互助：<strong>{{ role.roleCard.guildAidTimes }}</strong>
              </div>

              <div class="role-stat-cell">
                联盟募兵：<strong>{{ role.roleCard.guildOrderTimes }}</strong>
              </div>
              <div class="role-stat-cell">
                当前赛季：<strong>{{ role.roleCard.season }}</strong>
              </div>
              <div class="role-stat-cell">
                赛季状态：<strong>{{ role.roleCard.seasonRemainingText }}</strong>
              </div>
            </div>

            <div style="font-size: 12.5px; color: #4f6677; margin-bottom: 4px">
              硅矿与窗口：<strong style="font-weight: 500; color: #263d4b">
                {{
                  role.engineBinding.windowTitle
                    ? `${role.engineBinding.windowTitle}`
                    : role.roleCard.chipMineText
                }}
              </strong>
            </div>
            <div
              v-if="schedulerBrief.visible"
              class="role-scheduler-brief"
              :class="[`tone-${schedulerBrief.tone}`, { 'is-last-known': schedulerBrief.isLastKnown }]"
            >
              调度摘要：<strong class="role-scheduler-brief-text">{{ schedulerBrief.text }}</strong>
            </div>
            <div style="display: flex; justify-content: space-between; font-size: 12px; color: #7c909e">
              <span>期望配置修订 #v{{ role.configRevision }}（{{ schemaFieldCount }} 项已就绪）</span>
              <span>快照同步：{{ role.roleCard.updatedAtText }}</span>
            </div>
          </div>

          <!-- 底部操作栏（含活跃角色暂停/继续联动） -->
          <div class="role-actions-bar">
            <span
              class="status-dot"
              :class="status.dotClass"
              :title="status.statusText"
            />
            <button
              type="button"
              class="ss-btn-action ss-btn-start"
              :disabled="role.isStarted || isBusy(role.id)"
              @click="startSingleRole(role.id)"
            >
              {{
                startupSeconds !== null
                  ? `启动中 (${startupSeconds}s)`
                  : startupGraceWaiting
                    ? '等待撤手'
                    : '启 动'
              }}
            </button>
            <button
              v-if="canResumeRole(role)"
              type="button"
              class="ss-btn-action ss-btn-resume"
              :disabled="isBusy(role.id)"
              @click="resumeSingleRole(role.id)"
            >
              继 续
            </button>
            <button
              v-else-if="canPauseRole(role, effectiveNowMs)"
              type="button"
              class="ss-btn-action ss-btn-pause"
              :disabled="isBusy(role.id)"
              @click="pauseSingleRole(role.id)"
            >
              暂 停
            </button>
            <button
              type="button"
              class="ss-btn-action ss-btn-danger"
              :disabled="!role.isStarted || isBusy(role.id)"
              @click="stopSingleRole(role.id)"
            >
              停 止
            </button>
            <button
              type="button"
              class="ss-btn-action ss-btn-primary"
              @click="emit('open-logs', role)"
            >
              查看日志
            </button>
            <button
              type="button"
              class="ss-btn-action ss-btn-primary"
              @click="emit('open-config', role)"
            >
              修改配置
            </button>
          </div>
        </article>

        <!-- 虚线新建本地角色档案卡片 -->
        <div class="role-add-card" role="button" tabindex="0" @click="emit('create-role')">
          <div style="font-size: 40px; line-height: 1; font-weight: 300">+</div>
          <div style="font-size: 16px; font-weight: 500">添加本地角色档案</div>
          <div style="font-size: 12px; opacity: 0.8">
            免注册登录 · 自动初始化 {{ schemaFieldCount }} 项默认期望配置
          </div>
        </div>
      </div>
    </a-spin>

    <ConfigShareModal
      v-model:open="batchShareOpen"
      mode="batch-only"
      :initial-target-ids="consoleStore.selectedRoleIds"
    />
  </main>
</template>

<style scoped>
.role-scheduler-brief {
  font-size: 12px;
  color: #4f6677;
  margin-bottom: 5px;
  padding: 3px 8px;
  border-radius: 6px;
  background: #f3f8fc;
  border: 1px solid #d9e9f3;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.role-scheduler-brief-text {
  font-weight: 500;
  color: #1f567c;
}

.role-scheduler-brief.tone-cooling {
  background: #edfafe;
  border-color: #c5eaf2;
}

.role-scheduler-brief.tone-cooling .role-scheduler-brief-text {
  color: #0e6977;
}

.role-scheduler-brief.tone-paused {
  background: #fff8ed;
  border-color: #f5d8b3;
}

.role-scheduler-brief.tone-paused .role-scheduler-brief-text {
  color: #b45309;
}

.role-scheduler-brief.tone-degraded {
  background: #fff3f3;
  border-color: #f5c2c2;
}

.role-scheduler-brief.tone-degraded .role-scheduler-brief-text {
  color: #b91c1c;
}

.role-scheduler-brief.tone-muted,
.role-scheduler-brief.is-last-known {
  background: #f5f7f9;
  border-color: #dfe6ec;
  color: #6c8190;
}

.role-scheduler-brief.tone-muted .role-scheduler-brief-text,
.role-scheduler-brief.is-last-known .role-scheduler-brief-text {
  color: #536878;
}
</style>
