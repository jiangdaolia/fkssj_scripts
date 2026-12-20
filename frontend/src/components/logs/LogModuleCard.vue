<script setup lang="ts">
import { computed, ref } from 'vue'
import {
  deriveCardStatusTag,
  formatCountdownOrFrozen,
  normalizeCardAlert,
} from '../../engine/logDrawerDomain'
import type { DegradedCardTaskRef } from '../../engine/schedulerOverviewDomain'
import type {
  ChatChannel,
  EvtHistoryItem,
  ProjectedModuleCard,
  TablePayload,
} from '../../types/logDrawer'
import WorldOverviewSection from './WorldOverviewSection.vue'

const props = withDefaults(
  defineProps<{
    card: ProjectedModuleCard
    nowMs: number
    snapshotUpdatedAtMs: number
    online: boolean
    runStatus: string
    startupSeconds?: number | null
    startupGraceWaiting?: boolean
    yieldReason?: string | null
    stale?: boolean
    accountId?: number | null
    moduleEvents: EvtHistoryItem[]
    moduleEventCount: number
    degradedTasks?: DegradedCardTaskRef[]
    busyTaskTargetId?: string | null
  }>(),
  {
    startupGraceWaiting: false,
    degradedTasks: () => [],
    busyTaskTargetId: null,
  }
)

const emit = defineEmits<{
  (e: 'filter-module', moduleName: string): void
  (e: 'clear-degraded', payload: { taskId: string; displayName: string }): void
}>()

const activeChatChannel = ref<ChatChannel>('world')
const selectedPeerId = ref<string>('all')
const recentExpanded = ref(false)

const CHAT_CHANNEL_TABS: ReadonlyArray<{ key: ChatChannel; label: string }> = [
  { key: 'world', label: '世界' },
  { key: 'guild', label: '联盟' },
  { key: 'private', label: '私聊' },
  { key: 'system', label: '系统' },
]

function formatTs(ts?: number | null): string {
  if (!ts || !Number.isFinite(ts) || ts <= 0) return '--'
  return new Date(ts).toLocaleString('zh-CN', { hour12: false })
}

function formatCd(targetMs?: number | null): string {
  return formatCountdownOrFrozen({
    targetMs,
    nowMs: props.nowMs,
    snapshotUpdatedAtMs: props.snapshotUpdatedAtMs,
    online: props.online,
    runStatus: props.runStatus,
  }).text
}

function calcPct(current?: number, total?: number): number {
  const c = Number(current)
  const t = Number(total)
  if (!Number.isFinite(c) || !Number.isFinite(t) || t <= 0) return 0
  return Math.max(0, Math.min(100, Math.round((c / t) * 100)))
}

const overview = computed(() => props.card.layout?.overview ?? null)
const cardStatusTag = computed(() =>
  deriveCardStatusTag({
    isStaticUnimplemented: props.card.isStaticUnimplemented,
    online: props.online,
    runStatus: props.runStatus,
    startupSeconds: props.startupSeconds,
    startupGraceWaiting: props.startupGraceWaiting,
    yieldReason: props.yieldReason,
  })
)
const cardAlert = computed(() => normalizeCardAlert(props.card.layout?.alert ?? null))

const cardCapabilityTooltip = computed(() => {
  if (props.card.capability === 'connected') {
    return '真实执行引擎已接入该模块全部可见配置项'
  }
  if (props.card.capability === 'partial') {
    return '真实执行引擎已接入该模块部分配置项，其余子开关尚未实现'
  }
  if (props.card.capability === 'mock') {
    return '当前角色使用内置模拟运行，此卡片展示模拟快照数据'
  }
  return '真实执行引擎尚未接入该模块'
})

const allTables = computed<TablePayload[]>(() => {
  const out: TablePayload[] = []
  if (props.card.layout?.table) out.push(props.card.layout.table)
  if (Array.isArray(props.card.layout?.tables)) {
    out.push(...props.card.layout!.tables!)
  }
  return out
})

const filteredChatMessages = computed(() => {
  const list = props.card.chat?.messages ?? []
  return list.filter((m) => {
    if (m.channel !== activeChatChannel.value) return false
    if (
      activeChatChannel.value === 'private' &&
      selectedPeerId.value !== 'all' &&
      m.peerId !== selectedPeerId.value
    ) {
      return false
    }
    return true
  })
})

function countByChannel(ch: ChatChannel): number {
  return (props.card.chat?.messages ?? []).filter((m) => m.channel === ch).length
}
</script>

<template>
  <article
    class="evt-card"
    :class="{
      'is-unimplemented': props.card.isStaticUnimplemented,
      'is-offline': !props.online && !props.card.isStaticUnimplemented,
    }"
  >
    <!-- 卡片头部：拖拽手柄 + 模块标题 + 三态能力标识 + HeaderStats 胶囊 + 状态角标 -->
    <header class="ec-head">
      <div class="ec-head-left">
        <span class="ec-drag-handle" title="拖拽调整卡片顺序">⋮⋮</span>
        <strong class="ec-title">[{{ props.card.module }}]</strong>

        <span
          class="ec-cap-badge"
          :class="props.card.capability"
          :title="cardCapabilityTooltip"
        >
          {{ props.card.badgeText }}
        </span>

        <span
          v-if="
            !props.card.isStaticUnimplemented &&
            (props.card.module === '海商王' || props.card.module === '联盟商船') &&
            props.card.standaloneNote
          "
          class="ec-standalone-tag"
          :class="{ active: props.card.standaloneActive }"
        >
          {{ props.card.standaloneNote }}
        </span>

        <template
          v-if="
            !props.card.isStaticUnimplemented &&
            Array.isArray(props.card.layout?.headerStats)
          "
        >
          <span
            v-for="(chip, idx) in props.card.layout!.headerStats"
            :key="idx"
            class="ec-stat-chip"
            :class="chip.color || ''"
          >
            {{ chip.label }}: <b>{{ chip.value }}</b>
          </span>
        </template>
      </div>

      <div class="ec-head-right">
        <button
          v-if="props.moduleEventCount > 0"
          type="button"
          class="ec-filter-btn"
          title="在事件历史流中仅筛选该模块"
          @click="emit('filter-module', props.card.module)"
        >
          事件 {{ props.moduleEventCount }}
        </button>

        <a-tag :color="cardStatusTag.color">{{ cardStatusTag.label }}</a-tag>
      </div>
    </header>

    <!-- 真实引擎下未实现模块：静态展示「尚未实现」空态，严禁混入任何 MockEngine 模拟数据 -->
    <div v-if="props.card.isStaticUnimplemented" class="ec-unimplemented-empty">
      <div style="font-weight: 600; color: #3a5266; margin-bottom: 3px">尚未实现</div>
      <div>
        当前角色绑定真实执行引擎，<strong>{{ props.card.module }}</strong>
        模块自动化脚本尚未落地。卡片完整保留展示静态空态，不混入任何模拟运行数据。
      </div>
    </div>

    <template v-else>
      <!-- 局部降级 / 运行提示横幅 (layout.alert) -->
      <div v-if="cardAlert" class="ec-alert-wrap">
        <a-alert
          :type="cardAlert.type"
          :message="cardAlert.message"
          show-icon
          banner
          style="border-radius: 7px"
        />
        <div v-if="(props.degradedTasks || []).length > 0" class="ec-alert-actions">
          <button
            v-for="dt in props.degradedTasks"
            :key="dt.taskId"
            type="button"
            class="ec-clear-deg-btn"
            :disabled="props.busyTaskTargetId === dt.taskId"
            title="仅解除当前会话内该子任务的局部降级，不改动期望配置"
            @click="emit('clear-degraded', { taskId: dt.taskId, displayName: dt.displayName })"
          >
            解除降级 · {{ dt.displayName }}
          </button>
        </div>
      </div>

      <!-- 最新状态摘要行 -->
      <div v-if="props.card.latest" class="ec-latest-bar">
        <span class="ec-time">{{ formatTs(props.card.latest.ts || props.card.updatedAt) }}</span>
        <strong class="ec-latest-title">{{ props.card.latest.title }}</strong>
        <span v-if="props.card.latest.desc" class="ec-latest-desc">
          {{ props.card.latest.desc }}
        </span>
        <span
          v-for="(g, gIdx) in props.card.latest.gains || []"
          :key="gIdx"
          class="ec-gain-pill"
        >
          +{{ g.name }}×{{ g.count }}
        </span>
      </div>

      <!-- 世界 9 子面板 + 大地图画布接缝 -->
      <WorldOverviewSection
        v-if="props.card.module === '世界'"
        :world="props.card.world"
        :now-ms="props.nowMs"
        :snapshot-updated-at-ms="props.snapshotUpdatedAtMs"
        :online="props.online"
        :run-status="props.runStatus"
        :stale="props.stale"
        :account-id="props.accountId"
      />

      <!-- 四频道聊天增量面板（世界 / 联盟 / 私聊 / 系统） -->
      <div v-if="props.card.module === '聊天'" class="chat-panel">
        <div class="chat-tabs">
          <button
            v-for="tab in CHAT_CHANNEL_TABS"
            :key="tab.key"
            type="button"
            class="chat-tab"
            :class="{ active: activeChatChannel === tab.key }"
            @click="activeChatChannel = tab.key"
          >
            {{ tab.label }} ({{ countByChannel(tab.key) }})
          </button>

          <select
            v-if="activeChatChannel === 'private' && (props.card.chat?.peers?.length || 0) > 0"
            v-model="selectedPeerId"
            class="chat-peer-select"
          >
            <option value="all">全部私聊对象</option>
            <option
              v-for="peer in props.card.chat?.peers || []"
              :key="peer.id"
              :value="peer.id"
            >
              {{ peer.nickname }}
            </option>
          </select>
        </div>

        <div class="chat-msg-list">
          <div
            v-for="msg in filteredChatMessages.slice(-20)"
            :key="msg.id"
            class="chat-msg-row"
          >
            <span class="chat-msg-time">{{ formatTs(msg.timestamp) }}</span>
            <strong class="chat-msg-sender">{{ msg.sender?.nickname || '系统' }}:</strong>
            <span class="chat-msg-text">{{ msg.text }}</span>
          </div>
          <div v-if="filteredChatMessages.length === 0" class="ec-subtle-empty">
            当前频道暂无聊天记录
          </div>
        </div>
      </div>

      <!-- 专用 Overview 1：生产建筑队列与配方 (factory) -->
      <div v-if="overview?.kind === 'factory'" class="ov-factory-list">
        <div
          v-for="fac in overview.factories || []"
          :key="fac.id"
          class="ov-factory-box"
        >
          <div class="ov-fac-head">
            <div>
              <strong>{{ fac.name }}</strong>
              <span class="ov-sub-tag">Lv.{{ fac.level }}</span>
              <span v-if="fac.disabled" class="ov-sub-tag warn">常规冲上限已禁用（按需排产）</span>
            </div>
            <span class="ec-time">容量 {{ fac.queueCapacity }} 槽</span>
          </div>

          <div class="ov-fac-slots">
            <div
              v-for="(slot, sIdx) in fac.slots || []"
              :key="sIdx"
              class="ov-slot-cell"
              :class="{ empty: slot.empty }"
            >
              <template v-if="slot.empty">
                <span>{{ slot.state || '空闲' }}</span>
              </template>
              <template v-else>
                <div class="ov-slot-name">{{ slot.name }}</div>
                <div class="ov-slot-state">
                  {{ slot.state }}
                  <span v-if="slot.endsAt"> · {{ formatCd(slot.endsAt) }}</span>
                </div>
              </template>
            </div>
          </div>

          <div v-if="(fac.products || []).length > 0" class="ov-fac-products">
            <div v-for="prod in fac.products" :key="prod.id" class="ov-prod-row">
              <strong>{{ prod.name }}</strong>
              <span>库存 {{ prod.stock }} / 目标 {{ prod.target }}</span>
              <span
                v-for="(mat, mIdx) in prod.materials || []"
                :key="mIdx"
                class="ov-mat-chip"
              >
                耗材: {{ mat.name }}×{{ mat.count }}
              </span>
            </div>
          </div>
        </div>
      </div>

      <!-- 专用 Overview 2：居民订单 (resident) -->
      <div v-if="overview?.kind === 'resident'" class="ov-stack">
        <div
          v-for="ord in overview.orders || []"
          :key="ord.id"
          class="ov-order-card"
          :class="{ ready: ord.ready }"
        >
          <div class="ov-order-head">
            <strong>居民订单 #{{ ord.id }}</strong>
            <a-tag :color="ord.ready ? 'success' : 'default'">{{ ord.stateName }}</a-tag>
          </div>
          <div class="ov-order-reqs">
            <span v-for="(req, rIdx) in ord.requirements || []" :key="rIdx" class="ov-mat-chip">
              {{ req.name }}×{{ req.count }}
            </span>
            <span class="ec-time">奖励: 金币 +{{ ord.gold }} · 经验 +{{ ord.exp }}</span>
            <span v-if="ord.refreshAt" class="ec-time">刷新: {{ formatCd(ord.refreshAt) }}</span>
          </div>
          <div v-if="ord.reason" class="ov-order-reason">{{ ord.reason }}</div>
        </div>
      </div>

      <!-- 专用 Overview 3：贸易港口货轮 (cargo) -->
      <div v-if="overview?.kind === 'cargo'" class="ov-stack">
        <div v-for="ship in overview.ships || []" :key="ship.id" class="ov-order-card">
          <div class="ov-order-head">
            <strong>货轮 #{{ ship.id }} · {{ ship.stateName }}</strong>
            <span v-if="ship.arrivalAt" class="ec-time">
              船期: {{ formatCd(ship.arrivalAt) }}
            </span>
          </div>
          <div v-if="(ship.products || []).length > 0" class="ov-order-reqs">
            <span
              v-for="(p, pIdx) in ship.products || []"
              :key="pIdx"
              class="ov-mat-chip"
              :class="{ 'is-shortage': Boolean(p.isShortage) || p.color === 'red' || p.filled === false }"
            >
              {{ (Boolean(p.isShortage) || String(p.name || '').startsWith('缺:')) ? `${p.name}×${p.count}` : `货箱: ${p.name}×${p.count}` }}
            </span>
          </div>
        </div>
      </div>

      <!-- 专用 Overview 4：海商王跨港贸易 (trade) -->
      <div v-if="overview?.kind === 'trade'" class="ov-stack">
        <div v-if="overview.intel" class="ov-intel-bar">行情情报：{{ overview.intel }}</div>
        <div v-for="voy in overview.voyages || []" :key="voy.id" class="ov-order-card ready">
          <div class="ov-order-head">
            <strong>航次：{{ voy.fromName }} → {{ voy.toName }}</strong>
            <span v-if="voy.arrivalAt" class="ec-time">到港: {{ formatCd(voy.arrivalAt) }}</span>
          </div>
          <div v-if="(overview.purchases || []).length > 0" class="ov-order-reqs">
            <span v-for="pur in overview.purchases" :key="pur.id" class="ov-mat-chip">
              持仓: {{ pur.name }}×{{ pur.count }} (买入价 {{ pur.buyPrice }})
            </span>
          </div>
        </div>
      </div>

      <!-- 专用 Overview 5：联盟子板块 (guild) -->
      <div v-if="overview?.kind === 'guild'" class="ov-stack">
        <div v-for="sec in overview.sections || []" :key="sec.id" class="ov-order-card">
          <div class="ov-order-head">
            <strong>{{ sec.title }}</strong>
            <span v-if="sec.targetCity" class="ov-sub-tag">目标: {{ sec.targetCity }}</span>
          </div>
          <div class="ov-order-reason">
            <span v-if="sec.count !== undefined">进度 {{ sec.count }}/{{ sec.limit }} · </span>
            <span v-if="sec.helpCount !== undefined">互助 {{ sec.helpCount }}/{{ sec.helpLimit }} · </span>
            <span>{{ sec.status || sec.helpStatus || sec.claimStatus }}</span>
            <span v-if="sec.nextRefreshAt"> · 下次刷新 {{ formatCd(sec.nextRefreshAt) }}</span>
          </div>
        </div>
      </div>

      <!-- 专用 Overview 6：博物馆探宝 (museum) -->
      <div v-if="overview?.kind === 'museum'" class="ov-stack">
        <div class="ov-intel-bar">
          展馆容量 {{ overview.capacity }} · 人气 {{ overview.popularity }} · 待收门票 {{ overview.uncollectedRevenue }}
        </div>
        <div v-for="team in overview.teams || []" :key="team.id" class="ov-order-card">
          <div class="ov-order-head">
            <strong>{{ team.index }}号探宝小队 · {{ team.target }}</strong>
            <span v-if="team.endsAt" class="ec-time">返航: {{ formatCd(team.endsAt) }}</span>
          </div>
          <div class="ov-order-reqs">
            <span v-for="(h, hIdx) in team.heroes || []" :key="hIdx" class="ov-mat-chip">
              {{ h }}
            </span>
          </div>
        </div>
      </div>

      <!-- 专用 Overview 7：英雄概览 (hero) -->
      <div v-if="overview?.kind === 'hero'" class="ov-hero-grid">
        <div v-for="h in overview.heroes || []" :key="h.id" class="ov-hero-cell">
          <div style="display: flex; justify-content: space-between">
            <strong>{{ h.name }}</strong>
            <span class="ov-sub-tag">{{ h.careerName || '主力' }} · {{ h.star }}★</span>
          </div>
          <div class="ec-time" style="margin-top: 4px">
            Lv.{{ h.level }} · 战力 <b>{{ h.powerText || h.power }}</b>
          </div>
        </div>
      </div>

      <!-- 专用 Overview 8：主线闯关 (stage) -->
      <div v-if="overview?.kind === 'stage'" class="ov-intel-bar">
        当前驻守关卡：<b>{{ overview.currentStage }}</b> · 下一挑战关卡：<b>{{ overview.challengeStage }}</b>
      </div>

      <!-- 专用 Overview 9：福利今日汇总 (welfare) -->
      <div v-if="overview?.kind === 'welfare' && overview.todayTotals" class="ov-intel-bar">
        今日免费领奖汇总 ({{ overview.todayTotals.day }})：共 {{ overview.todayTotals.count }} 项
        <span
          v-for="(it, iIdx) in overview.todayTotals.items || []"
          :key="iIdx"
          class="ov-mat-chip"
          style="margin-left: 6px"
        >
          {{ it.name }}×{{ it.count }}
        </span>
      </div>

      <!-- 通用 KV 键值列表 -->
      <div v-if="(props.card.layout?.kvList || []).length > 0" class="ec-kv-list">
        <div
          v-for="(kv, kIdx) in props.card.layout!.kvList"
          :key="kIdx"
          class="ec-kv-row"
        >
          <span class="ec-kv-label">{{ kv.label }}</span>
          <span class="ec-kv-val">{{ kv.value }}</span>
        </div>
      </div>

      <!-- 通用统计网格 (statGrid，如钻石统计) -->
      <div v-if="(props.card.layout?.statGrid || []).length > 0" class="ec-stat-grid">
        <div
          v-for="(sg, sIdx) in props.card.layout!.statGrid"
          :key="sIdx"
          class="ec-stat-box"
        >
          <div class="ec-stat-label">{{ sg.label }}</div>
          <div class="ec-stat-val">{{ sg.value }}</div>
        </div>
      </div>

      <!-- 通用 Grid 与进度条/冻结感知倒计时 -->
      <div v-if="(props.card.layout?.grid?.items || []).length > 0" class="ec-grid">
        <div
          v-for="(gi, gIdx) in props.card.layout!.grid!.items"
          :key="gi.id || gIdx"
          class="ec-grid-cell"
        >
          <div class="ec-grid-top">
            <strong>{{ gi.label }}</strong>
            <span v-if="gi.badge" class="ov-sub-tag">{{ gi.badge }}</span>
          </div>
          <div v-if="gi.value !== undefined" class="ec-grid-val">{{ gi.value }}</div>
          <div v-if="gi.arrivalAt" class="ec-time" style="margin-top: 3px">
            剩余时间: <b>{{ formatCd(gi.arrivalAt) }}</b>
          </div>
          <div v-if="gi.progress" class="ec-prog-wrap">
            <div class="ec-prog-track">
              <div
                class="ec-prog-fill"
                :style="{ width: `${calcPct(gi.progress.current, gi.progress.total)}%` }"
              />
            </div>
            <span class="ec-prog-label">
              {{ gi.progress.label || '进度' }} {{ gi.progress.current }}/{{ gi.progress.total }}
            </span>
          </div>
        </div>
      </div>

      <!-- 通用排行列表 (rankList，如竞技场、积分赛) -->
      <div v-if="(props.card.layout?.rankList || []).length > 0" class="ec-rank-list">
        <div
          v-for="(rk, rIdx) in props.card.layout!.rankList"
          :key="rk.id || rIdx"
          class="ec-rank-row"
          :class="{ highlight: rk.highlight }"
        >
          <span>#{{ rk.rank }} <b>{{ rk.name }}</b></span>
          <span>{{ rk.score ?? rk.value }}</span>
        </div>
      </div>

      <!-- 通用表格与分物种材料矩阵 (tables / MaterialMatrix) -->
      <div v-for="(tbl, tIdx) in allTables" :key="tbl.id || tIdx" class="ec-table-wrap">
        <div v-if="tbl.label" class="ec-table-title">{{ tbl.label }}</div>

        <template v-if="tbl.kind === 'material-matrix'">
          <div
            v-for="(mr, mIdx) in tbl.rows || []"
            :key="mIdx"
            class="ec-matrix-row"
          >
            <strong>{{ mr.species }}</strong>
            <div class="ov-order-reqs">
              <span
                v-for="(mat, mi) in mr.materials || []"
                :key="mi"
                class="ov-mat-chip"
              >
                {{ mat.universal ? '[通用] ' : '' }}{{ mat.name }}×{{ mat.count }}
              </span>
            </div>
          </div>
        </template>

        <table v-else-if="(tbl.columns || []).length > 0" class="ec-table">
          <thead>
            <tr>
              <th v-for="col in tbl.columns" :key="col.key">{{ col.label }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-if="!tbl.rows || tbl.rows.length === 0">
              <td :colspan="tbl.columns!.length" style="color: #8da0b0">暂无记录</td>
            </tr>
            <tr v-for="(row, rIdx) in (tbl.rows || []).slice(0, 15)" :key="rIdx">
              <td v-for="col in tbl.columns" :key="col.key">{{ row[col.key] ?? '--' }}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <!-- 无任何快照记录时的等待同步提示（如真实引擎已实现但尚未首次上报） -->
      <div
        v-if="
          !props.card.latest &&
          !props.card.layout &&
          props.card.module !== '世界' &&
          props.card.module !== '聊天'
        "
        class="ec-subtle-empty"
      >
        {{
          props.card.capability === 'partial'
            ? '当前模块已部分接入执行，等待执行引擎上报首份运行快照…'
            : '当前模块已接入执行，等待执行引擎上报首份运行快照…'
        }}
      </div>

      <!-- 卡片底部最近本模块历史事件折叠预览 -->
      <footer v-if="props.moduleEvents.length > 0" class="ec-footer">
        <button
          type="button"
          class="ec-link-btn"
          @click="recentExpanded = !recentExpanded"
        >
          {{ recentExpanded ? '收起本模块最近事件 ▲' : `展开本模块最近 ${Math.min(5, props.moduleEvents.length)} 条事件 ▼` }}
        </button>
        <div v-if="recentExpanded" class="ec-mini-events">
          <div
            v-for="ev in props.moduleEvents.slice(0, 5)"
            :key="ev.id"
            class="ec-mini-ev-row"
          >
            <span class="ec-time">{{ formatTs(ev.ts) }}</span>
            <strong>{{ ev.title }}</strong>
            <span v-if="ev.desc" style="color: #5d7386">{{ ev.desc }}</span>
          </div>
        </div>
      </footer>
    </template>
  </article>
</template>

<style scoped>
.evt-card {
  background: var(--ss-card, #fcfeff);
  border: 1px solid var(--ss-border, #d3e3ed);
  border-radius: 14px;
  padding: 13px 16px;
  box-shadow: 0 2px 10px rgba(35, 78, 104, 0.05);
}

.evt-card.is-unimplemented {
  background: #f7fafc;
  border-color: #dce6ee;
}

.evt-card.is-offline {
  border-color: #ebd39f;
}

.ec-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 10px;
}

.ec-head-left {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}

.ec-drag-handle {
  color: #8aa2b5;
  cursor: grab;
  user-select: none;
  font-weight: 700;
  letter-spacing: -1px;
}

.ec-title {
  font-size: 15px;
  color: #1c4e73;
}

.ec-cap-badge {
  font-size: 11.5px;
  padding: 1px 8px;
  border-radius: 999px;
  border: 1px solid #d5e2ec;
  background: #f1f5f9;
  color: #576c7d;
}

.ec-cap-badge.mock {
  background: #edf6fb;
  border-color: #c6dfee;
  color: #287eae;
}

.ec-cap-badge.connected {
  background: #e4f5ec;
  border-color: #b7e1cb;
  color: #1f6f4a;
}

.ec-cap-badge.partial {
  background: #e6f2fa;
  border-color: #bcd9ee;
  color: #1f6492;
}

.ec-standalone-tag {
  font-size: 11.5px;
  padding: 1px 8px;
  border-radius: 999px;
  background: #fff7e6;
  border: 1px solid #ffd591;
  color: #ad6800;
}

.ec-standalone-tag.active {
  background: #e6f7ff;
  border-color: #91caff;
  color: #0958d9;
}

.ec-stat-chip {
  font-size: 12px;
  padding: 2px 8px;
  border-radius: 999px;
  background: #f0f6fa;
  border: 1px solid #dbe8f1;
  color: #3a5468;
}

.ec-stat-chip.green {
  background: #eaf8f0;
  border-color: #c2e7d2;
  color: #1e6b47;
}

.ec-stat-chip.amber {
  background: #fff8eb;
  border-color: #f5dab1;
  color: #9c6008;
}

.ec-head-right {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
}

.ec-filter-btn {
  border: 1px solid #cde0ed;
  background: #f3f9fd;
  color: #287eae;
  border-radius: 999px;
  padding: 2px 9px;
  font-size: 11.5px;
  cursor: pointer;
}

.ec-filter-btn:hover {
  background: #e4f2fb;
}

.ec-unimplemented-empty {
  margin-top: 10px;
  padding: 10px 12px;
  border-radius: 9px;
  background: #eef3f7;
  color: #5c7182;
  font-size: 12.5px;
  line-height: 1.5;
}

.ec-latest-bar {
  margin-top: 8px;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 12.5px;
}

.ec-alert-wrap {
  margin-top: 8px;
  margin-bottom: 8px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.ec-alert-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.ec-clear-deg-btn {
  border: 1px solid #f3b5b5;
  background: #fff1f1;
  color: #b91c1c;
  border-radius: 6px;
  padding: 2px 9px;
  font-size: 11.5px;
  cursor: pointer;
}

.ec-clear-deg-btn:hover:not(:disabled) {
  background: #fee2e2;
}

.ec-clear-deg-btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.ec-time {
  font-size: 11.5px;
  color: #6b8192;
}

.ec-latest-title {
  color: #263d4b;
}

.ec-latest-desc {
  color: #556c7d;
}

.ec-gain-pill {
  font-size: 11.5px;
  background: #eaf8f0;
  color: #1f6f4a;
  border: 1px solid #c3e8d4;
  border-radius: 6px;
  padding: 1px 6px;
}

.chat-panel {
  margin-top: 10px;
  border: 1px solid #dce8f1;
  border-radius: 10px;
  padding: 9px 11px;
  background: #fff;
}

.chat-tabs {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 8px;
}

.chat-tab {
  border: 1px solid #d4e3ed;
  background: #f5fafd;
  color: #3f5e74;
  border-radius: 999px;
  padding: 2px 10px;
  font-size: 12px;
  cursor: pointer;
}

.chat-tab.active {
  background: #287eae;
  border-color: #287eae;
  color: #fff;
}

.chat-peer-select {
  border: 1px solid #cbdce8;
  border-radius: 6px;
  padding: 2px 8px;
  font-size: 12px;
  color: #263d4b;
}

.chat-msg-list {
  max-height: 180px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.chat-msg-row {
  font-size: 12.5px;
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  padding: 3px 0;
  border-bottom: 1px dashed #eff4f8;
}

.chat-msg-time {
  color: #7d93a3;
  font-size: 11.5px;
}

.chat-msg-sender {
  color: #1f557b;
}

.chat-msg-text {
  color: #263d4b;
}

.ov-factory-list,
.ov-stack {
  margin-top: 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.ov-factory-box,
.ov-order-card {
  background: #fff;
  border: 1px solid #dde8f0;
  border-radius: 9px;
  padding: 9px 11px;
}

.ov-order-card.ready {
  border-color: #b7e1cb;
  background: #f9fdfb;
}

.ov-fac-head,
.ov-order-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  font-size: 13px;
}

.ov-sub-tag {
  margin-left: 6px;
  font-size: 11px;
  padding: 1px 6px;
  border-radius: 5px;
  background: #edf4f9;
  color: #3f6079;
}

.ov-sub-tag.warn {
  background: #fff7e6;
  color: #ad6800;
}

.ov-fac-slots {
  margin-top: 8px;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(125px, 1fr));
  gap: 6px;
}

.ov-slot-cell {
  border: 1px solid #bdd6ea;
  background: #eef6fc;
  border-radius: 7px;
  padding: 5px 7px;
  font-size: 12px;
}

.ov-slot-cell.empty {
  border-style: dashed;
  border-color: #cfdbe5;
  background: #f9fbfc;
  color: #8fa2b2;
}

.ov-slot-name {
  font-weight: 600;
  color: #1d5780;
}

.ov-slot-state {
  font-size: 11px;
  color: #497b96;
}

.ov-fac-products {
  margin-top: 7px;
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 12px;
}

.ov-prod-row,
.ov-order-reqs {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 5px;
  font-size: 12px;
}

.ov-mat-chip {
  font-size: 11.5px;
  background: #eef4f8;
  color: #41586b;
  border-radius: 5px;
  padding: 1px 7px;
}

.ov-mat-chip.is-shortage {
  background: #fef2f2;
  color: #b91c1c;
}

.ov-order-reason {
  margin-top: 5px;
  font-size: 12px;
  color: #5a7182;
}

.ov-intel-bar {
  margin-top: 9px;
  background: #f2f8fc;
  border: 1px solid #d7e7f2;
  border-radius: 8px;
  padding: 7px 10px;
  font-size: 12.5px;
  color: #2b4a60;
}

.ov-hero-grid {
  margin-top: 9px;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(175px, 1fr));
  gap: 8px;
}

.ov-hero-cell {
  background: #fff;
  border: 1px solid #dde8f0;
  border-radius: 8px;
  padding: 7px 10px;
  font-size: 12.5px;
}

.ec-kv-list {
  margin-top: 8px;
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 12.5px;
}

.ec-kv-row {
  display: flex;
  gap: 12px;
}

.ec-kv-label {
  color: #6b8192;
  min-width: 110px;
}

.ec-kv-val {
  color: #263d4b;
}

.ec-stat-grid {
  margin-top: 9px;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(130px, 1fr));
  gap: 8px;
}

.ec-stat-box {
  background: #fff;
  border: 1px solid #dde8f0;
  border-radius: 8px;
  padding: 7px 10px;
}

.ec-stat-label {
  font-size: 11.5px;
  color: #6a8091;
}

.ec-stat-val {
  font-size: 15px;
  font-weight: 600;
  color: #1d557a;
  margin-top: 2px;
}

.ec-grid {
  margin-top: 9px;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 8px;
}

.ec-grid-cell {
  background: #fff;
  border: 1px solid #dde8f0;
  border-radius: 8px;
  padding: 8px 10px;
  font-size: 12.5px;
}

.ec-grid-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
}

.ec-grid-val {
  margin-top: 3px;
  color: #3e586c;
}

.ec-prog-wrap {
  margin-top: 6px;
}

.ec-prog-track {
  height: 7px;
  background: #e1ebf2;
  border-radius: 999px;
  overflow: hidden;
}

.ec-prog-fill {
  height: 100%;
  background: #287eae;
  border-radius: 999px;
}

.ec-prog-label {
  display: block;
  margin-top: 3px;
  font-size: 11px;
  color: #687e8f;
}

.ec-rank-list {
  margin-top: 9px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.ec-rank-row {
  display: flex;
  justify-content: space-between;
  padding: 5px 9px;
  border-radius: 7px;
  background: #fff;
  border: 1px solid #e3ecf3;
  font-size: 12.5px;
}

.ec-rank-row.highlight {
  background: #edf6fb;
  border-color: #b7d7ec;
}

.ec-table-wrap {
  margin-top: 10px;
}

.ec-table-title {
  font-size: 12.5px;
  font-weight: 600;
  color: #2f5169;
  margin-bottom: 5px;
}

.ec-matrix-row {
  background: #fff;
  border: 1px solid #e1ebf2;
  border-radius: 8px;
  padding: 7px 10px;
  margin-bottom: 6px;
  font-size: 12.5px;
}

.ec-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
  background: #fff;
}

.ec-table th {
  text-align: left;
  padding: 6px 8px;
  background: #eef4f8;
  color: #46657c;
  font-weight: 500;
}

.ec-table td {
  padding: 5px 8px;
  border-bottom: 1px solid #eef3f7;
}

.ec-subtle-empty {
  margin-top: 8px;
  font-size: 12px;
  color: #7c91a1;
}

.ec-footer {
  margin-top: 10px;
  padding-top: 8px;
  border-top: 1px dashed #d8e5ee;
}

.ec-link-btn {
  border: none;
  background: transparent;
  color: #287eae;
  font-size: 12px;
  cursor: pointer;
  padding: 0;
}

.ec-mini-events {
  margin-top: 6px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.ec-mini-ev-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  font-size: 12px;
  background: #f8fbfd;
  border: 1px solid #e5eff6;
  border-radius: 6px;
  padding: 4px 8px;
}
</style>
