<script setup lang="ts">
import { ref, computed } from 'vue'
import { message } from 'ant-design-vue'
import {
  buildRoleLogsData,
  CAPSULE_SHORT_LABELS,
  normalizeEventCategory,
} from '../state/mockSnapshots'
import {
  consoleStore,
  currentRole,
  flushBufferedEvents,
  getRoleCardPrefs,
  pushSimulatedEvent,
  saveRoleCardPrefs,
  switchRoleInPlace,
} from '../state/consoleStore'
import type { CardPrefs } from '../types/console'
import CapabilityBadge from './CapabilityBadge.vue'
import LogModuleCard from './LogModuleCard.vue'
import CardManagerModal from './CardManagerModal.vue'

const autoRefresh60s = ref(true)
const selectedCategory = ref<string>('全部')
const cardManagerOpen = ref(false)
const simulateScrolledDown = ref(false)
const globalHistoryLimit = ref(30)
const forceOfflinePreview = ref(false)
const dragCardCat = ref<string | null>(null)

const prefs = computed(() => getRoleCardPrefs(currentRole.value.id))

const logsData = computed(() => {
  const extra = consoleStore.extraLiveEventsByRole[currentRole.value.id] || []
  return buildRoleLogsData(currentRole.value, extra)
})

const effectiveOffline = computed(
  () => forceOfflinePreview.value || !logsData.value.online
)

const orderedVisibleCategories = computed(() => {
  const hiddenSet = new Set(prefs.value.hidden)
  return prefs.value.order.filter((cat) => !hiddenSet.has(cat))
})

const displayedCategories = computed(() => {
  if (selectedCategory.value === '全部') return orderedVisibleCategories.value
  return [selectedCategory.value]
})

const eventsByCategory = computed(() => {
  const map: Record<string, any[]> = {}
  for (const ev of logsData.value.allEvents24h) {
    const cat = normalizeEventCategory(ev.module)
    if (!map[cat]) map[cat] = []
    map[cat].push(ev)
  }
  return map
})

const bufferedCount = computed(
  () => (consoleStore.bufferedEventsByRole[currentRole.value.id] || []).length
)

const filteredGlobalHistory = computed(() => {
  const all = logsData.value.allEvents24h
  if (selectedCategory.value === '全部') return all
  return all.filter((ev) => normalizeEventCategory(ev.module) === selectedCategory.value)
})

function formatTs(ts: number): string {
  return new Date(ts).toLocaleString('zh-CN', { hour12: false })
}

function handleSavePrefs(next: CardPrefs) {
  saveRoleCardPrefs(currentRole.value.id, next)
  if (selectedCategory.value !== '全部' && next.hidden.includes(selectedCategory.value)) {
    selectedCategory.value = '全部'
  }
  message.success(`已保存「${currentRole.value.nickname}」卡片排序与显隐偏好`)
}

function handleManualRefresh() {
  flushBufferedEvents(currentRole.value.id)
  message.success('已完成 evt-state 与 evt-history (protocol: 2) 双路并行刷新')
}

function onInlineCardDrop(targetCat: string) {
  if (!dragCardCat.value || dragCardCat.value === targetCat) return
  const order = [...prefs.value.order]
  const fromIdx = order.indexOf(dragCardCat.value)
  const toIdx = order.indexOf(targetCat)
  if (fromIdx < 0 || toIdx < 0) return
  order.splice(fromIdx, 1)
  order.splice(toIdx, 0, dragCardCat.value)
  saveRoleCardPrefs(currentRole.value.id, {
    version: 1,
    order,
    hidden: [...prefs.value.hidden],
  })
  dragCardCat.value = null
  message.success('已拖拽更新模块卡片排序')
}
</script>

<template>
  <div class="logs-overlay">
    <!-- Sticky Header with Role Switcher, Auto-Refresh & 25-Module Capsule Filter Bar (matching screenshot 19) -->
    <header class="logs-header">
      <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px">
        <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap">
          <a-button
            v-if="consoleStore.variant !== 'B'"
            size="small"
            @click="consoleStore.activeView = 'home'"
          >
            ← 返回首页
          </a-button>

          <a-select
            :value="currentRole.id"
            size="small"
            style="min-width: 175px"
            :options="consoleStore.roles.map((r) => ({
              value: r.id,
              label: `${r.nickname} (${!r.isOnline ? '离线保留' : r.engineBinding.engineType === 'wechat_vision' ? '真实引擎' : '在线'})`,
            }))"
            @change="(rid: any) => switchRoleInPlace(Number(rid))"
          />

          <CapabilityBadge
            :status="currentRole.engineBinding.engineType === 'wechat_vision' ? 'connected' : 'mock'"
            :custom-label="currentRole.engineBinding.engineType === 'wechat_vision' ? '真实引擎 (未接入模块零 Mock 污染)' : 'MockEngine 25模块全量快照'"
          />
        </div>

        <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap">
          <a-checkbox v-model:checked="forceOfflinePreview">
            <span style="font-size: 12.5px">模拟离线最后快照提示</span>
          </a-checkbox>
          <a-button
            size="small"
            @click="() => { simulateScrolledDown = true; pushSimulatedEvent(currentRole.id, true); }"
          >
            + 模拟新事件缓冲
          </a-button>
          <a-checkbox v-model:checked="autoRefresh60s">60秒自动刷新</a-checkbox>
        </div>
      </div>

      <!-- Horizontally Scrollable 25+ Module Capsules matching screenshot 19 -->
      <div class="capsule-scroll">
        <button
          type="button"
          class="module-capsule"
          :class="{ active: selectedCategory === '全部' }"
          @click="selectedCategory = '全部'"
        >
          全部 ({{ orderedVisibleCategories.length }})
        </button>

        <button
          v-for="cat in orderedVisibleCategories"
          :key="cat"
          type="button"
          class="module-capsule"
          :class="{ active: selectedCategory === cat }"
          @click="selectedCategory = selectedCategory === cat ? '全部' : cat"
        >
          <span>{{ CAPSULE_SHORT_LABELS[cat] || cat }}</span>
          <span v-if="logsData.moduleCounts24h[cat]" style="opacity: 0.72; font-size: 11.5px">
            {{ logsData.moduleCounts24h[cat] }}
          </span>
        </button>
      </div>
    </header>

    <!-- Body Container -->
    <div class="logs-body" :class="{ 'split-timeline': consoleStore.variant === 'B' || consoleStore.variant === 'C' }">
      <div>
        <!-- Event Stats Summary Bar matching screenshot 19 -->
        <div class="logs-meta-bar">
          <span>
            已加载 <b>{{ logsData.allEvents24h.length }}</b> 条事件。可查询最近24小时事件。最早记录：{{ formatTs(logsData.availableFrom) }}。
            <template v-if="prefs.hidden.length > 0">
              （已隐藏 {{ prefs.hidden.length }} 张卡片，<a @click="cardManagerOpen = true">管理</a>）
            </template>
          </span>
          <div style="display: flex; gap: 8px">
            <a-button size="small" @click="cardManagerOpen = true">
              卡片管理 ({{ orderedVisibleCategories.length }}/25)
            </a-button>
            <a-button size="small" @click="handleManualRefresh">刷新</a-button>
          </div>
        </div>

        <!-- Offline Last-Known Snapshot Retention Notice (Ticket #18 Requirement 3) -->
        <a-alert
          v-if="effectiveOffline"
          type="warning"
          show-icon
          style="margin-bottom: 12px; border-radius: 10px"
          :message="`离线最后快照保留中 · 「${currentRole.nickname}」当前未连接或已停止托管`"
          :description="`以下各模块展示最后一次同步的有效运行快照（冻结时刻：${currentRole.lastOfflineAt || formatTs(logsData.updatedAt)}）。世界地图动态行军倒计时已暂停推演，但仍可自由缩放查看城池与翻阅近 24 小时历史事件。`"
        />

        <!-- Scroll-Away Buffered Events Banner (`N 条新记录`) -->
        <div
          v-if="bufferedCount > 0"
          class="new-events-banner"
          @click="() => { flushBufferedEvents(currentRole.id); simulateScrolledDown = false; }"
        >
          ↑ 有 <b>{{ bufferedCount }}</b> 条新上报事件已缓冲（离开顶端时不打断阅读），点击纳入顶端并查看
        </div>

        <!-- Module Snapshot Cards List / Variant C Multi-Column Dashboard -->
        <div
          class="cards-stack"
          :class="{ 'vc-masonry-cards': consoleStore.variant === 'C' && selectedCategory === '全部' }"
        >
          <div
            v-for="cat in displayedCategories"
            :key="cat"
            draggable="true"
            @dragstart="dragCardCat = cat"
            @dragover.prevent
            @drop="onInlineCardDrop(cat)"
          >
            <LogModuleCard
              :category="cat"
              :card="logsData.cardsByCategory[cat]"
              :world-projection="logsData.projection?.world"
              :is-offline="effectiveOffline"
              :module-events="eventsByCategory[cat] || []"
              :total24h-count="logsData.moduleCounts24h[cat] || (eventsByCategory[cat]?.length || 0)"
            />
          </div>
        </div>

        <!-- Global 24h Paginated Structured Event Stream (in Variant A below cards; in B/C docked right) -->
        <div v-if="consoleStore.variant === 'A'" class="global-history-panel">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; flex-wrap: wrap; gap: 8px">
            <strong>
              近 24 小时结构化事件流水（{{ selectedCategory === '全部' ? '全模块汇总' : selectedCategory }} · 显示 {{ Math.min(globalHistoryLimit, filteredGlobalHistory.length) }} / {{ filteredGlobalHistory.length }} 条）
            </strong>
            <span style="font-size: 12px; color: #64748b">游标格式：v2:epoch:ts:seq</span>
          </div>

          <div class="gh-list">
            <div
              v-for="ev in filteredGlobalHistory.slice(0, globalHistoryLimit)"
              :key="ev.id"
              class="gh-row"
            >
              <span class="gh-time">{{ formatTs(ev.ts) }}</span>
              <a-tag size="small" color="geekblue">{{ ev.module }}</a-tag>
              <a-tag
                size="small"
                :color="ev.status === 'success' ? 'green' : ev.status === 'failed' ? 'red' : 'default'"
              >
                {{ ev.status }}
              </a-tag>
              <strong>{{ ev.title }}</strong>
              <span v-if="ev.desc" style="color: #5b7083">{{ ev.desc }}</span>
              <span
                v-for="(g, gi) in (ev.gains || [])"
                :key="gi"
                class="ss-stat-chip green"
              >
                {{ g.name }} ×{{ g.count }}
              </span>
            </div>
          </div>

          <div v-if="filteredGlobalHistory.length > globalHistoryLimit" style="margin-top: 10px">
            <a-button
              type="dashed"
              block
              @click="globalHistoryLimit += 40"
            >
              加载更早 24h 历史记录（每次游标回翻 +40 条 · 还可回翻 {{ filteredGlobalHistory.length - globalHistoryLimit }} 条）
            </a-button>
          </div>
        </div>
      </div>

      <!-- Variant B & C Right-Docked Live 24h Event Stream Sidebar -->
      <aside v-if="consoleStore.variant === 'B' || consoleStore.variant === 'C'" class="docked-timeline">
        <div style="font-weight: 600; font-size: 13.5px; color: #1e4b6e; margin-bottom: 8px; display: flex; justify-content: space-between">
          <span>24h 实时事件流 ({{ selectedCategory }})</span>
          <span style="font-size: 11.5px; color: #64748b">{{ filteredGlobalHistory.length }} 条</span>
        </div>
        <div class="docked-tl-scroll">
          <div
            v-for="ev in filteredGlobalHistory.slice(0, globalHistoryLimit)"
            :key="ev.id"
            class="docked-tl-item"
          >
            <div style="display: flex; justify-content: space-between; font-size: 11px; color: #64748b">
              <span>[{{ ev.module }}]</span>
              <span>{{ formatTs(ev.ts) }}</span>
            </div>
            <div style="font-size: 12.5px; font-weight: 600; margin-top: 2px">{{ ev.title }}</div>
            <div v-if="ev.desc" style="font-size: 11.5px; color: #5b7083">{{ ev.desc }}</div>
          </div>
          <a-button
            v-if="filteredGlobalHistory.length > globalHistoryLimit"
            size="small"
            type="dashed"
            block
            style="margin-top: 8px"
            @click="globalHistoryLimit += 40"
          >
            回翻更早 24h 事件 (+40)
          </a-button>
        </div>
      </aside>
    </div>

    <!-- Bottom-Left Floating Back Circle & Bottom-Right Floating Card Manager matching screenshot 19 & 24b -->
    <button
      v-if="consoleStore.variant === 'A'"
      type="button"
      class="logs-fab-back"
      title="返回控制台首页"
      @click="consoleStore.activeView = 'home'"
    >
      ←
    </button>

    <button
      type="button"
      class="logs-fab-cm"
      @click="cardManagerOpen = true"
    >
      <span>☷</span>
      <span>卡片管理</span>
    </button>

    <CardManagerModal
      v-model:open="cardManagerOpen"
      :prefs="prefs"
      @save="handleSavePrefs"
    />
  </div>
</template>

<style scoped>
.logs-body {
  max-width: 1320px;
  margin: 0 auto;
  padding: 14px 20px;
}

.logs-body.split-timeline {
  max-width: 1520px;
  display: grid;
  grid-template-columns: minmax(0, 1fr) 330px;
  gap: 16px;
  align-items: start;
}

.logs-meta-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 13px;
  color: #5b7083;
  margin-bottom: 12px;
}

.new-events-banner {
  background: #287eae;
  color: #fff;
  padding: 8px 14px;
  border-radius: 10px;
  font-size: 13px;
  margin-bottom: 12px;
  cursor: pointer;
  text-align: center;
  box-shadow: 0 4px 12px rgba(40, 126, 174, 0.25);
}

.cards-stack {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.cards-stack.vc-masonry-cards {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 540px), 1fr));
  gap: 14px;
  align-items: start;
}

.global-history-panel {
  margin-top: 18px;
  background: #f8fafb;
  border: 1px solid #d5e0e8;
  border-radius: 12px;
  padding: 14px 16px;
}

.gh-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 420px;
  overflow-y: auto;
}

.gh-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 7px;
  font-size: 12.5px;
  background: #fff;
  border: 1px solid #e5edf4;
  border-radius: 8px;
  padding: 6px 10px;
}

.gh-time {
  font-size: 11.5px;
  color: #64748b;
}

.docked-timeline {
  position: sticky;
  top: 108px;
  background: #f8fafb;
  border: 1px solid #d5e0e8;
  border-radius: 12px;
  padding: 12px;
}

.docked-tl-scroll {
  max-height: calc(100dvh - 190px);
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 7px;
}

.docked-tl-item {
  background: #fff;
  border: 1px solid #e3ecf3;
  border-radius: 8px;
  padding: 7px 9px;
}

.logs-fab-back {
  position: fixed;
  left: 20px;
  bottom: 74px;
  z-index: 46;
  width: 44px;
  height: 44px;
  border-radius: 50%;
  background: #f8fafb;
  border: 1px solid #cbd8e3;
  box-shadow: 0 6px 18px rgba(35, 78, 104, 0.16);
  font-size: 18px;
  color: #263d4b;
  cursor: pointer;
}

.logs-fab-cm {
  position: fixed;
  right: 22px;
  bottom: 74px;
  z-index: 46;
  height: 44px;
  padding: 0 18px;
  border-radius: 999px;
  background: #eff5f9;
  border: 1px solid #c5d8e6;
  box-shadow: 0 6px 20px rgba(35, 78, 104, 0.18);
  color: #2c5b84;
  font-size: 14px;
  font-weight: 600;
  display: inline-flex;
  align-items: center;
  gap: 7px;
  cursor: pointer;
}

.logs-fab-cm:hover {
  background: #e2eff8;
}

@media (max-width: 1024px) {
  .logs-body.split-timeline {
    grid-template-columns: 1fr;
  }
}
</style>
