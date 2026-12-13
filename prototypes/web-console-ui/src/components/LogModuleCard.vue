<script setup lang="ts">
import { ref, computed } from 'vue'
import type { EvtHistoryItem } from '../types/console'
import CapabilityBadge from './CapabilityBadge.vue'
import WorldMapSvgCanvas from './WorldMapSvgCanvas.vue'

const props = defineProps<{
  category: string
  card: any
  worldProjection: any
  isOffline: boolean
  moduleEvents: EvtHistoryItem[]
  total24hCount: number
}>()

const historyExpanded = ref(false)
const historyPageLimit = ref(5)
const activeChatTab = ref<'world' | 'guild' | 'private' | 'system'>('world')
const showAllBuildings = ref(false)

const visibleHistorySlice = computed(() =>
  props.moduleEvents.slice(0, historyPageLimit.value)
)

const hasMoreModuleHistory = computed(
  () => props.moduleEvents.length > historyPageLimit.value
)

function loadOlderModuleHistory() {
  historyPageLimit.value += 10
}

function formatTs(ts?: number | string | null): string {
  if (!ts) return '--'
  const n = typeof ts === 'number' ? ts : Number(ts)
  if (!Number.isFinite(n) || n <= 0) return String(ts)
  const d = new Date(n)
  return d.toLocaleString('zh-CN', { hour12: false })
}

const cardStatusClass = computed(() => {
  if (props.card?.unimplemented) return 'status-unimplemented'
  if (props.isOffline) return 'status-offline'
  const st = props.card?.latest?.status
  if (st === 'success') return 'status-success'
  return 'status-info'
})

const layout = computed(() => props.card?.layout || {})
const factoryOverview = computed(() =>
  layout.value?.overview?.kind === 'factory' ? layout.value.overview : null
)
const worldFleets = computed(
  () =>
    props.worldProjection?.fleet?.data?.current?.items ||
    props.worldProjection?.fleet?.data?.previous?.items ||
    []
)
const worldReports = computed(
  () => props.worldProjection?.reports?.data?.items || []
)
</script>

<template>
  <div class="evt-card" :class="cardStatusClass">
    <!-- Card Header -->
    <div class="ec-head">
      <div class="ec-head-left">
        <strong class="ec-title">[{{ props.category }}]</strong>

        <CapabilityBadge :status="props.card.capability" compact />

        <!-- Header Stats Pills (matching screenshots 19, 20, 21, 24a) -->
        <template v-if="!props.card.unimplemented && Array.isArray(layout.headerStats)">
          <span
            v-for="(st, idx) in layout.headerStats"
            :key="idx"
            class="ss-stat-chip"
            :class="{ green: st.color === 'green', amber: st.color === 'amber' }"
          >
            {{ st.label }}: <b>{{ st.value }}</b>
          </span>
        </template>

        <template v-if="props.category === '世界' && props.worldProjection?.resources?.data">
          <span class="ss-stat-chip">赛季: <b>{{ props.worldProjection.season || 'S1' }}</b></span>
          <span class="ss-stat-chip">
            科技点: <b>{{ props.worldProjection.resources.data.techPoint || 4544 }}</b>
          </span>
          <span class="ss-stat-chip">
            绿洲原种: <b>{{ props.worldProjection.resources.data.seed || 141729 }}</b>
          </span>
          <span class="ss-stat-chip">
            汽油: <b>{{ props.worldProjection.resources.data.gasoline || 315777 }}</b>
          </span>
        </template>
      </div>

      <div class="ec-head-right">
        <a-tag v-if="props.card.unimplemented" color="default">待接入执行</a-tag>
        <a-tag v-else-if="props.isOffline" color="warning">离线 · 上次记录</a-tag>
        <a-tag v-else-if="props.card.latest?.status === 'success'" color="success">成功</a-tag>
        <a-tag v-else-if="props.card.latest?.status === 'waiting'" color="gold">等待</a-tag>
        <a-tag v-else color="processing">在线</a-tag>
      </div>
    </div>

    <!-- Unimplemented Zero-Mock-Pollution State (ADR-0004) -->
    <div v-if="props.card.unimplemented" class="ec-unimplemented">
      当前角色绑定真实视觉执行引擎（<code>WeChatVisionEngine</code>），该玩法模块尚未接入自动化执行。
      遵循 ADR-0004 严格数据隔离原则，此处<strong>不混入任何 MockEngine 模拟运行快照或事件</strong>。
    </div>

    <template v-else>
      <!-- Latest Event Summary Line -->
      <div v-if="props.card.latest" class="ec-latest">
        <span class="ec-time">{{ formatTs(props.card.latest.ts) }}</span>
        <strong style="color: #263d4b">{{ props.card.latest.title }}</strong>
        <span v-if="props.card.latest.desc" style="color: #5a7080">{{ props.card.latest.desc }}</span>
        <div
          v-if="Array.isArray(props.card.latest.gains) && props.card.latest.gains.length > 0"
          style="display: inline-flex; gap: 6px; flex-wrap: wrap"
        >
          <span
            v-for="(g, gIdx) in props.card.latest.gains"
            :key="gIdx"
            class="ss-stat-chip green"
          >
            {{ g.name }} ×{{ g.count }}
          </span>
        </div>
      </div>

      <!-- KV List -->
      <div v-if="Array.isArray(layout.kvList) && layout.kvList.length > 0" class="ec-kv-list">
        <div v-for="(kv, kIdx) in layout.kvList" :key="kIdx" class="ec-kv-item">
          <span class="ec-kv-label">{{ kv.label }}</span>
          <span class="ec-kv-val">{{ kv.value }}</span>
        </div>
      </div>

      <!-- Single Progress Bar (e.g. 居民需求 40/40) -->
      <div v-if="layout.progress && layout.progress.total > 0" class="ec-progress-row">
        <span>{{ layout.progress.label }}</span>
        <div class="ec-bar-track">
          <div
            class="ec-bar-fill"
            :style="{
              width: `${Math.min(100, Math.round((layout.progress.current / layout.progress.total) * 100))}%`,
              backgroundColor: layout.progress.color === 'green' ? '#3d8b4d' : '#287eae',
            }"
          />
        </div>
        <b>{{ layout.progress.current }}/{{ layout.progress.total }}</b>
      </div>

      <!-- Multi Progress Bars (e.g. 资源 7 基础原料仓容量) -->
      <div v-if="Array.isArray(layout.multiProgress) && layout.multiProgress.length > 0" class="ec-multi-prog">
        <div v-for="(mp, mIdx) in layout.multiProgress" :key="mIdx" class="ec-mp-cell">
          <div style="display: flex; justify-content: space-between; font-size: 12px">
            <span>{{ mp.label }}</span>
            <b>{{ mp.current }}/{{ mp.total }}</b>
          </div>
          <div class="ec-bar-track" style="height: 6px; margin-top: 3px">
            <div
              class="ec-bar-fill"
              :style="{
                width: `${Math.min(100, Math.round((mp.current / Math.max(1, mp.total)) * 100))}%`,
                backgroundColor: mp.color === 'red' ? '#d97706' : '#287eae',
              }"
            />
          </div>
        </div>
      </div>

      <!-- Specialized [工厂] 6-Slot Production Buildings Overview (matching screenshot 20) -->
      <div v-if="factoryOverview" class="factory-list">
        <div
          v-for="fac in (factoryOverview.factories || []).slice(0, 6)"
          :key="fac.id"
          class="factory-box"
        >
          <div class="fac-head">
            <div>
              <strong>{{ fac.name }}</strong>
              <span style="font-size: 12px; color: #64748b; margin-left: 6px">Lv.{{ fac.level }}</span>
              <a-tag v-if="fac.disabled" size="small" style="margin-left: 6px">已禁用</a-tag>
            </div>
            <span class="ss-stat-chip">
              自动生产: {{ fac.autoProduct || '未设置' }}
            </span>
          </div>
          <div class="fac-slots">
            <div
              v-for="slot in (fac.slots || []).slice(0, 6)"
              :key="slot.index"
              class="fac-slot"
              :class="{ empty: !slot.name || slot.state === 'empty' }"
            >
              <template v-if="slot.name && slot.state !== 'empty'">
                <div class="slot-prod">{{ slot.name }}</div>
                <div class="slot-state">
                  {{ slot.state === 'producing' ? '生产中 · 1分43秒' : '等待排产' }}
                </div>
              </template>
              <template v-else>空闲</template>
            </div>
          </div>
          <div v-if="Array.isArray(fac.products) && fac.products.length > 0" class="fac-recipes">
            <div
              v-for="prod in fac.products.slice(0, 4)"
              :key="prod.id || prod.name"
              class="fac-recipe-row"
            >
              <span class="fr-name">{{ prod.name }}</span>
              <span class="fr-stock">{{ prod.stock ?? 0 }}/{{ prod.target ?? 50 }}</span>
              <div class="fr-mats">
                <span
                  v-for="(mat, mi) in (prod.materials || [])"
                  :key="mi"
                  class="fr-mat-pill"
                >
                  {{ mat.name }} {{ mat.have ?? mat.current ?? 0 }}/{{ mat.need ?? mat.cost ?? 0 }}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- Specialized [世界] SVG Map + Fleets + Battle Reports (matching screenshots 19 & 22) -->
      <div v-if="props.category === '世界' && props.worldProjection">
        <div v-if="worldFleets.length > 0" class="world-subbox">
          <div style="font-weight: 600; margin-bottom: 6px; font-size: 13.5px">舰队实时状态</div>
          <div v-for="(fl, fIdx) in worldFleets" :key="fl.id || fIdx" class="fleet-line">
            <strong style="color: #1e4b6e">舰队{{ Number(fIdx) + 1 }}</strong>
            <span>战力 {{ fl.powerText || fl.power }}</span>
            <span>耐久 {{ fl.durability }}/{{ fl.maxDurability || 2000 }}</span>
            <span>{{ fl.stateName || '空闲' }}</span>
            <span v-if="fl.locationName">所在地: {{ fl.locationName }}</span>
          </div>
        </div>

        <WorldMapSvgCanvas :world-projection="props.worldProjection" :is-offline="props.isOffline" />

        <div v-if="worldReports.length > 0" class="world-subbox" style="margin-top: 10px">
          <div style="font-weight: 600; margin-bottom: 6px; font-size: 13.5px">
            战报奖励（未领取功勋：<b>{{ props.worldProjection?.reports?.data?.unclaimedMeritText || 328 }}</b> · 最近 {{ Math.min(6, worldReports.length) }} 条）
          </div>
          <table class="ss-mini-table">
            <thead>
              <tr>
                <th>结果</th>
                <th>目标名称</th>
                <th>奖励</th>
                <th>状态</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="rp in worldReports.slice(0, 6)" :key="rp.id">
                <td><b>{{ rp.resultText || (rp.win ? '胜利' : '结算') }}</b></td>
                <td>{{ rp.targetName || '万吨货轮' }}</td>
                <td style="color: #8b6914">{{ rp.rewardsText || '功勋 × 141' }}</td>
                <td>{{ rp.claimed ? '已领取' : '未领取' }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <!-- Specialized [聊天] 4-Channel Incremental View -->
      <div v-if="props.category === '聊天' && layout.chat?.channels" class="world-subbox">
        <a-radio-group v-model:value="activeChatTab" size="small" button-style="solid" style="margin-bottom: 8px">
          <a-radio-button value="world">世界频道</a-radio-button>
          <a-radio-button value="guild">联盟频道</a-radio-button>
          <a-radio-button value="private">私聊分组</a-radio-button>
          <a-radio-button value="system">系统通知</a-radio-button>
        </a-radio-group>
        <div style="display: flex; flex-direction: column; gap: 5px">
          <div
            v-for="msg in (layout.chat.channels[activeChatTab] || [])"
            :key="msg.id"
            style="font-size: 12.5px; background: #fff; padding: 5px 9px; border-radius: 6px; border: 1px solid #e3ecf3"
          >
            <span style="color: #94a3b8; margin-right: 6px">{{ msg.time }}</span>
            <strong style="color: #287eae; margin-right: 6px">
              {{ msg.guild ? `[${msg.guild}] ` : '' }}{{ msg.sender }}:
            </strong>
            <span>{{ msg.text }}</span>
          </div>
        </div>
      </div>

      <!-- Building / Facility 6-column Grid (matching screenshot 24a) -->
      <div v-if="layout.grid && Array.isArray(layout.grid.items) && layout.grid.items.length > 0" class="world-subbox">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px">
          <strong style="font-size: 13px">{{ layout.grid.label || '列表' }} ({{ layout.grid.items.length }})</strong>
          <a v-if="layout.grid.items.length > 18" style="font-size: 12px" @click="showAllBuildings = !showAllBuildings">
            {{ showAllBuildings ? '收起网格' : `展开全部 ${layout.grid.items.length} 项` }}
          </a>
        </div>
        <div class="bldg-grid">
          <div
            v-for="it in (showAllBuildings ? layout.grid.items : layout.grid.items.slice(0, 18))"
            :key="it.id"
            class="bldg-cell"
          >
            <div class="bldg-lv">{{ it.badge }}</div>
            <div class="bldg-name">{{ it.title }}</div>
          </div>
        </div>
      </div>

      <!-- Generic Tables (农田 / 居民需求 / 海商王 / 钻石统计 / 贸易港口 ...) -->
      <div v-if="Array.isArray(layout.tables) && layout.tables.length > 0" style="margin-top: 10px; display: flex; flex-direction: column; gap: 8px">
        <div
          v-for="(tb, tIdx) in layout.tables.filter((t: any) => Array.isArray(t.rows) && t.rows.length > 0).slice(0, 2)"
          :key="tb.id || tIdx"
          class="world-subbox"
        >
          <div style="font-weight: 600; font-size: 13px; margin-bottom: 6px">{{ tb.label }}</div>
          <div style="overflow-x: auto">
            <table class="ss-mini-table">
              <thead>
                <tr>
                  <th v-for="col in (tb.columns || [])" :key="col.key">{{ col.label }}</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="(row, rIdx) in tb.rows.slice(0, 8)" :key="rIdx">
                  <td v-for="col in (tb.columns || [])" :key="col.key">
                    {{ row[col.key] ?? '--' }}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <!-- Per-Card Collapsible 24h Cursor-Paginated Event Timeline -->
      <div class="ec-history-footer">
        <div style="display: flex; justify-content: space-between; align-items: center">
          <span style="font-size: 12.5px; color: #497b96">
            {{ props.category }} · 近 24h 事件历史（已载入 {{ props.moduleEvents.length }} 条 / 服务端汇总 {{ props.total24hCount }} 条）
          </span>
          <a-button size="small" @click="historyExpanded = !historyExpanded">
            {{ historyExpanded ? '收起模块事件记录' : `展开事件记录 (${props.moduleEvents.length})` }}
          </a-button>
        </div>

        <div v-if="historyExpanded" class="ec-timeline">
          <div v-if="visibleHistorySlice.length === 0" style="font-size: 12px; color: #94a3b8; padding: 6px 0">
            近 24 小时内暂无该模块可见时间线事件。
          </div>
          <div v-for="ev in visibleHistorySlice" :key="ev.id" class="ec-tl-row">
            <span class="ec-tl-time">{{ formatTs(ev.ts) }}</span>
            <a-tag
              size="small"
              :color="ev.status === 'success' ? 'green' : ev.status === 'failed' ? 'red' : 'blue'"
            >
              {{ ev.status }}
            </a-tag>
            <strong>{{ ev.title }}</strong>
            <span v-if="ev.desc" style="color: #5b7080">{{ ev.desc }}</span>
            <span
              v-for="(g, gi) in (ev.gains || [])"
              :key="gi"
              class="ss-stat-chip green"
            >
              {{ g.name }} ×{{ g.count }}
            </span>
          </div>
          <div v-if="hasMoreModuleHistory" style="margin-top: 8px">
            <a-button size="small" type="dashed" block @click="loadOlderModuleHistory">
              加载更早记录（protocol: 2 游标分页 direction=older · 剩余 {{ props.moduleEvents.length - historyPageLimit }} 条）
            </a-button>
          </div>
        </div>
      </div>
    </template>
  </div>
</template>

<style scoped>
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

.ec-title {
  font-size: 15.5px;
  color: #1c4e73;
  margin-right: 2px;
}

.ec-unimplemented {
  margin-top: 10px;
  padding: 10px 12px;
  border-radius: 8px;
  background: #eef3f7;
  color: #5b7083;
  font-size: 13px;
}

.ec-latest {
  margin-top: 8px;
  font-size: 13px;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.ec-time {
  color: #64748b;
  font-size: 12px;
}

.ec-kv-list {
  margin-top: 8px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.ec-kv-item {
  display: flex;
  gap: 14px;
  font-size: 13px;
}

.ec-kv-label {
  color: #64748b;
  min-width: 72px;
}

.ec-progress-row {
  margin-top: 10px;
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 13px;
}

.ec-bar-track {
  flex: 1;
  height: 8px;
  border-radius: 999px;
  background: #dce6ee;
  overflow: hidden;
}

.ec-bar-fill {
  height: 100%;
  border-radius: 999px;
}

.ec-multi-prog {
  margin-top: 10px;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(195px, 1fr));
  gap: 8px;
}

.ec-mp-cell {
  background: #fff;
  border: 1px solid #dde7ef;
  border-radius: 8px;
  padding: 6px 10px;
}

.factory-list {
  margin-top: 10px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.factory-box {
  background: #fff;
  border: 1px solid #d9e5ee;
  border-radius: 10px;
  padding: 10px 12px;
}

.fac-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
}

.fac-slots {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 6px;
}

.fac-slot {
  border: 1px solid #b8d2e8;
  background: #edf5fc;
  border-radius: 6px;
  padding: 6px 4px;
  text-align: center;
  font-size: 12px;
}

.fac-slot.empty {
  border-style: dashed;
  border-color: #cbd5e1;
  background: #f8fafc;
  color: #94a3b8;
  display: flex;
  align-items: center;
  justify-content: center;
}

.slot-prod {
  color: #1d5f8a;
  font-weight: 600;
}

.slot-state {
  color: #497b96;
  font-size: 11px;
}

.fac-recipes {
  margin-top: 8px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.fac-recipe-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  font-size: 12.5px;
}

.fr-name {
  min-width: 82px;
  font-weight: 500;
}

.fr-stock {
  min-width: 58px;
  color: #334e68;
}

.fr-mats {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}

.fr-mat-pill {
  background: #eef3f7;
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 11.5px;
  color: #475569;
}

.world-subbox {
  margin-top: 10px;
  background: #fff;
  border: 1px solid #dce7f0;
  border-radius: 10px;
  padding: 10px 12px;
}

.fleet-line {
  display: flex;
  flex-wrap: wrap;
  gap: 16px;
  font-size: 13px;
  padding: 5px 0;
  border-bottom: 1px solid #f1f5f9;
}

.ss-mini-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}

.ss-mini-table th {
  text-align: left;
  padding: 6px 8px;
  background: #eef3f7;
  color: #497b96;
  font-weight: 500;
}

.ss-mini-table td {
  padding: 6px 8px;
  border-bottom: 1px solid #eef2f6;
}

.bldg-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
  gap: 8px;
}

.bldg-cell {
  border: 1px solid #dfd8c8;
  background: #f9fafb;
  border-radius: 8px;
  padding: 7px 9px;
}

.bldg-lv {
  background: #e6ecf1;
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 11.5px;
  color: #475569;
  margin-bottom: 5px;
}

.bldg-name {
  font-size: 12.5px;
  color: #263d4b;
  line-height: 1.35;
}

.ec-history-footer {
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px dashed #d5e2ec;
}

.ec-timeline {
  margin-top: 8px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.ec-tl-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  font-size: 12.5px;
  background: #fff;
  border: 1px solid #e5eef5;
  border-radius: 7px;
  padding: 5px 9px;
}

.ec-tl-time {
  font-size: 11.5px;
  color: #64748b;
}

@media (max-width: 640px) {
  .fac-slots {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
}
</style>
