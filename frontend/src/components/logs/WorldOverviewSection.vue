<script setup lang="ts">
import { computed, ref } from 'vue'
import {
  WORLD_SECTION_DEFINITIONS,
  formatCountdownOrFrozen,
} from '../../engine/logDrawerDomain'
import {
  formatFleetDurability,
  formatFleetPower,
  formatRadarLevelBadge,
  formatRadarLevelProgress,
  getRadarClaimableCount,
} from '../../engine/worldOverviewDomain'
import type { WorldSectionKey } from '../../types/logDrawer'
import WorldMapCanvas from './WorldMapCanvas.vue'

const props = defineProps<{
  world: Record<string, any> | null
  nowMs: number
  snapshotUpdatedAtMs: number
  online: boolean
  runStatus: string
  stale?: boolean
  accountId?: number | null
}>()

const activeSection = ref<'all' | WorldSectionKey>('all')

const worldMap = computed(() => props.world?.map ?? null)

function formatCd(targetMs?: number | null): string {
  return formatCountdownOrFrozen({
    targetMs,
    nowMs: props.nowMs,
    snapshotUpdatedAtMs: props.snapshotUpdatedAtMs,
    online: props.online,
    runStatus: props.runStatus,
  }).text
}

function isSectionShown(key: WorldSectionKey): boolean {
  return activeSection.value === 'all' || activeSection.value === key
}

function getSectionObj(key: WorldSectionKey): { known: boolean; data: Record<string, any> } {
  const sec = props.world?.[key]
  if (sec && sec.known === true && sec.data && typeof sec.data === 'object') {
    return { known: true, data: sec.data }
  }
  return { known: false, data: {} }
}
</script>

<template>
  <div v-if="props.world" class="world-container">
    <!-- 世界大地图画布接缝（供下游 Ticket #27 直接挂载离线 SVG 世界地图画布与 S2 降级视图） -->
    <div
      v-if="worldMap"
      class="world-map-seam"
      data-seam="world-map-canvas"
      :data-scenario-id="worldMap.scenarioId || 1"
    >
      <div class="wm-head">
        <div>
          <strong>
            海域战略地图 · 场景 S{{ worldMap.scenarioId || 1 }}
            （{{ props.world.season?.displayName || '疯狂水世界' }}）
          </strong>
          <span v-if="worldMap.summary?.reward" class="wm-reward">
            {{ worldMap.summary.reward }}
          </span>
        </div>
        <span class="wm-coords">
          基地坐标 ({{ worldMap.home?.position?.x ?? '--' }}, {{ worldMap.home?.position?.y ?? '--' }})
          · 城池 {{ (worldMap.cities || []).length }} 座 · 在线舰队 {{ (worldMap.fleets || []).length }} 支
        </span>
      </div>

      <slot
        name="map-canvas"
        :world-map="worldMap"
        :online="props.online"
        :run-status="props.runStatus"
        :stale="props.stale"
      >
        <WorldMapCanvas
          :world-map="worldMap"
          :now-ms="props.nowMs"
          :snapshot-updated-at-ms="props.snapshotUpdatedAtMs"
          :online="props.online"
          :run-status="props.runStatus"
          :stale="props.stale"
          :account-id="props.accountId"
        />
      </slot>
    </div>

    <!-- 9 个世界子面板筛选胶囊栏 -->
    <div class="ws-tabs">
      <button
        type="button"
        class="ws-tab"
        :class="{ active: activeSection === 'all' }"
        @click="activeSection = 'all'"
      >
        全部 9 子面板
      </button>
      <button
        v-for="sec in WORLD_SECTION_DEFINITIONS"
        :key="sec.key"
        type="button"
        class="ws-tab"
        :class="{ active: activeSection === sec.key }"
        @click="activeSection = activeSection === sec.key ? 'all' : sec.key"
      >
        {{ sec.name }}
      </button>
    </div>

    <!-- 9 个世界子面板网格 -->
    <div class="ws-grid">
      <!-- 1. 舰队 (fleet) -->
      <section v-if="isSectionShown('fleet')" class="ws-box">
        <div class="ws-box-title">1. 舰队</div>
        <template v-if="getSectionObj('fleet').known">
          <div
            v-for="f in getSectionObj('fleet').data.current || []"
            :key="f.id"
            class="ws-row"
          >
            <strong>{{ f.name || f.id }}</strong>
            <span>战力 {{ formatFleetPower(f) }}</span>
            <span>耐久 {{ formatFleetDurability(f) }}</span>
            <span class="ws-muted">{{ f.movement || f.state || '' }}</span>
          </div>
        </template>
        <div v-else class="ws-empty">暂无舰队同步数据</div>
      </section>

      <!-- 2. 战报奖励 (reports) -->
      <section v-if="isSectionShown('reports')" class="ws-box">
        <div class="ws-box-title">
          <span>2. 战报奖励</span>
          <span v-if="getSectionObj('reports').known" class="ws-badge">
            {{ getSectionObj('reports').data.unclaimedMeritText || `${getSectionObj('reports').data.unclaimedMerit || 0} 功勋` }}
          </span>
        </div>
        <template v-if="getSectionObj('reports').known">
          <div
            v-for="rep in (getSectionObj('reports').data.items || []).slice(0, 5)"
            :key="rep.id"
            class="ws-row"
          >
            <span>{{ rep.title || `战报 #${rep.id}` }}</span>
            <span :style="{ color: rep.claimed ? '#64748b' : '#287eae' }">
              {{ rep.claimed ? '已领' : '待领功勋' }}
            </span>
          </div>
        </template>
        <div v-else class="ws-empty">暂无战报同步数据</div>
      </section>

      <!-- 3. 搁浅的货轮 (cargo) -->
      <section v-if="isSectionShown('cargo')" class="ws-box">
        <div class="ws-box-title">
          <span>3. 搁浅的货轮</span>
          <span v-if="getSectionObj('cargo').known" class="ws-badge">
            今日 {{ getSectionObj('cargo').data.todayClaimed ?? 0 }}/{{ getSectionObj('cargo').data.dailyLimit ?? 3 }}
          </span>
        </div>
        <template v-if="getSectionObj('cargo').known">
          <div class="ws-subline">
            下轮刷新: {{ formatCd(getSectionObj('cargo').data.nextRefreshAt) }}
          </div>
          <div
            v-for="cg in getSectionObj('cargo').data.items || []"
            :key="cg.id"
            class="ws-row"
          >
            <strong>{{ cg.name }}</strong>
            <span>总进度 {{ cg.progressPercent ?? cg.estimatedProgressPercent ?? 0 }}%</span>
            <span class="ws-muted">{{ cg.ownerGuildName || '海域公海' }}</span>
          </div>
        </template>
        <div v-else class="ws-empty">暂无搁浅货轮数据</div>
      </section>

      <!-- 4. 硅矿 (chipMine) -->
      <section v-if="isSectionShown('chipMine')" class="ws-box">
        <div class="ws-box-title">
          <span>4. 硅矿</span>
          <span v-if="getSectionObj('chipMine').known" class="ws-badge">
            本轮 {{ getSectionObj('chipMine').data.claimed ?? 0 }}/{{ getSectionObj('chipMine').data.limit ?? 3 }}
          </span>
        </div>
        <template v-if="getSectionObj('chipMine').known">
          <div
            v-for="mf in getSectionObj('chipMine').data.fleets || []"
            :key="mf.id"
            class="ws-row"
          >
            <strong>{{ mf.quality || '硅矿点' }} ({{ mf.position }})</strong>
            <span>下次收益: {{ formatCd(mf.nextRewardAt) }}</span>
            <span class="ws-muted">争夺 {{ mf.fightTimes }}/{{ mf.maxFightTimes }}</span>
          </div>
        </template>
        <div v-else class="ws-empty">暂无硅矿采集数据</div>
      </section>

      <!-- 5. 世界 BOSS (boss) -->
      <section v-if="isSectionShown('boss')" class="ws-box">
        <div class="ws-box-title">5. 世界 BOSS</div>
        <template v-if="getSectionObj('boss').known">
          <div class="ws-row">
            <strong>{{ getSectionObj('boss').data.name || '世界首领' }}</strong>
            <span>个人排名 #{{ getSectionObj('boss').data.personalRank || '--' }}</span>
            <span>今日 {{ getSectionObj('boss').data.todayBattles ?? 0 }} 战</span>
          </div>
          <div class="ws-subline">
            最高伤害 {{ getSectionObj('boss').data.bestDamage?.toLocaleString?.() || getSectionObj('boss').data.bestDamage }}
            · {{ getSectionObj('boss').data.executionStatus }}
          </div>
        </template>
        <div v-else class="ws-empty">暂无世界 BOSS 数据</div>
      </section>

      <!-- 6. 海盗 (pirate) -->
      <section v-if="isSectionShown('pirate')" class="ws-box">
        <div class="ws-box-title">
          <span>6. 海盗</span>
          <span v-if="getSectionObj('pirate').known" class="ws-badge">
            扫荡 {{ getSectionObj('pirate').data.todaySweeps ?? 0 }}/{{ getSectionObj('pirate').data.dailyLimit ?? 5 }}
          </span>
        </div>
        <template v-if="getSectionObj('pirate').known">
          <div
            v-for="pt in getSectionObj('pirate').data.types || []"
            :key="pt.type"
            class="ws-row"
          >
            <strong>{{ pt.name }} (Lv.{{ pt.passedLevel }})</strong>
            <span class="ws-muted">{{ pt.latestSweep || pt.sweepRewardPreview }}</span>
          </div>
        </template>
        <div v-else class="ws-empty">暂无海盗扫荡数据</div>
      </section>

      <!-- 7. 联盟情报 (radar) -->
      <section v-if="isSectionShown('radar')" class="ws-box">
        <div class="ws-box-title">
          <span>7. 联盟情报</span>
          <span v-if="getSectionObj('radar').known" class="ws-badge">
            {{ formatRadarLevelBadge(getSectionObj('radar').data) }}
          </span>
        </div>
        <template v-if="getSectionObj('radar').known">
          <div class="ws-subline">
            升级进度 {{ formatRadarLevelProgress(getSectionObj('radar').data) }}
            · 下次刷新: {{ formatCd(getSectionObj('radar').data.nextRefreshAt) }}
            <template v-if="getRadarClaimableCount(getSectionObj('radar').data) !== null">
              · 待领奖 {{ getRadarClaimableCount(getSectionObj('radar').data) }}
            </template>
          </div>
          <div
            v-for="rd in getSectionObj('radar').data.items || []"
            :key="rd.id"
            class="ws-row"
          >
            <strong>{{ rd.title || '未识别情报' }}</strong>
            <span>{{ rd.stateName || '--' }}</span>
            <span v-if="rd.endsAt" class="ws-muted">{{ formatCd(rd.endsAt) }}</span>
          </div>
        </template>
        <div v-else class="ws-empty">暂无联盟情报数据</div>
      </section>

      <!-- 8. 资源地 (resField) -->
      <section v-if="isSectionShown('resField')" class="ws-box">
        <div class="ws-box-title">
          <span>8. 资源地</span>
          <span v-if="getSectionObj('resField').known" class="ws-badge">
            占领 {{ getSectionObj('resField').data.capacity?.used ?? 0 }}/{{ getSectionObj('resField').data.capacity?.limit ?? 0 }}
          </span>
        </div>
        <template v-if="getSectionObj('resField').known">
          <div
            v-for="dist in getSectionObj('resField').data.distribution || []"
            :key="dist.key"
            class="ws-row"
          >
            <strong>{{ dist.label || dist.name }}</strong>
            <span>实际 {{ dist.actual }} / 期望 {{ dist.expected }}</span>
          </div>
        </template>
        <div v-else class="ws-empty">暂无资源地分布数据</div>
      </section>

      <!-- 9. 城战 (cityWar) -->
      <section v-if="isSectionShown('cityWar')" class="ws-box">
        <div class="ws-box-title">
          <span>9. 城战</span>
          <span v-if="getSectionObj('cityWar').known" class="ws-badge">
            {{ getSectionObj('cityWar').data.phase === 'active' ? '交战进行中' : '筹备待命' }}
          </span>
        </div>
        <template v-if="getSectionObj('cityWar').known">
          <div class="ws-subline">
            下轮开启: {{ formatCd(getSectionObj('cityWar').data.nextOpenAt) }}
          </div>
          <div
            v-for="cf in getSectionObj('cityWar').data.fleets || []"
            :key="cf.index"
            class="ws-row"
          >
            <strong>{{ cf.index }}号城战舰队</strong>
            <span>{{ cf.state }}</span>
            <span class="ws-muted">指令 {{ cf.ordersCount ?? 0 }} 条</span>
          </div>
        </template>
        <div v-else class="ws-empty">暂无城战态势数据</div>
      </section>
    </div>
  </div>
</template>

<style scoped>
.world-container {
  margin-top: 10px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.world-map-seam {
  background: linear-gradient(135deg, #f3f9fd 0%, #e8f3fa 100%);
  border: 1px solid #c9dfed;
  border-radius: 10px;
  padding: 10px 12px;
}

.wm-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 13px;
  color: #1f4f73;
}

.wm-reward {
  margin-left: 8px;
  font-size: 12px;
  color: #2c6f4e;
  background: #e4f5ec;
  padding: 2px 8px;
  border-radius: 999px;
}

.wm-coords {
  font-size: 12px;
  color: #567387;
}

.ws-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.ws-tab {
  border: 1px solid #d4e3ed;
  background: #f6fafd;
  color: #3d5d73;
  border-radius: 999px;
  padding: 3px 11px;
  font-size: 12px;
  cursor: pointer;
}

.ws-tab.active {
  background: #287eae;
  border-color: #287eae;
  color: #fff;
  font-weight: 500;
}

.ws-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 280px), 1fr));
  gap: 10px;
}

.ws-box {
  background: #fff;
  border: 1px solid #dde8f0;
  border-radius: 9px;
  padding: 9px 11px;
  font-size: 12.5px;
}

.ws-box-title {
  font-weight: 600;
  color: #1f4e70;
  margin-bottom: 6px;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.ws-badge {
  font-size: 11px;
  font-weight: 500;
  background: #edf6fb;
  color: #287eae;
  padding: 1px 7px;
  border-radius: 999px;
}

.ws-subline {
  font-size: 11.5px;
  color: #5b7285;
  margin-bottom: 5px;
}

.ws-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  padding: 4px 0;
  border-top: 1px dashed #eef3f7;
}

.ws-muted {
  color: #6c8294;
  font-size: 11.5px;
}

.ws-empty {
  color: #8ea1b0;
  font-size: 12px;
}
</style>
