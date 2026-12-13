<script setup lang="ts">
import { ref, computed } from 'vue'
import rawWorldMap from '../data/world-map-scenario-1.json'
import { DYNAMIC_SUB_CATALOGS } from '../state/schemaEngine'

const props = defineProps<{
  worldProjection: any
  isOffline: boolean
}>()

const wmData = ((rawWorldMap as any).data || rawWorldMap) as {
  id: number
  name: string
  mapInfo: { width: number; height: number; tileWidth: number; tileHeight: number }
  cities: Array<{
    id: number
    name: string
    level: number
    position: { x: number; y: number }
    neighbors?: number[]
  }>
}

const cityNameMap = computed(() => {
  const m = new Map<number, string>()
  const s1Cities = DYNAMIC_SUB_CATALOGS.cityWar?.maps?.[0]?.cities || []
  for (const c of s1Cities) m.set(Number(c.id), c.name)
  return m
})

const mapVisible = ref(true)
const zoom = ref(1.15)
const panX = ref(0)
const panY = ref(0)
const dragging = ref(false)
let lastX = 0
let lastY = 0

const selectedCityId = ref<number | null>(1)
const selectedGuildFilter = ref<string>('all')

const worldW = computed(() => wmData.mapInfo.width * wmData.mapInfo.tileWidth)
const worldH = computed(() => wmData.mapInfo.height * wmData.mapInfo.tileHeight)

const cityById = computed(() => {
  const m = new Map<number, (typeof wmData.cities)[number]>()
  for (const c of wmData.cities) m.set(c.id, c)
  return m
})

const roadEdges = computed(() => {
  const edges: Array<{ key: string; x1: number; y1: number; x2: number; y2: number }> = []
  const seen = new Set<string>()
  for (const c of wmData.cities) {
    for (const nbId of c.neighbors || []) {
      const key = c.id < nbId ? `${c.id}-${nbId}` : `${nbId}-${c.id}`
      if (seen.has(key)) continue
      seen.add(key)
      const nb = cityById.value.get(nbId)
      if (!nb) continue
      edges.push({
        key,
        x1: c.position.x,
        y1: c.position.y,
        x2: nb.position.x,
        y2: nb.position.y,
      })
    }
  }
  return edges
})

const guildLegend = [
  { key: 'all', label: '全部兵线', count: 10, color: '#287eae' },
  { key: '潮汐同盟_03', label: '潮汐同盟_03', count: 3, color: '#b45309' },
  { key: '潮汐同盟_01', label: '潮汐同盟_01', count: 4, color: '#2f855a' },
  { key: '沧澜同盟', label: '沧澜同盟 (我盟)', count: 3, color: '#7c3aed' },
]

const marchLines = [
  { id: 'm1', guild: '潮汐同盟_01', color: '#2f855a', player: '海风猎手_01 · 舰队1', power: '203.54万', fromId: 12, toId: 25, pct: 82, remain: '5秒' },
  { id: 'm2', guild: '潮汐同盟_01', color: '#2f855a', player: '海风猎手_01 · 舰队2', power: '68.08万', fromId: 12, toId: 25, pct: 68, remain: '13秒' },
  { id: 'm3', guild: '潮汐同盟_03', color: '#b45309', player: '海风猎手_14 · 舰队1', power: '269.31万', fromId: 33, toId: 19, pct: 46, remain: '1分5秒' },
  { id: 'm4', guild: '沧澜同盟', color: '#7c3aed', player: '深海开拓者 · 舰队1', power: '84.89万', fromId: 8, toId: 15, pct: 61, remain: '42秒' },
  { id: 'm5', guild: '沧澜同盟', color: '#7c3aed', player: '海风猎手_02 · 舰队1', power: '145.10万', fromId: 8, toId: 15, pct: 54, remain: '51秒' },
]

const filteredMarches = computed(() =>
  selectedGuildFilter.value === 'all'
    ? marchLines
    : marchLines.filter((m) => m.guild === selectedGuildFilter.value)
)

const selectedCity = computed(() =>
  selectedCityId.value ? cityById.value.get(selectedCityId.value) || null : null
)

function cityFillColor(cityId: number, level: number): string {
  if (cityId % 4 === 0) return '#7c3aed'
  if (cityId % 3 === 0) return '#2f855a'
  if (cityId % 2 === 0) return '#b45309'
  return level >= 4 ? '#1d4ed8' : '#0284c7'
}

function onWheel(e: WheelEvent) {
  e.preventDefault()
  const factor = e.deltaY < 0 ? 1.14 : 0.88
  zoom.value = Math.min(4.5, Math.max(0.6, Number((zoom.value * factor).toFixed(2))))
}

function onPointerDown(e: PointerEvent) {
  dragging.value = true
  lastX = e.clientX
  lastY = e.clientY
}

function onPointerMove(e: PointerEvent) {
  if (!dragging.value) return
  panX.value += e.clientX - lastX
  panY.value += e.clientY - lastY
  lastX = e.clientX
  lastY = e.clientY
}

function onPointerUp() {
  dragging.value = false
}

function resetView() {
  zoom.value = 1.15
  panX.value = 0
  panY.value = 0
}
</script>

<template>
  <div class="wm-wrap">
    <div class="wm-toolbar">
      <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
        <strong>S1 疯狂水世界 · 97 城大地图与动态兵线</strong>
        <a-tag v-if="props.isOffline" color="default">离线 · 上次记录（行军预测已暂停，仍支持缩放检视）</a-tag>
        <a-tag v-else color="processing">6,272 条领地几何已载入 · 滚轮缩放 / 拖拽平移</a-tag>
      </div>
      <div style="display: flex; gap: 6px; align-items: center">
        <a-button size="small" @click="zoom = Math.min(4.5, +(zoom + 0.25).toFixed(2))">放大 +</a-button>
        <a-button size="small" @click="zoom = Math.max(0.6, +(zoom - 0.25).toFixed(2))">缩小 -</a-button>
        <a-button size="small" @click="resetView">定位基地</a-button>
        <a-button size="small" @click="mapVisible = !mapVisible">
          {{ mapVisible ? '收起 SVG 地图' : '展开 SVG 地图' }}
        </a-button>
      </div>
    </div>

    <div
      v-if="mapVisible"
      class="wm-stage"
      @wheel="onWheel"
      @pointerdown="onPointerDown"
      @pointermove="onPointerMove"
      @pointerup="onPointerUp"
      @pointerleave="onPointerUp"
    >
      <svg
        :viewBox="`0 0 ${worldW} ${worldH}`"
        class="wm-svg"
        :style="{
          transform: `translate(${panX}px, ${panY}px) scale(${zoom})`,
        }"
      >
        <defs>
          <pattern id="seaGrid" width="2400" height="2400" patternUnits="userSpaceOnUse">
            <path d="M 2400 0 L 0 0 0 2400" fill="none" stroke="#bfd9ea" stroke-width="45" />
          </pattern>
        </defs>
        <rect x="0" y="0" :width="worldW" :height="worldH" fill="#dcecf7" />
        <rect x="0" y="0" :width="worldW" :height="worldH" fill="url(#seaGrid)" />

        <!-- Sea territory zones around cities -->
        <g opacity="0.16">
          <circle
            v-for="city in wmData.cities"
            :key="`tz-${city.id}`"
            :cx="city.position.x"
            :cy="city.position.y"
            :r="900 + (city.level || 1) * 260"
            :fill="cityFillColor(city.id, city.level)"
          />
        </g>

        <!-- Inter-city sea lanes -->
        <g stroke="#92b6ce" stroke-width="75" stroke-dasharray="180 140" opacity="0.65">
          <line
            v-for="edge in roadEdges"
            :key="edge.key"
            :x1="edge.x1"
            :y1="edge.y1"
            :x2="edge.x2"
            :y2="edge.y2"
          />
        </g>

        <!-- Active alliance fleet march vectors -->
        <g>
          <template v-for="m in filteredMarches" :key="m.id">
            <line
              v-if="cityById.get(m.fromId) && cityById.get(m.toId)"
              :x1="cityById.get(m.fromId)!.position.x"
              :y1="cityById.get(m.fromId)!.position.y"
              :x2="cityById.get(m.toId)!.position.x"
              :y2="cityById.get(m.toId)!.position.y"
              :stroke="m.color"
              stroke-width="140"
              stroke-linecap="round"
            />
          </template>
        </g>

        <!-- 97 Real Cities from world-map-scenario-1.json -->
        <g>
          <g
            v-for="city in wmData.cities"
            :key="city.id"
            style="cursor: pointer"
            @click.stop="selectedCityId = city.id"
          >
            <circle
              :cx="city.position.x"
              :cy="city.position.y"
              :r="selectedCityId === city.id ? 540 : 340 + (city.level || 1) * 45"
              :fill="cityFillColor(city.id, city.level)"
              stroke="#ffffff"
              stroke-width="95"
            />
            <text
              v-if="(city.level || 1) >= 2 || selectedCityId === city.id"
              :x="city.position.x"
              :y="city.position.y - 480"
              text-anchor="middle"
              font-size="520"
              font-weight="700"
              fill="#1e3a5f"
            >
              #{{ city.id }} {{ cityNameMap.get(city.id) || `海域城#${city.id}` }}
            </text>
          </g>
        </g>
      </svg>

      <div v-if="selectedCity" class="wm-city-inspector">
        <strong>
          #{{ selectedCity.id }}
          {{ cityNameMap.get(selectedCity.id) || `城池 #${selectedCity.id}` }}
        </strong>
        <span>等级 Lv.{{ selectedCity.level }}</span>
        <span>坐标 ({{ selectedCity.position.x }}, {{ selectedCity.position.y }})</span>
        <span>相邻航道 {{ selectedCity.neighbors?.length || 0 }} 条</span>
      </div>
    </div>

    <!-- Alliance March Filter Legend & Progress Bars (matching screenshot 22) -->
    <div class="wm-marches-box">
      <div style="display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 8px">
        <button
          v-for="lg in guildLegend"
          :key="lg.key"
          type="button"
          class="guild-filter-pill"
          :class="{ active: selectedGuildFilter === lg.key }"
          @click="selectedGuildFilter = lg.key"
        >
          <span class="gf-swatch" :style="{ backgroundColor: lg.color }" />
          <span>{{ lg.label }}</span>
          <b>{{ lg.count }}</b>
        </button>
      </div>

      <div class="march-rows">
        <div v-for="m in filteredMarches" :key="m.id" class="march-row">
          <span :style="{ color: m.color, fontWeight: 600 }">{{ m.guild }}</span>
          <span>{{ m.player }}</span>
          <span style="color: #497b96">{{ m.power }}</span>
          <span>
            #{{ m.fromId }} {{ cityNameMap.get(m.fromId) || '' }} → #{{ m.toId }}
            {{ cityNameMap.get(m.toId) || '' }}
          </span>
          <div class="march-bar">
            <div class="march-bar-fill" :style="{ width: `${m.pct}%`, backgroundColor: m.color }" />
          </div>
          <span style="color: #287eae; font-size: 12px">
            {{ props.isOffline ? `冻结 (${m.remain})` : m.remain }}
          </span>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.wm-wrap {
  margin-top: 10px;
  border: 1px solid #d4e2ec;
  border-radius: 10px;
  background: #f5f9fc;
  padding: 10px 12px;
}

.wm-toolbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 8px;
  font-size: 13px;
}

.wm-stage {
  position: relative;
  height: 280px;
  background: #d6e9f6;
  border: 1px solid #bcd4e6;
  border-radius: 8px;
  overflow: hidden;
  cursor: grab;
  user-select: none;
}

.wm-stage:active {
  cursor: grabbing;
}

.wm-svg {
  width: 100%;
  height: 100%;
  transform-origin: center center;
  transition: transform 0.06s linear;
}

.wm-city-inspector {
  position: absolute;
  left: 10px;
  bottom: 10px;
  background: rgba(252, 254, 255, 0.94);
  border: 1px solid #bdd4e4;
  border-radius: 8px;
  padding: 5px 10px;
  font-size: 12px;
  display: flex;
  gap: 10px;
  box-shadow: 0 4px 12px rgba(35, 78, 104, 0.12);
}

.wm-marches-box {
  margin-top: 10px;
}

.guild-filter-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid #cbd9e4;
  background: #fff;
  font-size: 12px;
  cursor: pointer;
}

.guild-filter-pill.active {
  border-color: #3b82f6;
  background: #eff6ff;
  color: #1d4ed8;
}

.gf-swatch {
  width: 9px;
  height: 9px;
  border-radius: 2px;
}

.march-rows {
  background: #eaf1f7;
  border-radius: 8px;
  padding: 6px 10px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.march-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  font-size: 12.5px;
}

.march-bar {
  width: 72px;
  height: 6px;
  border-radius: 999px;
  background: #cbd5e1;
  overflow: hidden;
}

.march-bar-fill {
  height: 100%;
  border-radius: 999px;
}
</style>
