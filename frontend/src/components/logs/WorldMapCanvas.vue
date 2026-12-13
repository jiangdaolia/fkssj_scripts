<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { worldMapApi } from '../../api/worldMapApi'
import {
  MAX_WORLD_MAP_ZOOM,
  MIN_WORLD_MAP_ZOOM,
  WORLD_MAP_LAYER_DEFINITIONS,
  applyViewportPan,
  applyWheelZoom,
  buildCityRoadEdges,
  buildFallbackScenarioViewModel,
  buildGuildFilters,
  clampZoom,
  createDefaultLayerVisibility,
  createDefaultViewport,
  filterProjectedCities,
  filterProjectedFleets,
  getFleetFreezeState,
  getWorldSvgDimensions,
  mergeTerritoryRunsToRects,
  projectCitiesWithSnapshot,
  projectFleetsWithSnapshot,
  projectPositionToSvg,
  territoryRectToSvgBox,
  toggleWorldMapLayer,
} from '../../engine/worldMapDomain'
import type {
  MarchLineFilterMode,
  ProjectedCityNode,
  WorldMapConfigData,
  WorldMapLayerKey,
  WorldMapSnapshot,
  WorldMapViewportState,
  WorldPoint,
} from '../../types/worldMap'

const props = defineProps<{
  worldMap: WorldMapSnapshot | null
  nowMs: number
  snapshotUpdatedAtMs: number
  online: boolean
  runStatus: string
  stale?: boolean
  accountId?: number | null
}>()

const mapConfig = ref<WorldMapConfigData | null>(null)
const loading = ref(false)
const loadError = ref<string | null>(null)
const manualScenarioId = ref<number | null>(null)
const mapExpanded = ref(true)

const viewport = ref<WorldMapViewportState>(createDefaultViewport())
const dragging = ref(false)
let lastPointerX = 0
let lastPointerY = 0

const layerVisibility = ref<Record<WorldMapLayerKey, boolean>>(createDefaultLayerVisibility())
const selectedGuildKey = ref<string>('all')
const marchFilter = ref<MarchLineFilterMode>('all')
const citySearchKeyword = ref<string>('')
const selectedCityId = ref<number | null>(null)
const fallbackVisibleLimit = ref<number>(40)

const activeScenarioId = computed<number>(() => {
  if (manualScenarioId.value !== null && manualScenarioId.value > 0) {
    return manualScenarioId.value
  }
  const snapSid = Number(props.worldMap?.scenarioId)
  return Number.isFinite(snapSid) && snapSid >= 1 ? snapSid : 1
})

let requestSeq = 0

async function loadWorldMapConfig(scenarioId: number, forceRefresh = false): Promise<void> {
  const token = ++requestSeq
  loading.value = true
  loadError.value = null
  try {
    const data = await worldMapApi.getWorldMap({
      scenarioId,
      accountId: props.accountId ?? null,
      forceRefresh,
    })
    if (token !== requestSeq) return
    mapConfig.value = data
    layerVisibility.value = createDefaultLayerVisibility(data.layers)
    selectedGuildKey.value = 'all'
    citySearchKeyword.value = ''
    fallbackVisibleLimit.value = 40
    selectedCityId.value = data.cities[0]?.id ?? null
    viewport.value = createDefaultViewport()
  } catch (err) {
    if (token !== requestSeq) return
    loadError.value = err instanceof Error ? err.message : '加载世界地图静态数据失败'
  } finally {
    if (token === requestSeq) {
      loading.value = false
    }
  }
}

watch(
  () => props.worldMap?.scenarioId,
  (nextSid) => {
    if (typeof nextSid === 'number' && nextSid >= 1) {
      manualScenarioId.value = null
    }
  }
)

watch(
  activeScenarioId,
  (sid) => {
    void loadWorldMapConfig(sid, false)
  },
  { immediate: true }
)

const freezeState = computed(() =>
  getFleetFreezeState({
    online: props.online,
    runStatus: props.runStatus,
    stale: Boolean(props.stale),
  })
)

const svgDims = computed(() => {
  const info = mapConfig.value?.mapInfo ?? { width: 240, height: 640, tileWidth: 100, tileHeight: 75 }
  return getWorldSvgDimensions(info)
})

const mergedTerritoryRects = computed(() => {
  const cfg = mapConfig.value
  if (!cfg || !cfg.geometryAvailable || cfg.territoryRuns.length === 0) return []
  return mergeTerritoryRunsToRects(cfg.territoryRuns, cfg.mapInfo.width, cfg.mapInfo.height)
})

const projectedCities = computed<ProjectedCityNode[]>(() => {
  if (!mapConfig.value) return []
  return projectCitiesWithSnapshot(mapConfig.value, props.worldMap)
})

const cityById = computed(() => {
  const map = new Map<number, ProjectedCityNode>()
  for (const c of projectedCities.value) {
    map.set(c.id, c)
  }
  return map
})

const roadEdges = computed(() => {
  const cfg = mapConfig.value
  if (!cfg || !cfg.geometryAvailable) return []
  return buildCityRoadEdges(cfg.cities, cfg.mapInfo)
})

const projectedFleets = computed(() => {
  const info = mapConfig.value?.mapInfo ?? { width: 240, height: 640, tileWidth: 100, tileHeight: 75 }
  return projectFleetsWithSnapshot(props.worldMap, {
    nowMs: props.nowMs,
    snapshotUpdatedAtMs: props.snapshotUpdatedAtMs,
    serverTimeSec: props.worldMap?.serverTime ?? null,
    online: props.online,
    runStatus: props.runStatus,
    stale: Boolean(props.stale),
    ownGuildIndex: props.worldMap?.ownGuildIndex ?? null,
    mapInfo: info,
  })
})

const guildFilters = computed(() =>
  buildGuildFilters(projectedCities.value, projectedFleets.value, props.worldMap?.ownGuildIndex)
)

const filteredCities = computed(() =>
  filterProjectedCities(projectedCities.value, selectedGuildKey.value, citySearchKeyword.value)
)

const filteredCityIdSet = computed(() => new Set(filteredCities.value.map((c) => c.id)))

const filteredFleets = computed(() =>
  filterProjectedFleets(projectedFleets.value, selectedGuildKey.value, marchFilter.value)
)

const selectedCity = computed<ProjectedCityNode | null>(() =>
  selectedCityId.value != null ? cityById.value.get(selectedCityId.value) ?? null : null
)

const homeSvgPoint = computed<WorldPoint | null>(() => {
  if (!mapConfig.value || !props.worldMap?.home?.position) return null
  return projectPositionToSvg(props.worldMap.home.position, mapConfig.value.mapInfo)
})

const svgTerritoryBoxes = computed(() => {
  const cfg = mapConfig.value
  if (!cfg || !cfg.geometryAvailable) return []
  return mergedTerritoryRects.value.map((rect, idx) => {
    const city = cityById.value.get(rect.cityId)
    const box = territoryRectToSvgBox(rect, cfg.mapInfo)
    const dimmed =
      selectedGuildKey.value !== 'all' && !filteredCityIdSet.value.has(rect.cityId)
    return {
      key: `${rect.cityId}-${idx}`,
      cityId: rect.cityId,
      ...box,
      fill: city?.color ?? '#94a3b8',
      dimmed,
    }
  })
})

const POINT_LAYER_KEYS: readonly WorldMapLayerKey[] = [
  'mine',
  'chipMine',
  'cargo',
  'pirate',
  'boss',
  'radar',
  'resField',
]

const layerColorMap = Object.fromEntries(
  WORLD_MAP_LAYER_DEFINITIONS.map((d) => [d.key, d.color])
) as Record<WorldMapLayerKey, string>

const projectedLayerMarkers = computed(() => {
  const cfg = mapConfig.value
  const snapLayers = props.worldMap?.layers
  if (!cfg || !cfg.geometryAvailable || !snapLayers) return []

  const markers: Array<{
    key: string
    layerKey: WorldMapLayerKey
    label: string
    color: string
    point: WorldPoint
  }> = []

  for (const layerKey of POINT_LAYER_KEYS) {
    if (!layerVisibility.value[layerKey]) continue
    const layerData = snapLayers[layerKey]
    if (!layerData || layerData.known === false || !Array.isArray(layerData.items)) continue
    for (const item of layerData.items) {
      const pt = projectPositionToSvg(item.position, cfg.mapInfo)
      if (!pt) continue
      markers.push({
        key: `${layerKey}-${item.id}`,
        layerKey,
        label: item.label || item.name || layerKey,
        color: layerColorMap[layerKey] || '#287eae',
        point: pt,
      })
    }
  }
  return markers
})

const projectedTradeRoutes = computed(() => {
  const cfg = mapConfig.value
  const tradeLayer = props.worldMap?.layers?.trade
  if (
    !cfg ||
    !cfg.geometryAvailable ||
    !layerVisibility.value.trade ||
    !tradeLayer ||
    tradeLayer.known === false ||
    !Array.isArray(tradeLayer.routes)
  ) {
    return []
  }

  return tradeLayer.routes
    .map((route, idx) => {
      const from = projectPositionToSvg(route.from, cfg.mapInfo)
      const to = projectPositionToSvg(route.to, cfg.mapInfo)
      if (!from || !to) return null
      return { key: `trade-${idx}`, from, to }
    })
    .filter((item): item is NonNullable<typeof item> => item !== null)
})

const fallbackViewModel = computed(() => {
  if (!mapConfig.value || mapConfig.value.geometryAvailable) return null
  return buildFallbackScenarioViewModel({
    config: mapConfig.value,
    snapshot: props.worldMap,
    selectedGuildKey: selectedGuildKey.value,
    marchFilter: marchFilter.value,
    searchKeyword: citySearchKeyword.value,
    nowMs: props.nowMs,
    snapshotUpdatedAtMs: props.snapshotUpdatedAtMs,
    online: props.online,
    runStatus: props.runStatus,
    stale: Boolean(props.stale),
  })
})

function onToggleLayer(key: WorldMapLayerKey) {
  layerVisibility.value = toggleWorldMapLayer(layerVisibility.value, key)
}

function onWheel(e: WheelEvent) {
  viewport.value = applyWheelZoom(viewport.value, e.deltaY)
}

function onPointerDown(e: PointerEvent) {
  dragging.value = true
  lastPointerX = e.clientX
  lastPointerY = e.clientY
}

function onPointerMove(e: PointerEvent) {
  if (!dragging.value) return
  const dx = e.clientX - lastPointerX
  const dy = e.clientY - lastPointerY
  lastPointerX = e.clientX
  lastPointerY = e.clientY
  viewport.value = applyViewportPan(viewport.value, dx, dy)
}

function onPointerUp() {
  dragging.value = false
}

function zoomStep(delta: number) {
  viewport.value = {
    ...viewport.value,
    zoom: clampZoom(viewport.value.zoom + delta),
  }
}

function resetViewport() {
  viewport.value = createDefaultViewport()
}

function handleScenarioSwitch(sid: number) {
  manualScenarioId.value = sid
}

function handleReloadConfig() {
  void loadWorldMapConfig(activeScenarioId.value, true)
}

function selectCity(cityId: number) {
  selectedCityId.value = cityId
}
</script>

<template>
  <div class="wmc-root" :data-geometry-available="mapConfig?.geometryAvailable ? 'true' : 'false'">
    <!-- 顶部控制栏：赛季切换 + 冻结/在线推演徽章 + 缩放复位工具 -->
    <div class="wmc-toolbar">
      <div class="wmc-toolbar-left">
        <div v-if="(mapConfig?.availableScenarios?.length || 0) > 0" class="wmc-scenario-switch">
          <button
            v-for="sc in mapConfig!.availableScenarios"
            :key="sc.id"
            type="button"
            class="wmc-scenario-btn"
            :class="{ active: activeScenarioId === sc.id }"
            @click="handleScenarioSwitch(sc.id)"
          >
            S{{ sc.id }} {{ sc.name }} ({{ sc.cityCount }}城{{ sc.geometryAvailable ? '' : ' · 列表降级' }})
          </button>
        </div>

        <span
          class="wmc-freeze-badge"
          :class="freezeState.frozen ? `frozen-${freezeState.reason || 'offline'}` : 'live'"
          data-testid="world-map-freeze-badge"
        >
          {{ freezeState.badgeText }}
        </span>

        <span v-if="mapConfig?.geometryAvailable" class="wmc-meta-pill">
          {{ mapConfig.territoryRuns.length.toLocaleString() }} 游程 →
          {{ mergedTerritoryRects.length }} 合并矩形
        </span>
      </div>

      <div class="wmc-toolbar-right">
        <template v-if="mapConfig?.geometryAvailable">
          <button
            type="button"
            class="wmc-tool-btn"
            :disabled="viewport.zoom >= MAX_WORLD_MAP_ZOOM"
            @click="zoomStep(0.3)"
          >
            放大 +
          </button>
          <span class="wmc-zoom-val">{{ Math.round(viewport.zoom * 100) }}%</span>
          <button
            type="button"
            class="wmc-tool-btn"
            :disabled="viewport.zoom <= MIN_WORLD_MAP_ZOOM"
            @click="zoomStep(-0.3)"
          >
            缩小 -
          </button>
          <button type="button" class="wmc-tool-btn primary" @click="resetViewport">
            复位视角
          </button>
        </template>
        <button type="button" class="wmc-tool-btn" @click="handleReloadConfig">重载地图</button>
        <button type="button" class="wmc-tool-btn" @click="mapExpanded = !mapExpanded">
          {{ mapExpanded ? '收起画布' : '展开画布' }}
        </button>
      </div>
    </div>

    <!-- 冻结状态横幅：离线 / 托管休息 / 过期 / 停止时给出醒目说明 -->
    <div v-if="freezeState.frozen" class="wmc-freeze-banner" data-testid="world-map-freeze-banner">
      <strong>{{ freezeState.badgeText }}</strong>
      <span>
        当前仅展示最后已知快照，所有舰队行军坐标插值与到达倒计时均已严格冻结；您仍可自由缩放、拖拽地图与筛选城池。
      </span>
    </div>

    <div v-if="loadError" class="wmc-error-box">
      <span>加载世界地图数据失败：{{ loadError }}</span>
      <button type="button" class="wmc-tool-btn" @click="handleReloadConfig">重试</button>
    </div>

    <div v-else-if="loading && !mapConfig" class="wmc-loading-box">
      正在加载离线世界地图拓扑与领地几何...
    </div>

    <template v-else-if="mapConfig && mapExpanded">
      <!-- 联盟与兵线筛选栏（SVG 画布与 S2 降级列表共用） -->
      <div class="wmc-filter-row">
        <div class="wmc-filter-group">
          <span class="wmc-filter-label">联盟筛选:</span>
          <button
            v-for="gf in guildFilters"
            :key="gf.key"
            type="button"
            class="wmc-chip"
            :class="{ active: selectedGuildKey === gf.key }"
            @click="selectedGuildKey = gf.key"
          >
            <i class="wmc-dot" :style="{ background: gf.color }" />
            <span>{{ gf.label }}</span>
            <small>{{ gf.cityCount }}城/{{ gf.fleetCount }}队</small>
          </button>
        </div>

        <div class="wmc-filter-group">
          <span class="wmc-filter-label">兵线筛选:</span>
          <button
            type="button"
            class="wmc-chip"
            :class="{ active: marchFilter === 'all' }"
            @click="marchFilter = 'all'"
          >
            全部 ({{ projectedFleets.length }})
          </button>
          <button
            type="button"
            class="wmc-chip"
            :class="{ active: marchFilter === 'marching' }"
            @click="marchFilter = 'marching'"
          >
            行军中 ({{ projectedFleets.filter((f) => f.isMarching).length }})
          </button>
          <button
            type="button"
            class="wmc-chip"
            :class="{ active: marchFilter === 'mine' }"
            @click="marchFilter = 'mine'"
          >
            我方舰队 ({{ projectedFleets.filter((f) => f.mine).length }})
          </button>
        </div>
      </div>

      <!-- ==================== 模式 A：完整离线 SVG 世界地图画布 (geometryAvailable === true) ==================== -->
      <template v-if="mapConfig.geometryAvailable">
        <!-- 11 类地图图层显隐开关栏 -->
        <div class="wmc-layers-bar" data-testid="world-map-layers-bar">
          <span class="wmc-filter-label">11 类图层:</span>
          <button
            v-for="layer in WORLD_MAP_LAYER_DEFINITIONS"
            :key="layer.key"
            type="button"
            class="wmc-layer-btn"
            :class="{ enabled: layerVisibility[layer.key] }"
            :data-layer-key="layer.key"
            @click="onToggleLayer(layer.key)"
          >
            <i
              class="wmc-dot"
              :style="{ background: layerVisibility[layer.key] ? layer.color : '#cbd5e1' }"
            />
            <span>{{ layer.label }}</span>
          </button>
        </div>

        <!-- 交互式 SVG 舞台 -->
        <div
          class="wmc-stage"
          :class="{ dragging }"
          @wheel.prevent="onWheel"
          @pointerdown="onPointerDown"
          @pointermove="onPointerMove"
          @pointerup="onPointerUp"
          @pointerleave="onPointerUp"
        >
          <svg
            class="wmc-svg"
            :viewBox="`0 0 ${svgDims.width} ${svgDims.height}`"
            :style="{
              transform: `translate(${viewport.panX}px, ${viewport.panY}px) scale(${viewport.zoom})`,
            }"
          >
            <defs>
              <pattern
                id="fkssjSeaGridPattern"
                width="2400"
                height="2400"
                patternUnits="userSpaceOnUse"
              >
                <path
                  d="M 2400 0 L 0 0 0 2400"
                  fill="none"
                  stroke="#c3dceb"
                  stroke-width="36"
                />
              </pattern>
            </defs>

            <!-- 浅海蓝底图与经纬网格 -->
            <rect x="0" y="0" :width="svgDims.width" :height="svgDims.height" fill="#dfeff9" />
            <rect
              x="0"
              y="0"
              :width="svgDims.width"
              :height="svgDims.height"
              fill="url(#fkssjSeaGridPattern)"
            />

            <!-- 图层 1：领地游程纵向合并后的无损矩形色块 -->
            <g v-if="layerVisibility.territory" class="svg-layer-territory">
              <rect
                v-for="box in svgTerritoryBoxes"
                :key="box.key"
                :x="box.x"
                :y="box.y"
                :width="box.width"
                :height="box.height"
                :fill="box.fill"
                :fill-opacity="box.dimmed ? 0.08 : 0.24"
                stroke="#ffffff"
                stroke-opacity="0.45"
                stroke-width="28"
                @click.stop="selectCity(box.cityId)"
              />
            </g>

            <!-- 城池相邻航道连线 -->
            <g class="svg-layer-roads" stroke="#7ca7c4" stroke-width="64" stroke-dasharray="160 120" opacity="0.65">
              <line
                v-for="edge in roadEdges"
                :key="edge.key"
                :x1="edge.x1"
                :y1="edge.y1"
                :x2="edge.x2"
                :y2="edge.y2"
              />
            </g>

            <!-- 图层 9：贸易航线 -->
            <g v-if="layerVisibility.trade && projectedTradeRoutes.length > 0" class="svg-layer-trade">
              <line
                v-for="tr in projectedTradeRoutes"
                :key="tr.key"
                :x1="tr.from.x"
                :y1="tr.from.y"
                :x2="tr.to.x"
                :y2="tr.to.y"
                stroke="#059669"
                stroke-width="110"
                stroke-dasharray="220 120"
                opacity="0.85"
              />
            </g>

            <!-- 基地坐标标记 -->
            <g v-if="homeSvgPoint" class="svg-layer-home">
              <circle
                :cx="homeSvgPoint.x"
                :cy="homeSvgPoint.y"
                r="420"
                fill="#0ea5e9"
                fill-opacity="0.22"
                stroke="#0284c7"
                stroke-width="70"
              />
              <circle :cx="homeSvgPoint.x" :cy="homeSvgPoint.y" r="170" fill="#0369a1" />
              <text
                :x="homeSvgPoint.x"
                :y="homeSvgPoint.y - 480"
                text-anchor="middle"
                font-size="440"
                font-weight="700"
                fill="#0c4a6e"
              >
                基地
              </text>
            </g>

            <!-- 城池节点（始终展示拓扑锚点，点击可检视详情） -->
            <g class="svg-layer-cities">
              <g
                v-for="city in projectedCities"
                :key="city.id"
                class="svg-city-node"
                @click.stop="selectCity(city.id)"
              >
                <template v-if="city.svgPoint">
                  <circle
                    v-if="city.battling"
                    :cx="city.svgPoint.x"
                    :cy="city.svgPoint.y"
                    r="460"
                    fill="#ef4444"
                    fill-opacity="0.24"
                    stroke="#dc2626"
                    stroke-width="60"
                  />
                  <circle
                    :cx="city.svgPoint.x"
                    :cy="city.svgPoint.y"
                    :r="selectedCityId === city.id ? 330 : 210 + Math.min(city.level, 5) * 26"
                    :fill="city.color"
                    :fill-opacity="selectedGuildKey !== 'all' && !filteredCityIdSet.has(city.id) ? 0.3 : 0.95"
                    :stroke="selectedCityId === city.id ? '#0f172a' : '#ffffff'"
                    :stroke-width="selectedCityId === city.id ? 90 : 52"
                  />
                  <!-- 图层 11：城池名称开关（选中城池或开启 names 图层时渲染） -->
                  <text
                    v-if="layerVisibility.names || selectedCityId === city.id"
                    :x="city.svgPoint.x"
                    :y="city.svgPoint.y + 520"
                    text-anchor="middle"
                    font-size="420"
                    font-weight="600"
                    fill="#1e3a52"
                  >
                    {{ city.name }}
                  </text>
                </template>
              </g>
            </g>

            <!-- 图层 3~8、10：矿点/硅矿/货轮/海盗/世界BOSS/联盟情报/资源地标记 -->
            <g class="svg-layer-poi">
              <g v-for="mk in projectedLayerMarkers" :key="mk.key">
                <rect
                  :x="mk.point.x - 190"
                  :y="mk.point.y - 190"
                  width="380"
                  height="380"
                  rx="80"
                  :fill="mk.color"
                  stroke="#ffffff"
                  stroke-width="50"
                />
                <text
                  :x="mk.point.x"
                  :y="mk.point.y - 260"
                  text-anchor="middle"
                  font-size="360"
                  font-weight="600"
                  :fill="mk.color"
                >
                  {{ mk.label }}
                </text>
              </g>
            </g>

            <!-- 图层 2：舰队行军路线与当前位置（在线平滑插值 / 离线与休息严格冻结） -->
            <g v-if="layerVisibility.marches" class="svg-layer-marches">
              <g v-for="fl in filteredFleets" :key="fl.id">
                <line
                  v-if="fl.fromSvg && fl.toSvg"
                  :x1="fl.fromSvg.x"
                  :y1="fl.fromSvg.y"
                  :x2="fl.toSvg.x"
                  :y2="fl.toSvg.y"
                  :stroke="fl.color"
                  stroke-width="115"
                  stroke-linecap="round"
                  :stroke-dasharray="fl.frozen ? '200 160' : undefined"
                  opacity="0.82"
                />
                <g v-if="fl.currentSvg">
                  <circle
                    :cx="fl.currentSvg.x"
                    :cy="fl.currentSvg.y"
                    r="280"
                    :fill="fl.frozen ? '#f59e0b' : fl.color"
                    stroke="#ffffff"
                    stroke-width="65"
                  />
                  <text
                    :x="fl.currentSvg.x"
                    :y="fl.currentSvg.y - 360"
                    text-anchor="middle"
                    font-size="380"
                    font-weight="700"
                    fill="#0f172a"
                  >
                    {{ fl.name }} {{ fl.progressPercent }}%{{ fl.frozen ? ' (冻结)' : '' }}
                  </text>
                </g>
              </g>
            </g>
          </svg>

          <div class="wmc-stage-hint">
            滚轮缩放 · 按住左键拖拽平移 · 点击城池查看归属与邻城拓扑
          </div>
        </div>

        <!-- 选中城池详情条 + 舰队行军进度条面板 -->
        <div class="wmc-bottom-grid">
          <div v-if="selectedCity" class="wmc-detail-card">
            <div class="wmc-detail-head">
              <div>
                <strong>{{ selectedCity.name }}</strong>
                <span class="wmc-sub-badge">#{{ selectedCity.id }} · Lv.{{ selectedCity.level }}</span>
                <span
                  class="wmc-guild-tag"
                  :style="{ borderColor: selectedCity.color, color: selectedCity.color }"
                >
                  {{ selectedCity.ownerGuildName }}
                </span>
                <span v-if="selectedCity.battling" class="wmc-battle-tag">交战中</span>
              </div>
              <span class="wmc-coords-mini">
                ({{ selectedCity.position.x }}, {{ selectedCity.position.y }})
              </span>
            </div>
            <div class="wmc-detail-meta">
              <span>进攻 {{ selectedCity.attackTotal }} / 防守 {{ selectedCity.defenceTotal }}</span>
              <span v-if="selectedCity.task">状态: {{ selectedCity.task }}</span>
            </div>
            <div v-if="selectedCity.neighbors.length > 0" class="wmc-neighbors-row">
              <span class="wmc-filter-label">相邻航道:</span>
              <button
                v-for="(nbId, nIdx) in selectedCity.neighbors"
                :key="nbId"
                type="button"
                class="wmc-nb-btn"
                @click="selectCity(nbId)"
              >
                {{ selectedCity.neighborNames[nIdx] }}
              </button>
            </div>
          </div>

          <div class="wmc-fleets-card">
            <div class="wmc-card-subtitle">
              <strong>舰队行军兵线 ({{ filteredFleets.length }})</strong>
              <span class="wmc-sub-muted">{{ freezeState.badgeText }}</span>
            </div>
            <div v-if="filteredFleets.length === 0" class="wmc-empty-note">
              当前筛选条件下暂无舰队兵线
            </div>
            <div v-else class="wmc-fleet-list">
              <div v-for="fl in filteredFleets" :key="fl.id" class="wmc-fleet-item">
                <div class="wmc-fleet-top">
                  <div>
                    <i class="wmc-dot" :style="{ background: fl.color }" />
                    <strong>{{ fl.name }}</strong>
                    <span class="wmc-sub-badge">{{ fl.guildName }}</span>
                    <span class="wmc-sub-muted">战力 {{ fl.powerText }}</span>
                  </div>
                  <span class="wmc-fleet-cd" :class="{ frozen: fl.frozen }">
                    {{ fl.remainingText }}
                  </span>
                </div>
                <div class="wmc-fleet-task">{{ fl.task }}</div>
                <div v-if="fl.isMarching" class="wmc-progress-track">
                  <div
                    class="wmc-progress-fill"
                    :class="{ frozen: fl.frozen }"
                    :style="{ width: `${fl.progressPercent}%`, background: fl.frozen ? '#d97706' : fl.color }"
                  />
                </div>
              </div>
            </div>
          </div>
        </div>
      </template>

      <!-- ==================== 模式 B：缺省几何优雅降级列表视图 (geometryAvailable === false，如 S2 281 城) ==================== -->
      <div
        v-else-if="fallbackViewModel"
        class="wmc-fallback-panel"
        data-testid="world-map-fallback-view"
      >
        <div class="wmc-fallback-banner">
          <div>
            <strong>
              S{{ fallbackViewModel.scenarioId }} {{ fallbackViewModel.scenarioName }} · 结构化城池与兵线降级视图
            </strong>
            <p class="wmc-fallback-desc">{{ fallbackViewModel.fallbackReason }}</p>
          </div>
          <span class="wmc-meta-pill">
            城池名录 {{ fallbackViewModel.filteredCities.length }} / {{ fallbackViewModel.totalCities }} 座
          </span>
        </div>

        <div class="wmc-fallback-search">
          <input
            v-model="citySearchKeyword"
            type="text"
            class="wmc-search-input"
            placeholder="按城池名称、城池 ID 或所属联盟检索（支持 S2 全部 281 座城池）..."
          />
          <button
            v-if="citySearchKeyword"
            type="button"
            class="wmc-tool-btn"
            @click="citySearchKeyword = ''"
          >
            清空
          </button>
        </div>

        <div class="wmc-fallback-grid">
          <!-- 左侧：结构化城池名录与邻接拓扑 -->
          <div class="wmc-fallback-cities">
            <div class="wmc-card-subtitle">
              <strong>城池名录与归属拓扑 ({{ fallbackViewModel.filteredCities.length }})</strong>
              <span class="wmc-sub-muted">展示前 {{ Math.min(fallbackVisibleLimit, fallbackViewModel.filteredCities.length) }} 条</span>
            </div>

            <div class="wmc-city-table">
              <div
                v-for="city in fallbackViewModel.filteredCities.slice(0, fallbackVisibleLimit)"
                :key="city.id"
                class="wmc-city-row"
              >
                <div class="wmc-city-row-head">
                  <div>
                    <i class="wmc-dot" :style="{ background: city.color }" />
                    <strong>{{ city.name }}</strong>
                    <span class="wmc-sub-badge">#{{ city.id }} · Lv.{{ city.level }}</span>
                    <span v-if="city.battling" class="wmc-battle-tag">交战中</span>
                  </div>
                  <span
                    class="wmc-guild-tag"
                    :style="{ borderColor: city.color, color: city.color }"
                  >
                    {{ city.ownerGuildName }}
                  </span>
                </div>
                <div class="wmc-city-row-sub">
                  <span>坐标 ({{ city.position.x }}, {{ city.position.y }})</span>
                  <span v-if="city.neighborNames.length > 0">
                    邻城: {{ city.neighborNames.join(' / ') }}
                  </span>
                </div>
              </div>
              <div v-if="fallbackViewModel.filteredCities.length === 0" class="wmc-empty-note">
                未匹配到符合条件的城池
              </div>
            </div>

            <div
              v-if="fallbackViewModel.filteredCities.length > fallbackVisibleLimit"
              class="wmc-load-more"
            >
              <button
                type="button"
                class="wmc-tool-btn"
                @click="fallbackVisibleLimit += 60"
              >
                展开更多城池（剩余 {{ fallbackViewModel.filteredCities.length - fallbackVisibleLimit }} 座）
              </button>
              <button
                type="button"
                class="wmc-tool-btn"
                @click="fallbackVisibleLimit = fallbackViewModel.filteredCities.length"
              >
                全部显示 ({{ fallbackViewModel.filteredCities.length }})
              </button>
            </div>
          </div>

          <!-- 右侧：舰队行军进度条列表 -->
          <div class="wmc-fleets-card">
            <div class="wmc-card-subtitle">
              <strong>舰队行军进度列表 ({{ fallbackViewModel.filteredFleets.length }})</strong>
              <span class="wmc-sub-muted">{{ fallbackViewModel.freezeState.badgeText }}</span>
            </div>
            <div v-if="fallbackViewModel.filteredFleets.length === 0" class="wmc-empty-note">
              当前筛选条件下暂无舰队行军记录
            </div>
            <div v-else class="wmc-fleet-list">
              <div v-for="fl in fallbackViewModel.filteredFleets" :key="fl.id" class="wmc-fleet-item">
                <div class="wmc-fleet-top">
                  <div>
                    <i class="wmc-dot" :style="{ background: fl.color }" />
                    <strong>{{ fl.name }}</strong>
                    <span class="wmc-sub-badge">{{ fl.guildName }}</span>
                    <span class="wmc-sub-muted">战力 {{ fl.powerText }}</span>
                  </div>
                  <span class="wmc-fleet-cd" :class="{ frozen: fl.frozen }">
                    {{ fl.remainingText }}
                  </span>
                </div>
                <div class="wmc-fleet-task">
                  {{ fl.task }} · 进度 {{ fl.progressPercent }}%
                </div>
                <div class="wmc-progress-track">
                  <div
                    class="wmc-progress-fill"
                    :class="{ frozen: fl.frozen }"
                    :style="{ width: `${fl.progressPercent}%`, background: fl.frozen ? '#d97706' : fl.color }"
                  />
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </template>
  </div>
</template>

<style scoped>
.wmc-root {
  margin-top: 8px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.wmc-toolbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.wmc-toolbar-left,
.wmc-toolbar-right {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}

.wmc-scenario-switch {
  display: inline-flex;
  flex-wrap: wrap;
  gap: 4px;
}

.wmc-scenario-btn {
  border: 1px solid #c3dceb;
  background: #ffffff;
  color: #315670;
  border-radius: 6px;
  padding: 2px 9px;
  font-size: 11.5px;
  cursor: pointer;
}

.wmc-scenario-btn.active {
  background: #287eae;
  border-color: #287eae;
  color: #ffffff;
  font-weight: 600;
}

.wmc-freeze-badge {
  font-size: 11.5px;
  padding: 2px 8px;
  border-radius: 999px;
  font-weight: 600;
}

.wmc-freeze-badge.live {
  background: #e6f6ed;
  color: #1f7a49;
  border: 1px solid #b5e4c9;
}

.wmc-freeze-badge.frozen-offline,
.wmc-freeze-badge.frozen-stopped,
.wmc-freeze-badge.frozen-stale {
  background: #fff4e5;
  color: #b45309;
  border: 1px solid #f5cba0;
}

.wmc-freeze-badge.frozen-resting {
  background: #fef9e7;
  color: #9a6700;
  border: 1px solid #f2d57e;
}

.wmc-meta-pill {
  font-size: 11px;
  color: #486980;
  background: #eef6fb;
  border: 1px solid #d2e4f0;
  border-radius: 999px;
  padding: 2px 8px;
}

.wmc-tool-btn {
  border: 1px solid #c5dbea;
  background: #ffffff;
  color: #2c4e66;
  border-radius: 6px;
  padding: 2px 8px;
  font-size: 11.5px;
  cursor: pointer;
}

.wmc-tool-btn:hover:not(:disabled) {
  background: #edf6fb;
  border-color: #287eae;
}

.wmc-tool-btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.wmc-tool-btn.primary {
  background: #507aa4;
  border-color: #507aa4;
  color: #ffffff;
}

.wmc-zoom-val {
  font-size: 11.5px;
  color: #3e5f76;
  min-width: 38px;
  text-align: center;
}

.wmc-freeze-banner {
  background: #fff8eb;
  border: 1px solid #f3d29b;
  border-radius: 8px;
  padding: 6px 10px;
  font-size: 12px;
  color: #8a5108;
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}

.wmc-error-box,
.wmc-loading-box {
  background: #ffffff;
  border: 1px solid #d5e5f0;
  border-radius: 8px;
  padding: 12px;
  font-size: 12.5px;
  color: #4b687c;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.wmc-error-box {
  border-color: #f3c2c2;
  color: #a63434;
  background: #fff7f7;
}

.wmc-filter-row,
.wmc-layers-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  background: #ffffff;
  border: 1px solid #d8e7f2;
  border-radius: 8px;
  padding: 6px 9px;
}

.wmc-filter-group {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
}

.wmc-filter-label {
  font-size: 11.5px;
  color: #5a7588;
  font-weight: 600;
}

.wmc-chip,
.wmc-layer-btn {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  border: 1px solid #d2e2ee;
  background: #f8fbfd;
  color: #36566c;
  border-radius: 999px;
  padding: 2px 8px;
  font-size: 11.5px;
  cursor: pointer;
}

.wmc-chip.active,
.wmc-layer-btn.enabled {
  background: #e9f4fb;
  border-color: #287eae;
  color: #164f73;
  font-weight: 600;
}

.wmc-chip small {
  color: #6b8496;
  font-size: 10.5px;
}

.wmc-dot {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  flex-shrink: 0;
}

.wmc-stage {
  position: relative;
  width: 100%;
  height: 360px;
  overflow: hidden;
  border-radius: 10px;
  border: 1px solid #bdd7e8;
  background: #dfeff9;
  cursor: grab;
  user-select: none;
  touch-action: none;
}

.wmc-stage.dragging {
  cursor: grabbing;
}

.wmc-svg {
  width: 100%;
  height: 100%;
  transform-origin: center center;
  display: block;
}

.svg-city-node {
  cursor: pointer;
}

.wmc-stage-hint {
  position: absolute;
  right: 8px;
  bottom: 6px;
  font-size: 11px;
  color: #3d617a;
  background: rgba(255, 255, 255, 0.85);
  border: 1px solid #cde0ec;
  border-radius: 6px;
  padding: 2px 7px;
  pointer-events: none;
}

.wmc-bottom-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr));
  gap: 8px;
}

.wmc-detail-card,
.wmc-fleets-card,
.wmc-fallback-cities {
  background: #ffffff;
  border: 1px solid #d7e6f1;
  border-radius: 8px;
  padding: 9px 11px;
  font-size: 12px;
}

.wmc-detail-head,
.wmc-card-subtitle,
.wmc-fleet-top,
.wmc-city-row-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}

.wmc-detail-meta {
  margin-top: 6px;
  display: flex;
  gap: 12px;
  color: #526f84;
  font-size: 11.5px;
}

.wmc-neighbors-row {
  margin-top: 7px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
}

.wmc-nb-btn {
  border: 1px solid #cfe1ee;
  background: #f5fafd;
  color: #286a94;
  border-radius: 5px;
  padding: 1px 7px;
  font-size: 11px;
  cursor: pointer;
}

.wmc-nb-btn:hover {
  background: #e5f2fa;
}

.wmc-sub-badge {
  margin-left: 5px;
  font-size: 11px;
  color: #5d778a;
  background: #f1f6fa;
  border-radius: 4px;
  padding: 1px 5px;
}

.wmc-guild-tag {
  margin-left: 5px;
  font-size: 11px;
  border: 1px solid;
  border-radius: 999px;
  padding: 0 6px;
}

.wmc-battle-tag {
  margin-left: 5px;
  font-size: 11px;
  background: #fee2e2;
  color: #b91c1c;
  border-radius: 999px;
  padding: 1px 6px;
  font-weight: 600;
}

.wmc-coords-mini,
.wmc-sub-muted {
  font-size: 11px;
  color: #678094;
}

.wmc-fleet-list {
  margin-top: 7px;
  display: flex;
  flex-direction: column;
  gap: 7px;
  max-height: 240px;
  overflow-y: auto;
}

.wmc-fleet-item {
  border: 1px solid #e4eef5;
  background: #fafdff;
  border-radius: 7px;
  padding: 6px 8px;
}

.wmc-fleet-task {
  margin-top: 3px;
  font-size: 11.5px;
  color: #4f6c80;
}

.wmc-fleet-cd {
  font-size: 11.5px;
  font-weight: 600;
  color: #287eae;
}

.wmc-fleet-cd.frozen {
  color: #b45309;
}

.wmc-progress-track {
  margin-top: 5px;
  width: 100%;
  height: 6px;
  background: #e5eff6;
  border-radius: 999px;
  overflow: hidden;
}

.wmc-progress-fill {
  height: 100%;
  border-radius: 999px;
  transition: width 0.35s linear;
}

.wmc-progress-fill.frozen {
  transition: none;
}

.wmc-fallback-panel {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.wmc-fallback-banner {
  background: #eef6fc;
  border: 1px solid #bdd9ec;
  border-radius: 8px;
  padding: 8px 11px;
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 12px;
  color: #1f4f73;
}

.wmc-fallback-desc {
  margin: 3px 0 0;
  font-size: 11.5px;
  color: #4c6d84;
}

.wmc-fallback-search {
  display: flex;
  gap: 6px;
}

.wmc-search-input {
  flex: 1;
  border: 1px solid #c9ddeb;
  border-radius: 7px;
  padding: 5px 10px;
  font-size: 12px;
  color: #233c4d;
  background: #ffffff;
  outline: none;
}

.wmc-search-input:focus {
  border-color: #287eae;
}

.wmc-fallback-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr);
  gap: 8px;
}

@media (max-width: 768px) {
  .wmc-fallback-grid {
    grid-template-columns: 1fr;
  }
}

.wmc-city-table {
  margin-top: 7px;
  max-height: 300px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.wmc-city-row {
  border: 1px solid #e6eff6;
  background: #fafdff;
  border-radius: 7px;
  padding: 6px 8px;
}

.wmc-city-row-sub {
  margin-top: 3px;
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 6px;
  font-size: 11px;
  color: #627d91;
}

.wmc-load-more {
  margin-top: 7px;
  display: flex;
  gap: 6px;
  justify-content: center;
}

.wmc-empty-note {
  margin-top: 8px;
  color: #7d94a6;
  font-size: 12px;
  text-align: center;
  padding: 10px 0;
}
</style>
