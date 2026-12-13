import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { createWorldMapApi } from '../api/worldMapApi'
import {
  WORLD_MAP_LAYER_DEFINITIONS,
  applyWheelZoom,
  buildCityRoadEdges,
  buildFallbackScenarioViewModel,
  buildGuildFilters,
  createDefaultLayerVisibility,
  createDefaultViewport,
  filterProjectedCities,
  filterProjectedFleets,
  getFleetFreezeState,
  getWorldSvgDimensions,
  interpolateFleetMarch,
  mergeTerritoryRunsToRects,
  projectCitiesWithSnapshot,
  projectPositionToSvg,
  territoryRectToSvgBox,
  toggleWorldMapLayer,
} from '../engine/worldMapDomain'
import type {
  TerritoryRun,
  WorldMapConfigData,
  WorldMapInfo,
  WorldMapSnapshot,
  WorldMapSnapshotFleet,
} from '../types/worldMap'

const REPO_ROOT = resolve(__dirname, '../../..')
const S1_RAW = JSON.parse(
  readFileSync(resolve(REPO_ROOT, 'backend/assets/world-map-scenario-1.json'), 'utf-8')
).data as {
  id: number
  name: string
  mapInfo: WorldMapInfo
  cities: WorldMapConfigData['cities']
  territoryRuns: TerritoryRun[]
}
const SEED_CATALOG = JSON.parse(
  readFileSync(resolve(REPO_ROOT, 'backend/assets/merged-offline-seed-catalog.json'), 'utf-8')
) as {
  dynamicSubCatalogs: {
    cityWar: {
      maps: Array<{
        id: number
        name: string
        mapInfo: WorldMapInfo
        cities: WorldMapConfigData['cities']
      }>
    }
  }
}

describe('世界地图纯函数领域模块 (worldMapDomain)', () => {
  it('使用真实 world-map-scenario-1.json 严格验证 6,272 条领地游程纵向合并：总面积严格等于 240×640=153,600、零重叠、逐格 cityId 零偏差', () => {
    const { width, height } = S1_RAW.mapInfo
    expect(width).toBe(240)
    expect(height).toBe(640)
    expect(S1_RAW.territoryRuns).toHaveLength(6272)

    const mergedRects = mergeTerritoryRunsToRects(S1_RAW.territoryRuns, width, height)

    // 纵向合并后矩形数量应远少于原始 6,272 条游程（S1 实际可无损合并为 97 块矩形）
    expect(mergedRects.length).toBeGreaterThan(0)
    expect(mergedRects.length).toBeLessThan(S1_RAW.territoryRuns.length)

    // 1. 独立真值表：直接从原始 6,272 条游程逐格展开 153,600 个格子
    const totalCells = width * height
    expect(totalCells).toBe(153_600)
    const expectedGrid = new Int32Array(totalCells)
    for (const [cityId, startIdx, length] of S1_RAW.territoryRuns) {
      for (let offset = 0; offset < length; offset += 1) {
        expectedGrid[startIdx + offset] = cityId
      }
    }

    // 2. 用合并后的矩形逐格重建网格，严格校验面积守恒、零重叠与逐格 cityId 一致性
    const actualGrid = new Int32Array(totalCells)
    const visitCount = new Uint8Array(totalCells)
    let totalMergedArea = 0

    for (const rect of mergedRects) {
      expect(rect.x).toBeGreaterThanOrEqual(0)
      expect(rect.y).toBeGreaterThanOrEqual(0)
      expect(rect.width).toBeGreaterThan(0)
      expect(rect.height).toBeGreaterThan(0)
      expect(rect.x + rect.width).toBeLessThanOrEqual(width)
      expect(rect.y + rect.height).toBeLessThanOrEqual(height)

      totalMergedArea += rect.width * rect.height
      for (let row = rect.y; row < rect.y + rect.height; row += 1) {
        const rowBase = row * width
        for (let col = rect.x; col < rect.x + rect.width; col += 1) {
          const idx = rowBase + col
          visitCount[idx] += 1
          actualGrid[idx] = rect.cityId
        }
      }
    }

    expect(totalMergedArea).toBe(153_600)

    let overlapCount = 0
    let mismatchCount = 0
    for (let i = 0; i < totalCells; i += 1) {
      if (visitCount[i] !== 1) overlapCount += 1
      if (actualGrid[i] !== expectedGrid[i]) mismatchCount += 1
    }

    expect(overlapCount).toBe(0)
    expect(mismatchCount).toBe(0)
  })

  it('跨行领地游程能正确按行切分并对同城同宽相邻行无损纵向合并', () => {
    // 宽度 10 × 高度 4：
    // city 7 覆盖第 0 行 col 8..9 + 第 1 行 col 0..9 + 第 2 行 col 0..9（跨两行单条 run）
    // 以及第 1 行 col 0..9 与第 2 行 col 0..9 应纵向合并为一个 10×2 矩形
    const runs: TerritoryRun[] = [
      [1, 0, 8],
      [7, 8, 22], // row 0: [8..9] (w=2); row 1: [0..9] (w=10); row 2: [0..9] (w=10)
      [2, 30, 10],
    ]
    const rects = mergeTerritoryRunsToRects(runs, 10, 4)

    expect(rects).toEqual([
      { cityId: 1, x: 0, y: 0, width: 8, height: 1 },
      { cityId: 2, x: 0, y: 3, width: 10, height: 1 },
      { cityId: 7, x: 0, y: 1, width: 10, height: 2 },
      { cityId: 7, x: 8, y: 0, width: 2, height: 1 },
    ])
    const area = rects.reduce((sum, r) => sum + r.width * r.height, 0)
    expect(area).toBe(40)
  })

  it('等距坐标投影、领地矩形 SVG 映射、无向航道连线与视口缩放复位边界正确', () => {
    const dims = getWorldSvgDimensions(S1_RAW.mapInfo)
    expect(dims).toEqual({ width: 24_000, height: 24_000 })

    // 网格坐标（例如 mock_engine 中的 home_pos {x: 118, y: 316}）映射至 SVG 世界坐标
    const homeSvg = projectPositionToSvg({ x: 118, y: 316 }, S1_RAW.mapInfo)
    expect(homeSvg).toEqual({ x: 11_850, y: 11_850 })

    // 已是世界像素坐标（例如 S1 城池 position {x: 1250, y: 1200}）保持原值
    const citySvg = projectPositionToSvg({ x: 1250, y: 1200 }, S1_RAW.mapInfo)
    expect(citySvg).toEqual({ x: 1250, y: 1200 })

    // 非法坐标不渲染返回 null
    expect(projectPositionToSvg(null, S1_RAW.mapInfo)).toBeNull()
    expect(projectPositionToSvg({ x: Number.NaN, y: 100 }, S1_RAW.mapInfo)).toBeNull()

    // 领地矩形投影与城池 1 坐标对齐验证
    const box = territoryRectToSvgBox(
      { cityId: 1, x: 0, y: 0, width: 24, height: 64 },
      S1_RAW.mapInfo
    )
    expect(box).toEqual({ x: 0, y: 0, width: 2400, height: 2400 })

    // S1 97 座城池航道连线应去重无向
    const edges = buildCityRoadEdges(S1_RAW.cities, S1_RAW.mapInfo)
    expect(edges.length).toBeGreaterThan(90)
    const keys = new Set(edges.map((e) => e.key))
    expect(keys.size).toBe(edges.length)

    // 滚轮缩放应限制在合法区间并支持一键复位
    const v0 = createDefaultViewport()
    const zoomedIn = applyWheelZoom(v0, -120)
    expect(zoomedIn.zoom).toBeGreaterThan(v0.zoom)
    const zoomedOut = applyWheelZoom({ zoom: 0.5, panX: 10, panY: 20 }, 120)
    expect(zoomedOut.zoom).toBeGreaterThanOrEqual(0.5)
  })

  it('在线正常运行时按起止坐标与时间戳平滑插值；离线、停止、过期与托管休息态严格冻结坐标与倒计时', () => {
    const startSec = 1_797_138_900
    const endSec = 1_797_139_100 // 总航程 200 秒
    const serverSec = 1_797_138_950 // 快照时刻刚好在 25% (已走 50s，剩 150s)
    const snapUpdatedAtMs = 1_797_138_950_000

    const fleet: WorldMapSnapshotFleet = {
      id: 'fleet_1',
      name: '第一主力舰队',
      mine: true,
      guildIndex: 1,
      guildName: '沧澜同盟',
      power: 645_000,
      durability: 96,
      maxDura: 100,
      position: { x: 2500, y: 1200 },
      status: 'marching',
      task: '前往太阳岛驻防',
      route: {
        startAt: startSec,
        endAt: endSec,
        from: { x: 1000, y: 1200 },
        to: { x: 7000, y: 5200 },
        progress: 0.25,
        remainingSeconds: 150,
      },
    }

    // 1. 在线正常运行：时间推进 50 秒（到达 50% 航程，剩 100 秒）
    const onlineHalfway = interpolateFleetMarch(fleet, {
      nowMs: snapUpdatedAtMs + 50_000,
      snapshotUpdatedAtMs: snapUpdatedAtMs,
      serverTimeSec: serverSec,
      online: true,
      runStatus: 'running',
      stale: false,
      mapInfo: S1_RAW.mapInfo,
    })
    expect(onlineHalfway.frozen).toBe(false)
    expect(onlineHalfway.progress).toBeCloseTo(0.5, 4)
    expect(onlineHalfway.progressPercent).toBe(50)
    expect(onlineHalfway.remainingSeconds).toBe(100)
    expect(onlineHalfway.currentSvg).toEqual({ x: 4000, y: 3200 })

    // 继续推进 50 秒（到达 75% 航程，剩 50 秒）
    const onlineThreeQuarters = interpolateFleetMarch(fleet, {
      nowMs: snapUpdatedAtMs + 100_000,
      snapshotUpdatedAtMs: snapUpdatedAtMs,
      serverTimeSec: serverSec,
      online: true,
      runStatus: 'running',
      stale: false,
      mapInfo: S1_RAW.mapInfo,
    })
    expect(onlineThreeQuarters.progress).toBeCloseTo(0.75, 4)
    expect(onlineThreeQuarters.remainingSeconds).toBe(50)
    expect(onlineThreeQuarters.currentSvg).toEqual({ x: 5500, y: 4200 })

    // 2. 托管休息态（resting）：哪怕角色仍标记 online=true 且 nowMs 往后走 10 分钟，也必须严格冻结在快照 25% 位置！
    const restingState = getFleetFreezeState({
      online: true,
      runStatus: 'resting',
      stale: false,
    })
    expect(restingState.frozen).toBe(true)
    expect(restingState.reason).toBe('resting')
    expect(restingState.badgeText).toContain('托管休息')

    const restingFrozen = interpolateFleetMarch(fleet, {
      nowMs: snapUpdatedAtMs + 600_000,
      snapshotUpdatedAtMs: snapUpdatedAtMs,
      serverTimeSec: serverSec,
      online: true,
      runStatus: 'resting',
      stale: false,
      mapInfo: S1_RAW.mapInfo,
    })
    expect(restingFrozen.frozen).toBe(true)
    expect(restingFrozen.freezeReason).toBe('resting')
    expect(restingFrozen.progress).toBeCloseTo(0.25, 4)
    expect(restingFrozen.remainingSeconds).toBe(150)
    expect(restingFrozen.currentSvg).toEqual({ x: 2500, y: 2200 })

    // 3. 离线态（online=false）：同样严格冻结且显示离线冻结标识
    const offlineFrozen = interpolateFleetMarch(fleet, {
      nowMs: snapUpdatedAtMs + 600_000,
      snapshotUpdatedAtMs: snapUpdatedAtMs,
      serverTimeSec: serverSec,
      online: false,
      runStatus: 'stopped',
      stale: false,
      mapInfo: S1_RAW.mapInfo,
    })
    expect(offlineFrozen.frozen).toBe(true)
    expect(offlineFrozen.freezeReason).toBe('offline')
    expect(offlineFrozen.freezeBadgeText).toContain('离线冻结')
    expect(offlineFrozen.progress).toBeCloseTo(0.25, 4)
    expect(offlineFrozen.remainingSeconds).toBe(150)

    // 4. 快照过期态（stale=true）：同样严格冻结
    const staleFrozen = interpolateFleetMarch(fleet, {
      nowMs: snapUpdatedAtMs + 600_000,
      snapshotUpdatedAtMs: snapUpdatedAtMs,
      serverTimeSec: serverSec,
      online: true,
      runStatus: 'running',
      stale: true,
      mapInfo: S1_RAW.mapInfo,
    })
    expect(staleFrozen.frozen).toBe(true)
    expect(staleFrozen.freezeReason).toBe('stale')
    expect(staleFrozen.progress).toBeCloseTo(0.25, 4)

    // 5. 状态切换零跳变回归：即便快照携带近似/截断的 route.progress，在线与进入休息/离线/停止/过期冻结瞬间也共用同一时间锚点公式，坐标与倒计时零跳变
    const mismatchedProgressFleet: WorldMapSnapshotFleet = {
      ...fleet,
      route: {
        startAt: 1_797_138_880,
        endAt: 1_797_139_180, // 总航程 300s，serverSec=1_797_139_000 对应精确进度 120/300 = 0.40，剩 180s
        from: { x: 1000, y: 1200 },
        to: { x: 7000, y: 5200 },
        progress: 0.1, // 模拟截断/失配的旧 progress 字段
        remainingSeconds: 192,
      },
    }
    const anchorSec = 1_797_139_000
    const anchorMs = 1_797_139_000_000

    const onlineAtAnchor = interpolateFleetMarch(mismatchedProgressFleet, {
      nowMs: anchorMs,
      snapshotUpdatedAtMs: anchorMs,
      serverTimeSec: anchorSec,
      online: true,
      runStatus: 'running',
      stale: false,
      mapInfo: S1_RAW.mapInfo,
    })
    const restingAtAnchor = interpolateFleetMarch(mismatchedProgressFleet, {
      nowMs: anchorMs + 300_000,
      snapshotUpdatedAtMs: anchorMs,
      serverTimeSec: anchorSec,
      online: true,
      runStatus: 'resting',
      stale: false,
      mapInfo: S1_RAW.mapInfo,
    })
    const stoppedAtAnchor = interpolateFleetMarch(mismatchedProgressFleet, {
      nowMs: anchorMs + 300_000,
      snapshotUpdatedAtMs: anchorMs,
      serverTimeSec: anchorSec,
      online: false,
      runStatus: 'stopped',
      stale: false,
      mapInfo: S1_RAW.mapInfo,
    })

    expect(onlineAtAnchor.progress).toBeCloseTo(0.4, 6)
    expect(restingAtAnchor.progress).toBeCloseTo(onlineAtAnchor.progress, 6)
    expect(stoppedAtAnchor.progress).toBeCloseTo(onlineAtAnchor.progress, 6)
    expect(restingAtAnchor.currentSvg).toEqual(onlineAtAnchor.currentSvg)
    expect(stoppedAtAnchor.currentSvg).toEqual(onlineAtAnchor.currentSvg)
    expect(restingAtAnchor.remainingSeconds).toBe(onlineAtAnchor.remainingSeconds)
    expect(stoppedAtAnchor.remainingSeconds).toBe(onlineAtAnchor.remainingSeconds)
  })

  it('11 类地图图层开关默认值准确，且联盟/兵线筛选与 S2 281 城 geometryAvailable=false 降级视图完整可用', () => {
    expect(WORLD_MAP_LAYER_DEFINITIONS).toHaveLength(11)
    const defaults = createDefaultLayerVisibility()
    expect(defaults.territory).toBe(true)
    expect(defaults.marches).toBe(true)
    expect(defaults.pirate).toBe(false)
    expect(defaults.radar).toBe(false)
    expect(defaults.trade).toBe(false)
    expect(defaults.names).toBe(false)

    const toggled = toggleWorldMapLayer(defaults, 'names')
    expect(toggled.names).toBe(true)
    expect(defaults.names).toBe(false)

    // 构造 S2（黑潮侵袭 281 城）无几何降级配置 + 运行快照
    const s2Catalog = SEED_CATALOG.dynamicSubCatalogs.cityWar.maps.find((m) => m.id === 2)!
    expect(s2Catalog.cities).toHaveLength(281)

    const s2Config: WorldMapConfigData = {
      id: 2,
      scenarioId: 2,
      name: s2Catalog.name,
      geometryAvailable: false,
      source: 'catalog_fallback',
      fallbackReason: '本地未放置 S2 领地网格几何扩展文件',
      mapInfo: s2Catalog.mapInfo,
      cities: s2Catalog.cities,
      territoryRuns: [],
      layers: WORLD_MAP_LAYER_DEFINITIONS.map((l) => ({
        key: l.key,
        defaultEnabled: l.defaultEnabled,
      })),
      availableScenarios: [
        { id: 1, name: '疯狂水世界', cityCount: 97, geometryAvailable: true },
        { id: 2, name: '黑潮侵袭', cityCount: 281, geometryAvailable: false },
      ],
    }

    const s2Snapshot: WorldMapSnapshot = {
      visible: true,
      scenarioId: 2,
      ownGuildIndex: 1,
      serverTime: 1_797_139_000,
      cities: [
        {
          id: 1,
          name: '净水城A0',
          ownerGuildIndex: 1,
          ownerGuildName: '沧澜同盟',
          battling: false,
          attackTotal: 0,
          defenceTotal: 6,
          task: '推荐募兵',
        },
        {
          id: 2,
          name: s2Catalog.cities[1].name,
          ownerGuildIndex: 2,
          ownerGuildName: '黑潮敌盟',
          battling: true,
          attackTotal: 12,
          defenceTotal: 9,
          task: '交战集结',
        },
      ],
      fleets: [
        {
          id: 's2_f1',
          name: '主力远征舰队',
          mine: true,
          guildIndex: 1,
          guildName: '沧澜同盟',
          power: 920_000,
          status: 'marching',
          task: '突袭黑潮前哨',
          route: {
            startAt: 1_797_138_940,
            endAt: 1_797_139_060,
            from: s2Catalog.cities[0].position,
            to: s2Catalog.cities[1].position,
            progress: 0.5,
            remainingSeconds: 60,
          },
        },
        {
          id: 's2_f2',
          name: '黑潮先锋',
          mine: false,
          guildIndex: 2,
          guildName: '黑潮敌盟',
          power: 780_000,
          status: 'garrison',
          task: '驻防城池',
          route: null,
        },
      ],
    }

    const fallbackVm = buildFallbackScenarioViewModel({
      config: s2Config,
      snapshot: s2Snapshot,
      selectedGuildKey: 'all',
      marchFilter: 'all',
      searchKeyword: '',
      nowMs: 1_797_139_000_000,
      snapshotUpdatedAtMs: 1_797_139_000_000,
      online: true,
      runStatus: 'running',
      stale: false,
    })

    expect(fallbackVm.scenarioId).toBe(2)
    expect(fallbackVm.totalCities).toBe(281)
    expect(fallbackVm.filteredCities).toHaveLength(281)
    expect(fallbackVm.totalFleets).toBe(2)
    expect(fallbackVm.guildFilters.some((g) => g.label.includes('沧澜同盟'))).toBe(true)
    expect(fallbackVm.guildFilters.some((g) => g.label.includes('黑潮敌盟'))).toBe(true)

    // 按联盟筛选 + 按行军兵线筛选 + 按城名搜索
    const allCities = projectCitiesWithSnapshot(s2Config, s2Snapshot)
    const guildFilters = buildGuildFilters(allCities, fallbackVm.filteredFleets, 1)
    const ownGuildOption = guildFilters.find((g) => g.guildIndex === 1)!
    const ownCities = filterProjectedCities(allCities, ownGuildOption.key, '净水城A0')
    expect(ownCities).toHaveLength(1)
    expect(ownCities[0].id).toBe(1)

    const marchingOnly = filterProjectedFleets(fallbackVm.filteredFleets, 'all', 'marching')
    expect(marchingOnly).toHaveLength(1)
    expect(marchingOnly[0].id).toBe('s2_f1')
  })

  it('worldMapApi 正确拼接查询参数、命中客户端缓存并在 forceRefresh 时重新拉取', async () => {
    const requestedUrls: string[] = []
    const fakeFetcher: typeof fetch = async (input) => {
      requestedUrls.push(String(input))
      return new Response(
        JSON.stringify({
          code: 200,
          success: true,
          data: {
            id: 2,
            scenarioId: 2,
            name: '黑潮侵袭',
            geometryAvailable: false,
            source: 'catalog_fallback',
            fallbackReason: '缺省几何',
            mapInfo: { width: 408, height: 1088, tileWidth: 100, tileHeight: 75 },
            cities: [],
            territoryRuns: [],
            layers: [],
            availableScenarios: [],
          },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    }

    const api = createWorldMapApi(fakeFetcher)
    const first = await api.getWorldMap({ scenarioId: 2 })
    const second = await api.getWorldMap({ scenarioId: 2 })
    expect(first.geometryAvailable).toBe(false)
    expect(second.scenarioId).toBe(2)
    expect(requestedUrls).toEqual(['/api/game-config/world-map?scenarioId=2'])

    await api.getWorldMap({ scenarioId: 2, forceRefresh: true })
    expect(requestedUrls).toHaveLength(2)
  })
})
