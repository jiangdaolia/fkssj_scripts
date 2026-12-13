import type {
  CityRoadEdge,
  FallbackScenarioViewModel,
  FleetFreezeState,
  GuildFilterOption,
  MarchLineFilterMode,
  MergedTerritoryRect,
  ProjectedCityNode,
  ProjectedFleetMarch,
  SvgRectBox,
  TerritoryRun,
  WorldMapConfigData,
  WorldMapInfo,
  WorldMapLayerDefinition,
  WorldMapLayerKey,
  WorldMapSnapshot,
  WorldMapSnapshotCity,
  WorldMapSnapshotFleet,
  WorldMapStaticCity,
  WorldMapViewportState,
  WorldPoint,
} from '../types/worldMap'

export const MIN_WORLD_MAP_ZOOM = 0.5
export const MAX_WORLD_MAP_ZOOM = 5.0
export const DEFAULT_WORLD_MAP_ZOOM = 1.0

export const WORLD_MAP_LAYER_DEFINITIONS: readonly WorldMapLayerDefinition[] = [
  { key: 'territory', label: '领地色块', defaultEnabled: true, color: '#287eae' },
  { key: 'marches', label: '舰队兵线', defaultEnabled: true, color: '#2563eb' },
  { key: 'mine', label: '矿点', defaultEnabled: true, color: '#d97706' },
  { key: 'chipMine', label: '硅矿', defaultEnabled: true, color: '#7c3aed' },
  { key: 'cargo', label: '搁浅货轮', defaultEnabled: true, color: '#0d9488' },
  { key: 'pirate', label: '海盗', defaultEnabled: false, color: '#dc2626' },
  { key: 'boss', label: '世界 BOSS', defaultEnabled: true, color: '#b91c1c' },
  { key: 'radar', label: '联盟情报', defaultEnabled: false, color: '#0284c7' },
  { key: 'trade', label: '贸易航线', defaultEnabled: false, color: '#059669' },
  { key: 'resField', label: '资源地', defaultEnabled: true, color: '#16a34a' },
  { key: 'names', label: '城池名称', defaultEnabled: false, color: '#334155' },
] as const

const GUILD_PALETTE: readonly string[] = [
  '#94a3b8', // 0: 中立守军
  '#287eae', // 1: 我盟/默认主海蓝
  '#dc2626', // 2: 红方敌盟
  '#16a34a', // 3: 绿方联盟
  '#7c3aed', // 4: 紫方联盟
  '#d97706', // 5: 琥珀联盟
  '#0891b2', // 6: 青蓝联盟
  '#db2777', // 7: 玫红联盟
]

export function getGuildColor(guildIndex: number, ownGuildIndex?: number | null): string {
  if (!Number.isFinite(guildIndex) || guildIndex <= 0) {
    return GUILD_PALETTE[0]
  }
  if (ownGuildIndex != null && guildIndex === ownGuildIndex) {
    return '#287eae'
  }
  const idx = ((Math.trunc(guildIndex) - 1) % (GUILD_PALETTE.length - 1)) + 1
  return GUILD_PALETTE[idx] ?? '#287eae'
}

export function createDefaultLayerVisibility(
  serverLayers?: ReadonlyArray<{ key: WorldMapLayerKey; defaultEnabled: boolean }> | null
): Record<WorldMapLayerKey, boolean> {
  const result = {} as Record<WorldMapLayerKey, boolean>
  for (const def of WORLD_MAP_LAYER_DEFINITIONS) {
    result[def.key] = def.defaultEnabled
  }
  if (serverLayers && serverLayers.length > 0) {
    for (const item of serverLayers) {
      if (item && Object.prototype.hasOwnProperty.call(result, item.key)) {
        result[item.key] = Boolean(item.defaultEnabled)
      }
    }
  }
  return result
}

export function toggleWorldMapLayer(
  current: Readonly<Record<WorldMapLayerKey, boolean>>,
  key: WorldMapLayerKey
): Record<WorldMapLayerKey, boolean> {
  return {
    ...current,
    [key]: !current[key],
  }
}

/**
 * 将 `[cityId, startGridIdx, length]` 领地游程按行宽 `width` 跨行切分，
 * 并在同行相邻水平拼接后，按 `(cityId, x, width)` 对连续行 `y` 执行无损纵向矩形合并。
 */
export function mergeTerritoryRunsToRects(
  runs: ReadonlyArray<TerritoryRun>,
  width: number,
  height: number
): MergedTerritoryRect[] {
  if (!Array.isArray(runs) || runs.length === 0 || width <= 0 || height <= 0) {
    return []
  }

  const totalCells = width * height
  // Step 1: 跨行切分为不跨行的单行水平段，按 (cityId, y) 分桶以便水平拼接相邻段
  const rowBuckets = new Map<string, Array<{ x: number; w: number; cityId: number; y: number }>>()

  for (const run of runs) {
    if (!Array.isArray(run) || run.length < 3) continue
    const cityId = Number(run[0])
    let cur = Math.trunc(Number(run[1]))
    let rem = Math.trunc(Number(run[2]))
    if (!Number.isFinite(cityId) || !Number.isFinite(cur) || !Number.isFinite(rem) || rem <= 0) {
      continue
    }
    if (cur < 0) {
      rem += cur
      cur = 0
    }
    if (cur >= totalCells || rem <= 0) continue
    if (cur + rem > totalCells) {
      rem = totalCells - cur
    }

    while (rem > 0) {
      const y = Math.floor(cur / width)
      const x = cur % width
      const take = Math.min(rem, width - x)
      const bucketKey = `${cityId}:${y}`
      let list = rowBuckets.get(bucketKey)
      if (!list) {
        list = []
        rowBuckets.set(bucketKey, list)
      }
      list.push({ cityId, y, x, w: take })
      cur += take
      rem -= take
    }
  }

  // Step 2: 同城同行相邻段水平拼接，再按 (cityId, x, w) 分桶收集行号 y
  const colBuckets = new Map<string, { cityId: number; x: number; w: number; rows: number[] }>()

  for (const segs of rowBuckets.values()) {
    segs.sort((a, b) => a.x - b.x)
    let curX = segs[0].x
    let curW = segs[0].w
    const { cityId, y } = segs[0]

    const emitHorizontal = (x: number, w: number) => {
      const colKey = `${cityId}:${x}:${w}`
      let group = colBuckets.get(colKey)
      if (!group) {
        group = { cityId, x, w, rows: [] }
        colBuckets.set(colKey, group)
      }
      group.rows.push(y)
    }

    for (let i = 1; i < segs.length; i += 1) {
      const next = segs[i]
      if (next.x === curX + curW) {
        curW += next.w
      } else {
        emitHorizontal(curX, curW)
        curX = next.x
        curW = next.w
      }
    }
    emitHorizontal(curX, curW)
  }

  // Step 3: 对每个 (cityId, x, w) 桶内相邻连续行 y 纵向合并为一个高矩形
  const merged: MergedTerritoryRect[] = []
  for (const group of colBuckets.values()) {
    const rows = group.rows
    rows.sort((a, b) => a - b)

    let startY = rows[0]
    let runHeight = 1
    for (let i = 1; i < rows.length; i += 1) {
      const y = rows[i]
      if (y === startY + runHeight) {
        runHeight += 1
      } else if (y > startY + runHeight) {
        merged.push({
          cityId: group.cityId,
          x: group.x,
          y: startY,
          width: group.w,
          height: runHeight,
        })
        startY = y
        runHeight = 1
      }
    }
    merged.push({
      cityId: group.cityId,
      x: group.x,
      y: startY,
      width: group.w,
      height: runHeight,
    })
  }

  merged.sort((a, b) => a.cityId - b.cityId || a.x - b.x || a.y - b.y)
  return merged
}

export function getWorldSvgDimensions(mapInfo: WorldMapInfo): { width: number; height: number } {
  const rowStep = mapInfo.tileHeight / 2
  return {
    width: mapInfo.width * mapInfo.tileWidth,
    height: mapInfo.height * rowStep,
  }
}

export function territoryRectToSvgBox(
  rect: MergedTerritoryRect,
  mapInfo: WorldMapInfo
): SvgRectBox {
  const rowStep = mapInfo.tileHeight / 2
  return {
    x: rect.x * mapInfo.tileWidth,
    y: rect.y * rowStep,
    width: rect.width * mapInfo.tileWidth,
    height: rect.height * rowStep,
  }
}

/**
 * 将网格坐标或已展开的世界像素坐标统一投影为 SVG 世界坐标；非法点返回 null 不渲染。
 */
export function projectPositionToSvg(
  pos: WorldPoint | null | undefined,
  mapInfo: WorldMapInfo
): WorldPoint | null {
  if (!pos || typeof pos !== 'object') return null
  const x = Number(pos.x)
  const y = Number(pos.y)
  if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || y < 0) {
    return null
  }

  const rowStep = mapInfo.tileHeight / 2
  const worldW = mapInfo.width * mapInfo.tileWidth
  const worldH = mapInfo.height * rowStep

  // 网格坐标（例如 mock_engine 中的 home_pos / layers 点位处于 [0..width, 0..height]）
  if (x <= mapInfo.width && y <= mapInfo.height) {
    return {
      x: (x + 0.5) * mapInfo.tileWidth,
      y: y * rowStep,
    }
  }

  // 已是世界像素坐标（例如 S1 城池 position 处于 [1250..22850, 1200..22800]）
  if (x <= worldW * 1.05 && y <= worldH * 1.05) {
    return { x, y }
  }

  return null
}

export function buildCityRoadEdges(
  cities: ReadonlyArray<WorldMapStaticCity>,
  mapInfo: WorldMapInfo
): CityRoadEdge[] {
  const cityPointById = new Map<number, WorldPoint>()
  for (const city of cities) {
    const pt = projectPositionToSvg(city.position, mapInfo)
    if (pt) {
      cityPointById.set(city.id, pt)
    }
  }

  const seen = new Set<string>()
  const edges: CityRoadEdge[] = []
  for (const city of cities) {
    const p1 = cityPointById.get(city.id)
    if (!p1 || !Array.isArray(city.neighbors)) continue
    for (const nbId of city.neighbors) {
      const a = Math.min(city.id, nbId)
      const b = Math.max(city.id, nbId)
      if (a === b) continue
      const key = `${a}-${b}`
      if (seen.has(key)) continue
      const p2 = cityPointById.get(nbId)
      if (!p2) continue
      seen.add(key)
      edges.push({
        key,
        fromId: a,
        toId: b,
        x1: p1.x,
        y1: p1.y,
        x2: p2.x,
        y2: p2.y,
      })
    }
  }
  return edges
}

export function createDefaultViewport(): WorldMapViewportState {
  return {
    zoom: DEFAULT_WORLD_MAP_ZOOM,
    panX: 0,
    panY: 0,
  }
}

export function clampZoom(zoom: number): number {
  if (!Number.isFinite(zoom)) return DEFAULT_WORLD_MAP_ZOOM
  return Math.min(MAX_WORLD_MAP_ZOOM, Math.max(MIN_WORLD_MAP_ZOOM, Number(zoom.toFixed(2))))
}

export function applyWheelZoom(
  viewport: WorldMapViewportState,
  deltaY: number
): WorldMapViewportState {
  const factor = deltaY < 0 ? 1.15 : 0.87
  return {
    ...viewport,
    zoom: clampZoom(viewport.zoom * factor),
  }
}

export function applyViewportPan(
  viewport: WorldMapViewportState,
  dx: number,
  dy: number
): WorldMapViewportState {
  return {
    ...viewport,
    panX: viewport.panX + dx,
    panY: viewport.panY + dy,
  }
}

export function getFleetFreezeState(params: {
  online: boolean
  runStatus: string
  stale?: boolean
}): FleetFreezeState {
  if (!params.online) {
    return {
      frozen: true,
      reason: 'offline',
      badgeText: '离线冻结 · 行军推演已暂停',
    }
  }
  if (params.runStatus === 'resting') {
    return {
      frozen: true,
      reason: 'resting',
      badgeText: '托管休息 · 行军推演已冻结',
    }
  }
  if (params.runStatus === 'stopped' || params.runStatus === 'error') {
    return {
      frozen: true,
      reason: 'stopped',
      badgeText: '托管已停止 · 行军推演已冻结',
    }
  }
  if (params.stale) {
    return {
      frozen: true,
      reason: 'stale',
      badgeText: '快照已过期 · 行军推演已冻结',
    }
  }
  return {
    frozen: false,
    reason: null,
    badgeText: '在线实时推演',
  }
}

function toMsTimestamp(value?: number | null): number | null {
  if (value == null || !Number.isFinite(value) || value <= 0) return null
  return value < 1e11 ? value * 1000 : value
}

function clamp01(val: number): number {
  if (!Number.isFinite(val)) return 0
  return Math.max(0, Math.min(1, val))
}

export function formatRemainingSeconds(seconds: number, frozen: boolean): string {
  const sec = Math.max(0, Math.round(seconds))
  if (sec <= 0) {
    return frozen ? '已抵达（已冻结）' : '已抵达'
  }
  const mins = Math.floor(sec / 60)
  const rem = sec % 60
  const base = mins > 0 ? `${mins}分${rem}秒` : `${rem}秒`
  return frozen ? `${base}（已冻结）` : base
}

function formatPowerText(power?: number | string | null): string {
  if (power == null || power === '') return '--'
  const num = Number(power)
  if (!Number.isFinite(num)) return String(power)
  if (num >= 10_000) {
    return `${(num / 10_000).toFixed(1)}万`
  }
  return String(Math.round(num))
}

export interface InterpolateFleetContext {
  nowMs: number
  snapshotUpdatedAtMs: number
  serverTimeSec?: number | null
  online: boolean
  runStatus: string
  stale?: boolean
  ownGuildIndex?: number | null
  mapInfo: WorldMapInfo
}

/**
 * 舰队行军位置与倒计时推演：
 * - 在线且未冻结：根据起止坐标与起止时间戳随 `nowMs` 平滑线性插值；
 * - 离线、停止、过期或托管休息（`resting`）：严格冻结在快照时刻的进度、坐标与剩余倒计时，不受 `nowMs` 推进影响。
 */
export function interpolateFleetMarch(
  fleet: WorldMapSnapshotFleet,
  ctx: InterpolateFleetContext
): ProjectedFleetMarch {
  const freezeState = getFleetFreezeState({
    online: ctx.online,
    runStatus: ctx.runStatus,
    stale: ctx.stale,
  })
  const guildIndex = Number(fleet.guildIndex ?? 0)
  const guildName = (fleet.guildName || '').trim() || (guildIndex > 0 ? `联盟 #${guildIndex}` : '中立舰队')
  const color = getGuildColor(guildIndex, ctx.ownGuildIndex)
  const route = fleet.route ?? null

  const fromSvg = projectPositionToSvg(route?.from, ctx.mapInfo)
  const toSvg = projectPositionToSvg(route?.to, ctx.mapInfo)
  const fallbackPosSvg = projectPositionToSvg(fleet.position, ctx.mapInfo)

  const startMs = toMsTimestamp(route?.startAt)
  const endMs = toMsTimestamp(route?.endAt)
  const hasValidRouteWindow = startMs !== null && endMs !== null && endMs > startMs
  const isMarching = Boolean(
    route && (hasValidRouteWindow || (fromSvg && toSvg) || fleet.status === 'marching')
  )

  let progress = 0
  let remainingSeconds = 0
  let currentSvg: WorldPoint | null = fallbackPosSvg

  if (route) {
    const serverAnchorMs = toMsTimestamp(ctx.serverTimeSec) ?? ctx.snapshotUpdatedAtMs

    if (freezeState.frozen) {
      // 严格冻结：完全忽略 ctx.nowMs，仅以快照自身记录值或快照锚点时刻计算
      if (typeof route.progress === 'number' && Number.isFinite(route.progress)) {
        progress = clamp01(route.progress)
      } else if (hasValidRouteWindow && startMs !== null && endMs !== null) {
        progress = clamp01((serverAnchorMs - startMs) / (endMs - startMs))
      }

      if (typeof route.remainingSeconds === 'number' && Number.isFinite(route.remainingSeconds)) {
        remainingSeconds = Math.max(0, Math.round(route.remainingSeconds))
      } else if (hasValidRouteWindow && endMs !== null) {
        remainingSeconds = Math.max(0, Math.ceil((endMs - serverAnchorMs) / 1000))
      }
    } else {
      // 在线正常推进：用快照之后流逝的本地时钟增量叠加到服务端时钟锚点，既平滑推进又避免客户端时钟偏移
      const elapsedSinceSnapMs =
        ctx.snapshotUpdatedAtMs > 0 ? Math.max(0, ctx.nowMs - ctx.snapshotUpdatedAtMs) : 0
      const effectiveNowMs =
        ctx.serverTimeSec != null && ctx.snapshotUpdatedAtMs > 0
          ? serverAnchorMs + elapsedSinceSnapMs
          : ctx.nowMs

      if (hasValidRouteWindow && startMs !== null && endMs !== null) {
        progress = clamp01((effectiveNowMs - startMs) / (endMs - startMs))
        remainingSeconds = Math.max(0, Math.ceil((endMs - effectiveNowMs) / 1000))
      } else {
        progress = clamp01(route.progress ?? 0)
        remainingSeconds = Math.max(0, Math.round(route.remainingSeconds ?? 0))
      }
    }

    if (fromSvg && toSvg) {
      currentSvg = {
        x: fromSvg.x + (toSvg.x - fromSvg.x) * progress,
        y: fromSvg.y + (toSvg.y - fromSvg.y) * progress,
      }
    }
  }

  return {
    id: fleet.id,
    name: fleet.name || fleet.fleetName || fleet.id,
    nickname: fleet.nickname || (fleet.mine ? '当前角色' : '盟友/未知'),
    mine: Boolean(fleet.mine),
    guildIndex,
    guildName,
    color,
    powerText: formatPowerText(fleet.power),
    durability: fleet.durability ?? null,
    maxDura: fleet.maxDura ?? null,
    status: fleet.status || fleet.stateName || (isMarching ? 'marching' : 'idle'),
    task: fleet.task || fleet.stateName || (isMarching ? '行军中' : '驻防待命'),
    isMarching,
    fromSvg,
    toSvg,
    currentSvg,
    progress,
    progressPercent: Math.round(progress * 100),
    remainingSeconds,
    remainingText: isMarching
      ? formatRemainingSeconds(remainingSeconds, freezeState.frozen)
      : '驻防待命',
    frozen: freezeState.frozen,
    freezeReason: freezeState.reason,
    freezeBadgeText: freezeState.badgeText,
  }
}

export function projectCitiesWithSnapshot(
  config: WorldMapConfigData,
  snapshot?: WorldMapSnapshot | null
): ProjectedCityNode[] {
  const ownGuildIndex = snapshot?.ownGuildIndex ?? null
  const snapCityById = new Map<number, WorldMapSnapshotCity>()
  for (const sc of snapshot?.cities ?? []) {
    const cid = Number(sc.id ?? sc.cityId)
    if (Number.isFinite(cid) && cid > 0) {
      snapCityById.set(cid, sc)
    }
  }

  const staticNameById = new Map<number, string>()
  for (const c of config.cities) {
    staticNameById.set(c.id, c.name)
  }

  return config.cities.map((city) => {
    const snap = snapCityById.get(city.id)
    const ownerGuildIndex =
      snap?.ownerGuildIndex != null ? Number(snap.ownerGuildIndex) : Number(city.guildIndex ?? 0)
    const ownerGuildName =
      (snap?.ownerGuildName || '').trim() ||
      (ownerGuildIndex > 0 ? `联盟 #${ownerGuildIndex}` : '中立守军')
    const neighbors = Array.isArray(city.neighbors) ? city.neighbors : []

    return {
      id: city.id,
      name: (snap?.name || snap?.cityName || city.name || `城池#${city.id}`).trim(),
      level: Number(city.level ?? 1),
      position: city.position,
      svgPoint: projectPositionToSvg(city.position, config.mapInfo),
      neighbors,
      neighborNames: neighbors.map((nbId) => staticNameById.get(nbId) || `#${nbId}`),
      ownerGuildIndex,
      ownerGuildName,
      color: getGuildColor(ownerGuildIndex, ownGuildIndex),
      battling: Boolean(snap?.battling),
      attackTotal: Number(snap?.attackTotal ?? 0),
      defenceTotal: Number(snap?.defenceTotal ?? 0),
      task: (snap?.task || '').trim(),
      isOwnGuild: ownGuildIndex != null && ownerGuildIndex === ownGuildIndex,
    }
  })
}

export function projectFleetsWithSnapshot(
  snapshot: WorldMapSnapshot | null | undefined,
  ctx: InterpolateFleetContext
): ProjectedFleetMarch[] {
  const fleets = snapshot?.fleets ?? []
  return fleets.map((fleet) =>
    interpolateFleetMarch(fleet, {
      ...ctx,
      ownGuildIndex: ctx.ownGuildIndex ?? snapshot?.ownGuildIndex ?? null,
      serverTimeSec: ctx.serverTimeSec ?? snapshot?.serverTime ?? null,
    })
  )
}

export function buildGuildFilters(
  cities: ReadonlyArray<ProjectedCityNode>,
  fleets: ReadonlyArray<ProjectedFleetMarch>,
  ownGuildIndex?: number | null
): GuildFilterOption[] {
  const stats = new Map<
    string,
    { label: string; guildIndex: number | null; color: string; cityCount: number; fleetCount: number }
  >()

  const ensureGuild = (guildIndex: number, guildName: string) => {
    const key = `guild:${guildIndex}:${guildName}`
    let entry = stats.get(key)
    if (!entry) {
      const isOwn = ownGuildIndex != null && guildIndex === ownGuildIndex
      entry = {
        label: isOwn ? `${guildName} (我盟)` : guildName,
        guildIndex,
        color: getGuildColor(guildIndex, ownGuildIndex),
        cityCount: 0,
        fleetCount: 0,
      }
      stats.set(key, entry)
    }
    return entry
  }

  for (const city of cities) {
    ensureGuild(city.ownerGuildIndex, city.ownerGuildName).cityCount += 1
  }
  for (const fleet of fleets) {
    ensureGuild(fleet.guildIndex, fleet.guildName).fleetCount += 1
  }

  const options: GuildFilterOption[] = [
    {
      key: 'all',
      label: '全部联盟',
      guildIndex: null,
      color: '#287eae',
      cityCount: cities.length,
      fleetCount: fleets.length,
    },
  ]

  const sortedGuilds = Array.from(stats.entries())
    .map(([key, value]) => ({ key, ...value }))
    .sort((a, b) => {
      const aOwn = ownGuildIndex != null && a.guildIndex === ownGuildIndex ? 1 : 0
      const bOwn = ownGuildIndex != null && b.guildIndex === ownGuildIndex ? 1 : 0
      if (aOwn !== bOwn) return bOwn - aOwn
      if (b.fleetCount !== a.fleetCount) return b.fleetCount - a.fleetCount
      if (b.cityCount !== a.cityCount) return b.cityCount - a.cityCount
      return a.label.localeCompare(b.label, 'zh-CN')
    })

  return [...options, ...sortedGuilds]
}

export function filterProjectedCities(
  cities: ReadonlyArray<ProjectedCityNode>,
  selectedGuildKey: string,
  searchKeyword = ''
): ProjectedCityNode[] {
  const kw = searchKeyword.trim().toLowerCase()
  return cities.filter((city) => {
    if (selectedGuildKey && selectedGuildKey !== 'all') {
      const cityKey = `guild:${city.ownerGuildIndex}:${city.ownerGuildName}`
      if (cityKey !== selectedGuildKey) return false
    }
    if (kw) {
      const hay = `${city.id} ${city.name} ${city.ownerGuildName} ${city.task}`.toLowerCase()
      if (!hay.includes(kw)) return false
    }
    return true
  })
}

export function filterProjectedFleets(
  fleets: ReadonlyArray<ProjectedFleetMarch>,
  selectedGuildKey: string,
  marchFilter: MarchLineFilterMode = 'all'
): ProjectedFleetMarch[] {
  return fleets.filter((fleet) => {
    if (selectedGuildKey && selectedGuildKey !== 'all') {
      const fleetKey = `guild:${fleet.guildIndex}:${fleet.guildName}`
      if (fleetKey !== selectedGuildKey) return false
    }
    if (marchFilter === 'marching' && !fleet.isMarching) return false
    if (marchFilter === 'mine' && !fleet.mine) return false
    return true
  })
}

export interface BuildFallbackParams {
  config: WorldMapConfigData
  snapshot?: WorldMapSnapshot | null
  selectedGuildKey: string
  marchFilter: MarchLineFilterMode
  searchKeyword: string
  nowMs: number
  snapshotUpdatedAtMs: number
  online: boolean
  runStatus: string
  stale?: boolean
}

export function buildFallbackScenarioViewModel(
  params: BuildFallbackParams
): FallbackScenarioViewModel {
  const freezeState = getFleetFreezeState({
    online: params.online,
    runStatus: params.runStatus,
    stale: params.stale,
  })
  const allCities = projectCitiesWithSnapshot(params.config, params.snapshot)
  const allFleets = projectFleetsWithSnapshot(params.snapshot, {
    nowMs: params.nowMs,
    snapshotUpdatedAtMs: params.snapshotUpdatedAtMs,
    serverTimeSec: params.snapshot?.serverTime ?? null,
    online: params.online,
    runStatus: params.runStatus,
    stale: params.stale,
    ownGuildIndex: params.snapshot?.ownGuildIndex ?? null,
    mapInfo: params.config.mapInfo,
  })
  const guildFilters = buildGuildFilters(allCities, allFleets, params.snapshot?.ownGuildIndex)
  const filteredCities = filterProjectedCities(
    allCities,
    params.selectedGuildKey,
    params.searchKeyword
  )
  const filteredFleets = filterProjectedFleets(
    allFleets,
    params.selectedGuildKey,
    params.marchFilter
  )

  return {
    scenarioId: params.config.scenarioId,
    scenarioName: params.config.name,
    fallbackReason:
      params.config.fallbackReason ||
      `当前赛季 S${params.config.scenarioId} 未提供本地领地网格几何文件，已自动切换为结构化列表视图。`,
    totalCities: allCities.length,
    filteredCities,
    totalFleets: allFleets.length,
    filteredFleets,
    guildFilters,
    freezeState,
  }
}
