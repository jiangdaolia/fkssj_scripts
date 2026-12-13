export interface WorldMapInfo {
  width: number
  height: number
  tileWidth: number
  tileHeight: number
}

export interface WorldPoint {
  x: number
  y: number
}

export type WorldMapLayerKey =
  | 'territory'
  | 'marches'
  | 'mine'
  | 'chipMine'
  | 'cargo'
  | 'pirate'
  | 'boss'
  | 'radar'
  | 'trade'
  | 'resField'
  | 'names'

export interface WorldMapLayerDefinition {
  key: WorldMapLayerKey
  label: string
  defaultEnabled: boolean
  color: string
}

export type TerritoryRun = readonly [cityId: number, startGridIdx: number, length: number]

export interface MergedTerritoryRect {
  cityId: number
  x: number
  y: number
  width: number
  height: number
}

export interface SvgRectBox {
  x: number
  y: number
  width: number
  height: number
}

export interface WorldMapStaticCity {
  id: number
  name: string
  type?: number
  level?: number
  guildIndex?: number
  gridIdx?: number
  position: WorldPoint
  neighbors?: number[]
}

export interface WorldMapScenarioSummary {
  id: number
  name: string
  cityCount: number
  geometryAvailable: boolean
}

export interface WorldMapConfigData {
  id: number
  scenarioId: number
  name: string
  geometryAvailable: boolean
  source: 'builtin' | 'local_extension' | 'catalog_fallback'
  fallbackReason?: string | null
  mapInfo: WorldMapInfo
  cities: WorldMapStaticCity[]
  territoryRuns: TerritoryRun[]
  layers: Array<{ key: WorldMapLayerKey; defaultEnabled: boolean }>
  availableScenarios: WorldMapScenarioSummary[]
}

export interface WorldMapSnapshotCity {
  id?: number
  cityId?: number
  cityName?: string
  name?: string
  position?: WorldPoint | null
  ownerGuildIndex?: number | null
  ownerGuildName?: string | null
  battling?: boolean
  attackTotal?: number
  defenceTotal?: number
  task?: string | null
}

export interface WorldMapFleetRoute {
  startAt?: number | null
  endAt?: number | null
  from?: WorldPoint | null
  to?: WorldPoint | null
  progress?: number | null
  remainingSeconds?: number | null
  awaitingConfirmation?: boolean
}

export interface WorldMapSnapshotFleet {
  id: string
  index?: number
  name?: string
  fleetName?: string
  nickname?: string
  mine?: boolean
  guildIndex?: number | null
  guildName?: string | null
  power?: number | string | null
  durability?: number | null
  maxDura?: number | null
  cityId?: number | null
  cityName?: string | null
  targetCityId?: number | null
  targetCityName?: string | null
  position?: WorldPoint | null
  status?: string | null
  stateName?: string | null
  task?: string | null
  route?: WorldMapFleetRoute | null
}

export interface WorldMapSnapshotLayerItem {
  id: string
  position?: WorldPoint | null
  label?: string
  name?: string
  type?: string
}

export interface WorldMapTradeRoute {
  from?: WorldPoint | null
  to?: WorldPoint | null
}

export interface WorldMapSnapshotLayer {
  known?: boolean
  items?: WorldMapSnapshotLayerItem[]
  routes?: WorldMapTradeRoute[]
}

export interface WorldMapSnapshot {
  visible?: boolean
  scenarioId?: number
  ownGuildIndex?: number | null
  serverTime?: number | null
  summary?: {
    reward?: string | Record<string, unknown> | null
    [key: string]: unknown
  } | null
  home?: {
    position?: WorldPoint | null
  } | null
  cities?: WorldMapSnapshotCity[]
  fleets?: WorldMapSnapshotFleet[]
  layers?: Partial<Record<WorldMapLayerKey, WorldMapSnapshotLayer>>
}

export type FleetFreezeReason = 'offline' | 'resting' | 'stopped' | 'stale' | null

export interface FleetFreezeState {
  frozen: boolean
  reason: FleetFreezeReason
  badgeText: string
}

export interface ProjectedCityNode {
  id: number
  name: string
  level: number
  position: WorldPoint
  svgPoint: WorldPoint | null
  neighbors: number[]
  neighborNames: string[]
  ownerGuildIndex: number
  ownerGuildName: string
  color: string
  battling: boolean
  attackTotal: number
  defenceTotal: number
  task: string
  isOwnGuild: boolean
}

export interface CityRoadEdge {
  key: string
  fromId: number
  toId: number
  x1: number
  y1: number
  x2: number
  y2: number
}

export interface ProjectedFleetMarch {
  id: string
  name: string
  nickname: string
  mine: boolean
  guildIndex: number
  guildName: string
  color: string
  powerText: string
  durability: number | null
  maxDura: number | null
  status: string
  task: string
  isMarching: boolean
  fromSvg: WorldPoint | null
  toSvg: WorldPoint | null
  currentSvg: WorldPoint | null
  progress: number
  progressPercent: number
  remainingSeconds: number
  remainingText: string
  frozen: boolean
  freezeReason: FleetFreezeReason
  freezeBadgeText: string
}

export type MarchLineFilterMode = 'all' | 'marching' | 'mine'

export interface GuildFilterOption {
  key: string
  label: string
  guildIndex: number | null
  color: string
  cityCount: number
  fleetCount: number
}

export interface WorldMapViewportState {
  zoom: number
  panX: number
  panY: number
}

export interface FallbackScenarioViewModel {
  scenarioId: number
  scenarioName: string
  fallbackReason: string
  totalCities: number
  filteredCities: ProjectedCityNode[]
  totalFleets: number
  filteredFleets: ProjectedFleetMarch[]
  guildFilters: GuildFilterOption[]
  freezeState: FleetFreezeState
}
