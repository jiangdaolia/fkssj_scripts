import type { CatalogPayload } from '../../types/desiredConfig'
import { getByPath, setByPath } from '../schemaEngine'

export type CityWarOrderRole = 'attack' | 'defend' | 'assemble'
export type CityWarTargetMode = 'conditions' | 'cities' | 'follow'
export type FleetOrdersLifecycleState =
  | 'legacy_missing_orders'
  | 'explicit_no_dispatch'
  | 'active_orders'

export const CITY_WAR_ROLES: Array<{ value: CityWarOrderRole; label: string }> = [
  { value: 'attack', label: '进攻' },
  { value: 'defend', label: '驻防' },
  { value: 'assemble', label: '跟随集结' },
]

export const CITY_WAR_TARGET_MODES: Array<{ value: CityWarTargetMode; label: string }> = [
  { value: 'conditions', label: '按条件选城' },
  { value: 'cities', label: '指定城池' },
  { value: 'follow', label: '跟随玩家' },
]

const CITY_WAR_ROLE_LABEL_MAP: Readonly<Record<string, string>> = {
  ...Object.fromEntries(CITY_WAR_ROLES.map((item) => [item.value, item.label])),
  goto: '定点前往',
}

export function formatCityWarRoleLabel(role: string): string {
  return CITY_WAR_ROLE_LABEL_MAP[role] || role
}

export interface CityWarOrderItem {
  role: CityWarOrderRole
  targetMode: CityWarTargetMode
  cityIds: number[]
  excludeCityIds: number[]
  leastQueue: boolean
  avoidStrongDefenders: boolean
  defenderPowerPct: number
  minDefendersEnabled: boolean
  minDefenders: number
  followPlayer: string
  followFleet: number
  reattack: boolean
  minOwnDefenders: number
}

export interface CityWarCityOption {
  value: number
  label: string
  name: string
}

function cloneJson<T>(val: T): T {
  return JSON.parse(JSON.stringify(val)) as T
}

function dedupPositiveInts(raw: unknown): number[] {
  if (!Array.isArray(raw)) return []
  const seen = new Set<number>()
  const out: number[] = []
  for (const item of raw) {
    const n = Math.trunc(Number(item))
    if (Number.isFinite(n) && n > 0 && !seen.has(n)) {
      seen.add(n)
      out.push(n)
    }
  }
  return out
}

export function createDefaultCityWarOrder(): CityWarOrderItem {
  return {
    role: 'attack',
    targetMode: 'conditions',
    cityIds: [],
    excludeCityIds: [],
    leastQueue: false,
    avoidStrongDefenders: false,
    defenderPowerPct: 100,
    minDefendersEnabled: false,
    minDefenders: 3,
    followPlayer: '',
    followFleet: 1,
    reattack: false,
    minOwnDefenders: 0,
  }
}

export function sanitizeCityWarOrder(raw: Partial<CityWarOrderItem>): CityWarOrderItem {
  const base = createDefaultCityWarOrder()
  const role: CityWarOrderRole =
    raw.role === 'defend' || raw.role === 'assemble' || raw.role === 'attack'
      ? raw.role
      : base.role
  const targetMode: CityWarTargetMode =
    raw.targetMode === 'cities' || raw.targetMode === 'follow' || raw.targetMode === 'conditions'
      ? raw.targetMode
      : base.targetMode

  const rawPct = Number(raw.defenderPowerPct ?? base.defenderPowerPct)
  const defenderPowerPct = Number.isFinite(rawPct)
    ? Math.min(500, Math.max(5, Math.round(rawPct)))
    : base.defenderPowerPct

  const rawMinDef = Number(raw.minDefenders ?? base.minDefenders)
  const minDefenders = Number.isFinite(rawMinDef)
    ? Math.min(1000, Math.max(1, Math.round(rawMinDef)))
    : base.minDefenders

  const rawFleet = Math.trunc(Number(raw.followFleet ?? base.followFleet))
  const followFleet = Number.isFinite(rawFleet)
    ? Math.min(3, Math.max(1, rawFleet))
    : base.followFleet

  const rawOwn = Math.trunc(Number(raw.minOwnDefenders ?? base.minOwnDefenders))
  const minOwnDefenders = Number.isFinite(rawOwn) ? Math.max(0, rawOwn) : 0

  return {
    role,
    targetMode,
    cityIds: dedupPositiveInts(raw.cityIds),
    excludeCityIds: dedupPositiveInts(raw.excludeCityIds),
    leastQueue: raw.leastQueue === true,
    avoidStrongDefenders: raw.avoidStrongDefenders === true,
    defenderPowerPct,
    minDefendersEnabled: raw.minDefendersEnabled === true,
    minDefenders,
    followPlayer: typeof raw.followPlayer === 'string' ? raw.followPlayer.trim() : '',
    followFleet,
    reattack: raw.reattack === true,
    minOwnDefenders,
  }
}

export function inspectFleetOrdersState(
  fleet: Record<string, any> | null | undefined
): FleetOrdersLifecycleState {
  if (!fleet || typeof fleet !== 'object' || !Object.prototype.hasOwnProperty.call(fleet, 'orders')) {
    return 'legacy_missing_orders'
  }
  if (!Array.isArray(fleet.orders) || fleet.orders.length === 0) {
    return 'explicit_no_dispatch'
  }
  return 'active_orders'
}

export function upgradeLegacyFleetOrders(
  fleet: Record<string, any>,
  globalReattack = true
): Record<string, any> {
  const next = cloneJson(fleet || {})
  const legacyRoles: string[] = Array.isArray(next.roles) ? next.roles.map(String) : []
  const gotoCityId = Math.trunc(Number(next.gotoCityId || 0))

  const order = createDefaultCityWarOrder()
  if (legacyRoles.includes('defend')) {
    order.role = 'defend'
  } else if (legacyRoles.includes('assemble')) {
    order.role = 'assemble'
  } else {
    order.role = 'attack'
  }

  if (legacyRoles.includes('goto') && gotoCityId > 0) {
    order.targetMode = 'cities'
    order.cityIds = [gotoCityId]
  } else if (gotoCityId > 0) {
    order.targetMode = 'cities'
    order.cityIds = [gotoCityId]
  }

  order.reattack = Boolean(globalReattack)
  next.orders = [order]
  return next
}

export function setFleetOrdersExplicitEmpty(fleet: Record<string, any>): Record<string, any> {
  const next = cloneJson(fleet || {})
  next.orders = []
  return next
}

export function getCityOptionsForScenario(
  catalog: CatalogPayload,
  scenarioId: number
): CityWarCityOption[] {
  const normId = Number(scenarioId) === 2 ? 2 : 1
  const maps: any[] = catalog.dynamicSubCatalogs?.cityWar?.maps || []
  const hitMap = maps.find((m) => Number(m?.id) === normId)
  const cities: any[] = Array.isArray(hitMap?.cities) ? hitMap.cities : []
  return cities.map((c) => ({
    value: Number(c.id),
    name: String(c.name || `城池#${c.id}`),
    label: `${c.name || `城池#${c.id}`} (#${c.id})`,
  }))
}

export function detectCityWarMapSwitchConflict(
  cityWarConfig: Record<string, any> | null | undefined,
  nextScenarioId: number
): {
  hasConflict: boolean
  affectedFleetNumbers: number[]
  totalCityCount: number
} {
  const curScenario = Number(cityWarConfig?.mapScenarioId || 1) === 2 ? 2 : 1
  const targetScenario = Number(nextScenarioId) === 2 ? 2 : 1
  if (curScenario === targetScenario) {
    return { hasConflict: false, affectedFleetNumbers: [], totalCityCount: 0 }
  }

  const fleets: any[] = Array.isArray(cityWarConfig?.fleets) ? cityWarConfig!.fleets : []
  const affected: number[] = []
  let totalCityCount = 0

  fleets.forEach((fl, fIdx) => {
    if (!fl || typeof fl !== 'object') return
    let fleetCount = 0
    if (Object.prototype.hasOwnProperty.call(fl, 'orders') && Array.isArray(fl.orders)) {
      for (const ord of fl.orders) {
        fleetCount += Array.isArray(ord?.cityIds) ? ord.cityIds.length : 0
        fleetCount += Array.isArray(ord?.excludeCityIds) ? ord.excludeCityIds.length : 0
      }
    } else if (Number(fl.gotoCityId || 0) > 0) {
      fleetCount += 1
    }
    if (fleetCount > 0) {
      affected.push(fIdx + 1)
      totalCityCount += fleetCount
    }
  })

  return {
    hasConflict: totalCityCount > 0,
    affectedFleetNumbers: affected,
    totalCityCount,
  }
}

export function applyCityWarMapScenarioSwitch(
  draftConfig: Record<string, any>,
  nextScenarioId: number,
  resolution: 'clear_cities' | 'keep_cities'
): void {
  const normId = Number(nextScenarioId) === 2 ? 2 : 1
  setByPath(draftConfig, 'world.cityWar.mapScenarioId', normId)

  if (resolution !== 'clear_cities') {
    return
  }

  const fleets = getByPath(draftConfig, 'world.cityWar.fleets')
  if (!Array.isArray(fleets)) return
  const nextFleets = cloneJson(fleets)
  for (const fl of nextFleets) {
    if (!fl || typeof fl !== 'object') continue
    if (Number(fl.gotoCityId || 0) > 0) {
      fl.gotoCityId = 0
    }
    if (Array.isArray(fl.orders)) {
      for (const ord of fl.orders) {
        if (ord && typeof ord === 'object') {
          ord.cityIds = []
          ord.excludeCityIds = []
        }
      }
    }
  }
  setByPath(draftConfig, 'world.cityWar.fleets', nextFleets)
}
