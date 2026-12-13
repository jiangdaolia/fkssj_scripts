import type {
  CatalogOverridesDocument,
  RuntimeEvtStatePayload,
} from '../api/catalogOverridesApi'
import type {
  CatalogPayload,
  UnknownCatalogRef,
} from '../types/desiredConfig'
import { ALL_SCHEMA_FIELDS, SCHEMA_DEFAULTS, getByPath } from './schemaEngine'

export const OPEN_ENTITY_OPTION_GROUPS = new Set<string>([
  'heroes',
  'petSpecies',
  'supplyAttributes',
  'supplyBags',
  'materials',
  'orderMaterials',
  'residentMaterials',
  'fortificationMaterials',
  'merchantMaterials',
  'merchantRewardItems',
  'merchantRewards',
  'rewards',
  'guildItems',
  'seedStockItems',
  'buildingTypes',
  'antiqueSuits',
  'cargoRewards',
  'cities',
  'maps',
  'moonSweepStages',
  'museumFactors',
  'equipTypes',
  'techs',
  'pirates',
  'homelandProducts',
  'discountShopProducts',
  'uniqueLotteryRewards',
  'riverWavesItems',
  'avoidGuilds',
  'targetGuilds',
])

export const CATALOG_KEY_LABELS: Record<string, string> = {
  heroes: '英雄名录 (heroes)',
  petSpecies: '海兽品种 (petSpecies)',
  supplyAttributes: '英雄补给属性 (supplyAttributes)',
  supplyBags: '英雄补给材料袋 (supplyBags)',
  materials: '工厂/通用物资 (materials)',
  orderMaterials: '订单物资 (orderMaterials)',
  residentMaterials: '居民订单物资 (residentMaterials)',
  fortificationMaterials: '联盟工事物资 (fortificationMaterials)',
  merchantMaterials: '商船物资 (merchantMaterials)',
  merchantRewardItems: '商船筛选奖励 (merchantRewardItems)',
  guildItems: '联盟互助物资 (guildItems)',
  seedStockItems: '作物种子库存 (seedStockItems)',
  buildingTypes: '基地建筑类型 (buildingTypes)',
  antiqueSuits: '藏品套装 (antiqueSuits)',
  cargoRewards: '搁浅货轮奖励 (cargoRewards)',
  cities: '城战赛季城池 (cities)',
  ultraTrialAffixes: '极限试炼词条星级 (ultraTrialAffixes)',
  ultraTrialGroups: '极限试炼词条组 (ultraTrialGroups)',
  pirates: '世界海盗类型 (pirates)',
  techs: '联盟科技条目 (techs)',
  equipTypes: '装备类型 (equipTypes)',
  homelandProducts: '家园工坊产物 (homelandProducts)',
  discountShopProducts: '折扣商店商品 (discountShopProducts)',
  uniqueLotteryRewards: '福利转盘奖励 (uniqueLotteryRewards)',
  riverWavesItems: '乘风破浪道具 (riverWavesItems)',
  maps: '博物馆探宝地图 (maps)',
  targetGuilds: '目标联盟标识 (targetGuilds)',
  avoidGuilds: '避战联盟标识 (avoidGuilds)',
}

export function formatCatalogKeyLabel(catalogKey: string): string {
  return CATALOG_KEY_LABELS[catalogKey] || catalogKey
}

const SUB_CATALOG_PRIMARY_KEYS = [
  'id',
  'raidId',
  'heroId',
  'uid',
  'index',
  'times',
  'value',
] as const

function cloneJson<T>(val: T): T {
  return JSON.parse(JSON.stringify(val)) as T
}

function detectPrimaryKey(items: any[]): string | null {
  for (const item of items) {
    if (!item || typeof item !== 'object') continue
    for (const pk of SUB_CATALOG_PRIMARY_KEYS) {
      if (
        pk in item &&
        (typeof item[pk] === 'string' || typeof item[pk] === 'number')
      ) {
        return pk
      }
    }
  }
  return null
}

function deepMergeSubCatalogNode(targetNode: any, overrideNode: any): any {
  if (
    targetNode &&
    overrideNode &&
    typeof targetNode === 'object' &&
    typeof overrideNode === 'object' &&
    !Array.isArray(targetNode) &&
    !Array.isArray(overrideNode)
  ) {
    const out = cloneJson(targetNode)
    for (const [k, ov] of Object.entries(overrideNode)) {
      if (k === 'disabled') continue
      out[k] = k in out ? deepMergeSubCatalogNode(out[k], ov) : cloneJson(ov)
    }
    return out
  }

  if (Array.isArray(targetNode) && Array.isArray(overrideNode)) {
    const pk = detectPrimaryKey(overrideNode) || detectPrimaryKey(targetNode)
    if (pk) {
      const list: any[] = cloneJson(targetNode)
      const byPk = new Map<string, number>()
      list.forEach((el, idx) => {
        if (el && typeof el === 'object' && pk in el) {
          byPk.set(String(el[pk]), idx)
        }
      })
      for (const ovItem of overrideNode) {
        if (!ovItem || typeof ovItem !== 'object' || !(pk in ovItem)) continue
        const keyStr = String(ovItem[pk])
        if (ovItem.disabled === true) {
          const hit = byPk.get(keyStr)
          if (hit !== undefined) list[hit] = null
          continue
        }
        const clean = { ...cloneJson(ovItem) }
        delete clean.disabled
        const hit = byPk.get(keyStr)
        if (hit !== undefined && list[hit] !== null) {
          list[hit] = deepMergeSubCatalogNode(list[hit], clean)
        } else {
          byPk.set(keyStr, list.length)
          list.push(clean)
        }
      }
      return list.filter((x) => x !== null)
    }
    return cloneJson(overrideNode)
  }

  return cloneJson(overrideNode)
}

export function applyLocalOverridesToCatalog(
  baseCatalog: CatalogPayload,
  overrides: Partial<CatalogOverridesDocument>
): CatalogPayload {
  const merged = cloneJson(baseCatalog)

  if (overrides.options && typeof overrides.options === 'object') {
    for (const [groupKey, entries] of Object.entries(overrides.options)) {
      if (!Array.isArray(entries)) continue
      const existing: any[] = merged.options[groupKey] ? [...merged.options[groupKey]] : []
      const byVal = new Map<string, number>()
      existing.forEach((it, idx) => {
        if (it && typeof it === 'object' && 'value' in it) {
          byVal.set(String(it.value), idx)
        }
      })
      for (const entry of entries) {
        if (!entry || typeof entry !== 'object' || !('value' in entry)) continue
        const vStr = String(entry.value)
        if (entry.disabled === true) {
          const hit = byVal.get(vStr)
          if (hit !== undefined) existing[hit] = null
          continue
        }
        const clean: Record<string, any> = { ...cloneJson(entry) }
        delete clean.disabled
        if (!clean.label || !String(clean.label).trim()) {
          clean.label = String(clean.value)
        }
        const hit = byVal.get(vStr)
        if (hit !== undefined && existing[hit] !== null) {
          existing[hit] = { ...existing[hit], ...clean }
        } else {
          byVal.set(vStr, existing.length)
          existing.push(clean)
        }
      }
      merged.options[groupKey] = existing.filter((x) => x !== null)
    }
  }

  if (overrides.dynamicSubCatalogs && typeof overrides.dynamicSubCatalogs === 'object') {
    for (const [subKey, subPatch] of Object.entries(overrides.dynamicSubCatalogs)) {
      if (!subPatch || typeof subPatch !== 'object') continue
      merged.dynamicSubCatalogs[subKey] =
        subKey in merged.dynamicSubCatalogs
          ? deepMergeSubCatalogNode(merged.dynamicSubCatalogs[subKey], subPatch)
          : cloneJson(subPatch)
    }
  }

  // 同源跨目录对齐：supplyAttributes <-> heroSupply.attributes，cityWar.maps -> options.cities
  const supOpts = merged.options.supplyAttributes
  const heroSup = merged.dynamicSubCatalogs.heroSupply
  if (Array.isArray(supOpts) && heroSup && typeof heroSup === 'object') {
    heroSup.attributes = Array.isArray(heroSup.attributes) ? heroSup.attributes : []
    const subById = new Map<string, any>()
    for (const a of heroSup.attributes) {
      if (a && 'id' in a) subById.set(String(a.id), a)
    }
    const optByVal = new Map<string, any>()
    for (const o of supOpts) {
      if (o && 'value' in o) optByVal.set(String(o.value), o)
    }
    for (const [vStr, opt] of optByVal.entries()) {
      const hit = subById.get(vStr)
      if (!hit) {
        heroSup.attributes.push({ id: opt.value, name: String(opt.label || vStr) })
      } else {
        hit.name = String(opt.label || hit.name || vStr)
      }
    }
    for (const [idStr, sub] of subById.entries()) {
      if (!optByVal.has(idStr)) {
        supOpts.push({ value: sub.id, label: String(sub.name || idStr) })
      }
    }
  }

  const cwMaps = merged.dynamicSubCatalogs.cityWar?.maps
  const cityOpts = merged.options.cities
  if (Array.isArray(cwMaps) && Array.isArray(cityOpts)) {
    const knownCityVals = new Set(cityOpts.map((c) => String(c.value)))
    for (const m of cwMaps) {
      const mapName = String(m?.name || `S${m?.id ?? 1}`)
      for (const c of m?.cities || []) {
        if (c && 'id' in c && !knownCityVals.has(String(c.id))) {
          knownCityVals.add(String(c.id))
          cityOpts.push({
            value: c.id,
            label: `#${c.id} ${c.name || `城池#${c.id}`}（${mapName}）`,
          })
        }
      }
    }
  }

  return merged
}

export function buildQuickRegisterOverridePatch(
  ref: UnknownCatalogRef,
  displayName?: string,
  context?: { mapScenarioId?: number; ultraGroupId?: number; stars?: number; score?: number }
): Partial<CatalogOverridesDocument> {
  const cleanLabel = (displayName ?? '').trim() || String(ref.value)

  if (ref.catalogKey === 'cities') {
    const cid = Number(ref.value)
    const scenarioId = context?.mapScenarioId === 2 ? 2 : 1
    return {
      dynamicSubCatalogs: {
        cityWar: {
          maps: [
            {
              id: scenarioId,
              cities: [
                {
                  id: Number.isFinite(cid) && cid > 0 ? cid : ref.value,
                  name: cleanLabel,
                },
              ],
            },
          ],
        },
      },
    }
  }

  if (ref.catalogKey === 'ultraTrialAffixes') {
    const levelId = Number(ref.value)
    const customGroupId = context?.ultraGroupId ?? (9000 + (Number.isFinite(levelId) ? levelId : 1))
    return {
      dynamicSubCatalogs: {
        ultraTrial: {
          groups: [
            {
              id: customGroupId,
              name: cleanLabel,
              type: '本地扩展词条',
              levels: [
                {
                  id: Number.isFinite(levelId) ? levelId : ref.value,
                  stars: context?.stars ?? 1,
                  score: context?.score ?? 5,
                  effect: cleanLabel,
                },
              ],
            },
          ],
        },
      },
    }
  }

  if (ref.catalogKey === 'ultraTrialGroups') {
    const groupId = Number(ref.value)
    return {
      dynamicSubCatalogs: {
        ultraTrial: {
          groups: [
            {
              id: Number.isFinite(groupId) ? groupId : ref.value,
              name: cleanLabel,
              type: '本地扩展词条组',
              levels: [],
            },
          ],
        },
      },
    }
  }

  return {
    options: {
      [ref.catalogKey]: [
        {
          value: ref.value,
          label: cleanLabel,
        },
      ],
    },
  }
}

export function collectDraftUnknownCatalogRefs(
  config: Record<string, any>,
  catalog: CatalogPayload
): UnknownCatalogRef[] {
  const refs: UnknownCatalogRef[] = []
  const seen = new Set<string>()

  const record = (path: string, catalogKey: string, value: string | number) => {
    const key = `${path}::${catalogKey}::${value}`
    if (!seen.has(key)) {
      seen.add(key)
      refs.push({ path, catalogKey, value })
    }
  }

  // 1. 普通 Schema 开放枚举控件
  for (const field of ALL_SCHEMA_FIELDS) {
    if (field.path.startsWith('@') || !field.options) continue
    if (field.kind === 'radio' || !OPEN_ENTITY_OPTION_GROUPS.has(field.options)) continue
    if (
      field.kind !== 'select' &&
      field.kind !== 'checkbox' &&
      field.kind !== 'ordered'
    ) {
      continue
    }

    const optList = catalog.options[field.options] || []
    const known = new Set(optList.map((o) => String(o.value)))
    const val = getByPath(config, field.path)
    const defaultVal = getByPath(SCHEMA_DEFAULTS, field.path)

    if (Array.isArray(val)) {
      for (const item of val) {
        if ((typeof item === 'string' || typeof item === 'number') && !known.has(String(item))) {
          record(field.path, field.options, item)
        }
      }
    } else if (
      (typeof val === 'string' || typeof val === 'number') &&
      val !== '' &&
      val !== defaultVal &&
      !known.has(String(val))
    ) {
      record(field.path, field.options, val)
    }
  }

  // 2. 作物种子字典扩展键 & 农作物 & 海盗扫荡
  const seedStock = getByPath(config, 'island.factory.seedStock')
  if (seedStock && typeof seedStock === 'object') {
    const knownSeeds = new Set(
      (catalog.options.seedStockItems || []).map((o) => String(o.value))
    )
    for (const seedKey of Object.keys(seedStock)) {
      if (!knownSeeds.has(seedKey)) {
        record(`island.factory.seedStock.${seedKey}`, 'seedStockItems', seedKey)
      }
    }
  }

  const cropSettings = getByPath(config, 'island.farm.cropSettings')
  if (Array.isArray(cropSettings)) {
    const knownCrops = new Set<string>([
      ...((SCHEMA_DEFAULTS.island?.farm?.cropSettings || []).map((c: any) => String(c.itemId))),
      ...((catalog.options.guildItems || []).map((o) => String(o.value))),
      ...((catalog.options.materials || []).map((o) => String(o.value))),
    ])
    cropSettings.forEach((row: any, idx: number) => {
      const cid = String(row?.itemId ?? '').trim()
      if (cid && !knownCrops.has(cid)) {
        record(`island.farm.cropSettings.${idx}.itemId`, 'materials', cid)
      }
    })
  }

  const sweepTypes = getByPath(config, 'world.pirate.sweepTypes')
  if (Array.isArray(sweepTypes)) {
    const knownPirates = new Set((catalog.options.pirates || []).map((o) => String(o.value)))
    sweepTypes.forEach((sw: any, idx: number) => {
      const t = String(sw?.type ?? '').trim()
      if (t && !knownPirates.has(t)) {
        record(`world.pirate.sweepTypes.${idx}.type`, 'pirates', t)
      }
    })
  }

  // 3. 英雄补给拼图 (hero.supply.puzzle)
  const knownHeroIds = new Set<string>()
  for (const h of catalog.options.heroes || []) {
    knownHeroIds.add(String(h.value))
    if (h.id !== undefined) knownHeroIds.add(String(h.id))
  }
  for (const h of catalog.dynamicSubCatalogs?.formationAndEntities?.heroes || []) {
    if (h?.heroId !== undefined) knownHeroIds.add(String(h.heroId))
  }
  const knownPetSpecies = new Set(
    (catalog.options.petSpecies || []).map((p) => String(p.value))
  )
  const knownSupplyAttrs = new Set(
    (catalog.options.supplyAttributes || []).map((a) => Number(a.value))
  )

  const puzzleHeroes = getByPath(config, 'hero.supply.puzzle.heroes')
  if (Array.isArray(puzzleHeroes)) {
    puzzleHeroes.forEach((h: any, idx: number) => {
      const hid = String(h?.heroId ?? '').trim()
      if (hid && !knownHeroIds.has(hid)) {
        record(`hero.supply.puzzle.heroes.${idx}.heroId`, 'heroes', hid)
      }
      if (Array.isArray(h?.attributes)) {
        for (const aid of h.attributes) {
          const num = Number(aid)
          if (Number.isFinite(num) && !knownSupplyAttrs.has(num)) {
            record(`hero.supply.puzzle.heroes.${idx}.attributes`, 'supplyAttributes', num)
          }
        }
      }
    })
  }

  // 4. 10 套队伍阵型 (battle.formationPlans)
  const plans = getByPath(config, 'battle.formationPlans')
  if (Array.isArray(plans)) {
    plans.forEach((plan: any, pIdx: number) => {
      const petUid = String(plan?.formation?.petUid ?? '').trim()
      if (petUid.startsWith('species:')) {
        const speciesName = petUid.slice('species:'.length).trim()
        if (speciesName && !knownPetSpecies.has(speciesName)) {
          record(
            `battle.formationPlans.${pIdx}.formation.petUid`,
            'petSpecies',
            speciesName
          )
        }
      }
      const hps = plan?.formation?.heroPositions
      if (Array.isArray(hps)) {
        hps.forEach((hp: any, hIdx: number) => {
          const hid = String(hp?.heroId ?? '').trim()
          if (hid && !knownHeroIds.has(hid)) {
            record(
              `battle.formationPlans.${pIdx}.formation.heroPositions.${hIdx}.heroId`,
              'heroes',
              hid
            )
          }
        })
      }
    })
  }

  // 5. 城战三舰队指令 (world.cityWar)
  const scenarioId = Number(getByPath(config, 'world.cityWar.mapScenarioId') || 1) === 2 ? 2 : 1
  const cwMaps: any[] = catalog.dynamicSubCatalogs?.cityWar?.maps || []
  const activeMap = cwMaps.find((m) => Number(m?.id) === scenarioId)
  const knownCitiesForMap = new Set<number>(
    (activeMap?.cities || []).map((c: any) => Number(c.id))
  )
  const cwFleets = getByPath(config, 'world.cityWar.fleets')
  if (Array.isArray(cwFleets) && knownCitiesForMap.size > 0) {
    cwFleets.forEach((fleet: any, fIdx: number) => {
      if (!fleet || typeof fleet !== 'object') return
      if (!Object.prototype.hasOwnProperty.call(fleet, 'orders')) {
        const gotoCid = Number(fleet.gotoCityId || 0)
        if (gotoCid > 0 && !knownCitiesForMap.has(gotoCid)) {
          record(`world.cityWar.fleets.${fIdx}.gotoCityId`, 'cities', gotoCid)
        }
        return
      }
      if (Array.isArray(fleet.orders)) {
        fleet.orders.forEach((ord: any, oIdx: number) => {
          for (const fieldKey of ['cityIds', 'excludeCityIds'] as const) {
            const list = ord?.[fieldKey]
            if (Array.isArray(list)) {
              for (const rawCid of list) {
                const cid = Number(rawCid)
                if (Number.isFinite(cid) && cid > 0 && !knownCitiesForMap.has(cid)) {
                  record(
                    `world.cityWar.fleets.${fIdx}.orders.${oIdx}.${fieldKey}`,
                    'cities',
                    cid
                  )
                }
              }
            }
          }
        })
      }
    })
  }

  // 6. 极限试炼分难度词条 (activity.ultraTrial.manual.difficulties)
  const utGroups: any[] = catalog.dynamicSubCatalogs?.ultraTrial?.groups || []
  const knownLevelIds = new Set<number>()
  const knownGroupIds = new Set<number>()
  for (const grp of utGroups) {
    if (grp?.id !== undefined) knownGroupIds.add(Number(grp.id))
    for (const lv of grp?.levels || []) {
      if (lv?.id !== undefined) knownLevelIds.add(Number(lv.id))
    }
  }
  const diffs = getByPath(config, 'activity.ultraTrial.manual.difficulties')
  if (diffs && typeof diffs === 'object') {
    for (const dk of ['0', '1', '2']) {
      const dplan = diffs[dk]
      if (!dplan || typeof dplan !== 'object') continue
      if (Array.isArray(dplan.affixIds) && knownLevelIds.size > 0) {
        for (const rawAid of dplan.affixIds) {
          const aid = Number(rawAid)
          if (Number.isFinite(aid) && aid > 0 && !knownLevelIds.has(aid)) {
            record(
              `activity.ultraTrial.manual.difficulties.${dk}.affixIds`,
              'ultraTrialAffixes',
              aid
            )
          }
        }
      }
      if (Array.isArray(dplan.affixPriority) && knownGroupIds.size > 0) {
        for (const rawGid of dplan.affixPriority) {
          const gid = Number(rawGid)
          if (Number.isFinite(gid) && gid > 0 && !knownGroupIds.has(gid)) {
            record(
              `activity.ultraTrial.manual.difficulties.${dk}.affixPriority`,
              'ultraTrialGroups',
              gid
            )
          }
        }
      }
    }
  }

  return refs
}

export function getUnknownRefsForFieldPath(
  allRefs: UnknownCatalogRef[],
  fieldPathPrefix: string
): UnknownCatalogRef[] {
  return allRefs.filter(
    (r) => r.path === fieldPathPrefix || r.path.startsWith(`${fieldPathPrefix}.`)
  )
}

export interface SnapshotSubEditorContext {
  online: boolean
  roleEntities: Record<string, any> | null
  onlineUltraTrialRaidId: number | null
}

export function extractSnapshotSubEditorContext(
  evtState: RuntimeEvtStatePayload | null | undefined
): SnapshotSubEditorContext {
  if (!evtState || typeof evtState !== 'object') {
    return {
      online: false,
      roleEntities: null,
      onlineUltraTrialRaidId: null,
    }
  }
  const online = Boolean(evtState.online)
  const projection = evtState.modules?.['运行状态']?.layout?.projection || {}
  const roleEntities =
    (evtState.roleEntities && typeof evtState.roleEntities === 'object'
      ? evtState.roleEntities
      : null) ||
    (projection.roleEntities && typeof projection.roleEntities === 'object'
      ? projection.roleEntities
      : null)

  const rawRaidId = projection.activities?.ultraTrial?.raidId
  const onlineUltraTrialRaidId =
    online && typeof rawRaidId === 'number' && Number.isFinite(rawRaidId) && rawRaidId > 0
      ? Math.trunc(rawRaidId)
      : null

  return {
    online,
    roleEntities,
    onlineUltraTrialRaidId,
  }
}
