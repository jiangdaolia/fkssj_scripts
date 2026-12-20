import {
  DEFAULT_SEED_CATALOG,
  SCHEMA_DEFAULTS,
  SCHEMA_TABS,
  getByPath,
} from './schemaEngine'
import type { ShareDiffChange, ShareDiffGroup } from './shareDomain'
import type {
  CatalogOptionItem,
  CatalogPayload,
  SchemaField,
  UnmetPrerequisite,
} from '../types/desiredConfig'

export interface TranslatedFieldPath {
  isVisible: boolean
  tabKey: string
  tabLabel: string
  sectionLabel: string
  fieldLabel: string
  breadcrumb: string
}

export interface HumanReadableDiffChange extends ShareDiffChange {
  breadcrumb: string
  displayLabel: string
}

export interface HumanReadableDiffGroup {
  tabKey: string
  tabLabel: string
  sectionLabel: string
  changes: HumanReadableDiffChange[]
}

export interface HumanReadableShareDiffView {
  visibleGroups: HumanReadableDiffGroup[]
  visibleChangeCount: number
  compatChangeCount: number
  compatPaths: string[]
}

export interface RevisionTabSummary {
  tabKey: string
  tabLabel: string
  customizedCount: number
}

export interface RevisionConfigHighlight {
  path: string
  breadcrumb: string
  valueText: string
}

export interface RevisionConfigSummary {
  totalVisibleCustomized: number
  compatCustomizedCount: number
  enabledModules: string[]
  tabSummaries: RevisionTabSummary[]
  highlights: RevisionConfigHighlight[]
}

interface FieldIndexEntry {
  tabKey: string
  tabLabel: string
  sectionLabel: string
  fieldLabel: string
  hidden: boolean
  field?: SchemaField
}

const FIELD_INDEX_BY_PATH = new Map<string, FieldIndexEntry>()
const OPTION_GROUP_FALLBACK_LABEL = new Map<string, string>()

for (const tab of SCHEMA_TABS) {
  for (const group of tab.groups) {
    const secLabel = group.label
    for (const field of group.fields) {
      const sectionLabel = secLabel || field.section || tab.label
      FIELD_INDEX_BY_PATH.set(field.path, {
        tabKey: tab.key,
        tabLabel: tab.label,
        sectionLabel,
        fieldLabel: field.label,
        hidden: Boolean(field.hidden),
        field,
      })
      if (field.options && !OPTION_GROUP_FALLBACK_LABEL.has(field.options)) {
        OPTION_GROUP_FALLBACK_LABEL.set(
          field.options,
          `${tab.label} · ${sectionLabel} · ${field.label}`
        )
      }
    }
  }
}

// 后端 share_codec 额外追踪的 4 项可视化子编辑器扩展路径
const DEDICATED_VISIBLE_DIFF_PATHS: Record<string, FieldIndexEntry> = {
  'world.cityWar.fleets.0.orders': {
    tabKey: 'cityWar',
    tabLabel: '城战',
    sectionLabel: '城战 · 舰队1',
    fieldLabel: '舰队1战术指令列表',
    hidden: false,
  },
  'world.cityWar.fleets.1.orders': {
    tabKey: 'cityWar',
    tabLabel: '城战',
    sectionLabel: '城战 · 舰队2',
    fieldLabel: '舰队2战术指令列表',
    hidden: false,
  },
  'world.cityWar.fleets.2.orders': {
    tabKey: 'cityWar',
    tabLabel: '城战',
    sectionLabel: '城战 · 舰队3',
    fieldLabel: '舰队3战术指令列表',
    hidden: false,
  },
  'activity.ultraTrial.manual.difficulties': {
    tabKey: 'activity',
    tabLabel: '活动',
    sectionLabel: '极限试炼',
    fieldLabel: '极限试炼分难度词条方案',
    hidden: false,
  },
}

for (const [path, entry] of Object.entries(DEDICATED_VISIBLE_DIFF_PATHS)) {
  if (!FIELD_INDEX_BY_PATH.has(path)) {
    FIELD_INDEX_BY_PATH.set(path, entry)
  }
}

// 全部下拉候选词典的纯中文名称单一真值源（禁止携带英文键名后缀，避免与本地词典抽屉漂移）
export const CATALOG_KEY_LABELS: Readonly<Record<string, string>> = {
  heroes: '英雄名录',
  petSpecies: '海兽品种',
  supplyAttributes: '英雄补给属性',
  supplyBags: '英雄补给材料袋',
  materials: '工厂与通用物资',
  orderMaterials: '订单物资',
  residentMaterials: '居民订单物资',
  fortificationMaterials: '联盟工事物资',
  merchantMaterials: '联盟商船物资',
  merchantRewardItems: '商船筛选奖励',
  merchantRewards: '商船奖励类型',
  rewards: '通用奖励类型',
  guildItems: '联盟互助物资',
  seedStockItems: '作物种子库存',
  buildingTypes: '基地建筑类型',
  antiqueSuits: '藏品套装',
  cargoRewards: '搁浅货轮奖励',
  cities: '城战赛季城池',
  ultraTrialAffixes: '极限试炼词条星级',
  ultraTrialGroups: '极限试炼词条组',
  pirates: '世界海盗类型',
  techs: '联盟科技条目',
  equipTypes: '装备类型',
  homelandProducts: '家园工坊产物',
  discountShopProducts: '折扣商店商品',
  uniqueLotteryRewards: '福利转盘奖励',
  riverWavesItems: '走江踏浪道具',
  maps: '博物馆探宝地图',
  targetGuilds: '目标联盟标识',
  avoidGuilds: '避战联盟标识',
  demandSources: '工厂需求优先级来源',
  farmDemandSources: '农田需求优先级来源',
}

const SUB_CATALOG_LABELS: Record<string, string> = {
  homeland: '家园工坊',
  discountShop: '折扣商店',
  heroSupply: '英雄补给',
  cityWar: '城战地图',
  ultraTrial: '极限试炼',
  formationAndEntities: '阵型与实体名录',
}

export function formatDemandSourceLabel(
  sourceKey: string | undefined,
  catalog: CatalogPayload = DEFAULT_SEED_CATALOG
): string {
  if (!sourceKey) return ''
  const customList = catalog?.options?.demandSources || []
  const hitCustom = customList.find((item) => String(item.value) === sourceKey)
  if (hitCustom?.label) return hitCustom.label

  const seedList = DEFAULT_SEED_CATALOG.options?.demandSources || []
  const hitSeed = seedList.find((item) => String(item.value) === sourceKey)
  if (hitSeed?.label) return hitSeed.label

  return '其他需求来源'
}

export function formatHumanCatalogKeyLabel(catalogKey: string): string {
  if (!catalogKey) return '未分类词典'
  if (CATALOG_KEY_LABELS[catalogKey]) {
    return CATALOG_KEY_LABELS[catalogKey]
  }
  if (OPTION_GROUP_FALLBACK_LABEL.has(catalogKey)) {
    return OPTION_GROUP_FALLBACK_LABEL.get(catalogKey)!
  }
  return '扩展词典项'
}

export function formatExpectedPrerequisiteValues(
  fieldPath: string,
  expectedValues: readonly string[],
  catalogOptions: Record<string, CatalogOptionItem[]> = DEFAULT_SEED_CATALOG.options
): string[] {
  const field = FIELD_INDEX_BY_PATH.get(fieldPath)?.field
  const options =
    Array.isArray(field?.staticOptions) && field.staticOptions.length > 0
      ? field.staticOptions
      : field?.options
        ? catalogOptions?.[field.options] || DEFAULT_SEED_CATALOG.options?.[field.options] || []
        : []
  const labelByValue = new Map<string, string>(
    options.map((opt) => [String(opt.value), String(opt.label)])
  )
  return expectedValues.map((val) => labelByValue.get(String(val)) || String(val))
}

export function formatUnmetPrerequisiteText(
  unmet: UnmetPrerequisite,
  catalogOptions: Record<string, CatalogOptionItem[]> = DEFAULT_SEED_CATALOG.options
): string {
  if (unmet.expectedValues && unmet.expectedValues.length > 0) {
    const labels = formatExpectedPrerequisiteValues(
      unmet.path,
      unmet.expectedValues,
      catalogOptions
    )
    const joined = labels.join('/')
    return unmet.invert ? `${unmet.label} ≠ ${joined}` : `${unmet.label} = ${joined}`
  }
  return unmet.invert ? `关闭 ${unmet.label}` : unmet.label
}

export function formatSubCatalogLabel(subKey: string): string {
  return SUB_CATALOG_LABELS[subKey] || '专用子目录'
}

export function translateConfigFieldPath(path: string): TranslatedFieldPath | null {
  if (!path) return null
  const hit = FIELD_INDEX_BY_PATH.get(path)
  if (!hit) return null
  return {
    isVisible: !hit.hidden,
    tabKey: hit.tabKey,
    tabLabel: hit.tabLabel,
    sectionLabel: hit.sectionLabel,
    fieldLabel: hit.fieldLabel,
    breadcrumb: `${hit.tabLabel} › ${hit.sectionLabel} › ${hit.fieldLabel}`,
  }
}

export function buildHumanReadableShareDiff(
  groups: ShareDiffGroup[] | null | undefined
): HumanReadableShareDiffView {
  const visibleGroups: HumanReadableDiffGroup[] = []
  let visibleChangeCount = 0
  let compatChangeCount = 0
  const compatPaths: string[] = []

  for (const grp of groups || []) {
    const visibleChanges: HumanReadableDiffChange[] = []
    for (const ch of grp.changes || []) {
      const translated = translateConfigFieldPath(ch.path)
      if (translated && translated.isVisible) {
        visibleChanges.push({
          ...ch,
          breadcrumb: translated.breadcrumb,
          displayLabel: translated.fieldLabel,
        })
        visibleChangeCount += 1
      } else {
        compatChangeCount += 1
        if (ch.path) compatPaths.push(ch.path)
      }
    }
    if (visibleChanges.length > 0) {
      visibleGroups.push({
        tabKey: grp.tabKey,
        tabLabel: grp.tabLabel,
        sectionLabel: grp.sectionLabel,
        changes: visibleChanges,
      })
    }
  }

  return {
    visibleGroups,
    visibleChangeCount,
    compatChangeCount,
    compatPaths,
  }
}

function stableJsonEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (a === undefined && b === undefined) return true
  try {
    return JSON.stringify(a) === JSON.stringify(b)
  } catch {
    return false
  }
}

function formatSummaryFieldValue(
  field: SchemaField,
  value: unknown,
  catalog: CatalogPayload
): string {
  if (typeof value === 'boolean') {
    return value ? '开启' : '关闭'
  }
  if (value === null || value === undefined || value === '') {
    return '未设置'
  }
  if (field.path === 'basic.taskPriorities') {
    if (typeof value === 'object' && Object.keys(value as Record<string, unknown>).length > 0) {
      return '已自定义调度顺序'
    }
    return '默认调度顺序'
  }
  const options =
    Array.isArray(field.staticOptions) && field.staticOptions.length > 0
      ? field.staticOptions
      : field.options
        ? catalog.options?.[field.options] || DEFAULT_SEED_CATALOG.options?.[field.options] || []
        : []
  const labelByVal = new Map<string, string>(
    options.map((opt) => [String(opt.value), String(opt.label)])
  )
  if (Array.isArray(value)) {
    if (value.length === 0) return '空列表'
    if (options.length > 0 && value.length <= 3) {
      const mapped = value.map((v) => labelByVal.get(String(v))).filter(Boolean)
      if (mapped.length === value.length) {
        return mapped.join('、')
      }
    }
    return `共 ${value.length} 项`
  }
  if (typeof value === 'object') {
    return '已自定义'
  }
  const mapped = labelByVal.get(String(value))
  if (mapped) return mapped
  if (typeof value === 'number') {
    return String(value)
  }
  const str = String(value).trim()
  return str.length > 24 ? `${str.slice(0, 24)}…` : str
}

export function summarizeDesiredConfigSnapshot(
  desiredConfig: Record<string, any> | null | undefined,
  catalog: CatalogPayload = DEFAULT_SEED_CATALOG
): RevisionConfigSummary {
  if (!desiredConfig || typeof desiredConfig !== 'object') {
    return {
      totalVisibleCustomized: 0,
      compatCustomizedCount: 0,
      enabledModules: [],
      tabSummaries: [],
      highlights: [],
    }
  }

  let totalVisibleCustomized = 0
  let compatCustomizedCount = 0
  const enabledModules: string[] = []
  const tabSummaries: RevisionTabSummary[] = []
  const highlights: RevisionConfigHighlight[] = []
  const seenPaths = new Set<string>()

  for (const tab of SCHEMA_TABS) {
    let tabCustomized = 0
    for (const group of tab.groups) {
      const secLabel = group.label || tab.label
      for (const field of group.fields) {
        if (field.path.startsWith('@') || seenPaths.has(field.path)) continue
        seenPaths.add(field.path)

        const currentVal = getByPath(desiredConfig, field.path)
        const defaultVal = getByPath(SCHEMA_DEFAULTS, field.path)

        if (!field.hidden && field.kind === 'switch' && field.path.endsWith('.enabled') && currentVal === true) {
          if (!enabledModules.includes(secLabel)) {
            enabledModules.push(secLabel)
          }
        }

        if (currentVal !== undefined && !stableJsonEqual(currentVal, defaultVal)) {
          if (field.hidden) {
            compatCustomizedCount += 1
          } else {
            totalVisibleCustomized += 1
            tabCustomized += 1
            if (highlights.length < 8) {
              highlights.push({
                path: field.path,
                breadcrumb: `${tab.label} › ${secLabel} › ${field.label}`,
                valueText: formatSummaryFieldValue(field, currentVal, catalog),
              })
            }
          }
        }
      }
    }
    if (tabCustomized > 0) {
      tabSummaries.push({
        tabKey: tab.key,
        tabLabel: tab.label,
        customizedCount: tabCustomized,
      })
    }
  }

  return {
    totalVisibleCustomized,
    compatCustomizedCount,
    enabledModules,
    tabSummaries,
    highlights,
  }
}
