import type { CapabilityStatus, EngineType } from '../types/console'
import type {
  AccountCapabilitiesPayload,
  SchemaTab,
  TabCapabilitySummary,
} from '../types/desiredConfig'
import { SCHEMA_TABS } from './schemaEngine'

const SECTION_TO_MODULE: Record<string, string> = {
  'island:基础设置': 'island.basic',
  'island:建筑': 'island.building',
  'island:工厂': 'island.factory',
  'island:农田': 'island.farm',
  'island:采集': 'island.gather',
  'island:居民需求': 'island.resident',
  'island:贸易港口': 'island.cargo',
  'island:随机事件': 'island.choiceEvent',
  'island:海兽培育室': 'island.pet.breed',
  'island:海兽战备室': 'island.pet.combat',
  'island:装备厂': 'island.equip',
  'island:博物馆': 'island.museum',
  'island:家园': 'island.homeland',
  'island:加速设置': 'island.accelerator',
  'island:钻石设置': 'island.diamond',
  'island:每日点金': 'island.dailyGold',
  'island:折扣商店': 'island.discountShop',
  'hero:英雄': 'hero.growth',
  'hero:英雄补给': 'hero.supply',
  'antique:藏品': 'antique.core',
  'battle:队伍阵型': 'battle.formations',
  'battle:主线闯关': 'battle.stage',
  'battle:竞技场': 'battle.arena',
  'battle:试炼副本': 'battle.trial',
  'battle:英雄经验副本': 'battle.trial',
  'battle:强化石副本': 'battle.trial',
  'battle:海兽经验副本': 'battle.trial',
  'battle:积分赛': 'battle.league',
  'battle:远征副本': 'battle.expedition',
  'world:战报奖励': 'world.report',
  'world:舰队设置': 'world.fleet',
  'world:世界BOSS': 'world.worldBoss',
  'world:海盗': 'world.pirate',
  'world:资源地': 'world.resField',
  'world:硅矿': 'world.chipMine',
  'world:硅矿 · 舰队1': 'world.chipMine',
  'world:硅矿 · 舰队2': 'world.chipMine',
  'world:硅矿 · 舰队3': 'world.chipMine',
  'world:搁浅的货轮': 'world.treasureLoot',
  'world:搁浅的货轮 · 舰队1': 'world.treasureLoot',
  'world:搁浅的货轮 · 舰队2': 'world.treasureLoot',
  'world:搁浅的货轮 · 舰队3': 'world.treasureLoot',
  'world:联盟情报': 'world.radar',
  'guild:联盟': 'guild.aidAndTech',
  'guild:联盟商船': 'guild.merchant',
  'guild:联盟工事': 'guild.fortification',
  'activity:不差钱商人': 'activity.weekOrder',
  'activity:超凡英雄活动': 'activity.heroRaid',
  'activity:海商王': 'activity.seaKing',
  'activity:周（每日）活动': 'activity.weekly',
  'activity:活动设置': 'activity.general',
  'activity:酆都诡事': 'activity.fengdu',
  'activity:龙王罗盘': 'activity.compass',
  'activity:远古邪龟': 'activity.ancientTurtle',
  'activity:远古邪龟 · 出征舰队1': 'activity.ancientTurtle',
  'activity:远古邪龟 · 出征舰队2': 'activity.ancientTurtle',
  'activity:远古邪龟 · 出征舰队3': 'activity.ancientTurtle',
  'activity:走江踏浪': 'activity.riverWaves',
  'activity:双节活动（中秋国庆活动）': 'activity.midAutumn',
  'activity:水世界牌': 'activity.cardGame',
  'activity:机械蛞蝓入侵': 'activity.mechanicalSlug',
  'activity:极限试炼': 'activity.ultraTrial',
  'welfare:福利': 'welfare.daily',
  'cityWar:城战': 'cityWar.core',
  'cityWar:城战 · 舰队1': 'cityWar.core',
  'cityWar:城战 · 舰队2': 'cityWar.core',
  'cityWar:城战 · 舰队3': 'cityWar.core',
}

const DEMAND_TO_MODULE: Record<string, string> = {
  trade: 'island.cargo',
  museum: 'island.museum',
  guildShip: 'guild.merchant',
  heroRaid: 'activity.heroRaid',
  guild: 'guild.order',
  resident: 'island.resident',
  weekOrder: 'activity.weekOrder',
  building: 'island.building.construct',
  refugee: 'island.refugee',
  petAdvance: 'island.pet.combat',
  petFeed: 'island.pet.breed',
  factory: 'island.factory',
}

const LOG_CARD_TO_MODULE: Record<string, string> = {
  登录与连接: 'island.basic',
  资源: 'island.basic',
  世界: 'world.fleet',
  聊天: 'world.chat',
  活动: 'activity.general',
  海商王: 'activity.seaKing',
  联盟商船: 'guild.merchant',
  工厂: 'island.factory',
  农田: 'island.farm',
  居民需求: 'island.resident',
  联盟: 'guild.order',
  建筑: 'island.building',
  贸易港口: 'island.cargo',
  博物馆探宝: 'island.museum',
  闯关: 'battle.stage',
  装备厂: 'island.equip',
  海兽: 'island.pet.breed',
  英雄: 'hero.growth',
  藏品: 'antique.core',
  试炼副本: 'battle.trial',
  福利: 'welfare.daily',
  钻石统计: 'island.diamond',
  竞技场: 'battle.arena',
  积分赛: 'battle.league',
  远征副本: 'battle.expedition',
}

const COMPOSITE_SECTION_MODULES: Record<string, readonly string[]> = {
  'guild:联盟': ['guild.order', 'guild.aidAndTech'],
}

const COMPOSITE_LOG_CARD_MODULES: Record<string, readonly string[]> = {
  联盟: ['guild.order', 'guild.aidAndTech', 'guild.fortification'],
  海兽: ['island.pet.breed', 'island.pet.combat'],
}

function aggregateCompositeStatus(statuses: readonly CapabilityStatus[]): CapabilityStatus {
  if (statuses.length === 0) return 'unimplemented'
  if (statuses.every((s) => s === 'mock')) return 'mock'
  const allConnected = statuses.every((s) => s === 'connected')
  if (allConnected) return 'connected'
  const hasConnectedOrPartial = statuses.some((s) => s === 'connected' || s === 'partial')
  if (hasConnectedOrPartial) return 'partial'
  return 'unimplemented'
}

export function formatCapabilityBadgeText(status: CapabilityStatus): string {
  if (status === 'connected') return '已实现'
  if (status === 'partial') return '部分实现'
  if (status === 'mock') return '尚未实现（当前为模拟数据）'
  return '尚未实现'
}

export function deriveAccountCapabilitiesFromModules(
  engineType: EngineType,
  declaredModules?: Record<string, CapabilityStatus> | null
): AccountCapabilitiesPayload {
  const allModuleIds = new Set<string>([
    ...Object.values(SECTION_TO_MODULE),
    ...Object.values(DEMAND_TO_MODULE),
    ...Object.values(LOG_CARD_TO_MODULE),
  ])
  for (const list of Object.values(COMPOSITE_SECTION_MODULES)) {
    for (const modId of list) allModuleIds.add(modId)
  }
  for (const list of Object.values(COMPOSITE_LOG_CARD_MODULES)) {
    for (const modId of list) allModuleIds.add(modId)
  }

  const fallback: CapabilityStatus = engineType === 'mock' ? 'mock' : 'unimplemented'
  const modules: Record<string, CapabilityStatus> = {}
  for (const modId of allModuleIds) {
    if (engineType === 'mock') {
      modules[modId] = 'mock'
    } else {
      const st = declaredModules?.[modId]
      modules[modId] = st === 'connected' || st === 'partial' ? st : 'unimplemented'
    }
  }

  const sections: Record<string, CapabilityStatus> = {}
  const tabs: Record<string, TabCapabilitySummary> = {}

  for (const tab of SCHEMA_TABS) {
    let connectedCount = 0
    let partialCount = 0
    let allMock = true
    for (const grp of tab.groups) {
      const secKey = `${tab.key}:${grp.label}`
      const compositeMods = COMPOSITE_SECTION_MODULES[secKey]
      let st: CapabilityStatus
      if (engineType !== 'mock' && compositeMods) {
        st = aggregateCompositeStatus(compositeMods.map((m) => modules[m] || fallback))
      } else {
        const modId = SECTION_TO_MODULE[secKey] || ''
        st = modules[modId] || fallback
      }
      sections[secKey] = st
      if (st === 'connected') connectedCount++
      else if (st === 'partial') partialCount++
      if (st !== 'mock') allMock = false
    }
    const totalCount = tab.groups.length
    const activeGroupCount = connectedCount + partialCount
    if (engineType === 'mock' && allMock) {
      tabs[tab.key] = {
        status: 'mock',
        label: '尚未实现（当前为模拟数据）',
        connectedCount: 0,
        totalCount,
      }
    } else if (totalCount > 0 && connectedCount === totalCount && partialCount === 0) {
      tabs[tab.key] = {
        status: 'connected',
        label: '已实现',
        connectedCount,
        totalCount,
      }
    } else if (activeGroupCount > 0) {
      tabs[tab.key] = {
        status: 'partial',
        label: `部分实现 ${activeGroupCount}/${totalCount}`,
        connectedCount: activeGroupCount,
        totalCount,
      }
    } else {
      tabs[tab.key] = {
        status: 'unimplemented',
        label: '尚未实现',
        connectedCount: 0,
        totalCount,
      }
    }
  }

  const demandSources: Record<string, CapabilityStatus> = {}
  for (const [src, modId] of Object.entries(DEMAND_TO_MODULE)) {
    demandSources[src] = modules[modId] || fallback
  }

  const logCards: Record<string, CapabilityStatus> = {}
  for (const [cardName, modId] of Object.entries(LOG_CARD_TO_MODULE)) {
    const compositeMods = COMPOSITE_LOG_CARD_MODULES[cardName]
    if (engineType !== 'mock' && compositeMods) {
      logCards[cardName] = aggregateCompositeStatus(
        compositeMods.map((m) => modules[m] || fallback)
      )
    } else {
      logCards[cardName] = modules[modId] || fallback
    }
  }

  return {
    engineType,
    modules,
    sections,
    demandSources,
    logCards,
    tabs,
  }
}

export function buildFallbackAccountCapabilities(
  engineType: EngineType
): AccountCapabilitiesPayload {
  return deriveAccountCapabilitiesFromModules(engineType, null)
}

export function getSectionCapability(
  capabilities: AccountCapabilitiesPayload | null | undefined,
  tabKey: string,
  sectionLabel: string,
  fallbackEngineType: EngineType = 'mock'
): CapabilityStatus {
  const resolved = capabilities || buildFallbackAccountCapabilities(fallbackEngineType)
  const secKey = `${tabKey}:${sectionLabel}`
  if (resolved.sections[secKey]) return resolved.sections[secKey]
  return resolved.engineType === 'mock' ? 'mock' : 'unimplemented'
}

export function getDemandSourceCapability(
  capabilities: AccountCapabilitiesPayload | null | undefined,
  sourceKey: string,
  fallbackEngineType: EngineType = 'mock'
): CapabilityStatus {
  const resolved = capabilities || buildFallbackAccountCapabilities(fallbackEngineType)
  if (resolved.demandSources[sourceKey]) return resolved.demandSources[sourceKey]
  return resolved.engineType === 'mock' ? 'mock' : 'unimplemented'
}

export function getTabCapabilitySummary(
  capabilities: AccountCapabilitiesPayload | null | undefined,
  tab: SchemaTab,
  fallbackEngineType: EngineType = 'mock'
): TabCapabilitySummary {
  const resolved = capabilities || buildFallbackAccountCapabilities(fallbackEngineType)
  if (resolved.tabs[tab.key]) return resolved.tabs[tab.key]
  return {
    status: resolved.engineType === 'mock' ? 'mock' : 'unimplemented',
    label: resolved.engineType === 'mock' ? '尚未实现（当前为模拟数据）' : '尚未实现',
    connectedCount: 0,
    totalCount: tab.groups.length,
  }
}
