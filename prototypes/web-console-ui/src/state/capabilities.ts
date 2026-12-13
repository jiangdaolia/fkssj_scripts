import type { CapabilityStatus, EngineType, SchemaTab, TabCapabilitySummary } from '../types/console'

/**
 * 在真实视觉执行引擎 (WeChatVisionEngine) 首批 MVP 已接入或即将直连的玩法子模块集合。
 * 遵循 ADR-0003 & ADR-0004：
 * - engineType === 'mock' 时，所有子模块统一标识为 `mock`（Mock 演示）。
 * - engineType === 'wechat_vision' 时，已实现的基地日常/免费领奖子模块标识为 `connected`（已接入真实引擎），
 *   其余未实现子模块严格标识为 `unimplemented`（待接入执行），绝不混入 Mock 假数据。
 */
const CONNECTED_CONFIG_SECTIONS = new Set<string>([
  'island:基础设置',
  'island:建筑',
  'island:工厂',
  'island:农田',
  'island:居民需求',
  'island:贸易港口',
  'island:采集',
  'island:拾荒',
  'island:钓鱼',
  'island:潜水',
  'battle:试炼副本',
  'guild:联盟募兵',
  'guild:城市募兵',
  'welfare:福利',
  'welfare:每日福利',
])

const CONNECTED_LOG_CARDS = new Set<string>([
  '登录与连接',
  '资源',
  '工厂',
  '农田',
  '居民需求',
  '贸易港口',
  '建筑',
  '试炼副本',
  '福利',
])

export function getSectionCapability(
  engineType: EngineType,
  tabKey: string,
  sectionLabel: string
): CapabilityStatus {
  if (engineType === 'mock') return 'mock'
  if (tabKey === 'welfare') return 'connected'
  if (CONNECTED_CONFIG_SECTIONS.has(`${tabKey}:${sectionLabel}`)) return 'connected'
  if (
    tabKey === 'island' &&
    /基础|建筑|工厂|农田|居民|贸易|采集|拾荒|钓鱼|潜水|收集/.test(sectionLabel)
  ) {
    return 'connected'
  }
  if (tabKey === 'guild' && /募兵/.test(sectionLabel)) {
    return 'connected'
  }
  return 'unimplemented'
}

export function getTabCapabilitySummary(
  engineType: EngineType,
  tab: SchemaTab
): TabCapabilitySummary {
  const visibleGroups = tab.groups.filter((g) => g.fields.some((f) => !f.hidden))
  const totalCount = Math.max(1, visibleGroups.length)
  if (engineType === 'mock') {
    return {
      status: 'mock',
      label: 'Mock 演示',
      connectedCount: 0,
      totalCount,
    }
  }

  let connectedCount = 0
  for (const g of visibleGroups) {
    if (getSectionCapability(engineType, tab.key, g.label) === 'connected') {
      connectedCount++
    }
  }

  if (connectedCount === totalCount) {
    return {
      status: 'connected',
      label: '已接入真实引擎',
      connectedCount,
      totalCount,
    }
  }
  if (connectedCount > 0) {
    return {
      status: 'partial',
      label: `部分接入 ${connectedCount}/${totalCount}`,
      connectedCount,
      totalCount,
    }
  }
  return {
    status: 'unimplemented',
    label: '待接入执行',
    connectedCount: 0,
    totalCount,
  }
}

export function getLogCardCapability(
  engineType: EngineType,
  cardCategory: string
): CapabilityStatus {
  if (engineType === 'mock') return 'mock'
  if (CONNECTED_LOG_CARDS.has(cardCategory)) return 'connected'
  return 'unimplemented'
}
