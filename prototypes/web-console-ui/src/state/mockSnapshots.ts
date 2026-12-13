import rawProjections from '../data/module-projections.json'
import rawEvtState from '../data/evt-state.sanitized.json'
import rawEvtHistory from '../data/evt-history.sanitized.json'
import type { EvtHistoryItem, RoleProfile } from '../types/console'
import { getLogCardCapability } from './capabilities'

export const DEFAULT_CARD_CATEGORIES: string[] = ((rawProjections as any).modules || []).map(
  (m: any) => m.name as string
)

export const CAPSULE_SHORT_LABELS: Record<string, string> = {
  登录与连接: '登录',
}

const CATEGORY_TO_RAW_MODULES: Record<string, string[]> = {
  登录与连接: ['登录与连接', '采集'],
  资源: ['资源'],
  世界: ['世界', '搁浅的货轮', '世界BOSS'],
  聊天: ['聊天'],
  活动: ['周活动'],
  海商王: ['海商王'],
  联盟商船: ['联盟商船'],
  工厂: ['工厂'],
  农田: ['农田'],
  居民需求: ['居民需求'],
  联盟: ['不差钱商人', '联盟'],
  建筑: ['建筑'],
  贸易港口: ['贸易港口'],
  博物馆探宝: ['博物馆探宝'],
  闯关: ['闯关'],
  装备厂: ['装备厂'],
  海兽: ['海兽'],
  英雄: ['英雄'],
  藏品: ['藏品'],
  试炼副本: ['试炼副本'],
  福利: ['兑换码领取'],
  钻石统计: ['钻石统计'],
  竞技场: ['竞技场'],
  积分赛: ['积分赛'],
  远征副本: ['远征副本'],
}

export function normalizeEventCategory(rawModule: string): string {
  for (const [cat, mods] of Object.entries(CATEGORY_TO_RAW_MODULES)) {
    if (cat === rawModule || mods.includes(rawModule)) return cat
  }
  if (/福利|礼包|奖励|兑换/.test(rawModule)) return '福利'
  if (/活动|转盘|翻翻/.test(rawModule)) return '活动'
  if (/货轮|硅矿|海盗|雷达|城战|BOSS/.test(rawModule)) return '世界'
  if (/商船/.test(rawModule)) return '联盟商船'
  if (/募兵|互助|商人/.test(rawModule)) return '联盟'
  return rawModule
}

const SUPPLEMENTAL_MODULES: Record<string, any> = {
  聊天: {
    updatedAt: 1797138960000,
    latest: {
      id: 'chat_latest_1',
      ts: 1797138960000,
      module: '聊天',
      title: '四频道增量游标已同步 (cursor: c_8842)',
      status: 'info',
      desc: '世界 6 条 · 联盟 5 条 · 私聊 2 个会话 · 系统 4 条',
    },
    layout: {
      schemaVersion: 2,
      headerStats: [
        { label: '游标', value: 'c_8842', color: 'blue' },
        { label: '世界', value: 6, color: 'blue' },
        { label: '联盟', value: 5, color: 'green' },
        { label: '私聊会话', value: 2, color: 'blue' },
      ],
      chat: {
        cursor: 'c_8842',
        channels: {
          world: [
            { id: 'cw1', time: '13:35:40', sender: '海风猎手_03', guild: '潮汐同盟_01', text: '下午万吨货轮刷新在东海区域，组队集结！' },
            { id: 'cw2', time: '13:32:18', sender: '海风猎手_09', guild: '沧澜同盟', text: 'S1 太阳岛外围哨塔守军已补满' },
            { id: 'cw3', time: '13:28:05', sender: '海风猎手_14', guild: '潮汐同盟_03', text: '收稀有海兽基因与紫色补给箱路线情报' },
          ],
          guild: [
            { id: 'cg1', time: '13:36:02', sender: '海风猎手_02 (R4)', guild: '沧澜同盟', text: '今晚 20:00 准时城战集结 #12 铁锈港，记得留汽油' },
            { id: 'cg2', time: '13:31:15', sender: '深海开拓者', guild: '沧澜同盟', text: '已完成今日联盟互助 ×20 与城市募兵补给' },
            { id: 'cg3', time: '13:22:44', sender: '海风猎手_06', guild: '沧澜同盟', text: '大红船 14:00 发船，大家提前备水币' },
          ],
          private: [
            { id: 'cp1', peer: '海风猎手_02', time: '13:30:11', sender: '海风猎手_02', text: '互刷功勋接力已切好二队，随时可开' },
            { id: 'cp2', peer: '海风猎手_08', time: '12:54:09', sender: '海风猎手_08', text: '海商王珍珠港目前高溢价 +28%' },
          ],
          system: [
            { id: 'cs1', time: '13:34:00', sender: '系统公告', text: '【世界BOSS】鳌蟹实验室守卫本轮挑战结算已完成' },
            { id: 'cs2', time: '13:00:00', sender: '系统公告', text: '【搁浅的货轮】海域新一批万吨货轮已刷新' },
          ],
        },
      },
    },
  },
  联盟商船: {
    updatedAt: 1797138500000,
    latest: {
      id: 'gship_1',
      ts: 1797138500000,
      module: '联盟商船',
      title: '等待下一班大（红）船发船窗口',
      status: 'waiting',
      desc: '已预留水币 12,400 · 目标开启时间 14:00',
    },
    layout: {
      schemaVersion: 2,
      headerStats: [
        { label: '商船状态', value: '待开船 (14:00)', color: 'blue' },
        { label: '当前水币', value: 12400, color: 'blue' },
        { label: '今日护航', value: '2/3', color: 'green' },
      ],
      tables: [
        {
          label: '商船舱位策略状态',
          columns: [
            { key: 'tier', label: '船型' },
            { key: 'minCoin', label: '最低水币线' },
            { key: 'state', label: '当前状态' },
          ],
          rows: [
            { tier: '大（红）船', minCoin: '5,000', state: '满足条件 · 优先抢舱' },
            { tier: '中（橙）船', minCoin: '3,000', state: '候补待命' },
            { tier: '小（紫）船', minCoin: '1,500', state: '仅空余次数补齐' },
          ],
        },
      ],
    },
  },
  闯关: {
    updatedAt: 1797138420000,
    latest: {
      id: 'stage_1',
      ts: 1797138420000,
      module: '闯关',
      title: '主线关卡挂机收益已满仓收取',
      status: 'success',
      desc: '当前进度 第 18-24 关 · 战力达标后自动推进下一关',
      gains: [
        { name: '英雄经验', count: 14800 },
        { name: '金币', count: 6200 },
      ],
    },
    layout: {
      schemaVersion: 2,
      headerStats: [
        { label: '当前主线', value: '18-24', color: 'blue' },
        { label: '启用阵型', value: '默认推图阵', color: 'blue' },
        { label: '挂机宝箱', value: '已领 (12m前)', color: 'green' },
      ],
    },
  },
  英雄: {
    updatedAt: 1797138300000,
    latest: {
      id: 'hero_1',
      ts: 1797138300000,
      module: '英雄',
      title: '免费招募与补给拼图巡检完成',
      status: 'success',
      desc: '已同步 20 名英雄 · 保留双暴/攻击词条补给 14 件',
    },
    layout: {
      schemaVersion: 2,
      headerStats: [
        { label: '已同步英雄', value: 20, color: 'blue' },
        { label: '主力均等', value: 'Lv.120', color: 'blue' },
        { label: '今日免费招募', value: '已领 3/3', color: 'green' },
      ],
    },
  },
  藏品: {
    updatedAt: 1797138180000,
    latest: {
      id: 'antique_1',
      ts: 1797138180000,
      module: '藏品',
      title: '藏品免费寻宝已完成',
      status: 'success',
      desc: '优先激活套装：味觉叙事、深海回响 · 今日寻宝 5/5',
    },
    layout: {
      schemaVersion: 2,
      headerStats: [
        { label: '已激活套装', value: '12 / 31 套', color: 'blue' },
        { label: '寻宝券库存', value: 28, color: 'blue' },
      ],
      progress: { label: '心愿套装碎片进度', current: 35, total: 50, color: 'blue' },
    },
  },
  试炼副本: {
    updatedAt: 1797138100000,
    latest: {
      id: 'trial_1',
      ts: 1797138100000,
      module: '试炼副本',
      title: '三类日常试炼免费扫荡全部完成',
      status: 'success',
      desc: '英雄经验副本 ×2 · 强化石副本 ×2 · 海兽经验副本 ×2（纯免费扫荡）',
      gains: [
        { name: '英雄经验', count: 36000 },
        { name: '强化石', count: 240 },
        { name: '海兽经验', count: 12000 },
      ],
    },
    layout: {
      schemaVersion: 2,
      headerStats: [
        { label: '英雄经验试炼', value: '2/2 已扫荡', color: 'green' },
        { label: '强化石试炼', value: '2/2 已扫荡', color: 'green' },
        { label: '海兽经验试炼', value: '2/2 已扫荡', color: 'green' },
      ],
    },
  },
  竞技场: {
    updatedAt: 1797137900000,
    latest: {
      id: 'arena_1',
      ts: 1797137900000,
      module: '竞技场',
      title: '竞技场刷新并击败低战力目标',
      status: 'success',
      desc: '当前排名 #77（↑4） · 剩余挑战券 4 张',
    },
    layout: {
      schemaVersion: 2,
      headerStats: [
        { label: '当前排名', value: '#77', color: 'green' },
        { label: '挑战券', value: '4 / 10', color: 'blue' },
        { label: '挑战时段', value: '全天允许', color: 'blue' },
      ],
    },
  },
  积分赛: {
    updatedAt: 1797137750000,
    latest: {
      id: 'league_1',
      ts: 1797137750000,
      module: '积分赛',
      title: '跨服积分赛段位奖励巡检',
      status: 'info',
      desc: '当前段位：钻石 II · 积分 2,180',
    },
    layout: {
      schemaVersion: 2,
      headerStats: [
        { label: '当前段位', value: '钻石 II', color: 'blue' },
        { label: '赛季积分', value: 2180, color: 'blue' },
      ],
    },
  },
  远征副本: {
    updatedAt: 1797137600000,
    latest: {
      id: 'exp_1',
      ts: 1797137600000,
      module: '远征副本',
      title: '深海远征每日扫荡与宝箱领取完成',
      status: 'success',
      desc: '已通关第 42 层 · 远征币 +850',
      gains: [{ name: '远征币', count: 850 }],
    },
    layout: {
      schemaVersion: 2,
      headerStats: [
        { label: '最高层数', value: '第 42 层', color: 'blue' },
        { label: '今日扫荡', value: '已完成', color: 'green' },
      ],
    },
  },
}

const rawStateData = (rawEvtState as any).data
const rawHistoryData = (rawEvtHistory as any).data

export interface BuiltRoleLogsData {
  online: boolean
  stale: boolean
  updatedAt: number
  availableFrom: number
  projection: any
  cardsByCategory: Record<string, any>
  allEvents24h: EvtHistoryItem[]
  moduleCounts24h: Record<string, number>
}

/**
 * 构建单个角色档案的 25 类卡片运行快照 + 24h 多页历史事件（含真实脱敏基准 + 24h 早前分页回翻池）
 */
export function buildRoleLogsData(role: RoleProfile, extraLiveEvents: EvtHistoryItem[] = []): BuiltRoleLogsData {
  const baseModules = JSON.parse(JSON.stringify(rawStateData.modules || {}))
  for (const [k, v] of Object.entries(SUPPLEMENTAL_MODULES)) {
    if (!baseModules[k]) baseModules[k] = JSON.parse(JSON.stringify(v))
  }

  // Adjust nickname in 资源 card to match current RoleProfile
  if (baseModules['资源']?.layout?.headerStats?.[0]) {
    baseModules['资源'].layout.headerStats[0].value = role.nickname
  }

  const projection = JSON.parse(
    JSON.stringify(baseModules['运行状态']?.layout?.projection || {})
  )
  // Default enable SVG World Map canvas so user can directly inspect zoom/pan & 97 cities
  if (projection?.world?.map) {
    projection.world.map.visible = true
  }

  const cardsByCategory: Record<string, any> = {}
  for (const cat of DEFAULT_CARD_CATEGORIES) {
    const cap = getLogCardCapability(role.engineBinding.engineType, cat)
    if (cap === 'unimplemented') {
      // ADR-0004: 真实引擎角色未实现模块严格零 Mock 数据污染
      cardsByCategory[cat] = {
        category: cat,
        capability: cap,
        unimplemented: true,
        updatedAt: null,
        latest: null,
        layout: null,
      }
      continue
    }

    const candidates = CATEGORY_TO_RAW_MODULES[cat] || [cat]
    let picked: any = null
    const subModules: Array<{ name: string; data: any }> = []
    for (const modName of candidates) {
      if (baseModules[modName]) {
        if (!picked) picked = baseModules[modName]
        subModules.push({ name: modName, data: baseModules[modName] })
      }
    }

    cardsByCategory[cat] = {
      category: cat,
      capability: cap,
      unimplemented: false,
      updatedAt: picked?.updatedAt || rawStateData.updatedAt,
      latest: picked?.latest || null,
      layout: picked?.layout || {},
      subModules,
      isWorld: cat === '世界',
      isChat: cat === '聊天',
    }
  }

  // Build 24h structured event history (200 real events + 240 older 24h synthetic cursor-paginated events)
  const realEvents: EvtHistoryItem[] = JSON.parse(JSON.stringify(rawHistoryData.events || []))
  const earliestTs = realEvents.length > 0 ? realEvents[realEvents.length - 1].ts : 1797125000000
  const older24hPool: EvtHistoryItem[] = []

  const olderTemplates = [
    { module: '工厂', title: '生产队列成品入库并补排需求缺口', status: 'success', desc: '海水提取厂收取淡水 ×6，按优先级补排黏土 ×4', gains: [{ name: '淡水', count: 6 }] },
    { module: '农田', title: '成熟农作物自动收割与补种', status: 'success', desc: '收割 6 块耕地小麦并消耗小麦种子完成复播', gains: [{ name: '小麦', count: 18 }] },
    { module: '建筑', title: '收取资源收集器与训练营周期气泡', status: 'success', desc: '一次性收取海湾资源收集器与训练营挂机经验', gains: [{ name: '木材', count: 120 }, { name: '英雄经验', count: 1980 }] },
    { module: '居民需求', title: '交付高性价比居民订单', status: 'success', desc: '扣除高优库存预留后交付 2 单居民物资，跳过低金币单 1 单', gains: [{ name: '金币', count: 1650 }] },
    { module: '贸易港口', title: '货轮货箱装船交付', status: 'success', desc: '贸易订单装船 3/4 箱，剩余 1 箱缺口已下发排产', gains: [{ name: '贸易币', count: 320 }] },
    { module: '世界', title: '搁浅的货轮舰队返航结算', status: 'info', desc: '舰队1 自万吨货轮返航，耐久 1840/2000 无需维修', gains: [{ name: '功勋', count: 145 }] },
    { module: '采集', title: '基地日常三项自动补采达标返回', status: 'success', desc: '拾荒 / 钓鱼 / 潜水均依托内置自动模式补至原料仓满载', gains: [{ name: '鱼', count: 260 }, { name: '海藻', count: 190 }] },
    { module: '试炼副本', title: '每日免费扫荡奖励入账', status: 'success', desc: '完成强化石与英雄经验副本免费扫荡', gains: [{ name: '强化石', count: 120 }] },
    { module: '兑换码领取', title: '自动核销全局游戏兑换码池', status: 'success', desc: '口令 FKSSJ2026 兑换成功并记入角色台账', gains: [{ name: '钻石', count: 288 }, { name: '招募卡', count: 2 }] },
    { module: '登录与连接', title: '心跳与运行快照同步正常', status: 'info', desc: 'protocol: 2 增量状态对账通过，耗时 38ms' },
  ]

  for (let i = 0; i < 180; i++) {
    const tpl = olderTemplates[i % olderTemplates.length]
    const ts = earliestTs - (i + 1) * 390 * 1000 // spans ~19.5 hours back within 24h window
    older24hPool.push({
      id: `older24h_${i + 1}`,
      ts,
      module: tpl.module,
      title: `${tpl.title}`,
      status: tpl.status,
      desc: tpl.desc,
      gains: tpl.gains,
      kv: [
        { label: '游标页', value: `24h 历史块 #${Math.floor(i / 30) + 2}` },
        { label: '角色', value: role.nickname },
      ],
    })
  }

  let combined = [...extraLiveEvents, ...realEvents, ...older24hPool]
  if (role.engineBinding.engineType === 'wechat_vision') {
    combined = combined.filter(
      (ev) => getLogCardCapability('wechat_vision', normalizeEventCategory(ev.module)) === 'connected'
    )
  }

  const moduleCounts24h: Record<string, number> = {}
  for (const m of rawHistoryData.modules || []) {
    const cat = normalizeEventCategory(m.module)
    if (
      role.engineBinding.engineType === 'wechat_vision' &&
      getLogCardCapability('wechat_vision', cat) === 'unimplemented'
    ) {
      continue
    }
    moduleCounts24h[cat] = Math.max(moduleCounts24h[cat] || 0, Number(m.count) || 0)
  }
  for (const ev of combined) {
    const cat = normalizeEventCategory(ev.module)
    moduleCounts24h[cat] = Math.max(moduleCounts24h[cat] || 0, 1)
  }

  const isOffline = !role.isOnline || role.runStatus === 'stopped'
  return {
    online: !isOffline,
    stale: isOffline,
    updatedAt: isOffline ? earliestTs - 1800000 : rawStateData.updatedAt,
    availableFrom: combined.length > 0 ? combined[combined.length - 1].ts : rawHistoryData.availableFrom,
    projection,
    cardsByCategory,
    allEvents24h: combined,
    moduleCounts24h,
  }
}
