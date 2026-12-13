import { reactive, computed } from 'vue'
import { message } from 'ant-design-vue'
import type {
  BatchActionType,
  BatchQueueState,
  CardPrefs,
  EngineType,
  EvtHistoryItem,
  RedeemCodeEntry,
  RoleProfile,
  VariantKey,
} from '../types/console'
import { cloneDefaultConfig, setByPath } from './schemaEngine'
import { DEFAULT_CARD_CATEGORIES } from './mockSnapshots'

function readInitialVariant(): VariantKey {
  if (typeof window === 'undefined') return 'A'
  const v = new URLSearchParams(window.location.search).get('variant')?.toUpperCase()
  if (v === 'A' || v === 'B' || v === 'C') return v
  return 'A'
}

function makePresetConfig(tweaks: Array<[string, any]>): Record<string, any> {
  const cfg = cloneDefaultConfig()
  for (const [path, val] of tweaks) {
    setByPath(cfg, path, val)
  }
  return cfg
}

const initialRoles: RoleProfile[] = [
  {
    id: 10001,
    nickname: '深海开拓者',
    accountCode: 'local_profile_01',
    channel: '微信小游戏',
    serverName: '101服',
    sortOrder: 1,
    isStarted: true,
    runStatus: 'running',
    isOnline: true,
    engineBinding: {
      engineType: 'mock',
      note: '内置 MockEngine 全模块确定性模拟器',
    },
    roleCard: {
      level: 23,
      powerText: '91.47万',
      diamondText: '2.03万',
      goldText: '10.89万',
      guildName: '沧澜同盟',
      arenaRank: 77,
      leagueRankText: '142',
      leagueScoreText: '2180',
      leagueDanText: '钻石II',
      cargoRemainingText: '剩余 2/3',
      worldBossText: '已打',
      guildAidTimes: 20,
      guildOrderTimes: 3,
      season: 'S1',
      seasonRemainingText: '剩余 20 天',
      chipMineText: '舰队1 5级硅矿采集中；本轮三日 2/3',
      updatedAtText: '2026/12/13 13:36:05',
    },
    desiredConfig: makePresetConfig([
      ['island.building.enabled', true],
      ['island.factory.enabled', true],
      ['island.factory.produce', true],
      ['island.farm.enabled', true],
      ['island.resident.enabled', true],
      ['world.treasureLoot.enabled', true],
      ['welfare.redeemCode', true],
      ['activity.ultraTrial.enabled', true],
      ['activity.ultraTrial.autoChallenge', true],
      ['activity.ultraTrial.mode', 'manual'],
    ]),
    configRevision: 3,
    revisions: [
      {
        revision: 3,
        source: 'manual_save',
        savedAt: '2026/12/13 13:20:00',
        note: '开启基地工厂/农田/搁浅货轮与极限试炼手选词条',
        snapshot: makePresetConfig([
          ['island.building.enabled', true],
          ['island.factory.enabled', true],
          ['island.factory.produce', true],
          ['island.farm.enabled', true],
          ['world.treasureLoot.enabled', true],
        ]),
      },
      {
        revision: 2,
        source: 'share_import',
        savedAt: '2026/12/13 10:15:30',
        note: '导入离线分享码 fkssj1. (基地 + 福利)',
        snapshot: makePresetConfig([['island.building.enabled', true]]),
      },
    ],
  },
  {
    id: 10002,
    nickname: '沧澜领航员',
    accountCode: 'wechat_vision_02',
    channel: '微信小游戏',
    serverName: '102服',
    sortOrder: 2,
    isStarted: true,
    runStatus: 'running',
    isOnline: true,
    engineBinding: {
      engineType: 'wechat_vision',
      windowTitle: 'WeChat.app · 疯狂水世界 (1280×720)',
      note: '真实视觉引擎绑定（基地日常已接入，其余模块严格隔离零 Mock 污染）',
    },
    roleCard: {
      level: 26,
      powerText: '128.60万',
      diamondText: '3.45万',
      goldText: '24.10万',
      guildName: '沧澜同盟',
      arenaRank: '--',
      leagueRankText: '--',
      leagueScoreText: '--',
      leagueDanText: '--',
      cargoRemainingText: '待接入',
      worldBossText: '待接入',
      guildAidTimes: 0,
      guildOrderTimes: 4,
      season: 'S1',
      seasonRemainingText: '剩余 20 天',
      chipMineText: '真实引擎模式：世界硅矿子模块待接入',
      updatedAtText: '2026/12/13 13:35:48',
    },
    desiredConfig: makePresetConfig([
      ['island.building.enabled', true],
      ['island.factory.enabled', true],
      ['island.factory.produce', true],
      ['island.farm.enabled', true],
      ['island.resident.enabled', true],
      ['guild.cityRecruit.enabled', true],
      ['welfare.redeemCode', true],
    ]),
    configRevision: 2,
    revisions: [],
  },
  {
    id: 10003,
    nickname: '潮汐守望者',
    accountCode: 'local_profile_03',
    channel: '抖音小游戏',
    serverName: '105服',
    sortOrder: 3,
    isStarted: true,
    runStatus: 'resting',
    isOnline: true,
    engineBinding: {
      engineType: 'mock',
      note: '处于期望配置设定的托管时间窗之外，在线待命休息中',
    },
    roleCard: {
      level: 21,
      powerText: '74.20万',
      diamondText: '1.18万',
      goldText: '8.42万',
      guildName: '潮汐同盟_01',
      arenaRank: 118,
      leagueRankText: '256',
      leagueScoreText: '1840',
      leagueDanText: '铂金I',
      cargoRemainingText: '剩余 3/3',
      worldBossText: '未开始',
      guildAidTimes: 14,
      guildOrderTimes: 2,
      season: 'S1',
      seasonRemainingText: '剩余 20 天',
      chipMineText: '托管休息中（下一窗口 20:00-02:00 自动恢复）',
      updatedAtText: '2026/12/13 12:00:02',
    },
    desiredConfig: makePresetConfig([
      ['basic.hostingTime', '08:00-12:00,20:00-02:00'],
      ['island.building.enabled', true],
      ['island.farm.enabled', true],
    ]),
    configRevision: 1,
    revisions: [],
  },
  {
    id: 10004,
    nickname: '珊瑚拾荒人',
    accountCode: 'local_profile_04',
    channel: '微信小游戏',
    serverName: '108服',
    sortOrder: 4,
    isStarted: false,
    runStatus: 'stopped',
    isOnline: false,
    lastOfflineAt: '2026/12/13 11:40:12',
    engineBinding: {
      engineType: 'mock',
      note: '已停止托管，保留离线最后已知运行快照供随时检视',
    },
    roleCard: {
      level: 19,
      powerText: '52.90万',
      diamondText: '9,640',
      goldText: '5.15万',
      guildName: '潮汐同盟_03',
      arenaRank: 205,
      leagueRankText: '--',
      leagueScoreText: '--',
      leagueDanText: '--',
      cargoRemainingText: '离线保留',
      worldBossText: '离线保留',
      guildAidTimes: 8,
      guildOrderTimes: 1,
      season: 'S1',
      seasonRemainingText: '离线 · 上次同步 11:40',
      chipMineText: '未启动（点击「查看日志」可检视离线保留快照）',
      updatedAtText: '2026/12/13 11:40:12',
    },
    desiredConfig: makePresetConfig([['island.building.enabled', true]]),
    configRevision: 1,
    revisions: [],
  },
]

export const consoleStore = reactive({
  variant: readInitialVariant() as VariantKey,
  activeView: 'home' as 'home' | 'config' | 'logs',
  selectedRoleId: 10001,
  configTabKey: 'island',
  highlightedFieldPath: '' as string,
  configDraft: JSON.parse(JSON.stringify(initialRoles[0].desiredConfig)) as Record<string, any>,
  configDirtyCount: 0,

  roles: initialRoles as RoleProfile[],
  checkedRoleIds: [10001, 10002, 10003, 10004] as number[],

  batchQueue: {
    visible: false,
    running: false,
    action: 'start',
    cancelRequested: false,
    doneCount: 0,
    totalCount: 0,
    currentLabel: '',
    items: [],
  } as BatchQueueState,

  redeemCodes: [
    {
      code: 'FKSSJ2026VIP',
      note: '12月官方周末福利礼包（钻石×288 + 招募卡×2）',
      status: 'active',
      createdAt: '2026/12/13 09:30',
      ledger: { 10001: 'redeemed', 10002: 'redeemed', 10003: 'pending', 10004: 'pending' },
    },
    {
      code: 'SEASALT888',
      note: '深海远航补给口令（加速器×30 + 汽油×5000）',
      status: 'active',
      createdAt: '2026/12/13 11:00',
      ledger: { 10001: 'redeemed', 10002: 'pending', 10003: 'pending', 10004: 'pending' },
    },
    {
      code: 'EXPIRED_NOV11',
      note: '双十一过期口令（触发全局过期熔断示例）',
      status: 'expired',
      createdAt: '2026/11/12 10:00',
      ledger: {
        10001: 'skipped_expired',
        10002: 'skipped_expired',
        10003: 'skipped_expired',
        10004: 'skipped_expired',
      },
    },
  ] as RedeemCodeEntry[],

  extraLiveEventsByRole: {} as Record<number, EvtHistoryItem[]>,
  bufferedEventsByRole: {} as Record<number, EvtHistoryItem[]>,
  cardPrefsVersionTick: 0,
})

export const currentRole = computed<RoleProfile>(() => {
  return consoleStore.roles.find((r) => r.id === consoleStore.selectedRoleId) || consoleStore.roles[0]
})

export function setVariant(next: VariantKey): void {
  consoleStore.variant = next
  if (typeof window !== 'undefined') {
    const url = new URL(window.location.href)
    url.searchParams.set('variant', next)
    window.history.replaceState({}, '', url.toString())
  }
}

export function openConfigForRole(roleId: number, tabKey?: string): void {
  const role = consoleStore.roles.find((r) => r.id === roleId)
  if (!role) return
  consoleStore.selectedRoleId = role.id
  consoleStore.configDraft = JSON.parse(JSON.stringify(role.desiredConfig))
  consoleStore.configDirtyCount = 0
  if (tabKey) consoleStore.configTabKey = tabKey
  consoleStore.activeView = 'config'
}

export function switchRoleInPlace(roleId: number): void {
  const role = consoleStore.roles.find((r) => r.id === roleId)
  if (!role) return
  consoleStore.selectedRoleId = role.id
  consoleStore.configDraft = JSON.parse(JSON.stringify(role.desiredConfig))
  consoleStore.configDirtyCount = 0
}

export function openLogsForRole(roleId: number): void {
  const role = consoleStore.roles.find((r) => r.id === roleId)
  if (!role) return
  consoleStore.selectedRoleId = role.id
  consoleStore.activeView = 'logs'
}

export function saveCurrentConfigDraft(source: 'manual_save' | 'share_import' | 'copy_from' = 'manual_save', note = '手动保存期望配置'): void {
  const role = currentRole.value
  if (!role) return
  role.desiredConfig = JSON.parse(JSON.stringify(consoleStore.configDraft))
  role.configRevision += 1
  const nowStr = new Date().toLocaleString('zh-CN', { hour12: false })
  role.revisions.unshift({
    revision: role.configRevision,
    source,
    savedAt: nowStr,
    note,
    snapshot: JSON.parse(JSON.stringify(role.desiredConfig)),
  })
  if (role.revisions.length > 20) role.revisions.length = 20
  consoleStore.configDirtyCount = 0

  // Dynamic hostingTime resting state feedback
  if (role.isStarted) {
    const ht = String(role.desiredConfig?.basic?.hostingTime || '').trim()
    if (ht && ht.includes('20:00')) {
      role.runStatus = 'resting'
    } else if (role.runStatus === 'resting' && !ht) {
      role.runStatus = 'running'
    }
  }
  message.success(`已保存「${role.nickname}」期望配置 (修订 #v${role.configRevision}，已热通知执行引擎)`)
}

export function rollbackToRevision(revNumber: number): void {
  const role = currentRole.value
  const entry = role?.revisions.find((r) => r.revision === revNumber)
  if (!role || !entry) return
  consoleStore.configDraft = JSON.parse(JSON.stringify(entry.snapshot))
  saveCurrentConfigDraft('manual_save', `回滚至历史修订 #v${revNumber}`)
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

/**
 * 单角色两阶段异步启停状态机（先确认意图进入过渡态 -> 补读同步引擎投影）
 */
export async function startSingleRole(roleId: number): Promise<boolean> {
  const role = consoleStore.roles.find((r) => r.id === roleId)
  if (!role) return false
  if (role.isStarted && (role.runStatus === 'running' || role.runStatus === 'resting')) {
    message.info(`「${role.nickname}」已在运行中，已跳过重复启动`)
    return false
  }
  role.isStarted = true
  role.runStatus = 'starting'
  role.syncHint = '操作已接受，正在同步运行快照...'
  await sleep(550)
  const ht = String(role.desiredConfig?.basic?.hostingTime || '').trim()
  role.isOnline = true
  role.runStatus = ht === '08:00-12:00,20:00-02:00' ? 'resting' : 'running'
  role.syncHint = undefined
  role.roleCard.updatedAtText = new Date().toLocaleTimeString('zh-CN', { hour12: false })
  message.success(`「${role.nickname}」已启动托管并完成快照同步`)
  return true
}

export async function stopSingleRole(roleId: number): Promise<boolean> {
  const role = consoleStore.roles.find((r) => r.id === roleId)
  if (!role) return false
  if (!role.isStarted && role.runStatus === 'stopped') {
    message.info(`「${role.nickname}」当前未启用，无需停止`)
    return false
  }
  role.isStarted = false
  role.runStatus = 'stopping'
  role.syncHint = '已下发停机指令，等待原子动作收尾...'
  await sleep(600)
  role.isOnline = false
  role.runStatus = 'stopped'
  role.syncHint = undefined
  role.lastOfflineAt = new Date().toLocaleString('zh-CN', { hour12: false })
  message.success(`「${role.nickname}」已安全停止（最后运行快照已保留）`)
  return true
}

/**
 * 顶部串行可取消批量队列状态机（严格按顺序逐角色预检 -> 提交 -> 可中途取消未执行项）
 */
export async function runBatchQueue(action: BatchActionType, targetIds?: number[]): Promise<void> {
  if (consoleStore.batchQueue.running) {
    message.warning('当前已有批量队列正在执行中')
    return
  }
  const targets = (targetIds && targetIds.length > 0
    ? consoleStore.roles.filter((r) => targetIds.includes(r.id))
    : consoleStore.roles
  ).map((r) => ({ id: r.id, label: `${r.nickname} (${r.serverName})` }))

  if (targets.length === 0) return

  consoleStore.batchQueue = {
    visible: true,
    running: true,
    action,
    cancelRequested: false,
    doneCount: 0,
    totalCount: targets.length,
    currentLabel: targets[0].label,
    items: targets.map((t) => ({
      id: t.id,
      label: t.label,
      status: 'pending',
      reason: '排队等待',
    })),
  }

  for (let i = 0; i < consoleStore.batchQueue.items.length; i++) {
    const item = consoleStore.batchQueue.items[i]
    const role = consoleStore.roles.find((r) => r.id === item.id)
    if (!role) continue

    if (consoleStore.batchQueue.cancelRequested) {
      item.status = 'cancelled'
      item.reason = '队列中途取消，未执行'
      consoleStore.batchQueue.doneCount += 1
      continue
    }

    consoleStore.batchQueue.currentLabel = item.label
    item.status = 'running'
    item.reason = '正在预检并同步引擎...'

    if (action === 'start') {
      if (role.isStarted) {
        await sleep(280)
        item.status = 'skipped'
        item.reason = '已处于启用状态，跳过'
      } else {
        role.isStarted = true
        role.runStatus = 'starting'
        await sleep(750)
        role.isOnline = true
        const ht = String(role.desiredConfig?.basic?.hostingTime || '').trim()
        role.runStatus = ht === '08:00-12:00,20:00-02:00' ? 'resting' : 'running'
        item.status = 'success'
        item.reason = role.runStatus === 'resting' ? '已启用（进入托管休息窗）' : '启动成功'
      }
    } else if (action === 'stop') {
      if (!role.isStarted) {
        await sleep(280)
        item.status = 'skipped'
        item.reason = '原本已停止，跳过'
      } else {
        role.isStarted = false
        role.runStatus = 'stopping'
        await sleep(750)
        role.isOnline = false
        role.runStatus = 'stopped'
        role.lastOfflineAt = new Date().toLocaleString('zh-CN', { hour12: false })
        item.status = 'success'
        item.reason = '已停止并冻结最后快照'
      }
    } else if (action === 'restart') {
      if (role.isStarted) {
        role.isStarted = false
        role.runStatus = 'stopping'
        item.reason = '第 1/2 步：正在停止当前会话...'
        await sleep(550)
        role.isOnline = false
        role.runStatus = 'stopped'
      }
      if (consoleStore.batchQueue.cancelRequested) {
        item.status = 'cancelled'
        item.reason = '已停止，取消后未重新启动'
        consoleStore.batchQueue.doneCount += 1
        continue
      }
      item.reason = '第 2/2 步：正在分配新 epoch 重新启动...'
      role.isStarted = true
      role.runStatus = 'starting'
      await sleep(600)
      role.isOnline = true
      const ht = String(role.desiredConfig?.basic?.hostingTime || '').trim()
      role.runStatus = ht === '08:00-12:00,20:00-02:00' ? 'resting' : 'running'
      item.status = 'success'
      item.reason = '重启完成 (新 epoch 已生效)'
    }

    consoleStore.batchQueue.doneCount += 1
  }

  consoleStore.batchQueue.running = false
  consoleStore.batchQueue.currentLabel = ''
}

export function cancelBatchQueueRemaining(): void {
  if (!consoleStore.batchQueue.running) return
  consoleStore.batchQueue.cancelRequested = true
  message.warning('已标记取消剩余未提交角色，当前在途项完成后立即终止队列')
}

export function createOrUpdateRole(payload: {
  id?: number
  nickname: string
  accountCode: string
  channel: '微信小游戏' | '抖音小游戏' | '本地自定义窗口'
  serverName: string
  engineType: EngineType
  windowTitle?: string
}): RoleProfile {
  if (payload.id) {
    const existing = consoleStore.roles.find((r) => r.id === payload.id)
    if (existing) {
      existing.nickname = payload.nickname
      existing.accountCode = payload.accountCode
      existing.channel = payload.channel
      existing.serverName = payload.serverName
      existing.engineBinding = {
        engineType: payload.engineType,
        windowTitle: payload.windowTitle,
        note:
          payload.engineType === 'wechat_vision'
            ? '真实视觉引擎绑定（未接入模块严格隔离零 Mock 污染）'
            : '内置 MockEngine 确定性模拟器',
      }
      message.success(`已更新角色档案「${existing.nickname}」`)
      return existing
    }
  }

  const nextId = Math.max(10000, ...consoleStore.roles.map((r) => r.id)) + 1
  const created: RoleProfile = {
    id: nextId,
    nickname: payload.nickname.trim() || `新开拓者_${nextId - 10000}`,
    accountCode: payload.accountCode.trim() || `local_profile_${nextId - 10000}`,
    channel: payload.channel,
    serverName: payload.serverName.trim() || '110服',
    sortOrder: consoleStore.roles.length + 1,
    isStarted: false,
    runStatus: 'stopped',
    isOnline: false,
    lastOfflineAt: '尚未启动（初始档案）',
    engineBinding: {
      engineType: payload.engineType,
      windowTitle: payload.windowTitle,
      note:
        payload.engineType === 'wechat_vision'
          ? '真实视觉引擎绑定（未接入模块严格隔离零 Mock 污染）'
          : '内置 MockEngine 确定性模拟器',
    },
    roleCard: {
      level: 15,
      powerText: '36.80万',
      diamondText: '6,800',
      goldText: '4.20万',
      guildName: '沧澜同盟',
      arenaRank: '--',
      leagueRankText: '--',
      leagueScoreText: '--',
      leagueDanText: '--',
      cargoRemainingText: '剩余 3/3',
      worldBossText: '未开始',
      guildAidTimes: 0,
      guildOrderTimes: 0,
      season: 'S1',
      seasonRemainingText: '尚未同步',
      chipMineText: '新建本地档案 · 免外部扫码鉴权直连',
      updatedAtText: '刚刚创建',
    },
    desiredConfig: cloneDefaultConfig(),
    configRevision: 1,
    revisions: [],
  }
  consoleStore.roles.push(created)
  consoleStore.checkedRoleIds.push(created.id)
  message.success(`已创建本地角色档案「${created.nickname}」`)
  return created
}

export async function deleteRoleProfile(roleId: number): Promise<void> {
  const idx = consoleStore.roles.findIndex((r) => r.id === roleId)
  if (idx === -1) return
  const target = consoleStore.roles[idx]
  if (target.isStarted) {
    await stopSingleRole(roleId)
  }
  consoleStore.roles.splice(idx, 1)
  consoleStore.checkedRoleIds = consoleStore.checkedRoleIds.filter((id) => id !== roleId)
  if (consoleStore.selectedRoleId === roleId && consoleStore.roles.length > 0) {
    consoleStore.selectedRoleId = consoleStore.roles[0].id
  }
  message.success(`已级联移除角色档案「${target.nickname}」及其快照与台账`)
}

export function moveRoleOrder(roleId: number, delta: -1 | 1): void {
  const idx = consoleStore.roles.findIndex((r) => r.id === roleId)
  const targetIdx = idx + delta
  if (idx < 0 || targetIdx < 0 || targetIdx >= consoleStore.roles.length) return
  const [moved] = consoleStore.roles.splice(idx, 1)
  consoleStore.roles.splice(targetIdx, 0, moved)
}

export function getRoleCardPrefs(accountId: number): CardPrefs {
  void consoleStore.cardPrefsVersionTick
  const key = `fkssj:evt-cards:v1:${accountId}`
  try {
    const raw = localStorage.getItem(key)
    if (raw) {
      const parsed = JSON.parse(raw)
      if (parsed?.version === 1 && Array.isArray(parsed.order) && Array.isArray(parsed.hidden)) {
        const validSet = new Set(DEFAULT_CARD_CATEGORIES)
        const order = parsed.order.filter((n: any) => typeof n === 'string' && validSet.has(n))
        for (const cat of DEFAULT_CARD_CATEGORIES) {
          if (!order.includes(cat)) order.push(cat)
        }
        const hidden = parsed.hidden.filter((n: any) => typeof n === 'string' && validSet.has(n))
        return { version: 1, order, hidden }
      }
    }
  } catch {
    // ignore storage errors
  }
  return {
    version: 1,
    order: [...DEFAULT_CARD_CATEGORIES],
    hidden: [],
  }
}

export function saveRoleCardPrefs(accountId: number, prefs: CardPrefs): void {
  const key = `fkssj:evt-cards:v1:${accountId}`
  try {
    localStorage.setItem(key, JSON.stringify(prefs))
  } catch {
    // ignore
  }
  consoleStore.cardPrefsVersionTick += 1
}

export function pushSimulatedEvent(roleId: number, scrolledDown: boolean): void {
  const role = consoleStore.roles.find((r) => r.id === roleId)
  if (!role) return
  const now = Date.now()
  const ev: EvtHistoryItem = {
    id: `live_${now.toString(36)}`,
    ts: 1797139000000 + Math.floor(Math.random() * 60000),
    module: '工厂',
    title: '拓扑净需求缺口排产完成 (实时推送演示)',
    status: 'success',
    desc: `为「${role.nickname}」贸易订单缺口自动补排黏土 ×2、铁板 ×2`,
    gains: [
      { name: '黏土', count: 2 },
      { name: '铁板', count: 2 },
    ],
    kv: [{ label: '触发源', value: '贸易订单净缺口' }],
  }
  if (scrolledDown) {
    if (!consoleStore.bufferedEventsByRole[roleId]) {
      consoleStore.bufferedEventsByRole[roleId] = []
    }
    consoleStore.bufferedEventsByRole[roleId].unshift(ev)
  } else {
    if (!consoleStore.extraLiveEventsByRole[roleId]) {
      consoleStore.extraLiveEventsByRole[roleId] = []
    }
    consoleStore.extraLiveEventsByRole[roleId].unshift(ev)
  }
}

export function flushBufferedEvents(roleId: number): void {
  const buf = consoleStore.bufferedEventsByRole[roleId] || []
  if (buf.length === 0) return
  if (!consoleStore.extraLiveEventsByRole[roleId]) {
    consoleStore.extraLiveEventsByRole[roleId] = []
  }
  consoleStore.extraLiveEventsByRole[roleId].unshift(...buf)
  consoleStore.bufferedEventsByRole[roleId] = []
}
