import type { CapabilityStatus, EngineType, RoleRunStatus } from '../types/console'
import { formatHumanYieldStatus, isStartupGraceWaiting } from './roleProfileDomain'
import type {
  CardPreferences,
  ChatChannel,
  ChatMessageItem,
  ChatStateProjection,
  EventStreamState,
  EvtHistoryItem,
  EvtHistoryResponse,
  EvtStatePayload,
  ProjectedModuleCard,
  RawChatDeltaPayload,
  RawModuleState,
  RuntimeProjectionState,
  WorldSectionDefinition,
} from '../types/logDrawer'

export const LOG_POLL_INTERVAL_MS = 60_000

export const DEFAULT_LOG_CARD_MODULES: readonly string[] = [
  '登录与连接',
  '资源',
  '世界',
  '聊天',
  '活动',
  '海商王',
  '联盟商船',
  '工厂',
  '农田',
  '居民需求',
  '联盟',
  '建筑',
  '贸易港口',
  '博物馆探宝',
  '闯关',
  '装备厂',
  '海兽',
  '英雄',
  '藏品',
  '试炼副本',
  '福利',
  '钻石统计',
  '竞技场',
  '积分赛',
  '远征副本',
] as const

export const WORLD_SECTION_DEFINITIONS: readonly WorldSectionDefinition[] = [
  { key: 'fleet', name: '舰队' },
  { key: 'reports', name: '战报奖励' },
  { key: 'cargo', name: '搁浅的货轮' },
  { key: 'chipMine', name: '硅矿' },
  { key: 'boss', name: '世界 BOSS' },
  { key: 'pirate', name: '海盗' },
  { key: 'radar', name: '联盟情报' },
  { key: 'resField', name: '资源地' },
  { key: 'cityWar', name: '城战' },
] as const

export const CAPSULE_SHORT_LABELS: Record<string, string> = {
  登录与连接: '连接',
  资源: '资源',
  世界: '世界',
  聊天: '聊天',
  活动: '活动',
  海商王: '海商王',
  联盟商船: '商船',
  工厂: '工厂',
  农田: '农田',
  居民需求: '居民',
  联盟: '联盟',
  建筑: '建筑',
  贸易港口: '港口',
  博物馆探宝: '博物馆',
  闯关: '闯关',
  装备厂: '装备厂',
  海兽: '海兽',
  英雄: '英雄',
  藏品: '藏品',
  试炼副本: '试炼',
  福利: '福利',
  钻石统计: '钻石',
  竞技场: '竞技场',
  积分赛: '积分赛',
  远征副本: '远征',
}

export const EXCLUDED_LEGACY_CARD_NAMES = new Set<string>([
  '全部',
  '城战',
  '硅矿',
  '远古邪龟',
  '走江踏浪',
])

const MODULE_ALIASES: Record<string, string> = {
  登录: '登录与连接',
  连接: '登录与连接',
  重连: '登录与连接',
  商船: '联盟商船',
  博物馆: '博物馆探宝',
  主线闯关: '闯关',
  挂机收益: '闯关',
  海兽培育室: '海兽',
  海兽战备室: '海兽',
  英雄经验副本: '试炼副本',
  强化石副本: '试炼副本',
  海兽经验副本: '试炼副本',
  兑换码: '福利',
  兑换码领取: '福利',
  跨服积分赛: '积分赛',
  远征: '远征副本',
  舰队设置: '世界',
  搁浅的货轮: '世界',
  世界BOSS: '世界',
  采集: '资源',
}

export function normalizeModuleCategory(rawModule: string): string {
  const trimmed = (rawModule || '').trim()
  if (!trimmed) return '登录与连接'
  return MODULE_ALIASES[trimmed] ?? trimmed
}

export function formatCapabilityBadgeText(status: CapabilityStatus): string {
  if (status === 'connected') return '已实现'
  if (status === 'partial') return '部分实现'
  if (status === 'mock') return '尚未实现（当前为模拟数据）'
  return '尚未实现'
}

export function getCardPrefsStorageKey(accountId: number): string {
  return `fkssj:evt-cards:v1:${accountId}`
}

function cleanCardNameList(raw: unknown): string[] {
  if (!Array.isArray(raw)) return []
  const result: string[] = []
  const seen = new Set<string>()
  for (const item of raw) {
    if (typeof item !== 'string') continue
    const trimmed = item.trim()
    if (!trimmed || trimmed.length > 80 || EXCLUDED_LEGACY_CARD_NAMES.has(trimmed)) {
      continue
    }
    if (seen.has(trimmed)) continue
    seen.add(trimmed)
    result.push(trimmed)
    if (result.length >= 100) break
  }
  return result
}

export function sanitizeCardPreferences(raw: unknown): CardPreferences {
  const obj = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {}
  const cleanedOrder = cleanCardNameList(obj.order)
  const seen = new Set<string>(cleanedOrder)
  for (const mod of DEFAULT_LOG_CARD_MODULES) {
    if (!seen.has(mod)) {
      seen.add(mod)
      cleanedOrder.push(mod)
    }
  }
  const orderSet = new Set<string>(cleanedOrder)
  const cleanedHidden = cleanCardNameList(obj.hidden).filter((name) => orderSet.has(name))
  return {
    version: 1,
    order: cleanedOrder,
    hidden: cleanedHidden,
  }
}

export function reorderCardPreferences(
  prefs: CardPreferences,
  fromModule: string,
  toModule: string
): CardPreferences {
  const clean = sanitizeCardPreferences(prefs)
  if (!fromModule || !toModule || fromModule === toModule) return clean
  const order = [...clean.order]
  const fromIdx = order.indexOf(fromModule)
  const toIdx = order.indexOf(toModule)
  if (fromIdx < 0 || toIdx < 0) return clean
  const [moved] = order.splice(fromIdx, 1)
  order.splice(toIdx, 0, moved)
  return {
    version: 1,
    order,
    hidden: [...clean.hidden],
  }
}

export function moveCardPreferenceStep(
  prefs: CardPreferences,
  index: number,
  delta: -1 | 1
): CardPreferences {
  const clean = sanitizeCardPreferences(prefs)
  const targetIdx = index + delta
  if (index < 0 || index >= clean.order.length) return clean
  if (targetIdx < 0 || targetIdx >= clean.order.length) return clean
  const order = [...clean.order]
  const [moved] = order.splice(index, 1)
  order.splice(targetIdx, 0, moved)
  return {
    version: 1,
    order,
    hidden: [...clean.hidden],
  }
}

export function toggleCardVisibility(
  prefs: CardPreferences,
  moduleName: string,
  visible: boolean
): CardPreferences {
  const clean = sanitizeCardPreferences(prefs)
  const hiddenSet = new Set(clean.hidden)
  if (visible) {
    hiddenSet.delete(moduleName)
  } else if (clean.order.includes(moduleName)) {
    hiddenSet.add(moduleName)
  }
  return {
    version: 1,
    order: [...clean.order],
    hidden: clean.order.filter((m) => hiddenSet.has(m)),
  }
}

export function loadCardPrefsFromLocalCache(
  accountId: number,
  storage?: Pick<Storage, 'getItem'> | null
): CardPreferences | null {
  const store =
    storage !== undefined
      ? storage
      : typeof globalThis.localStorage !== 'undefined'
        ? globalThis.localStorage
        : null
  if (!store) return null
  try {
    const raw = store.getItem(getCardPrefsStorageKey(accountId))
    if (!raw) return null
    return sanitizeCardPreferences(JSON.parse(raw))
  } catch {
    return null
  }
}

export function writeCardPrefsToLocalCache(
  accountId: number,
  prefs: CardPreferences,
  storage?: Pick<Storage, 'setItem'> | null
): void {
  const store =
    storage !== undefined
      ? storage
      : typeof globalThis.localStorage !== 'undefined'
        ? globalThis.localStorage
        : null
  if (!store) return
  try {
    store.setItem(
      getCardPrefsStorageKey(accountId),
      JSON.stringify(sanitizeCardPreferences(prefs))
    )
  } catch {
    // 忽略浏览器隐私模式配额限制
  }
}

export function createEmptyChatProjection(): ChatStateProjection {
  return {
    cursor: null,
    messages: [],
    peers: [],
    loaded: { world: false, system: false, private: false, guild: false },
  }
}

export function createEmptyRuntimeProjectionState(
  engineType: EngineType = 'mock'
): RuntimeProjectionState {
  return {
    epoch: null,
    revision: null,
    online: false,
    limited: false,
    stale: false,
    runStatus: 'stopped',
    updatedAt: 0,
    engineType,
    capabilities: {},
    roleCard: null,
    roleEntities: null,
    scheduler: null,
    modules: {},
    chat: createEmptyChatProjection(),
  }
}

export function applyChatDelta(
  prev: ChatStateProjection,
  delta: RawChatDeltaPayload | undefined | null
): ChatStateProjection {
  if (!delta) return prev
  const nextCursor = typeof delta.cursor === 'string' ? delta.cursor : prev.cursor
  const nextPeers = Array.isArray(delta.peers) ? delta.peers : prev.peers
  const nextLoaded: Record<ChatChannel, boolean> = {
    world: Boolean(delta.loaded?.world ?? prev.loaded.world),
    system: Boolean(delta.loaded?.system ?? prev.loaded.system),
    private: Boolean(delta.loaded?.private ?? prev.loaded.private),
    guild: Boolean(delta.loaded?.guild ?? prev.loaded.guild),
  }

  // 无字符串 cursor 时直接使用完整 messages
  if (typeof delta.cursor !== 'string') {
    const fullMsgs = Array.isArray(delta.messages) ? delta.messages : prev.messages
    return {
      cursor: null,
      messages: [...fullMsgs],
      peers: [...nextPeers],
      loaded: nextLoaded,
    }
  }

  if (delta.unchanged && !delta.reset) {
    return {
      ...prev,
      cursor: nextCursor,
      peers: [...nextPeers],
      loaded: nextLoaded,
    }
  }

  const byId = new Map<string, ChatMessageItem>()
  if (!delta.reset) {
    for (const msg of prev.messages) {
      if (msg?.id) byId.set(msg.id, msg)
    }
  }

  const incoming = Array.isArray(delta.upsert)
    ? delta.upsert
    : Array.isArray(delta.messages)
      ? delta.messages
      : []
  for (const msg of incoming) {
    if (msg?.id) byId.set(msg.id, msg)
  }

  let nextMessages: ChatMessageItem[]
  if (Array.isArray(delta.order) && delta.order.length > 0) {
    const seenOrder = new Set<string>()
    nextMessages = []
    for (const id of delta.order) {
      if (!id || seenOrder.has(id)) continue
      seenOrder.add(id)
      const found = byId.get(id)
      if (found) {
        nextMessages.push(found)
      }
    }
  } else {
    nextMessages = Array.from(byId.values())
  }

  return {
    cursor: nextCursor,
    messages: nextMessages,
    peers: [...nextPeers],
    loaded: nextLoaded,
  }
}

export function applyEvtStateUpdate(
  prev: RuntimeProjectionState,
  payload: EvtStatePayload
): RuntimeProjectionState {
  const epochChanged =
    Boolean(prev.epoch) && Boolean(payload.epoch) && prev.epoch !== payload.epoch

  const baseState = epochChanged
    ? createEmptyRuntimeProjectionState(payload.engineType ?? prev.engineType)
    : prev

  const nextEngineType = payload.engineType ?? baseState.engineType
  const nextCapabilities =
    payload.capabilities && Object.keys(payload.capabilities).length > 0
      ? { ...payload.capabilities }
      : baseState.capabilities
  const runtimeFields = {
    startupReadyAtMs: payload.startupReadyAtMs,
    startupGraceWaiting: Boolean(payload.startupGraceWaiting),
    serverNowMs: payload.serverNowMs,
    yieldReason: payload.yieldReason,
    yieldSource: payload.yieldSource,
    yieldForegroundApp: payload.yieldForegroundApp,
  }

  const nextScheduler =
    payload.scheduler !== undefined ? payload.scheduler : baseState.scheduler

  if (payload.unchanged && !epochChanged) {
    return {
      ...baseState,
      ...runtimeFields,
      epoch: payload.epoch || baseState.epoch,
      revision: typeof payload.revision === 'number' ? payload.revision : baseState.revision,
      online: payload.online === true,
      limited: payload.limited === true,
      stale: payload.stale === true,
      runStatus: payload.runStatus ?? baseState.runStatus,
      updatedAt: Number(payload.updatedAt) || baseState.updatedAt,
      engineType: nextEngineType,
      capabilities: nextCapabilities,
      roleCard: payload.roleCard ?? baseState.roleCard,
      roleEntities:
        payload.roleEntities !== undefined ? payload.roleEntities : baseState.roleEntities,
      scheduler: nextScheduler,
    }
  }

  const incomingModules = payload.modules ?? {}
  const incomingKeys = Object.keys(incomingModules)
  const isChatOnlyDelta =
    !epochChanged &&
    incomingKeys.length === 1 &&
    incomingKeys[0] === '聊天' &&
    Object.keys(baseState.modules).length > 0

  const mergedModules: Record<string, RawModuleState> = isChatOnlyDelta
    ? { ...baseState.modules, 聊天: incomingModules['聊天'] }
    : { ...incomingModules }

  const chatRaw = incomingModules['聊天']?.layout?.chat
  const nextChat = chatRaw ? applyChatDelta(baseState.chat, chatRaw) : baseState.chat

  return {
    ...runtimeFields,
    epoch: payload.epoch || baseState.epoch,
    revision: typeof payload.revision === 'number' ? payload.revision : baseState.revision,
    online: payload.online === true,
    limited: payload.limited === true,
    stale: payload.stale === true,
    runStatus: payload.runStatus ?? (payload.online === true ? 'running' : 'stopped'),
    updatedAt: Number(payload.updatedAt) || baseState.updatedAt,
    engineType: nextEngineType,
    capabilities: nextCapabilities,
    roleCard: payload.roleCard ?? baseState.roleCard,
    roleEntities:
      payload.roleEntities !== undefined ? payload.roleEntities : baseState.roleEntities,
    scheduler: nextScheduler,
    modules: mergedModules,
    chat: nextChat,
  }
}

function resolveRawModuleEntry(
  modules: Record<string, RawModuleState>,
  canonicalName: string
): RawModuleState | undefined {
  if (modules[canonicalName]) return modules[canonicalName]
  if (canonicalName === '登录与连接') {
    return modules['登录'] ?? modules['连接'] ?? modules['重连']
  }
  if (canonicalName === '联盟商船') {
    return modules['商船']
  }
  if (canonicalName === '博物馆探宝') {
    return modules['博物馆']
  }
  if (canonicalName === '闯关') {
    return modules['主线闯关']
  }
  if (canonicalName === '福利') {
    return modules['兑换码领取']
  }
  if (canonicalName === '积分赛') {
    return modules['跨服积分赛']
  }
  if (canonicalName === '远征副本') {
    return modules['远征']
  }
  return undefined
}

export interface ProjectModuleCardsInput {
  engineType: EngineType
  capabilities: Record<string, CapabilityStatus>
  projectionState: RuntimeProjectionState
  cardPrefs: CardPreferences
}

/**
 * 将运行快照与能力声明投影为全部 25 类默认模块状态卡片（严格零隐藏）。
 * 真实执行引擎下凡能力为 unimplemented 的模块，一律返回静态空态并清零全部快照字段，
 * 严禁混入任何 MockEngine 模拟运行数据。
 */
export function projectModuleCards(input: ProjectModuleCardsInput): ProjectedModuleCard[] {
  const cleanPrefs = sanitizeCardPreferences(input.cardPrefs)
  const hiddenSet = new Set(cleanPrefs.hidden)
  const rootProjection =
    input.projectionState.modules['运行状态']?.layout?.projection ?? null
  const fallbackWorldProjection =
    input.projectionState.modules['世界']?.layout?.projection?.world ?? null
  const rawWorldProj =
    rootProjection && typeof rootProjection.world === 'object' && rootProjection.world !== null
      ? rootProjection.world
      : fallbackWorldProjection
  const worldProj =
    rawWorldProj && typeof rawWorldProj === 'object'
      ? (rawWorldProj as Record<string, any>)
      : null

  const seaKingOpen =
    rootProjection?.activities?.seaKing?.status === 'open' ||
    rootProjection?.activities?.seaKing?.open === true
  const guildShipOpen = rootProjection?.guildShipOpen === true

  return cleanPrefs.order.map((moduleName) => {
    let capability: CapabilityStatus
    if (input.engineType === 'mock') {
      capability = 'mock'
    } else {
      const declared = input.capabilities[moduleName]
      capability =
        declared === 'connected' || declared === 'partial' ? declared : 'unimplemented'
    }

    const isStaticUnimplemented =
      input.engineType !== 'mock' && capability === 'unimplemented'

    if (isStaticUnimplemented) {
      return {
        module: moduleName,
        shortLabel: CAPSULE_SHORT_LABELS[moduleName] ?? moduleName,
        capability: 'unimplemented',
        badgeText: formatCapabilityBadgeText('unimplemented'),
        isStaticUnimplemented: true,
        userHidden: hiddenSet.has(moduleName),
        standaloneActive: false,
        standaloneNote: '',
        updatedAt: 0,
        latest: null,
        layout: null,
        world: null,
        chat: null,
      }
    }

    const rawMod = resolveRawModuleEntry(input.projectionState.modules, moduleName)
    let standaloneActive = true
    let standaloneNote = ''
    if (moduleName === '海商王') {
      standaloneActive = Boolean(seaKingOpen && input.projectionState.online && !input.projectionState.stale)
      standaloneNote = standaloneActive ? '独立航次已激活' : '未激活独立航次（归入活动摘要）'
    } else if (moduleName === '联盟商船') {
      standaloneActive = Boolean(guildShipOpen)
      standaloneNote = standaloneActive ? '独立护航已激活' : '未激活独立商船（归入联盟摘要）'
    }

    const modUpdatedAt =
      Number(rawMod?.updatedAt) ||
      Number(rawMod?.latest?.ts) ||
      input.projectionState.updatedAt ||
      0

    return {
      module: moduleName,
      shortLabel: CAPSULE_SHORT_LABELS[moduleName] ?? moduleName,
      capability,
      badgeText: formatCapabilityBadgeText(capability),
      isStaticUnimplemented: false,
      userHidden: hiddenSet.has(moduleName),
      standaloneActive,
      standaloneNote,
      updatedAt: modUpdatedAt,
      latest: rawMod?.latest ?? null,
      layout: rawMod?.layout ?? null,
      world: moduleName === '世界' ? worldProj : null,
      chat: moduleName === '聊天' ? input.projectionState.chat : null,
    }
  })
}

export function createInitialEventStreamState(): EventStreamState {
  return {
    activeModule: null,
    epoch: null,
    events: [],
    bufferedEvents: [],
    nextOlderCursor: null,
    liveCursor: null,
    hasMore: false,
    availableFrom: null,
    moduleCounts: {},
  }
}

function buildModuleCountsMap(resp: EvtHistoryResponse): Record<string, number> {
  const counts: Record<string, number> = {}
  for (const item of resp.modules ?? []) {
    if (!item?.module) continue
    const cat = normalizeModuleCategory(item.module)
    counts[cat] = (counts[cat] ?? 0) + (Number(item.count) || 0)
  }
  return counts
}

function deduplicateEventsDesc(items: ReadonlyArray<EvtHistoryItem>): EvtHistoryItem[] {
  const seen = new Set<string>()
  const out: EvtHistoryItem[] = []
  for (const ev of items) {
    if (!ev || typeof ev.id !== 'string' || !ev.module || !Number.isFinite(ev.ts)) {
      continue
    }
    if (seen.has(ev.id)) continue
    seen.add(ev.id)
    out.push(ev)
  }
  return out
}

export function applyInitialOrResetHistoryPage(
  prev: EventStreamState,
  resp: EvtHistoryResponse,
  activeModule: string | null
): EventStreamState {
  return {
    activeModule,
    epoch: resp.epoch || prev.epoch,
    events: deduplicateEventsDesc(resp.events ?? []),
    bufferedEvents: [],
    nextOlderCursor: resp.nextCursor ?? null,
    liveCursor: resp.liveCursor ?? resp.nextCursor ?? null,
    hasMore: Boolean(resp.hasMore),
    availableFrom: Number(resp.availableFrom) || prev.availableFrom,
    moduleCounts: buildModuleCountsMap(resp),
  }
}

export function applyOlderHistoryPage(
  prev: EventStreamState,
  resp: EvtHistoryResponse
): EventStreamState {
  const merged = deduplicateEventsDesc([...prev.events, ...(resp.events ?? [])])
  return {
    ...prev,
    epoch: resp.epoch || prev.epoch,
    events: merged,
    nextOlderCursor: resp.nextCursor ?? prev.nextOlderCursor,
    liveCursor: prev.liveCursor ?? resp.liveCursor ?? null,
    hasMore: Boolean(resp.hasMore),
    availableFrom: Number(resp.availableFrom) || prev.availableFrom,
    moduleCounts:
      resp.modules && resp.modules.length > 0 ? buildModuleCountsMap(resp) : prev.moduleCounts,
  }
}

export function applyNewerHistoryPage(
  prev: EventStreamState,
  resp: EvtHistoryResponse,
  isAtTop: boolean
): EventStreamState {
  const incoming = deduplicateEventsDesc(resp.events ?? [])
  const nextLive = resp.liveCursor ?? resp.nextCursor ?? prev.liveCursor
  const nextCounts =
    resp.modules && resp.modules.length > 0 ? buildModuleCountsMap(resp) : prev.moduleCounts

  if (incoming.length === 0) {
    return {
      ...prev,
      liveCursor: nextLive,
      moduleCounts: nextCounts,
    }
  }

  const existingIds = new Set<string>([
    ...prev.events.map((e) => e.id),
    ...prev.bufferedEvents.map((e) => e.id),
  ])
  const trulyNew = incoming.filter((e) => !existingIds.has(e.id))
  if (trulyNew.length === 0) {
    return {
      ...prev,
      liveCursor: nextLive,
      moduleCounts: nextCounts,
    }
  }

  if (isAtTop) {
    return {
      ...prev,
      events: deduplicateEventsDesc([...trulyNew, ...prev.events]),
      liveCursor: nextLive,
      moduleCounts: nextCounts,
    }
  }

  return {
    ...prev,
    bufferedEvents: deduplicateEventsDesc([...trulyNew, ...prev.bufferedEvents]),
    liveCursor: nextLive,
    moduleCounts: nextCounts,
  }
}

export function flushBufferedEventsToTop(prev: EventStreamState): EventStreamState {
  if (prev.bufferedEvents.length === 0) return prev
  return {
    ...prev,
    events: deduplicateEventsDesc([...prev.bufferedEvents, ...prev.events]),
    bufferedEvents: [],
  }
}

export function formatBufferedEventsBannerText(bufferedCount: number): string {
  if (bufferedCount <= 0) return ''
  return `有 ${bufferedCount} 条新事件，点击查看`
}

export interface CountdownFormatInput {
  targetMs: number | null | undefined
  nowMs: number
  snapshotUpdatedAtMs: number
  online: boolean
  runStatus?: string
}

export interface FormattedCountdown {
  text: string
  remainingSeconds: number
  frozen: boolean
}

function formatSecondsAsClock(totalSeconds: number): string {
  const clamped = Math.max(0, Math.floor(totalSeconds))
  const hours = Math.floor(clamped / 3600)
  const mins = Math.floor((clamped % 3600) / 60)
  const secs = clamped % 60
  const mm = String(mins).padStart(2, '0')
  const ss = String(secs).padStart(2, '0')
  if (hours > 0) {
    return `${String(hours).padStart(2, '0')}:${mm}:${ss}`
  }
  return `${mm}:${ss}`
}

export function formatCountdownOrFrozen(input: CountdownFormatInput): FormattedCountdown {
  if (!input.targetMs || !Number.isFinite(input.targetMs) || input.targetMs <= 0) {
    return { text: '--', remainingSeconds: 0, frozen: !input.online }
  }
  const isFrozen =
    !input.online ||
    input.runStatus === 'stopped' ||
    input.runStatus === 'offline' ||
    input.runStatus === 'error' ||
    input.runStatus === 'paused' ||
    input.runStatus === 'resting'

  const referenceClockMs = isFrozen
    ? input.snapshotUpdatedAtMs > 0
      ? input.snapshotUpdatedAtMs
      : input.targetMs
    : input.nowMs

  const remainingSeconds = Math.max(
    0,
    Math.floor((input.targetMs - referenceClockMs) / 1000)
  )
  const clockStr = formatSecondsAsClock(remainingSeconds)
  return {
    text: isFrozen ? `${clockStr} (已冻结)` : clockStr,
    remainingSeconds,
    frozen: isFrozen,
  }
}

export type OfflineBannerKind =
  | 'none'
  | 'starting'
  | 'offline'
  | 'error'
  | 'resting'
  | 'paused'
  | 'yielding'
  | 'cooling'

export interface OfflineBannerState {
  visible: boolean
  kind: OfflineBannerKind
  title: string
  description: string
}

export function deriveOfflineBannerState(params: {
  nickname: string
  isStarted: boolean
  online: boolean
  runStatus: string
  updatedAt: number
  startupSeconds?: number | null
  startupGraceWaiting?: boolean
  yieldReason?: string | null
}): OfflineBannerState {
  const timeText =
    params.updatedAt > 0
      ? new Date(params.updatedAt).toLocaleString('zh-CN', { hour12: false })
      : '尚未生成快照'

  if (params.runStatus === 'error') {
    return {
      visible: true,
      kind: 'error',
      title: `安全熔断已停机 · 「${params.nickname}」检测到不可自动恢复异常`,
      description: `已自动复位托管开关并完整保留停机前最后一份运行快照（快照时刻：${timeText}）。请查看右侧异常事件及脱敏现场截图，排查后再手动重新启动。`,
    }
  }

  if (params.startupSeconds != null) {
    return {
      visible: true,
      kind: 'starting',
      title: `启动缓冲中 (${params.startupSeconds}s)`,
      description: '请松开键鼠，无需手动切窗或移入鼠标，缓冲结束后将自动接管；期间可暂停或停止。',
    }
  }

  if (
    isStartupGraceWaiting({
      isStarted: params.isStarted,
      runStatus: params.runStatus as RoleRunStatus,
      startupGraceWaiting: params.startupGraceWaiting,
    })
  ) {
    return {
      visible: true,
      kind: 'starting',
      title: '启动缓冲 · 等待撤手（请松开键鼠）',
      description: '检测到当前仍有键鼠活动，请松开键鼠，无需手动切窗或移入鼠标，静默 3 秒后将自动接管。',
    }
  }

  if (
    !params.isStarted ||
    !params.online ||
    params.runStatus === 'stopped' ||
    params.runStatus === 'offline'
  ) {
    return {
      visible: true,
      kind: 'offline',
      title: `离线最后快照保留中 · 「${params.nickname}」当前已停止托管或未连接`,
      description: `以下状态卡片保留停机前最后一份已知运行快照（快照时刻：${timeText}），全部卡片倒计时与舰队行军推演已冻结。`,
    }
  }

  if (params.runStatus === 'paused') {
    return {
      visible: true,
      kind: 'paused',
      title: `手动暂停中 · 「${params.nickname}」已暂停自动化操作并释放焦点`,
      description: `当前会话上下文已保留（最近同步：${timeText}），不会随空闲自动续跑，请点击「继续」或通过桌面悬浮条恢复运行。`,
    }
  }

  if (params.runStatus === 'yielding') {
    return {
      visible: true,
      kind: 'yielding',
      title: params.yieldReason?.trim()
        ? formatHumanYieldStatus(params.yieldReason)
        : `人工退让中 · 「${params.nickname}」检测到本机键鼠活动或切离前台`,
      description: `执行引擎已静默让出操作权且绝不反抢焦点（最近同步：${timeText}），本机空闲后将自动恢复巡检。`,
    }
  }

  if (params.runStatus === 'cooling') {
    return {
      visible: true,
      kind: 'cooling',
      title: `轮间冷却中 · 「${params.nickname}」本轮巡检已完成，正在随机冷却休眠`,
      description: `冷却期间已停止截帧并释放窗口焦点（最近同步：${timeText}），倒计时结束后自动开启下一轮巡检。`,
    }
  }

  if (params.runStatus === 'resting') {
    return {
      visible: true,
      kind: 'resting',
      title: `托管休息待命中 · 「${params.nickname}」当前位于期望配置托管时间窗之外`,
      description: `执行引擎保持在线调度待命并暂停游戏自动化操作（最近同步：${timeText}），进入活跃时间窗后将自动恢复运行。`,
    }
  }

  return {
    visible: false,
    kind: 'none',
    title: '',
    description: '',
  }
}

export function deriveCardStatusTag(params: {
  isStaticUnimplemented: boolean
  online: boolean
  runStatus: string
  startupSeconds?: number | null
  startupGraceWaiting?: boolean
  yieldReason?: string | null
}): { label: string; color: string } {
  if (params.isStaticUnimplemented) {
    return { label: '尚未实现', color: 'default' }
  }
  if (params.runStatus === 'error') {
    return { label: '安全熔断', color: 'error' }
  }
  if (params.startupSeconds != null) {
    return { label: `启动缓冲中 (${params.startupSeconds}s)`, color: 'processing' }
  }
  if (
    isStartupGraceWaiting({
      isStarted: true,
      runStatus: params.runStatus as RoleRunStatus,
      startupGraceWaiting: params.startupGraceWaiting,
    })
  ) {
    return { label: '启动缓冲 · 等待撤手', color: 'processing' }
  }
  if (!params.online) {
    return { label: '离线冻结', color: 'warning' }
  }
  switch (params.runStatus) {
    case 'paused':
      return { label: '手动暂停', color: 'orange' }
    case 'yielding':
      return {
        label: params.yieldReason?.trim() ? formatHumanYieldStatus(params.yieldReason) : '人工退让',
        color: 'purple',
      }
    case 'cooling':
      return { label: '轮间冷却', color: 'cyan' }
    case 'resting':
      return { label: '托管休息', color: 'gold' }
    default:
      return { label: '在线同步', color: 'processing' }
  }
}

export type NormalizedCardAlertType = 'warning' | 'error' | 'info' | 'success'

export interface NormalizedCardAlert {
  type: NormalizedCardAlertType
  message: string
}

export function normalizeCardAlert(
  rawAlert?: { type?: string; message?: string } | null
): NormalizedCardAlert | null {
  if (!rawAlert || typeof rawAlert !== 'object') return null
  const msg = typeof rawAlert.message === 'string' ? rawAlert.message.trim() : ''
  if (!msg) return null
  const rawType = typeof rawAlert.type === 'string' ? rawAlert.type.trim().toLowerCase() : 'warning'
  const allowed: NormalizedCardAlertType[] = ['warning', 'error', 'info', 'success']
  const type: NormalizedCardAlertType = allowed.includes(rawType as NormalizedCardAlertType)
    ? (rawType as NormalizedCardAlertType)
    : 'warning'
  return { type, message: msg }
}

export interface VisibilityAwarePollerOptions {
  intervalMs?: number
  getIntervalMs?: () => number
  isHidden?: () => boolean
  isEnabled?: () => boolean
  onPoll: () => Promise<void> | void
  setTimer?: typeof setTimeout
  clearTimer?: typeof clearTimeout
}

export function createVisibilityAwarePoller(options: VisibilityAwarePollerOptions) {
  const defaultIntervalMs = options.intervalMs ?? LOG_POLL_INTERVAL_MS
  const resolveIntervalMs = () => {
    const raw = options.getIntervalMs ? options.getIntervalMs() : defaultIntervalMs
    return Number.isFinite(raw) && raw > 0 ? Math.trunc(raw) : defaultIntervalMs
  }
  const isHidden =
    options.isHidden ??
    (() => typeof document !== 'undefined' && Boolean(document.hidden))
  const isEnabled = options.isEnabled ?? (() => true)
  const setTimer = options.setTimer ?? globalThis.setTimeout.bind(globalThis)
  const clearTimer = options.clearTimer ?? globalThis.clearTimeout.bind(globalThis)

  let active = false
  let inFlight = false
  let timerId: ReturnType<typeof setTimeout> | null = null

  function clearScheduled() {
    if (timerId !== null) {
      clearTimer(timerId)
      timerId = null
    }
  }

  async function executePollIfVisible(): Promise<void> {
    if (!active || inFlight || !isEnabled() || isHidden()) {
      return
    }
    inFlight = true
    try {
      await options.onPoll()
    } finally {
      inFlight = false
    }
  }

  function scheduleNext() {
    clearScheduled()
    if (!active) return
    timerId = setTimer(() => {
      void triggerScheduledTickForTest()
    }, resolveIntervalMs())
  }

  function reschedule(): void {
    if (!active || inFlight) return
    scheduleNext()
  }

  async function triggerScheduledTickForTest(): Promise<void> {
    if (!active) return
    if (!isHidden() && isEnabled()) {
      await executePollIfVisible()
    }
    scheduleNext()
  }

  async function handleVisibilityChange(): Promise<void> {
    if (!active) return
    if (!isHidden() && isEnabled()) {
      await executePollIfVisible()
      scheduleNext()
    }
  }

  function start(): void {
    active = true
    scheduleNext()
  }

  function stop(): void {
    active = false
    clearScheduled()
  }

  return {
    start,
    stop,
    reschedule,
    handleVisibilityChange,
    triggerScheduledTickForTest,
  }
}
