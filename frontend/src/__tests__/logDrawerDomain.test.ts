import { createRenderer, h, nextTick, type App } from 'vue'
import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  CursorExpiredError,
  createRuntimeLogsApi,
  fetchEvtHistoryWithGoneFallback,
  runtimeLogsApi,
} from '../api/runtimeLogsApi'
import LogDrawer from '../components/logs/LogDrawer.vue'
import LogModuleCard from '../components/logs/LogModuleCard.vue'
import { buildFallbackAccountCapabilities } from '../engine/capabilities'
import { consoleStore, syncRoleSchedulerSummary } from '../stores/consoleStore'
import { LOG_POLL_FAST_INTERVAL_MS } from '../engine/schedulerOverviewDomain'
import {
  DEFAULT_LOG_CARD_MODULES,
  LOG_POLL_INTERVAL_MS,
  WORLD_SECTION_DEFINITIONS,
  applyEvtStateUpdate,
  applyInitialOrResetHistoryPage,
  applyNewerHistoryPage,
  applyOlderHistoryPage,
  createEmptyRuntimeProjectionState,
  createInitialEventStreamState,
  createVisibilityAwarePoller,
  deriveCardStatusTag,
  deriveOfflineBannerState,
  flushBufferedEventsToTop,
  formatBufferedEventsBannerText,
  formatCapabilityBadgeText,
  formatCountdownOrFrozen,
  getCardPrefsStorageKey,
  moveCardPreferenceStep,
  normalizeModuleCategory,
  projectModuleCards,
  reorderCardPreferences,
  sanitizeCardPreferences,
  toggleCardVisibility,
} from '../engine/logDrawerDomain'
import type { RoleProfile } from '../types/console'
import type {
  EvtHistoryResponse,
  EvtStatePayload,
  ProjectedModuleCard,
  SchedulerSnapshotPayload,
  WaveLogItem,
  WaveLogsResponse,
} from '../types/logDrawer'

vi.mock('ant-design-vue', () => ({
  message: { error: vi.fn(), info: vi.fn(), success: vi.fn() },
}))

describe('日志监控抽屉纯领域引擎与 protocol:2 双路接口契约 (logDrawerDomain & runtimeLogsApi)', () => {
  it('快照修订未变时仍更新运行态，横幅和模块徽章显示缓冲与退让原因', () => {
    const evtState: EvtStatePayload = {
      success: true, protocol: 2, revision: 3, epoch: 'vision-1',
      online: true, limited: false, stale: false, runStatus: 'running',
      updatedAt: 20_000, unchanged: false, modules: {},
      startupReadyAtMs: 30_000, serverNowMs: 20_000,
      yieldReason: null, yieldSource: null, yieldForegroundApp: null,
    }
    const running = applyEvtStateUpdate(createEmptyRuntimeProjectionState(), evtState)
    expect(running).toMatchObject({ startupReadyAtMs: 30_000, serverNowMs: 20_000 })
    const banner = { nickname: '测试角色', isStarted: true, online: true, updatedAt: 20_000 }
    const card = { isStaticUnimplemented: false, online: true }
    expect(deriveOfflineBannerState({ ...banner, runStatus: running.runStatus, startupSeconds: 3 }))
      .toMatchObject({ visible: true, title: '启动缓冲中 (3s)' })
    expect(deriveCardStatusTag({ ...card, runStatus: running.runStatus, startupSeconds: 1 }))
      .toEqual({ label: '启动缓冲中 (1s)', color: 'processing' })

    const yielding = applyEvtStateUpdate(running, {
      ...evtState, unchanged: true, runStatus: 'yielding',
      startupReadyAtMs: null, serverNowMs: 30_000,
      yieldReason: '窗口失焦（Chrome）', yieldSource: 'foreground_lost', yieldForegroundApp: 'Chrome',
    })
    expect(yielding).toMatchObject({
      startupReadyAtMs: null, serverNowMs: 30_000,
      yieldReason: '窗口失焦（Chrome）', yieldSource: 'foreground_lost', yieldForegroundApp: 'Chrome',
    })
    expect(deriveOfflineBannerState({ ...banner, ...yielding }).title)
      .toBe('人工退让中 · 窗口失焦（Chrome）')
    expect(deriveCardStatusTag({ ...card, ...yielding }))
      .toEqual({ label: '人工退让中 · 窗口失焦（Chrome）', color: 'purple' })
  })

  it('启动缓冲横幅明确引导撤手，进入撤手顺延时透传 startupGraceWaiting 并展示等待撤手状态', () => {
    const banner = { nickname: '测试角色', isStarted: true, online: true, updatedAt: 20_000 }
    const card = { isStaticUnimplemented: false, online: true }

    const countdownBanner = deriveOfflineBannerState({
      ...banner,
      runStatus: 'running',
      startupSeconds: 5,
    })
    expect(countdownBanner).toMatchObject({
      visible: true,
      kind: 'starting',
      title: '启动缓冲中 (5s)',
    })
    expect(countdownBanner.description).toContain('请松开键鼠，无需手动切窗或移入鼠标')

    const graceEvt: EvtStatePayload = {
      success: true,
      protocol: 2,
      revision: 4,
      epoch: 'vision-1',
      online: true,
      limited: false,
      stale: false,
      runStatus: 'running',
      updatedAt: 30_000,
      unchanged: true,
      modules: {},
      startupReadyAtMs: null,
      startupGraceWaiting: true,
      serverNowMs: 30_000,
      yieldReason: null,
      yieldSource: null,
      yieldForegroundApp: null,
    }
    const graceState = applyEvtStateUpdate(createEmptyRuntimeProjectionState(), graceEvt)
    expect(graceState.startupGraceWaiting).toBe(true)

    const graceBanner = deriveOfflineBannerState({
      ...banner,
      runStatus: graceState.runStatus,
      startupSeconds: null,
      startupGraceWaiting: graceState.startupGraceWaiting,
    })
    expect(graceBanner).toMatchObject({
      visible: true,
      kind: 'starting',
      title: '启动缓冲 · 等待撤手（请松开键鼠）',
    })
    expect(graceBanner.description).toContain('请松开键鼠，无需手动切窗或移入鼠标')
    expect(graceBanner.title).not.toContain('0s')

    expect(
      deriveCardStatusTag({
        ...card,
        runStatus: graceState.runStatus,
        startupSeconds: null,
        startupGraceWaiting: graceState.startupGraceWaiting,
      })
    ).toEqual({ label: '启动缓冲 · 等待撤手', color: 'processing' })

    const clearedState = applyEvtStateUpdate(graceState, {
      ...graceEvt,
      startupGraceWaiting: false,
    })
    expect(clearedState.startupGraceWaiting).toBe(false)
  })

  it('严格执行 25 类默认卡片全量零隐藏、9 个世界子面板定义，且真实引擎下 unimplemented 模块强制零假数据污染', () => {
    expect(DEFAULT_LOG_CARD_MODULES).toHaveLength(25)
    expect(WORLD_SECTION_DEFINITIONS.map((s) => s.key)).toEqual([
      'fleet',
      'reports',
      'cargo',
      'chipMine',
      'boss',
      'pirate',
      'radar',
      'resField',
      'cityWar',
    ])

    expect(formatCapabilityBadgeText('mock')).toBe('尚未实现（当前为模拟数据）')
    expect(formatCapabilityBadgeText('connected')).toBe('已实现')
    expect(formatCapabilityBadgeText('partial')).toBe('部分实现')
    expect(formatCapabilityBadgeText('unimplemented')).toBe('尚未实现')

    // 前端未拉取到后端能力声明时：真实引擎默认保守降级为全部 unimplemented，绝不硬编码升格 MVP 模块
    const realFallback = buildFallbackAccountCapabilities('wechat_vision')
    expect(Object.values(realFallback.modules).every((v) => v === 'unimplemented')).toBe(true)
    expect(Object.values(realFallback.sections).every((v) => v === 'unimplemented')).toBe(true)
    expect(Object.values(realFallback.logCards).every((v) => v === 'unimplemented')).toBe(true)
    expect(Object.values(realFallback.tabs).every((t) => t.status === 'unimplemented')).toBe(true)

    const mockFallback = buildFallbackAccountCapabilities('mock')
    expect(Object.values(mockFallback.modules).every((v) => v === 'mock')).toBe(true)
    expect(Object.values(mockFallback.logCards).every((v) => v === 'mock')).toBe(true)
    expect(Object.values(mockFallback.sections).every((v) => v === 'unimplemented')).toBe(true)

    // 模拟运行角色：25 类全部标注「尚未实现（当前为模拟数据）」，且准确派生海商王/联盟商船独立激活状态
    const mockSnapshot = createEmptyRuntimeProjectionState()
    const appliedMock = applyEvtStateUpdate(mockSnapshot, {
      success: true,
      protocol: 2,
      revision: 3,
      epoch: 'mock-1-g1',
      online: true,
      limited: false,
      stale: false,
      runStatus: 'running',
      updatedAt: 1_797_000_000_000,
      unchanged: false,
      engineType: 'mock',
      capabilities: Object.fromEntries(DEFAULT_LOG_CARD_MODULES.map((m) => [m, 'mock'])),
      modules: {
        运行状态: {
          layout: {
            projection: {
              guildShipOpen: true,
              activities: { seaKing: { status: 'open', open: true } },
              world: { schemaVersion: 1, resources: { known: true, data: { seed: 9500 } } },
            },
          },
        },
        工厂: { layout: { headerStats: [{ label: '槽位', value: '18/24' }] } },
        海商王: { layout: { headerStats: [{ label: '利润', value: '+3420' }] } },
        联盟商船: { layout: { headerStats: [{ label: '品质', value: '红船' }] } },
      },
    })

    const mockCards = projectModuleCards({
      engineType: 'mock',
      capabilities: appliedMock.capabilities,
      projectionState: appliedMock,
      cardPrefs: sanitizeCardPreferences(null),
    })
    expect(mockCards).toHaveLength(25)
    expect(mockCards.every((c) => c.badgeText === '尚未实现（当前为模拟数据）')).toBe(true)
    expect(mockCards.find((c) => c.module === '海商王')?.standaloneActive).toBe(true)
    expect(mockCards.find((c) => c.module === '联盟商船')?.standaloneActive).toBe(true)

    // 真实视觉引擎角色：25 类卡片全量保留零隐藏；connected 展示真实数据，unimplemented 静态展示「尚未实现」且剥离任何残余模拟载荷
    const realState = applyEvtStateUpdate(createEmptyRuntimeProjectionState(), {
      success: true,
      protocol: 2,
      revision: 1,
      epoch: 'vision-2-ep',
      online: true,
      limited: false,
      stale: false,
      runStatus: 'running',
      updatedAt: 1_797_000_005_000,
      unchanged: false,
      engineType: 'wechat_vision',
      capabilities: {
        工厂: 'connected',
        资源: 'connected',
        联盟: 'partial',
        世界: 'unimplemented',
        英雄: 'unimplemented',
      },
      modules: {
        工厂: { layout: { headerStats: [{ label: '真实队列', value: '4/4' }] } },
        联盟: { layout: { metrics: [{ label: '每日募兵上限', value: '5' }] } },
        // 即使异常传入了未实现模块的残余字段，投影层也必须强制剥离清零
        英雄: { layout: { headerStats: [{ label: '伪造战力', value: '999万' }] } },
      },
    })

    const realCards = projectModuleCards({
      engineType: 'wechat_vision',
      capabilities: realState.capabilities,
      projectionState: realState,
      cardPrefs: sanitizeCardPreferences(null),
    })
    expect(realCards).toHaveLength(25)

    const factoryCard = realCards.find((c) => c.module === '工厂')!
    expect(factoryCard.capability).toBe('connected')
    expect(factoryCard.badgeText).toBe('已实现')
    expect(factoryCard.isStaticUnimplemented).toBe(false)
    expect(factoryCard.layout?.headerStats?.[0]?.value).toBe('4/4')

    const guildCard = realCards.find((c) => c.module === '联盟')!
    expect(guildCard.capability).toBe('partial')
    expect(guildCard.badgeText).toBe('部分实现')
    expect(guildCard.isStaticUnimplemented).toBe(false)

    const heroCard = realCards.find((c) => c.module === '英雄')!
    expect(heroCard.capability).toBe('unimplemented')
    expect(heroCard.badgeText).toBe('尚未实现')
    expect(heroCard.isStaticUnimplemented).toBe(true)
    expect(heroCard.layout).toBeNull()
    expect(heroCard.latest).toBeNull()
  })

  it('真机引擎不含冗余「运行状态」根键时，「世界」卡片自动回退读取 modules["世界"].layout.projection.world', () => {
    const worldProjPayload = {
      schemaVersion: 1,
      radar: {
        known: true,
        updatedAt: 1_765_872_000_000,
        data: {
          level: 7,
          levelProgress: { current: 29, max: 50 },
          nextRefreshAt: 1_765_874_400_000,
          claimableCount: 1,
          items: [
            {
              id: 'pin-540-1080',
              title: '打捞宝箱',
              quality: 'blue',
              state: 3,
              stateName: '待领奖',
            },
          ],
        },
      },
      fleet: {
        known: true,
        updatedAt: 1_765_872_000_000,
        data: {
          current: [
            {
              id: 'fleet-1',
              name: '舰队一',
              power: 1_501_600,
              powerText: '150.16万',
              durability: null,
              maxDurability: null,
              state: '空闲中',
            },
          ],
        },
      },
      pirate: { known: false, updatedAt: 0, data: null },
    }
    const state = applyEvtStateUpdate(createEmptyRuntimeProjectionState(), {
      success: true,
      protocol: 2,
      revision: 3,
      epoch: 'real-world-1',
      online: true,
      limited: false,
      stale: false,
      runStatus: 'running',
      updatedAt: 1_765_872_000_000,
      unchanged: false,
      engineType: 'wechat_vision',
      capabilities: { 世界: 'partial' },
      modules: {
        世界: {
          updatedAt: 1_765_872_000_000,
          layout: {
            schemaVersion: 2,
            projection: {
              world: worldProjPayload,
            },
          },
        },
      },
    })
    expect(state.modules['运行状态']).toBeUndefined()

    const cards = projectModuleCards({
      engineType: 'wechat_vision',
      capabilities: { 世界: 'partial' },
      projectionState: state,
      cardPrefs: sanitizeCardPreferences(null),
    })
    const worldCard = cards.find((c) => c.module === '世界')!
    expect(worldCard.capability).toBe('partial')
    expect(worldCard.isStaticUnimplemented).toBe(false)
    expect(worldCard.world).toEqual(worldProjPayload)
    expect(worldCard.world?.radar?.data?.level).toBe(7)
    expect(worldCard.world?.radar?.data?.levelProgress).toEqual({ current: 29, max: 50 })
    expect(worldCard.world?.fleet?.data?.current?.[0]?.durability).toBeNull()
  })

  it('卡片偏好清洗剔除旧排除名、自动补齐完整 25 类卡片，并支持拖拽排序、步进调序与显隐切换', () => {
    expect(getCardPrefsStorageKey(42)).toBe('fkssj:evt-cards:v1:42')

    const sanitized = sanitizeCardPreferences({
      version: 1,
      order: ['工厂', '全部', '城战', '硅矿', '农田', '工厂', '   '],
      hidden: ['钻石统计', '全部', '未知旧卡', '竞技场'],
    })
    expect(sanitized.order).toHaveLength(25)
    expect(sanitized.order.slice(0, 2)).toEqual(['工厂', '农田'])
    expect(sanitized.hidden).toEqual(['钻石统计', '竞技场'])

    const dragged = reorderCardPreferences(sanitized, '世界', '工厂')
    expect(dragged.order.slice(0, 3)).toEqual(['世界', '工厂', '农田'])

    const moved = moveCardPreferenceStep(dragged, 0, 1)
    expect(moved.order.slice(0, 3)).toEqual(['工厂', '世界', '农田'])

    const toggled = toggleCardVisibility(moved, '钻石统计', true)
    expect(toggled.hidden).toEqual(['竞技场'])
  })

  it('evt-state 归约器支持同 epoch 无变化保持、chatCursor 轻量增量 upsert 合并与跨 epoch 自动清空重建', () => {
    const initPayload: EvtStatePayload = {
      success: true,
      protocol: 2,
      revision: 10,
      epoch: 'ep-100',
      online: true,
      limited: false,
      stale: false,
      runStatus: 'running',
      updatedAt: 1_000_000,
      unchanged: false,
      modules: {
        工厂: { layout: { headerStats: [{ label: '在产', value: 5 }] } },
        聊天: {
          layout: {
            chat: {
              cursor: 'chat:ep-100:2',
              reset: true,
              unchanged: false,
              messages: [
                {
                  id: 'm1',
                  channel: 'world',
                  text: '第一条世界消息',
                  timestamp: 999_000,
                  sender: { nickname: '舰长A' },
                },
                {
                  id: 'm2',
                  channel: 'guild',
                  text: '第一条联盟消息',
                  timestamp: 1_000_000,
                  sender: { nickname: '盟主B' },
                },
              ],
              order: ['m1', 'm2'],
              peers: [{ id: 'p1', nickname: '副盟主' }],
            },
          },
        },
      },
    }

    const s1 = applyEvtStateUpdate(createEmptyRuntimeProjectionState(), initPayload)
    expect(s1.revision).toBe(10)
    expect(s1.chat.cursor).toBe('chat:ep-100:2')
    expect(s1.chat.messages.map((m) => m.id)).toEqual(['m1', 'm2'])

    // 1. unchanged=true -> 完整保留工厂与聊天状态
    const s2 = applyEvtStateUpdate(s1, {
      ...initPayload,
      unchanged: true,
      modules: {},
    })
    expect(s2.modules['工厂']).toEqual(s1.modules['工厂'])
    expect(s2.chat.messages).toHaveLength(2)

    // 2. 仅聊天变化：轻量 chatCursor 增量 upsert -> 不影响工厂等其余模块，精确合并追加新消息
    const s3 = applyEvtStateUpdate(s2, {
      ...initPayload,
      unchanged: false,
      modules: {
        聊天: {
          layout: {
            chat: {
              cursor: 'chat:ep-100:3',
              reset: false,
              unchanged: false,
              upsert: [
                {
                  id: 'm3',
                  channel: 'private',
                  peerId: 'p1',
                  text: '新增私聊增量消息',
                  timestamp: 1_005_000,
                  sender: { nickname: '副盟主' },
                },
              ],
              order: ['m1', 'm2', 'm3'],
              peers: [{ id: 'p1', nickname: '副盟主' }],
            },
          },
        },
      },
    })
    expect(s3.modules['工厂']).toEqual(s1.modules['工厂'])
    expect(s3.chat.cursor).toBe('chat:ep-100:3')
    expect(s3.chat.messages.map((m) => m.id)).toEqual(['m1', 'm2', 'm3'])

    // 3. 跨 epoch 切换 -> 清空旧 epoch 的工厂快照与旧聊天记录
    const s4 = applyEvtStateUpdate(s3, {
      ...initPayload,
      epoch: 'ep-200',
      revision: 1,
      modules: {},
    })
    expect(s4.epoch).toBe('ep-200')
    expect(s4.modules['工厂']).toBeUndefined()
    expect(s4.chat.messages).toEqual([])
    expect(s4.chat.cursor).toBeNull()
  })

  it('事件流支持游标回翻、离开顶端阅读时新事件进入顶部待读缓冲区，且收到 410 Gone 自动剥离游标重拉最新页', async () => {
    expect(normalizeModuleCategory('兑换码领取')).toBe('福利')
    expect(normalizeModuleCategory('英雄经验副本')).toBe('试炼副本')
    expect(normalizeModuleCategory('主线闯关')).toBe('闯关')
    expect(normalizeModuleCategory('不差钱商人')).toBe('活动')

    const headResp: EvtHistoryResponse = {
      success: true,
      protocol: 2,
      epoch: 'ep-1',
      events: [
        { id: 'e3', ts: 3000, module: '工厂', status: 'success', title: '事件3', desc: '' },
        { id: 'e2', ts: 2000, module: '农田', status: 'success', title: '事件2', desc: '' },
      ],
      nextCursor: 'v2:ep-1:2000:2',
      liveCursor: 'v2:ep-1:3000:3',
      hasMore: true,
      availableFrom: 1000,
      modules: [
        { module: '工厂', count: 1 },
        { module: '农田', count: 1 },
      ],
    }

    let stream = applyInitialOrResetHistoryPage(createInitialEventStreamState(), headResp, null)
    expect(stream.events.map((e) => e.id)).toEqual(['e3', 'e2'])

    // 向下滚动游标回翻 older
    stream = applyOlderHistoryPage(stream, {
      ...headResp,
      events: [{ id: 'e1', ts: 1000, module: '福利', status: 'info', title: '事件1', desc: '' }],
      nextCursor: 'v2:ep-1:1000:1',
      hasMore: false,
    })
    expect(stream.events.map((e) => e.id)).toEqual(['e3', 'e2', 'e1'])
    expect(stream.hasMore).toBe(false)

    // 用户离开顶端查阅旧记录（isAtTop = false）时，新到达事件进入顶部缓冲区而不打断当前列表
    stream = applyNewerHistoryPage(
      stream,
      {
        ...headResp,
        events: [
          { id: 'e5', ts: 5000, module: '世界', status: 'info', title: '新事件5', desc: '' },
          { id: 'e4', ts: 4000, module: '工厂', status: 'success', title: '新事件4', desc: '' },
        ],
        nextCursor: 'v2:ep-1:5000:5',
        liveCursor: 'v2:ep-1:5000:5',
      },
      false
    )
    expect(stream.events.map((e) => e.id)).toEqual(['e3', 'e2', 'e1'])
    expect(stream.bufferedEvents.map((e) => e.id)).toEqual(['e5', 'e4'])
    expect(formatBufferedEventsBannerText(stream.bufferedEvents.length)).toBe(
      '有 2 条新事件，点击查看'
    )

    // 点击顶部缓冲提示条：合并到顶端并清空缓冲区
    stream = flushBufferedEventsToTop(stream)
    expect(stream.bufferedEvents).toHaveLength(0)
    expect(stream.events.map((e) => e.id)).toEqual(['e5', 'e4', 'e3', 'e2', 'e1'])

    // 验证收到 HTTP 410 Gone 时自动剥离过期游标并重拉最新头页
    const requestedUrls: string[] = []
    const fakeFetch: typeof fetch = (async (input: RequestInfo | URL) => {
      const url = String(input)
      requestedUrls.push(url)
      if (url.includes('cursor=v2%3Astale-ep%3A1000%3A1')) {
        return new Response(JSON.stringify({ detail: '事件游标所属 epoch 已失效' }), {
          status: 410,
          headers: { 'Content-Type': 'application/json' },
        })
      }
      return new Response(
        JSON.stringify({
          code: 200,
          success: true,
          data: headResp,
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    }) as typeof fetch

    const api = createRuntimeLogsApi(fakeFetch)
    await expect(
      api.getEvtHistory({ id: 9, direction: 'older', cursor: 'v2:stale-ep:1000:1' })
    ).rejects.toBeInstanceOf(CursorExpiredError)

    const fallbackResult = await fetchEvtHistoryWithGoneFallback(api, {
      id: 9,
      direction: 'older',
      cursor: 'v2:stale-ep:1000:1',
      module: '工厂',
    })
    expect(fallbackResult.resetByGone).toBe(true)
    expect(fallbackResult.response.epoch).toBe('ep-1')
    expect(requestedUrls.slice(-2)).toEqual([
      '/api/game-accounts/evt-history?id=9&direction=older&limit=200&cursor=v2%3Astale-ep%3A1000%3A1&module=%E5%B7%A5%E5%8E%82',
      '/api/game-accounts/evt-history?id=9&direction=older&limit=200&module=%E5%B7%A5%E5%8E%82',
    ])
  })

  it('离线/停机状态展示保留横幅且倒计时仍按当前时钟实时递减，60秒可见性感知轮询在后台暂停、切回立即刷新', async () => {
    expect(LOG_POLL_INTERVAL_MS).toBe(60_000)

    const targetEndMs = 2_000_000
    const snapAtMs = 1_900_000 // 快照同步时刻剩余 100s (01:40)
    const browserNowMs = 1_960_000 // 浏览器墙钟已过 60s，剩余 40s (00:40)

    const liveCd = formatCountdownOrFrozen({
      targetMs: targetEndMs,
      nowMs: browserNowMs,
      snapshotUpdatedAtMs: snapAtMs,
      online: true,
      runStatus: 'running',
    })
    expect(liveCd.frozen).toBe(false)
    expect(liveCd.remainingSeconds).toBe(40)
    expect(liveCd.text).toBe('00:40')

    // 停机/离线/暂停/休息状态下倒计时均不冻结，继续按当前墙钟实时递减
    for (const [online, runStatus] of [
      [false, 'stopped'],
      [false, 'offline'],
      [false, 'error'],
      [true, 'paused'],
      [true, 'resting'],
    ] as const) {
      const cd = formatCountdownOrFrozen({
        targetMs: targetEndMs,
        nowMs: browserNowMs,
        snapshotUpdatedAtMs: snapAtMs,
        online,
        runStatus,
      })
      expect(cd.frozen).toBe(false)
      expect(cd.remainingSeconds).toBe(40)
      expect(cd.text).toBe('00:40')
    }

    const offlineBanner = deriveOfflineBannerState({
      nickname: '深海一号',
      isStarted: false,
      online: false,
      runStatus: 'stopped',
      updatedAt: snapAtMs,
    })
    expect(offlineBanner.visible).toBe(true)
    expect(offlineBanner.kind).toBe('offline')

    // 60 秒可见性感知轮询器：后台暂停，切回前台立即触发一次双路刷新
    let hidden = false
    let tickCalls = 0
    let scheduledCallback: (() => void) | null = null

    const poller = createVisibilityAwarePoller({
      intervalMs: LOG_POLL_INTERVAL_MS,
      isHidden: () => hidden,
      onPoll: async () => {
        tickCalls += 1
      },
      setTimer: ((fn: () => void) => {
        scheduledCallback = fn
        return 1 as unknown as ReturnType<typeof setTimeout>
      }) as typeof setTimeout,
      clearTimer: (() => {
        scheduledCallback = null
      }) as typeof clearTimeout,
    })

    poller.start()
    expect(scheduledCallback).not.toBeNull()

    // 页签切入后台：定时器触发时跳过网络轮询
    hidden = true
    await poller.triggerScheduledTickForTest()
    expect(tickCalls).toBe(0)

    // 页签切回前台：立即触发一次刷新
    hidden = false
    await poller.handleVisibilityChange()
    expect(tickCalls).toBe(1)
    poller.stop()
  })
})

interface RenderNode {
  tag: string
  text: string
  props: Record<string, unknown>
  children: RenderNode[]
  parent: RenderNode | null
}

function createMemoryNode(tag: string, text = ''): RenderNode {
  return { tag, text, props: {}, children: [], parent: null }
}

function removeMemoryNode(node: RenderNode): void {
  if (!node.parent) return
  const idx = node.parent.children.indexOf(node)
  if (idx >= 0) node.parent.children.splice(idx, 1)
  node.parent = null
}

const memoryRenderer = createRenderer<RenderNode, RenderNode>({
  createElement: (tag) => createMemoryNode(tag),
  createText: (text) => createMemoryNode('#text', text),
  createComment: () => createMemoryNode('#comment'),
  setText: (node, text) => {
    node.text = text
  },
  setElementText: (node, text) => {
    node.text = text
    node.children = []
  },
  patchProp: (node, key, _, value) => {
    node.props[key] = value
  },
  insert: (node, parent, anchor) => {
    removeMemoryNode(node)
    const index = anchor ? parent.children.indexOf(anchor) : parent.children.length
    parent.children.splice(index, 0, node)
    node.parent = parent
  },
  remove: removeMemoryNode,
  parentNode: (node) => node.parent,
  nextSibling: (node) => node.parent?.children[node.parent.children.indexOf(node) + 1] ?? null,
})

function collectNodes(node: RenderNode): RenderNode[] {
  return [node, ...node.children.flatMap(collectNodes)]
}

function collectText(node: RenderNode): string {
  return collectNodes(node)
    .map((item) => item.text)
    .join('')
    .trim()
}

function registerAntStubs(app: App<RenderNode>): void {
  app.component('a-tag', (props: Record<string, unknown>, { slots }) =>
    h('span', { class: 'a-tag-stub', color: props.color }, slots.default?.())
  )
  app.component('a-alert', (props: Record<string, unknown>) =>
    h('div', {
      class: 'a-alert-stub',
      message: props.message,
      description: props.description,
    })
  )
  app.component('a-button', (props: Record<string, unknown>, { slots }) =>
    h('button', { class: 'a-button-stub', onClick: props.onClick }, slots.default?.())
  )
  for (const name of ['drawer', 'spin', 'checkbox']) {
    app.component(`a-${name}`, (_, { slots }) => h('div', slots.default?.()))
  }
  for (const name of ['select', 'modal', 'input', 'switch']) {
    app.component(`a-${name}`, () => null)
  }
}

function makeProjectedCard(overrides: Partial<ProjectedModuleCard> = {}): ProjectedModuleCard {
  return {
    module: '工厂',
    shortLabel: '工厂',
    capability: 'connected',
    badgeText: '已实现',
    isStaticUnimplemented: false,
    userHidden: false,
    standaloneActive: true,
    standaloneNote: '',
    updatedAt: 30_000,
    latest: null,
    layout: null,
    world: null,
    chat: null,
    ...overrides,
  }
}

function makeGraceRole(overrides: Partial<RoleProfile> = {}): RoleProfile {
  return {
    id: 1,
    nickname: '深海开拓者',
    accountCode: 'local_01',
    channel: '微信小游戏',
    serverName: '110服',
    serverNo: '110',
    sortOrder: 0,
    isStarted: true,
    runStatus: 'running',
    isOnline: true,
    startupReadyAtMs: null,
    startupGraceWaiting: true,
    serverNowMs: 30_000,
    engineBinding: { engineType: 'wechat_vision' },
    configRevision: 1,
    roleCard: {
      level: 1,
      powerText: '--',
      diamondText: '--',
      goldText: '--',
      guildName: '未同步',
      arenaRank: '--',
      leagueRankText: '--',
      leagueScoreText: '--',
      leagueDanText: '--',
      cargoRemainingText: '--',
      worldBossText: '--',
      guildAidTimes: 0,
      guildOrderTimes: 0,
      season: '110服',
      seasonRemainingText: '--',
      chipMineText: '--',
      updatedAtText: '--',
    },
    ...overrides,
  }
}

describe('LogModuleCard 与 LogDrawer 撤手顺延态透传', () => {
  let mounted: App<RenderNode> | undefined

  afterEach(() => {
    mounted?.unmount()
    mounted = undefined
    vi.restoreAllMocks()
  })

  it('LogModuleCard 默认 startupGraceWaiting=false 显示在线同步，传入 true 时渲染等待撤手标签', () => {
    const baseProps = {
      card: makeProjectedCard(),
      nowMs: 30_000,
      snapshotUpdatedAtMs: 30_000,
      online: true,
      runStatus: 'running',
      startupSeconds: null,
      yieldReason: null,
      moduleEvents: [],
      moduleEventCount: 0,
    }

    const defaultRoot = createMemoryNode('root')
    const defaultApp = memoryRenderer.createApp({
      render: () => h(LogModuleCard, baseProps),
    })
    registerAntStubs(defaultApp)
    defaultApp.mount(defaultRoot)
    mounted = defaultApp
    const defaultTag = collectNodes(defaultRoot).find((n) => n.props.class === 'a-tag-stub')
    expect(defaultTag).toBeDefined()
    expect(collectText(defaultTag!)).toBe('在线同步')
    defaultApp.unmount()

    const graceRoot = createMemoryNode('root')
    const graceApp = memoryRenderer.createApp({
      render: () => h(LogModuleCard, { ...baseProps, startupGraceWaiting: true }),
    })
    registerAntStubs(graceApp)
    graceApp.mount(graceRoot)
    mounted = graceApp
    const graceTag = collectNodes(graceRoot).find((n) => n.props.class === 'a-tag-stub')
    expect(graceTag).toBeDefined()
    expect(collectText(graceTag!)).toBe('启动缓冲 · 等待撤手')
  })

  it('LogDrawer 处于撤手顺延期时与横幅数据源一致，每张已实现模块卡片均显示等待撤手标签', async () => {
    const evtState: EvtStatePayload = {
      success: true,
      protocol: 2,
      revision: 4,
      epoch: 'vision-1',
      online: true,
      limited: false,
      stale: false,
      runStatus: 'running',
      updatedAt: 30_000,
      unchanged: false,
      engineType: 'wechat_vision',
      capabilities: { 工厂: 'connected', 资源: 'connected' },
      modules: {},
      startupReadyAtMs: null,
      startupGraceWaiting: true,
      serverNowMs: 30_000,
      yieldReason: null,
      yieldSource: null,
      yieldForegroundApp: null,
    }
    const emptyHistory: EvtHistoryResponse = {
      success: true,
      protocol: 2,
      epoch: 'vision-1',
      events: [],
      nextCursor: null,
      liveCursor: null,
      hasMore: false,
      availableFrom: 0,
      modules: [],
    }
    vi.spyOn(runtimeLogsApi, 'getEvtState').mockResolvedValue(evtState)
    vi.spyOn(runtimeLogsApi, 'getEvtHistory').mockResolvedValue(emptyHistory)
    vi.spyOn(runtimeLogsApi, 'getCardPrefs').mockResolvedValue({
      version: 1,
      order: ['工厂', '资源'],
      hidden: [],
    })

    const role = makeGraceRole()
    const root = createMemoryNode('root')
    const app = memoryRenderer.createApp({
      render: () => h(LogDrawer, { open: true, roleId: role.id, roles: [role] }),
    })
    registerAntStubs(app)
    app.mount(root)
    mounted = app

    await new Promise((resolve) => setTimeout(resolve, 0))
    await nextTick()

    const bannerAlert = collectNodes(root).find(
      (n) => n.props.class === 'a-alert-stub' && String(n.props.message).includes('等待撤手')
    )
    expect(bannerAlert).toBeDefined()

    const tagLabels = collectNodes(root)
      .filter((n) => n.props.class === 'a-tag-stub')
      .map((n) => collectText(n))
    expect(tagLabels.filter((label) => label === '启动缓冲 · 等待撤手')).toHaveLength(2)
    expect(tagLabels).not.toContain('在线同步')
  })
})

function makeRunningSchedulerSnapshot(
  overrides: Partial<SchedulerSnapshotPayload> = {}
): SchedulerSnapshotPayload {
  return {
    queueState: 'draining',
    runningTaskId: 'island.factory:produce',
    runningDisplayName: '生产建筑排产',
    nextWakeAtMs: null,
    nextWakeKind: null,
    moduleDemandTable: [],
    tasks: [
      {
        taskId: 'island.factory:produce',
        groupId: 'island.factory',
        displayName: '生产建筑排产',
        state: 'running',
        reason: '',
        configuredTier: 'P1',
        effectiveTier: 'P1',
        waitSummary: '',
        wakeAtMs: null,
        canPause: true,
        canClearDegraded: false,
      },
    ],
    bootstrapTasks: [],
    ...overrides,
  }
}

function makeWaveItem(overrides: Partial<WaveLogItem> = {}): WaveLogItem {
  return {
    waveId: 'vision-2:w1',
    seq: 1,
    epoch: 'vision-2',
    waveNo: 1,
    wakeKind: 'cold_start',
    status: 'running',
    startedAt: 30_000,
    endedAt: null,
    updatedAt: 32_000,
    activeDurationMs: 2_000,
    totalDurationMs: 2_000,
    waitDurationMs: 0,
    hudGateDurationMs: 0,
    roundsStarted: 1,
    yieldCount: 0,
    pauseCount: 0,
    reconnectCount: 0,
    hudGateRuns: 1,
    actionCount: 1,
    noopCount: 0,
    issueCount: 0,
    modules: ['工厂'],
    tasks: [
      {
        taskId: 'island.factory:produce',
        displayName: '生产建筑排产',
        module: '工厂',
        roundIndex: 1,
        startedAt: 30_000,
        endedAt: 32_000,
        durationMs: 2_000,
        outcomeStatus: 'completed',
        kind: 'action',
        title: '生产建筑排产完成',
        summary: '秒产 5 件',
      },
    ],
    issues: [],
    interrupts: [],
    ...overrides,
  }
}

function makeWaveLogsResp(waves: WaveLogItem[]): WaveLogsResponse {
  return {
    success: true,
    protocol: 2,
    epoch: 'vision-2',
    waves,
    nextCursor: waves.length > 0 ? 'w2:vision-2:30000:1' : null,
    liveCursor: waves.length > 0 ? 'w2:vision-2:30000:1' : null,
    hasMore: false,
    availableFrom: 30_000,
    summary: {
      totalWaves: waves.length,
      issueWaves: 0,
      runningWaves: waves.filter((w) => w.status === 'running').length,
      avgActiveDurationMs: 2_000,
    },
    modules: [{ module: '工厂', count: waves.length }],
  }
}

describe('LogDrawer watcher 防无限重载与按状态推进刷新波次日志', () => {
  let mounted: App<RenderNode> | undefined

  afterEach(() => {
    mounted?.unmount()
    mounted = undefined
    consoleStore.roles = []
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('打开抽屉挂载响应式 consoleStore.roles 时不会触发 watcher 无限重载，且相同调度摘要不替换角色对象引用', async () => {
    const scheduler = makeRunningSchedulerSnapshot()
    const role = makeGraceRole({
      id: 2,
      startupGraceWaiting: false,
      schedulerSummary: null,
    })
    consoleStore.roles = [role]

    const evtState: EvtStatePayload = {
      success: true,
      protocol: 2,
      revision: 5,
      epoch: 'vision-2',
      online: true,
      limited: false,
      stale: false,
      runStatus: 'running',
      updatedAt: 32_000,
      unchanged: false,
      engineType: 'wechat_vision',
      capabilities: { 工厂: 'connected', 农田: 'connected' },
      scheduler,
      modules: {},
      startupReadyAtMs: null,
      startupGraceWaiting: false,
      serverNowMs: 32_000,
      yieldReason: null,
      yieldSource: null,
      yieldForegroundApp: null,
    }
    const historyResp: EvtHistoryResponse = {
      success: true,
      protocol: 2,
      epoch: 'vision-2',
      events: [],
      nextCursor: 'v2:vision-2:32000:1',
      liveCursor: 'v2:vision-2:32000:1',
      hasMore: false,
      availableFrom: 30_000,
      modules: [],
    }
    const waveResp = makeWaveLogsResp([makeWaveItem()])

    let evtStateCalls = 0
    const getEvtStateSpy = vi.spyOn(runtimeLogsApi, 'getEvtState').mockImplementation(() => {
      evtStateCalls += 1
      // 防回归死循环演变为 microtask 饥饿卡死测试：超过 5 次即挂起，让断言明确报出调用次数 > 1
      if (evtStateCalls > 5) {
        return new Promise<EvtStatePayload>(() => {})
      }
      return Promise.resolve(evtState)
    })
    const getWaveLogsSpy = vi.spyOn(runtimeLogsApi, 'getWaveLogs').mockResolvedValue(waveResp)
    const getEvtHistorySpy = vi.spyOn(runtimeLogsApi, 'getEvtHistory').mockResolvedValue(historyResp)
    vi.spyOn(runtimeLogsApi, 'getCardPrefs').mockResolvedValue({
      version: 1,
      order: ['工厂', '农田'],
      hidden: [],
    })

    const root = createMemoryNode('root')
    const app = memoryRenderer.createApp({
      render: () => h(LogDrawer, { open: true, roleId: 2, roles: consoleStore.roles }),
    })
    registerAntStubs(app)
    app.mount(root)
    mounted = app

    // 等待多轮 microtask + macrotask，若存在单 getter 数组 watcher 死循环会在毫秒级连发多次重载
    for (let i = 0; i < 6; i += 1) {
      await nextTick()
      await new Promise((resolve) => setTimeout(resolve, 10))
    }

    expect(getEvtStateSpy).toHaveBeenCalledTimes(1)
    expect(getWaveLogsSpy).toHaveBeenCalledTimes(1)
    expect(getEvtHistorySpy).toHaveBeenCalledTimes(1)
    expect(collectText(root)).toContain('第 1 波')
    expect(collectText(root)).toContain('生产建筑排产')

    // 相同 scheduler 摘要再次同步时，不构造新对象替换 consoleStore.roles[0]
    const roleRefAfterInit = consoleStore.roles[0]
    syncRoleSchedulerSummary(2, makeRunningSchedulerSnapshot())
    expect(consoleStore.roles[0]).toBe(roleRefAfterInit)
  })

  it('后续轮询 unchanged=true 时不冗余拉波次日志；revision 推进时原地刷新波次；手动刷新强制拉取波次', async () => {
    vi.useFakeTimers()

    const scheduler = makeRunningSchedulerSnapshot()
    const role = makeGraceRole({
      id: 2,
      startupGraceWaiting: false,
      schedulerSummary: null,
    })
    consoleStore.roles = [role]

    const baseEvtState: EvtStatePayload = {
      success: true,
      protocol: 2,
      revision: 5,
      epoch: 'vision-2',
      online: true,
      limited: false,
      stale: false,
      runStatus: 'running',
      updatedAt: 32_000,
      unchanged: false,
      engineType: 'wechat_vision',
      capabilities: { 工厂: 'connected', 农田: 'connected' },
      scheduler,
      modules: {},
      startupReadyAtMs: null,
      startupGraceWaiting: false,
      serverNowMs: 32_000,
      yieldReason: null,
      yieldSource: null,
      yieldForegroundApp: null,
    }
    const historyResp: EvtHistoryResponse = {
      success: true,
      protocol: 2,
      epoch: 'vision-2',
      events: [],
      nextCursor: 'v2:vision-2:32000:1',
      liveCursor: 'v2:vision-2:32000:1',
      hasMore: false,
      availableFrom: 30_000,
      modules: [],
    }
    const waveV1 = makeWaveItem()
    const waveV2 = makeWaveItem({
      updatedAt: 36_000,
      activeDurationMs: 6_000,
      totalDurationMs: 6_000,
      actionCount: 2,
      modules: ['工厂', '农田'],
      tasks: [
        ...waveV1.tasks,
        {
          taskId: 'island.farm:replant',
          displayName: '农田补种',
          module: '农田',
          roundIndex: 1,
          startedAt: 33_000,
          endedAt: 36_000,
          durationMs: 3_000,
          outcomeStatus: 'completed',
          kind: 'action',
          title: '农田补种完成',
          summary: '播种小麦 6 块',
        },
      ],
    })

    const getEvtStateSpy = vi
      .spyOn(runtimeLogsApi, 'getEvtState')
      .mockResolvedValueOnce(baseEvtState)
      .mockResolvedValueOnce({ ...baseEvtState, revision: 5, unchanged: true, modules: {} })
      .mockResolvedValueOnce({
        ...baseEvtState,
        revision: 6,
        unchanged: false,
        updatedAt: 36_000,
        serverNowMs: 36_000,
      })
      .mockResolvedValueOnce({ ...baseEvtState, revision: 6, unchanged: true, modules: {} })

    const getWaveLogsSpy = vi
      .spyOn(runtimeLogsApi, 'getWaveLogs')
      .mockResolvedValueOnce(makeWaveLogsResp([waveV1]))
      .mockResolvedValueOnce(makeWaveLogsResp([waveV2]))
      .mockResolvedValueOnce(makeWaveLogsResp([waveV2]))

    const getEvtHistorySpy = vi.spyOn(runtimeLogsApi, 'getEvtHistory').mockResolvedValue(historyResp)
    vi.spyOn(runtimeLogsApi, 'getCardPrefs').mockResolvedValue({
      version: 1,
      order: ['工厂', '农田'],
      hidden: [],
    })

    const root = createMemoryNode('root')
    const app = memoryRenderer.createApp({
      render: () => h(LogDrawer, { open: true, roleId: 2, roles: consoleStore.roles }),
    })
    registerAntStubs(app)
    app.mount(root)
    mounted = app

    // 1. 初始加载完成后：各调用 1 次，展示初始波次
    await vi.advanceTimersByTimeAsync(0)
    await nextTick()
    expect(getEvtStateSpy).toHaveBeenCalledTimes(1)
    expect(getWaveLogsSpy).toHaveBeenCalledTimes(1)
    expect(getEvtHistorySpy).toHaveBeenCalledTimes(1)
    expect(collectText(root)).toContain('第 1 波')

    // 2. 下一轮自动轮询返回 unchanged=true：不冗余请求 getWaveLogs 与 getEvtHistory
    await vi.advanceTimersByTimeAsync(LOG_POLL_FAST_INTERVAL_MS)
    await nextTick()
    expect(getEvtStateSpy).toHaveBeenCalledTimes(2)
    expect(getWaveLogsSpy).toHaveBeenCalledTimes(1)
    expect(getEvtHistorySpy).toHaveBeenCalledTimes(1)
    expect(collectText(root)).toContain('第 1 波')

    // 3. 下一轮自动轮询 revision 推进（unchanged=false，模块完成）：触发 1 次 getWaveLogs 原地刷新且不把波次数清零
    await vi.advanceTimersByTimeAsync(LOG_POLL_FAST_INTERVAL_MS)
    await nextTick()
    expect(getEvtStateSpy).toHaveBeenCalledTimes(3)
    expect(getWaveLogsSpy).toHaveBeenCalledTimes(2)
    expect(getEvtHistorySpy).toHaveBeenCalledTimes(2)
    expect(collectText(root)).toContain('第 1 波')
    expect(collectText(root)).toContain('农田补种')

    // 4. 点击「立即刷新」按钮：即使 evt-state 返回 unchanged=true，仍强制拉取一次波次日志
    const refreshBtn = collectNodes(root).find(
      (node) => node.props.class === 'a-button-stub' && collectText(node) === '立即刷新'
    )
    expect(refreshBtn).toBeDefined()
    const onClick = refreshBtn!.props.onClick as (() => Promise<void> | void) | undefined
    expect(typeof onClick).toBe('function')
    await onClick!()
    await nextTick()
    expect(getEvtStateSpy).toHaveBeenCalledTimes(4)
    expect(getWaveLogsSpy).toHaveBeenCalledTimes(3)
  })
})
