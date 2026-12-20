import { createRenderer, h, nextTick, type App } from 'vue'
import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  CursorExpiredError,
  createRuntimeLogsApi,
  fetchWaveLogsWithGoneFallback,
  runtimeLogsApi,
} from '../api/runtimeLogsApi'
import LogDrawer from '../components/logs/LogDrawer.vue'
import WaveLogPanel from '../components/logs/WaveLogPanel.vue'
import {
  applyInitialOrResetWavePage,
  applyRefreshedWaveHeadPage,
  createInitialWaveStreamState,
  flushBufferedWavesToTop,
  formatDetailGroupInline,
  formatDurationMs,
  formatWaveDiagnosticText,
  formatWaveStatusBadge,
  groupWaveByRounds,
  partitionWaveTasks,
  resolveWaveDisplayDurations,
} from '../engine/waveLogDomain'
import type { RoleProfile } from '../types/console'
import type { EvtHistoryResponse, EvtStatePayload, WaveLogItem, WaveLogsResponse } from '../types/logDrawer'

vi.mock('ant-design-vue', () => ({
  message: { error: vi.fn(), info: vi.fn(), success: vi.fn() },
}))

interface TestNode {
  kind: 'element' | 'text' | 'comment'
  tag?: string
  props: Record<string, any>
  text: string
  children: TestNode[]
  parent: TestNode | null
}

function createVNodeCollector() {
  const makeNode = (kind: TestNode['kind'], tag = '', text = ''): TestNode => ({
    kind,
    tag,
    props: {},
    text,
    children: [],
    parent: null,
  })
  const renderer = createRenderer<TestNode, TestNode>({
    patchProp(el, key, _prevValue, nextValue) {
      el.props[key] = nextValue
    },
    insert(child, parent, anchor) {
      child.parent = parent
      const idx = anchor ? parent.children.indexOf(anchor) : -1
      if (idx >= 0) parent.children.splice(idx, 0, child)
      else parent.children.push(child)
    },
    remove(child) {
      const parent = child.parent
      if (!parent) return
      const idx = parent.children.indexOf(child)
      if (idx >= 0) parent.children.splice(idx, 1)
      child.parent = null
    },
    createElement(type) {
      return makeNode('element', type)
    },
    createText(text) {
      return makeNode('text', '', text)
    },
    createComment(text) {
      return makeNode('comment', '', text)
    },
    setText(node, text) {
      node.text = text
    },
    setElementText(node, text) {
      node.children = text ? [makeNode('text', '', text)] : []
    },
    parentNode(node) {
      return node.parent
    },
    nextSibling(node) {
      if (!node.parent) return null
      const idx = node.parent.children.indexOf(node)
      return idx >= 0 ? node.parent.children[idx + 1] ?? null : null
    },
  })

  return {
    mount(renderComponent: () => ReturnType<typeof h>, configureApp?: (app: App) => void) {
      const root = makeNode('element', 'root')
      const app = renderer.createApp({ render: renderComponent })
      if (configureApp) configureApp(app)
      app.mount(root)
      return { root, app }
    },
  }
}

function collectText(node: TestNode): string {
  if (node.kind === 'text') return node.text
  if (node.kind === 'comment') return ''
  return node.children.map(collectText).join('')
}

function findElements(node: TestNode, predicate: (el: TestNode) => boolean): TestNode[] {
  const out: TestNode[] = []
  const visit = (cur: TestNode) => {
    if (cur.kind === 'element' && predicate(cur)) out.push(cur)
    for (const child of cur.children) visit(child)
  }
  visit(node)
  return out
}

function makeSampleWave(overrides: Partial<WaveLogItem> = {}): WaveLogItem {
  return {
    waveId: 'ep-1:w5',
    seq: 5,
    epoch: 'ep-1',
    waveNo: 5,
    wakeKind: 'regular',
    status: 'completed_with_issues',
    startedAt: 1_790_100_000_000,
    endedAt: 1_790_100_180_000,
    updatedAt: 1_790_100_180_000,
    activeDurationMs: 42_000,
    totalDurationMs: 180_000,
    waitDurationMs: 138_000,
    hudGateDurationMs: 1_500,
    roundsStarted: 2,
    yieldCount: 1,
    pauseCount: 0,
    reconnectCount: 0,
    hudGateRuns: 2,
    actionCount: 1,
    noopCount: 2,
    issueCount: 1,
    modules: ['工厂', '农田', '博物馆探宝'],
    tasks: [
      {
        taskId: 'island.factory:produce',
        displayName: '生产建筑排产',
        module: '工厂',
        roundIndex: 2,
        startedAt: 1_790_100_140_000,
        endedAt: 1_790_100_168_400,
        durationMs: 28_400,
        outcomeStatus: 'completed',
        kind: 'action',
        title: '生产建筑排产完成',
        summary: '原地连搓秒产 17 件 · 长耗时入队 4 槽',
        detailGroups: [
          {
            label: '秒产',
            items: [
              { name: '木板', count: 12 },
              { name: '绳子', count: 5 },
              { name: '布料', count: 4 },
              { name: '玻璃', count: 3 },
              { name: '铁钉', count: 2 },
              { name: '齿轮', count: 1 },
            ],
          },
        ],
      },
      {
        taskId: 'island.farm:replant',
        displayName: '农田补种',
        module: '农田',
        roundIndex: 2,
        startedAt: 1_790_100_168_400,
        endedAt: 1_790_100_170_200,
        durationMs: 1_800,
        outcomeStatus: 'completed',
        kind: 'noop',
        title: '农田补种检视无事',
        summary: '暂无成熟地块与空地',
      },
      {
        taskId: 'island.museum:explore',
        displayName: '博物馆探宝派遣',
        module: '博物馆探宝',
        roundIndex: 2,
        startedAt: 1_790_100_170_200,
        endedAt: 1_790_100_174_200,
        durationMs: 4_000,
        outcomeStatus: 'degraded',
        kind: 'issue',
        title: '博物馆探宝派遣局部降级',
        summary: '进场正交验真失败',
        errorReason: '进场正交验真失败',
        snapshotPath: 'snap_museum_1.png',
      },
      {
        taskId: 'welfare.daily:idle_chest',
        displayName: '挂机宝箱',
        module: '福利',
        roundIndex: 2,
        startedAt: 1_790_100_174_200,
        endedAt: 1_790_100_175_100,
        durationMs: 900,
        outcomeStatus: 'waiting_schedule',
        kind: 'noop',
        title: '挂机宝箱检视无事',
        summary: '距离下次领取还有 2 小时',
      },
    ],
    issues: [
      {
        ts: 1_790_100_174_200,
        severity: 'warning',
        category: 'task_degraded',
        module: '博物馆探宝',
        taskId: 'island.museum:explore',
        title: '任务「博物馆探宝派遣」局部降级',
        detail: '进场正交验真失败',
        faultCode: 'TASK_RECOVERABLE_DEGRADED',
        snapshotPath: 'snap_museum_1.png',
        roundIndex: 2,
      },
    ],
    interrupts: [
      {
        ts: 1_790_100_139_000,
        kind: 'yield',
        stage: 'round_execution',
        reason: '检测到键鼠活动',
        waitDurationMs: 138_000,
        roundIndex: 1,
        interruptedTaskName: '生产建筑排产',
      },
    ],
    nextState: 'cooling',
    nextWakeAt: 1_790_100_600_000,
    nextWakeKind: 'regular',
    ...overrides,
  }
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe('波次执行日志纯领域逻辑与 API 契约 (waveLogDomain)', () => {
  it('formatDurationMs 精确格式化毫秒、秒与分秒', () => {
    expect(formatDurationMs(0)).toBe('0秒')
    expect(formatDurationMs(40)).toBe('<0.1秒')
    expect(formatDurationMs(1_800)).toBe('1.8秒')
    expect(formatDurationMs(28_400)).toBe('28.4秒')
    expect(formatDurationMs(83_000)).toBe('1分23秒')
    expect(formatDurationMs(3_900_000)).toBe('1小时5分')
  })

  it('applyRefreshedWaveHeadPage 原地更新执行中波次，并按顶端位置决定插入或缓冲新波次', () => {
    const runningW5 = makeSampleWave({
      waveId: 'ep-1:w5',
      waveNo: 5,
      status: 'running',
      endedAt: null,
      updatedAt: 1_790_100_010_000,
      actionCount: 0,
      tasks: [],
    })
    const initialResp: WaveLogsResponse = {
      success: true,
      protocol: 2,
      epoch: 'ep-1',
      waves: [runningW5],
      nextCursor: 'w2:ep-1:1790100000000:5',
      liveCursor: 'w2:ep-1:1790100000000:5',
      hasMore: false,
      availableFrom: runningW5.startedAt,
      summary: { totalWaves: 1, issueWaves: 0, runningWaves: 1, avgActiveDurationMs: 0 },
      modules: [],
    }
    const state1 = applyInitialOrResetWavePage(createInitialWaveStreamState(), initialResp, null, false)
    expect(state1.waves[0].status).toBe('running')

    const finishedW5 = makeSampleWave({ waveId: 'ep-1:w5', status: 'completed_with_issues' })
    const newW6 = makeSampleWave({
      waveId: 'ep-1:w6',
      seq: 6,
      waveNo: 6,
      status: 'completed',
      startedAt: 1_790_100_600_000,
      endedAt: 1_790_100_612_000,
      updatedAt: 1_790_100_612_000,
      issues: [],
      issueCount: 0,
    })
    const refreshedResp: WaveLogsResponse = {
      ...initialResp,
      waves: [newW6, finishedW5],
      liveCursor: 'w2:ep-1:1790100600000:6',
      summary: { totalWaves: 2, issueWaves: 1, runningWaves: 0, avgActiveDurationMs: 27_000 },
    }

    // 用户离开顶端：w5 原地更新为完成态，全新 w6 暂存至 bufferedWaves
    const stateScrolled = applyRefreshedWaveHeadPage(state1, refreshedResp, false)
    expect(stateScrolled.waves).toHaveLength(1)
    expect(stateScrolled.waves[0].status).toBe('completed_with_issues')
    expect(stateScrolled.bufferedWaves.map((w) => w.waveId)).toEqual(['ep-1:w6'])

    const flushed = flushBufferedWavesToTop(stateScrolled)
    expect(flushed.waves.map((w) => w.waveId)).toEqual(['ep-1:w6', 'ep-1:w5'])
    expect(flushed.bufferedWaves).toHaveLength(0)
  })

  it('partitionWaveTasks 与 resolveWaveDisplayDurations 区分实质动作、无事检视与含等待跨度', () => {
    const wave = makeSampleWave()
    const part = partitionWaveTasks(wave)
    expect(part.actionTasks).toHaveLength(1)
    expect(part.noopTasks).toHaveLength(2)
    expect(part.issueTasks).toHaveLength(1)
    expect(part.noopTotalDurationMs).toBe(2_700)

    const dur = resolveWaveDisplayDurations(wave, 1_790_100_200_000)
    expect(dur.activeMs).toBe(42_000)
    expect(dur.totalMs).toBe(180_000)
    expect(dur.showWaitSpan).toBe(true)
  })

  it('detailGroups 默认截断前 5 项、重开状态徽标为非告警 info，且复制诊断输出完整全量明细', () => {
    const wave = makeSampleWave()
    const grp = wave.tasks[0].detailGroups![0]
    const collapsed = formatDetailGroupInline(grp, false)
    expect(collapsed.truncated).toBe(true)
    expect(collapsed.text).toContain('木板×12')
    expect(collapsed.text).toContain('铁钉×2')
    expect(collapsed.text).not.toContain('齿轮×1')
    expect(collapsed.text).toContain('等共 6 项')

    const expanded = formatDetailGroupInline(grp, true)
    expect(expanded.truncated).toBe(false)
    expect(expanded.text).toContain('齿轮×1')

    expect(formatWaveStatusBadge('restarted_completed').tone).toBe('info')

    const grouped = groupWaveByRounds(wave)
    expect(grouped.isMultiRound).toBe(true)
    expect(grouped.rounds).toHaveLength(2)
    expect(grouped.rounds[0].statusLabel).toBe('退让中断')
    expect(grouped.rounds[1].noopTasks).toHaveLength(2)

    const diag = formatWaveDiagnosticText(wave)
    expect(diag).toContain('第 5 波')
    expect(diag).toContain('实际执行 42秒')
    expect(diag).toContain('含等待总跨度 3分')
    expect(diag).toContain('齿轮×1')
    expect(diag).toContain('snap_museum_1.png')

    // PR #213 回归：轮间 pre_cycle 中断（roundIndex=1）留在第 1 轮后，不误置唤醒前；单轮诊断包含 issueTasks 与 gains/kv
    const round2PreCycleWave = makeSampleWave({
      interrupts: [
        {
          ts: 1_790_100_139_000,
          kind: 'yield',
          stage: 'pre_cycle',
          reason: '检测到键鼠活动',
          waitDurationMs: 60_000,
          roundIndex: 1,
        },
      ],
    })
    const g2 = groupWaveByRounds(round2PreCycleWave)
    expect(g2.preRoundInterrupts).toHaveLength(0)
    expect(g2.rounds[0].trailingInterrupts).toHaveLength(1)

    const singleWithIssue = makeSampleWave({
      roundsStarted: 1,
      interrupts: [],
      tasks: [
        {
          ...wave.tasks[0],
          roundIndex: 1,
          gains: [{ name: '金币', count: 500 }],
          kv: [{ label: '槽位', value: '4/4' }],
        },
        { ...wave.tasks[2], roundIndex: 1 },
      ],
    })
    const singleDiag = formatWaveDiagnosticText(singleWithIssue)
    expect(singleDiag).toContain('异常任务（1）')
    expect(singleDiag).toContain('+金币×500')
    expect(singleDiag).toContain('槽位:4/4')
  })

  it('fetchWaveLogsWithGoneFallback 遇到 410 Gone 时剥离失效游标自动重置头页', async () => {
    const calls: string[] = []
    const fakeFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      calls.push(url)
      if (url.includes('cursor=')) {
        return new Response(JSON.stringify({ detail: '波次游标已过期' }), {
          status: 410,
          headers: { 'Content-Type': 'application/json' },
        })
      }
      return new Response(
        JSON.stringify({
          code: 200,
          data: {
            success: true,
            protocol: 2,
            epoch: 'ep-new',
            waves: [],
            nextCursor: null,
            liveCursor: null,
            hasMore: false,
            availableFrom: null,
            summary: { totalWaves: 0, issueWaves: 0, runningWaves: 0, avgActiveDurationMs: 0 },
            modules: [],
          },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    }) as unknown as typeof fetch

    const api = createRuntimeLogsApi(fakeFetch)
    await expect(
      api.getWaveLogs({ id: 7, cursor: 'w2:old:100:1' })
    ).rejects.toBeInstanceOf(CursorExpiredError)

    const fallback = await fetchWaveLogsWithGoneFallback(api, {
      id: 7,
      cursor: 'w2:old:100:1',
      issuesOnly: true,
    })
    expect(fallback.resetByGone).toBe(true)
    expect(calls[calls.length - 1]).toContain('issuesOnly=true')
    expect(calls[calls.length - 1]).not.toContain('cursor=')
  })
})

describe('WaveLogPanel 与 LogDrawer 波次视图交互渲染', () => {
  it('WaveLogPanel 展示每波干了什么、执行与含等待耗时、问题与截图预览，并支持展开折叠的无事检视明细', async () => {
    const wave = makeSampleWave()
    const prevEpochWave = makeSampleWave({
      waveId: 'ep-0:w4',
      seq: 4,
      epoch: 'ep-0',
      waveNo: 4,
      status: 'completed',
      roundsStarted: 1,
      yieldCount: 0,
      waitDurationMs: 0,
      totalDurationMs: 12_000,
      activeDurationMs: 12_000,
      startedAt: 1_790_099_000_000,
      endedAt: 1_790_099_012_000,
      updatedAt: 1_790_099_012_000,
      issues: [],
      issueCount: 0,
      interrupts: [],
      tasks: [],
    })
    const waveStream = applyInitialOrResetWavePage(
      createInitialWaveStreamState(),
      {
        success: true,
        protocol: 2,
        epoch: 'ep-1',
        waves: [wave, prevEpochWave],
        nextCursor: null,
        liveCursor: 'w2:ep-1:1790100000000:5',
        hasMore: false,
        availableFrom: prevEpochWave.startedAt,
        summary: { totalWaves: 2, issueWaves: 1, runningWaves: 0, avgActiveDurationMs: 27_000 },
        modules: [{ module: '工厂', count: 1 }],
      },
      null,
      false
    )

    const onToggleIssues = vi.fn()
    const { mount } = createVNodeCollector()
    const { root, app } = mount(
      () =>
        h(WaveLogPanel, {
          waveStream,
          selectedCategory: '全部',
          accountId: 2,
          nowMs: 1_790_100_200_000,
          loadingInitial: false,
          loadingOlder: false,
          onToggleIssuesOnly: onToggleIssues,
        }),
      (a) => {
        a.component('AButton', {
          setup(_p: Record<string, unknown>, { slots, attrs }: { slots: Record<string, any>; attrs: Record<string, any> }) {
            return () => h('button', attrs, slots.default?.())
          },
        })
      }
    )

    await nextTick()
    const textBefore = collectText(root)
    expect(textBefore).toContain('第 5 波')
    expect(textBefore).toContain('执行 42秒')
    expect(textBefore).toContain('含等待 3分')
    expect(textBefore).toContain('第 1 轮')
    expect(textBefore).toContain('退让中断')
    expect(textBefore).toContain('第 2 轮')
    expect(textBefore).toContain('新会话启动')
    expect(textBefore).toContain('任务「博物馆探宝派遣」局部降级')
    expect(textBefore).toContain('人工退让 · 中断「生产建筑排产」 · 检测到键鼠活动')
    expect(textBefore).toContain('生产建筑排产')
    expect(textBefore).toContain('木板×12')
    expect(textBefore).toContain('等共 6 项')
    expect(textBefore).not.toContain('齿轮×1')
    expect(textBefore).toContain('本轮其余 2 项检视无事（共 2.7秒）')
    // 折叠态下不直接展开无事检视任务详情
    expect(textBefore).not.toContain('暂无成熟地块与空地')

    // 点击「展开全部」查看超出 5 项的明细
    const detailBtn = findElements(
      root,
      (el) => el.tag === 'button' && String(el.props.class || '').includes('wc-detail-toggle')
    )[0]
    expect(detailBtn).toBeDefined()
    detailBtn.props.onClick()
    await nextTick()
    expect(collectText(root)).toContain('齿轮×1')

    // 点击展开本轮无事检视明细
    const noopBtn = findElements(
      root,
      (el) => el.tag === 'button' && String(el.props.class || '').includes('wc-noop-toggle')
    )[0]
    expect(noopBtn).toBeDefined()
    noopBtn.props.onClick()
    await nextTick()

    const textAfterExpand = collectText(root)
    expect(textAfterExpand).toContain('暂无成熟地块与空地')
    expect(textAfterExpand).toContain('距离下次领取还有 2 小时')

    // 点击「查看脱敏现场截图」渲染带安全 URL 的 img
    const snapBtn = findElements(
      root,
      (el) => el.tag === 'button' && String(el.props.class || '').includes('wc-snapshot-toggle')
    )[0]
    expect(snapBtn).toBeDefined()
    snapBtn.props.onClick()
    await nextTick()
    const imgs = findElements(root, (el) => el.tag === 'img')
    expect(imgs).toHaveLength(1)
    expect(imgs[0].props.src).toBe('/api/runtime-artifacts/snapshots/2/snap_museum_1.png')

    // 点击「仅看有异常」触发事件
    const issuePill = findElements(
      root,
      (el) => el.tag === 'button' && collectText(el).includes('仅看有异常')
    )[0]
    expect(issuePill).toBeDefined()
    issuePill.props.onClick()
    expect(onToggleIssues).toHaveBeenCalledWith(true)

    app.unmount()
  })

  it('LogDrawer 右侧直接以波次视图替代旧扁平流水，并联动异常筛选与模块筛选', async () => {
    const role: RoleProfile = {
      id: 2,
      nickname: '测试船长',
      channel: 'wx',
      serverName: '1服',
      serverNo: '1',
      accountCode: 'acc-2',
      sortOrder: 1,
      isStarted: true,
      isOnline: true,
      runStatus: 'cooling',
      configRevision: 1,
      engineBinding: { engineType: 'wechat_vision' },
      roleCard: {
        level: 30,
        powerText: '100K',
        diamondText: '500',
        goldText: '10K',
        guildName: '海风',
        arenaRank: '--',
        leagueRankText: '--',
        leagueScoreText: '--',
        leagueDanText: '--',
        cargoRemainingText: '--',
        worldBossText: '--',
        guildAidTimes: 0,
        guildOrderTimes: 0,
        season: 'S1',
        seasonRemainingText: '--',
        chipMineText: '--',
        updatedAtText: '--',
      },
      schedulerSummary: null,
      updatedAt: 1_790_100_180_000,
    }
    const evtState: EvtStatePayload = {
      success: true,
      protocol: 2,
      revision: 1,
      epoch: 'ep-1',
      online: true,
      limited: false,
      stale: false,
      runStatus: 'cooling',
      updatedAt: 1_790_100_180_000,
      unchanged: false,
      engineType: 'wechat_vision',
      capabilities: { 工厂: 'connected', 农田: 'connected' },
      modules: {},
    }
    const emptyHistory: EvtHistoryResponse = {
      success: true,
      protocol: 2,
      epoch: 'ep-1',
      events: [],
      nextCursor: null,
      liveCursor: null,
      hasMore: false,
      availableFrom: null,
      modules: [],
    }
    const waveResp: WaveLogsResponse = {
      success: true,
      protocol: 2,
      epoch: 'ep-1',
      waves: [makeSampleWave()],
      nextCursor: null,
      liveCursor: 'w2:ep-1:1790100000000:5',
      hasMore: false,
      availableFrom: 1_790_100_000_000,
      summary: { totalWaves: 1, issueWaves: 1, runningWaves: 0, avgActiveDurationMs: 42_000 },
      modules: [{ module: '工厂', count: 1 }],
    }

    vi.spyOn(runtimeLogsApi, 'getEvtState').mockResolvedValue(evtState)
    vi.spyOn(runtimeLogsApi, 'getEvtHistory').mockResolvedValue(emptyHistory)
    const waveSpy = vi.spyOn(runtimeLogsApi, 'getWaveLogs').mockResolvedValue(waveResp)
    vi.spyOn(runtimeLogsApi, 'getCardPrefs').mockResolvedValue({
      version: 1,
      order: ['工厂', '农田'],
      hidden: [],
    })

    const { mount } = createVNodeCollector()
    const { root, app } = mount(
      () => h(LogDrawer, { open: true, roleId: 2, roles: [role] }),
      (a) => {
        for (const comp of ['ADrawer', 'ASelect', 'AButton', 'ACheckbox', 'AAlert', 'ASpin', 'ATag', 'AModal']) {
          a.component(comp, {
            setup(_p: Record<string, unknown>, { slots, attrs }: { slots: Record<string, any>; attrs: Record<string, any> }) {
              return () => h('div', attrs, slots.default?.())
            },
          })
        }
      }
    )

    await nextTick()
    await nextTick()
    await nextTick()

    const drawerText = collectText(root)
    expect(drawerText).toContain('波次执行日志（全模块）')
    expect(drawerText).toContain('第 5 波')
    expect(drawerText).not.toContain('事件历史流水')
    expect(waveSpy).toHaveBeenCalledWith(
      expect.objectContaining({ id: 2, direction: 'older', issuesOnly: false })
    )

    // 切换「仅看有异常」触发重新拉取
    const issueBtn = findElements(
      root,
      (el) => el.tag === 'button' && collectText(el).includes('仅看有异常')
    )[0]
    expect(issueBtn).toBeDefined()
    issueBtn.props.onClick()
    await nextTick()
    await nextTick()
    expect(waveSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({ id: 2, issuesOnly: true })
    )

    app.unmount()
  })
})
