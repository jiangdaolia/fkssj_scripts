import { describe, expect, it } from 'vitest'
import { createGameAccountsApi } from '../api/gameAccountsApi'
import { buildRuntimeSnapshotArtifactUrl } from '../api/runtimeLogsApi'
import { executeSerialBatchQueue, summarizeBatchQueueCounts } from '../engine/batchQueueDomain'
import {
  deriveCardStatusTag,
  deriveOfflineBannerState,
  formatCountdownOrFrozen,
  normalizeCardAlert,
} from '../engine/logDrawerDomain'
import { reconcileRolesWithPlayerRecords } from '../engine/roleLifecycleDomain'
import {
  canPauseRole,
  canResumeRole,
  createDeleteGuardState,
  deriveRoleStatusPresentation,
} from '../engine/roleProfileDomain'
import type { PlayerRecordItem, RoleProfile, RoleRunStatus } from '../types/console'

function makeRole(overrides: Partial<RoleProfile> = {}): RoleProfile {
  return {
    id: 1,
    nickname: '真机测试号',
    accountCode: 'local_01',
    channel: '微信小游戏',
    serverName: '201服',
    serverNo: '201',
    sortOrder: 10,
    isStarted: false,
    runStatus: 'stopped',
    isOnline: false,
    engineBinding: { engineType: 'wechat_vision', windowTitle: 'WeChat.app · 疯狂水世界' },
    configRevision: 1,
    roleCard: {
      level: 25,
      powerText: '120万',
      diamondText: '2000',
      goldText: '30万',
      guildName: '沧澜同盟',
      arenaRank: 20,
      leagueRankText: '88',
      leagueScoreText: '3200',
      leagueDanText: '钻石',
      cargoRemainingText: '剩余 1/3',
      worldBossText: '已挑战',
      guildAidTimes: 5,
      guildOrderTimes: 3,
      season: 'S1',
      seasonRemainingText: '运行中',
      chipMineText: 'WeChat.app',
      updatedAtText: '14:00:00',
    },
    ...overrides,
  }
}

describe('Ticket #32 前端五活跃子态、暂停/继续、409 批量隔离、layout.alert 与脱敏截图预览', () => {
  it('player_records 对账精准透传五活跃子态与 error，且状态展示与暂停/继续可用态完全一致', () => {
    const substates: RoleRunStatus[] = ['running', 'cooling', 'yielding', 'paused', 'resting']
    const roles = substates.map((st, idx) =>
      makeRole({
        id: idx + 1,
        nickname: `角色_${st}`,
        isStarted: true,
        isOnline: true,
        runStatus: 'running',
      })
    )
    roles.push(
      makeRole({
        id: 99,
        nickname: '熔断角色',
        isStarted: true,
        isOnline: true,
        runStatus: 'running',
      })
    )

    const records: PlayerRecordItem[] = [
      ...substates.map((st, idx) => ({
        id: idx + 1,
        isStarted: true,
        isOnline: true,
        status: st,
        runtime: { status: st, epoch: `real-${idx + 1}`, revision: 2 },
        record: { isOnline: true, roleCard: roles[idx].roleCard, roleEntities: null },
      })),
      {
        id: 99,
        isStarted: false,
        isOnline: false,
        status: 'error',
        runtime: { status: 'error', epoch: 'real-99', revision: 3 },
        record: { isOnline: false, roleCard: roles[5].roleCard, roleEntities: null },
      },
    ]

    const reconciled = reconcileRolesWithPlayerRecords(roles, records)
    expect(reconciled.map((r) => [r.id, r.runStatus, r.isStarted, r.isOnline])).toEqual([
      [1, 'running', true, true],
      [2, 'cooling', true, true],
      [3, 'yielding', true, true],
      [4, 'paused', true, true],
      [5, 'resting', true, true],
      [99, 'error', false, false],
    ])

    // 校验展示色点与中文状态文案
    expect(deriveRoleStatusPresentation(reconciled[1])).toMatchObject({
      dotClass: 'cooling',
      statusText: '轮间冷却中',
    })
    expect(deriveRoleStatusPresentation(reconciled[2])).toMatchObject({
      dotClass: 'yielding',
      statusText: '人工退让中',
    })
    expect(deriveRoleStatusPresentation(reconciled[3])).toMatchObject({
      dotClass: 'paused',
      statusText: '手动暂停中',
    })
    expect(deriveRoleStatusPresentation(reconciled[5])).toMatchObject({
      dotClass: 'error',
    })
    expect(deriveRoleStatusPresentation(reconciled[5]).statusText).toContain('熔断')

    // 暂停/继续按钮可用态：running/cooling/yielding/resting 可暂停；paused 可继续；error/stopped 均不可
    expect(canPauseRole(reconciled[0])).toBe(true)
    expect(canPauseRole(reconciled[1])).toBe(true)
    expect(canPauseRole(reconciled[2])).toBe(true)
    expect(canPauseRole(reconciled[3])).toBe(false)
    expect(canResumeRole(reconciled[3])).toBe(true)
    expect(canPauseRole(reconciled[4])).toBe(true)
    expect(canPauseRole(reconciled[5])).toBe(false)
    expect(canResumeRole(reconciled[5])).toBe(false)

    // 冷却 / 退让 / 暂停态均视为活跃托管，删除须 20s 保护；error 已停机无需倒计时
    expect(createDeleteGuardState(reconciled[1]).requiresCountdown).toBe(true)
    expect(createDeleteGuardState(reconciled[2]).requiresCountdown).toBe(true)
    expect(createDeleteGuardState(reconciled[3]).requiresCountdown).toBe(true)
    expect(createDeleteGuardState(reconciled[5]).requiresCountdown).toBe(false)
  })

  it('gameAccountsApi 正确编码 pause/resume 请求，且批量启动混合真实与模拟角色遇 409 仅标记第二个真实角色失败', async () => {
    const calls: string[] = []
    let activeRealRoleId: number | null = null

    const roles: RoleProfile[] = [
      makeRole({
        id: 1,
        nickname: '真机大号A',
        engineBinding: { engineType: 'wechat_vision' },
      }),
      makeRole({
        id: 2,
        nickname: '真机小号B',
        engineBinding: { engineType: 'wechat_vision' },
      }),
      makeRole({
        id: 3,
        nickname: '模拟伴随号C',
        engineBinding: { engineType: 'mock' },
      }),
    ]

    const fakeFetch: typeof fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      calls.push(`${method} ${url}`)

      const startMatch = url.match(/^\/api\/game-accounts\/(\d+)\/start$/)
      if (startMatch && method === 'POST') {
        const id = Number(startMatch[1])
        const target = roles.find((r) => r.id === id)!
        if (target.engineBinding.engineType === 'wechat_vision') {
          if (activeRealRoleId !== null && activeRealRoleId !== id) {
            return new Response(
              JSON.stringify({
                detail: '单机单微信窗口互斥：真实视觉引擎当前已被角色「真机大号A」(#1)占用，请先停止该角色后再启动。',
              }),
              { status: 409, headers: { 'Content-Type': 'application/json' } }
            )
          }
          activeRealRoleId = id
        }
        target.isStarted = true
        target.runStatus = 'running'
        return new Response(JSON.stringify({ code: 200, success: true, data: target }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        })
      }

      if (url === '/api/game-accounts/1/pause' && method === 'POST') {
        const updated = { ...roles[0], runStatus: 'paused' as const }
        return new Response(JSON.stringify({ code: 200, success: true, data: updated }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        })
      }

      if (url === '/api/game-accounts/1/resume' && method === 'POST') {
        const updated = { ...roles[0], runStatus: 'running' as const }
        return new Response(JSON.stringify({ code: 200, success: true, data: updated }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        })
      }

      return new Response(JSON.stringify({ detail: 'not found' }), {
        status: 404,
        headers: { 'Content-Type': 'application/json' },
      })
    }) as typeof fetch

    const api = createGameAccountsApi(fakeFetch)

    const batchState = await executeSerialBatchQueue({
      action: 'start',
      roles,
      executor: {
        getLatestRole: (id) => roles.find((r) => r.id === id),
        startRole: async (id) => api.startAccount(id),
        stopRole: async (id) => api.stopAccount(id),
      },
    })

    expect(summarizeBatchQueueCounts(batchState.items)).toEqual({
      total: 3,
      done: 3,
      pending: 0,
      running: 0,
      success: 2,
      skipped: 0,
      failed: 1,
      cancelled: 0,
    })
    expect(batchState.items.map((x) => [x.id, x.status])).toEqual([
      [1, 'success'],
      [2, 'failed'],
      [3, 'success'],
    ])
    expect(batchState.items[1].reason).toContain('单机单微信窗口互斥')
    expect(batchState.items[1].reason).toContain('真机大号A')

    const paused = await api.pauseAccount(1)
    expect(paused.runStatus).toBe('paused')
    const resumed = await api.resumeAccount(1)
    expect(resumed.runStatus).toBe('running')

    expect(calls).toEqual([
      'POST /api/game-accounts/1/start',
      'POST /api/game-accounts/2/start',
      'POST /api/game-accounts/3/start',
      'POST /api/game-accounts/1/pause',
      'POST /api/game-accounts/1/resume',
    ])
  })

  it('日志抽屉横幅、倒计时冻结、卡片状态标签、layout.alert 规范化与脱敏截图 URL 构造均符合契约', () => {
    // 1. 横幅状态覆盖 error / paused / yielding / cooling / resting / running
    const errBanner = deriveOfflineBannerState({
      nickname: '真机大号',
      isStarted: false,
      online: false,
      runStatus: 'error',
      updatedAt: 1_700_000_000_000,
    })
    expect(errBanner.visible).toBe(true)
    expect(errBanner.kind).toBe('error')
    expect(errBanner.title).toContain('安全熔断')

    const pausedBanner = deriveOfflineBannerState({
      nickname: '真机大号',
      isStarted: true,
      online: true,
      runStatus: 'paused',
      updatedAt: 1_700_000_000_000,
    })
    expect(pausedBanner.visible).toBe(true)
    expect(pausedBanner.kind).toBe('paused')
    expect(pausedBanner.title).toContain('手动暂停')

    const yieldingBanner = deriveOfflineBannerState({
      nickname: '真机大号',
      isStarted: true,
      online: true,
      runStatus: 'yielding',
      updatedAt: 1_700_000_000_000,
    })
    expect(yieldingBanner.visible).toBe(true)
    expect(yieldingBanner.kind).toBe('yielding')

    const coolingBanner = deriveOfflineBannerState({
      nickname: '真机大号',
      isStarted: true,
      online: true,
      runStatus: 'cooling',
      updatedAt: 1_700_000_000_000,
    })
    expect(coolingBanner.visible).toBe(true)
    expect(coolingBanner.kind).toBe('cooling')

    // 2. paused / resting / error 下倒计时均不冻结，始终按当前墙钟实时递减
    const pausedCd = formatCountdownOrFrozen({
      targetMs: 2_000_000,
      nowMs: 1_960_000,
      snapshotUpdatedAtMs: 1_900_000,
      online: true,
      runStatus: 'paused',
    })
    expect(pausedCd.frozen).toBe(false)
    expect(pausedCd.text).toBe('00:40')

    const errorCd = formatCountdownOrFrozen({
      targetMs: 2_000_000,
      nowMs: 1_960_000,
      snapshotUpdatedAtMs: 1_900_000,
      online: false,
      runStatus: 'error',
    })
    expect(errorCd.frozen).toBe(false)
    expect(errorCd.text).toBe('00:40')

    // 3. 卡片右上角状态标签覆盖全部子态
    expect(
      deriveCardStatusTag({ isStaticUnimplemented: false, online: false, runStatus: 'error' })
    ).toMatchObject({ label: '安全熔断', color: 'error' })
    expect(
      deriveCardStatusTag({ isStaticUnimplemented: false, online: true, runStatus: 'paused' })
    ).toMatchObject({ label: '手动暂停' })
    expect(
      deriveCardStatusTag({ isStaticUnimplemented: false, online: true, runStatus: 'yielding' })
    ).toMatchObject({ label: '人工退让' })
    expect(
      deriveCardStatusTag({ isStaticUnimplemented: false, online: true, runStatus: 'cooling' })
    ).toMatchObject({ label: '轮间冷却' })

    // 4. layout.alert 规范化（支持 warning/error/info/success，空白忽略）
    expect(
      normalizeCardAlert({ type: 'warning', message: '农田坐标偏移，本会话局部降级跳过' })
    ).toEqual({
      type: 'warning',
      message: '农田坐标偏移，本会话局部降级跳过',
    })
    expect(normalizeCardAlert({ type: 'unknown', message: ' 提示消息 ' })).toEqual({
      type: 'warning',
      message: '提示消息',
    })
    expect(normalizeCardAlert({ type: 'warning', message: '   ' })).toBeNull()
    expect(normalizeCardAlert(null)).toBeNull()

    // 5. meta.snapshotPath 截图预览链接构造与路径穿越防呆
    expect(buildRuntimeSnapshotArtifactUrl(12, '20261213-143000-unknown-modal.png')).toBe(
      '/api/runtime-artifacts/snapshots/12/20261213-143000-unknown-modal.png'
    )
    expect(buildRuntimeSnapshotArtifactUrl(12, 'snapshots/12/20261213-143000.webp')).toBe(
      '/api/runtime-artifacts/snapshots/12/20261213-143000.webp'
    )
    expect(
      buildRuntimeSnapshotArtifactUrl(12, '/api/runtime-artifacts/snapshots/12/fault_1.jpg')
    ).toBe('/api/runtime-artifacts/snapshots/12/fault_1.jpg')

    // 跨角色路径、路径穿越与非法后缀一律拒绝返回 null
    expect(buildRuntimeSnapshotArtifactUrl(12, '../13/secret.png')).toBeNull()
    expect(buildRuntimeSnapshotArtifactUrl(12, 'snapshots/13/other.png')).toBeNull()
    expect(buildRuntimeSnapshotArtifactUrl(12, 'notes.txt')).toBeNull()
    expect(buildRuntimeSnapshotArtifactUrl(null, 'a.png')).toBeNull()
  })
})
