import { describe, expect, it } from 'vitest'
import { createGameAccountsApi } from '../api/gameAccountsApi'
import { createRedeemCodesApi } from '../api/redeemCodesApi'
import {
  FAST_POLL_INTERVAL_MS,
  FAST_POLL_WINDOW_MS,
  REGULAR_POLL_INTERVAL_MS,
  applyOptimisticStartTransition,
  applyOptimisticStopTransition,
  deriveRedeemLedgerBadge,
  previewBatchRedeemCodeInput,
  reconcileRolesWithPlayerRecords,
  resolveNextHomePollDelayMs,
} from '../engine/roleLifecycleDomain'
import { deriveRoleStatusPresentation } from '../engine/roleProfileDomain'
import type { PlayerRecordItem, RoleProfile } from '../types/console'

function makeRole(overrides: Partial<RoleProfile> = {}): RoleProfile {
  return {
    id: 1,
    nickname: '深海开拓者',
    accountCode: 'local_01',
    channel: '微信小游戏',
    serverName: '110服',
    serverNo: '110',
    sortOrder: 0,
    isStarted: false,
    runStatus: 'stopped',
    isOnline: false,
    engineBinding: { engineType: 'mock' },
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
      seasonRemainingText: '待启动同步',
      chipMineText: '暂无运行快照',
      updatedAtText: '尚未启动',
    },
    ...overrides,
  }
}

describe('两阶段启停轮询对账与全局兑换码纯领域模块 (roleLifecycleDomain & APIs)', () => {
  it('覆盖启动/停止过渡态与 player_records 五态对账（运行中 / 托管休息 / 已停止 / 待同步 / 离线）及快慢轮询调度', () => {
    const r1 = applyOptimisticStartTransition(makeRole({ id: 1 }))
    const r2 = makeRole({ id: 2, isStarted: true, runStatus: 'running', isOnline: true })
    const r3 = applyOptimisticStopTransition(
      makeRole({ id: 3, isStarted: true, runStatus: 'running', isOnline: true })
    )
    const r4 = makeRole({ id: 4, isStarted: true, runStatus: 'running', isOnline: true })

    expect(r1.isStarted).toBe(true)
    expect(r1.runStatus).toBe('starting')
    expect(r3.isStarted).toBe(false)
    expect(r3.runStatus).toBe('stopping')

    // 存在过渡态角色或处于启停后快轮询窗口内时采用 1000ms 快轮询，稳定后切回 10000ms 常规轮询
    expect(FAST_POLL_INTERVAL_MS).toBe(1000)
    expect(REGULAR_POLL_INTERVAL_MS).toBe(10_000)
    expect(resolveNextHomePollDelayMs([r1, r2], 50_000, 0)).toBe(1000)
    expect(resolveNextHomePollDelayMs([r2], 50_000, 50_000 + FAST_POLL_WINDOW_MS)).toBe(1000)
    expect(resolveNextHomePollDelayMs([r2], 60_000, 55_000)).toBe(10_000)

    const records: PlayerRecordItem[] = [
      // r1: 已置 isStarted=true，引擎尚未推送在线快照 -> 维持 starting（待同步）
      {
        id: 1,
        isStarted: true,
        isOnline: false,
        status: 'starting',
        runtime: { status: 'starting', epoch: null, revision: 0 },
        record: { isOnline: false, roleCard: r1.roleCard, roleEntities: null },
      },
      // r2: 在线但处于托管时间窗外 -> resting（托管休息）并同步最新 roleCard
      {
        id: 2,
        isStarted: true,
        isOnline: true,
        status: 'resting',
        runtime: { status: 'resting', epoch: 'mock-2-ep', revision: 4 },
        record: {
          isOnline: true,
          roleCard: { ...r2.roleCard, level: 36, powerText: '148.2万', updatedAtText: '16:20:00' },
          roleEntities: null,
        },
      },
      // r3: 停机完成 -> stopped（已停止）
      {
        id: 3,
        isStarted: false,
        isOnline: false,
        status: 'offline',
        runtime: { status: 'stopped', epoch: 'mock-3-ep', revision: 5 },
        record: { isOnline: false, roleCard: r3.roleCard, roleEntities: null },
      },
      // r4: 仍启用但引擎窗口断连 -> offline（离线）
      {
        id: 4,
        isStarted: true,
        isOnline: false,
        status: 'offline',
        runtime: { status: 'offline', epoch: 'vision-4-ep', revision: 9 },
        record: { isOnline: false, roleCard: r4.roleCard, roleEntities: null },
      },
    ]

    const reconciled = reconcileRolesWithPlayerRecords([r1, r2, r3, r4], records)
    expect(reconciled.map((r) => [r.id, r.runStatus, r.isOnline])).toEqual([
      [1, 'starting', false],
      [2, 'resting', true],
      [3, 'stopped', false],
      [4, 'offline', false],
    ])
    expect(reconciled[1].roleCard.level).toBe(36)
    expect(reconciled[1].roleCard.powerText).toBe('148.2万')

    // 验证后端两阶段停止中 (stopping) 与后台启动异常 (error) 的过渡对账
    const stoppingAndError = reconcileRolesWithPlayerRecords(
      [r3, makeRole({ id: 5, isStarted: true, runStatus: 'starting' })],
      [
        {
          id: 3,
          isStarted: false,
          isOnline: false,
          status: 'stopping',
          runtime: { status: 'stopping', syncing: true, epoch: 'mock-3-ep', revision: 5 },
          record: { isOnline: false, roleCard: r3.roleCard, roleEntities: null },
        },
        {
          id: 5,
          isStarted: true,
          isOnline: false,
          status: 'error',
          runtime: { status: 'error', syncing: false, epoch: 'err-ep', revision: 1 },
          record: { isOnline: false, roleCard: r3.roleCard, roleEntities: null },
        },
      ]
    )
    expect(stoppingAndError.map((r) => [r.id, r.runStatus])).toEqual([
      [3, 'stopping'],
      [5, 'error'],
    ])

    const offlinePres = deriveRoleStatusPresentation(reconciled[3])
    expect(offlinePres.dotClass).toBe('offline')
    expect(offlinePres.statusText).toContain('离线')
  })

  it('批量兑换码输入预检自动 trim、大小写不敏感去重并保留原始字面量，准确映射五态台账徽标', () => {
    const preview = previewBatchRedeemCodeInput(
      '  Water2026VIP \n water2026vip , SeaSalt_888 ; Existing_Pack \n  ',
      ['existing_pack']
    )
    expect(preview).toEqual({
      uniqueNewCodes: ['Water2026VIP', 'SeaSalt_888'],
      inBatchDuplicates: ['water2026vip'],
      alreadyRegisteredDuplicates: ['Existing_Pack'],
    })

    expect(deriveRedeemLedgerBadge('pending').label).toBe('待领取')
    expect(deriveRedeemLedgerBadge('redeemed').label).toBe('已兑换')
    expect(deriveRedeemLedgerBadge('skipped_expired').label).toBe('过期熔断跳过')
    expect(deriveRedeemLedgerBadge('skipped_claimed').label).toBe('已领过跳过')
    expect(deriveRedeemLedgerBadge('failed').canRetry).toBe(true)
    expect(deriveRedeemLedgerBadge('redeemed').canRetry).toBe(false)
  })

  it('player_records 与全局游戏兑换码同构 REST 客户端按契约编码请求', async () => {
    const calls: Array<{ method: string; url: string; body?: unknown }> = []
    const fakeFetch: typeof fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      const body = init?.body ? JSON.parse(String(init.body)) : undefined
      calls.push({ method, url, body })

      if (url.startsWith('/api/game-accounts/player_records')) {
        return new Response(
          JSON.stringify({ code: 200, success: true, data: { results: [] } }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        )
      }
      return new Response(
        JSON.stringify({
          code: 200,
          success: true,
          data: { items: [], ineligibleAccounts: [], created: [], duplicates: [], createdCount: 0, duplicateCount: 0 },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    }) as typeof fetch

    const accountsApi = createGameAccountsApi(fakeFetch)
    const redeemApi = createRedeemCodesApi(fakeFetch)

    await accountsApi.getPlayerRecords([1, 2, 1])
    await redeemApi.listRedeemCodes()
    await redeemApi.batchRegisterRedeemCodes({ rawText: 'Water666\nVIP888', note: '测试' })
    await redeemApi.updateRedeemCode(5, { enabled: false, note: '停用' })
    await redeemApi.updateRedeemCode(5, { reactivate: true })
    await redeemApi.retryAccountRedeemCode(5, 2)
    await redeemApi.deleteRedeemCode(5)

    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual([
      'GET /api/game-accounts/player_records?ids=1,2',
      'GET /api/console/redeem-codes',
      'POST /api/console/redeem-codes',
      'PATCH /api/console/redeem-codes/5',
      'PATCH /api/console/redeem-codes/5',
      'POST /api/console/redeem-codes/5/accounts/2/retry',
      'DELETE /api/console/redeem-codes/5',
    ])
  })
})
