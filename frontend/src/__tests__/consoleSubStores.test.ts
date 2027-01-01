import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import * as backendHealthApi from '../api/backendHealthApi'
import type { BackendRuntimeHealth } from '../api/backendHealthApi'
import { gameAccountsApi } from '../api/gameAccountsApi'
import { redeemCodesApi } from '../api/redeemCodesApi'
import {
  backendHealthStore,
  checkBackendHealthOnce,
  stopBackendHealthChecks,
} from '../stores/backendHealthStore'
import { consoleStore } from '../stores/consoleStore'
import {
  loadRedeemCodes,
  patchRedeemCodeItem,
  redeemCodesStore,
  registerBatchRedeemCodes,
  removeRedeemCodeItem,
  retrySingleRoleRedeem,
} from '../stores/redeemCodesStore'
import {
  loadRoles,
  removeRoleProfile,
  roleLifecycleStore,
  toggleRoleSelection,
  toggleSelectAllRoles,
} from '../stores/roleLifecycleStore'
import {
  extendFastPollWindow,
  pollPlayerRecordsOnce,
  rolePollingStore,
  stopHomePollingLoop,
  syncRoleSchedulerSummary,
} from '../stores/rolePollingStore'
import type { RedeemCodeEntry, RoleProfile } from '../types/console'

vi.mock('ant-design-vue', () => ({
  message: {
    error: vi.fn(),
    info: vi.fn(),
    success: vi.fn(),
    warning: vi.fn(),
  },
}))

function makeRole(overrides: Partial<RoleProfile> = {}): RoleProfile {
  return {
    id: 1,
    nickname: '测试船长',
    accountCode: 'acc_1',
    channel: '微信小游戏',
    serverName: '101服',
    serverNo: '101',
    sortOrder: 0,
    isStarted: false,
    runStatus: 'stopped',
    isOnline: false,
    engineBinding: { engineType: 'mock' },
    configRevision: 1,
    roleCard: {
      level: 10,
      powerText: '10万',
      diamondText: '100',
      goldText: '1万',
      guildName: '海风盟',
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
    ...overrides,
  }
}

function makeRedeemEntry(overrides: Partial<RedeemCodeEntry> = {}): RedeemCodeEntry {
  return {
    id: 11,
    code: 'SEASALT2026',
    note: '测试礼包',
    enabled: true,
    globalStatus: 'active',
    createdAt: 1_700_000_000_000,
    updatedAt: 1_700_000_000_000,
    ledger: [],
    summary: {
      pending: 0,
      redeemed: 0,
      skipped_expired: 0,
      skipped_claimed: 0,
      failed: 0,
    },
    ...overrides,
  }
}

function makeHealth(stale: boolean): BackendRuntimeHealth {
  return {
    pid: 1001,
    startedAtMs: 1_700_000_000_000,
    bootGitHead: 'aaa',
    currentGitHead: stale ? 'bbb' : 'aaa',
    stale,
    reasons: stale ? ['git_head_changed'] : [],
    staleSummary: stale ? '需要重启' : '',
    restartCommand: './scripts/restart_console.sh',
  }
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.setSystemTime(1_700_000_000_000)
  vi.clearAllMocks()
  backendHealthStore.backendRuntimeHealth = null
  rolePollingStore.roles = []
  rolePollingStore.busyRoleIds = []
  rolePollingStore.fastPollUntilMs = 0
  rolePollingStore.serverClockOffsetMs = 0
  roleLifecycleStore.loading = false
  roleLifecycleStore.selectedRoleIds = []
  redeemCodesStore.redeemCodes = []
  redeemCodesStore.ineligibleRedeemAccounts = []
  redeemCodesStore.redeemLoading = false
  redeemCodesStore.redeemDrawerOpen = false
})

afterEach(() => {
  stopBackendHealthChecks()
  stopHomePollingLoop()
  vi.restoreAllMocks()
  vi.useRealTimers()
})

describe('consoleStore 正交子 Store 拆解与聚合门面兼容 (#373)', () => {
  it('backendHealthStore 独立管理健康状态并与 consoleStore.backendRuntimeHealth 双向同步', async () => {
    const staleHealth = makeHealth(true)
    vi.spyOn(backendHealthApi, 'getBackendRuntimeHealth').mockResolvedValue(staleHealth)

    await checkBackendHealthOnce(true)
    expect(backendHealthStore.backendRuntimeHealth).toEqual(staleHealth)
    expect(consoleStore.backendRuntimeHealth).toEqual(staleHealth)

    const freshHealth = makeHealth(false)
    consoleStore.backendRuntimeHealth = freshHealth
    expect(backendHealthStore.backendRuntimeHealth).toEqual(freshHealth)
  })

  it('rolePollingStore 与 roleLifecycleStore 协作管理角色状态、选择集与快轮询窗口，并保持 consoleStore 门面引用一致', async () => {
    const r1 = makeRole({ id: 1, nickname: '一号船长', serverNowMs: 1_700_000_002_000 })
    const r2 = makeRole({ id: 2, nickname: '二号船长', sortOrder: 1 })
    vi.spyOn(gameAccountsApi, 'listAccounts').mockResolvedValue([r1, r2])
    vi.spyOn(gameAccountsApi, 'getPlayerRecords').mockResolvedValue([])
    vi.spyOn(gameAccountsApi, 'deleteAccount').mockResolvedValue({ deletedId: 1 })

    await loadRoles()
    expect(rolePollingStore.roles).toHaveLength(2)
    expect(consoleStore.roles).toBe(rolePollingStore.roles)
    expect(rolePollingStore.serverClockOffsetMs).toBe(2000)
    expect(consoleStore.serverClockOffsetMs).toBe(2000)

    toggleSelectAllRoles(true)
    expect(roleLifecycleStore.selectedRoleIds).toEqual([1, 2])
    expect(consoleStore.selectedRoleIds).toEqual([1, 2])

    toggleRoleSelection(2, false)
    expect(consoleStore.selectedRoleIds).toEqual([1])

    syncRoleSchedulerSummary(1, {
      queueState: 'draining',
      runningTaskId: 'island.factory:produce',
      runningDisplayName: '生产建筑排产',
      nextWakeAtMs: null,
      nextWakeKind: 'none',
      tasks: [],
      bootstrapTasks: [],
      moduleDemandTable: [],
    })
    expect(consoleStore.roles[0].schedulerSummary?.runningTaskId).toBe('island.factory:produce')

    extendFastPollWindow(5000)
    expect(rolePollingStore.fastPollUntilMs).toBe(1_700_000_005_000)
    expect(consoleStore.fastPollUntilMs).toBe(1_700_000_005_000)

    await removeRoleProfile(1)
    expect(rolePollingStore.roles.map((r) => r.id)).toEqual([2])
    expect(roleLifecycleStore.selectedRoleIds).toEqual([])
    expect(consoleStore.roles.map((r) => r.id)).toEqual([2])
    await pollPlayerRecordsOnce()
  })

  it('redeemCodesStore 独立管理全局兑换码池，变更操作触发快轮询窗口并与 consoleStore 门面双向同步', async () => {
    const entry = makeRedeemEntry()
    const listSpy = vi.spyOn(redeemCodesApi, 'listRedeemCodes').mockResolvedValue({
      items: [entry],
      ineligibleAccounts: [{ accountId: 9, nickname: '未开开关号', serverName: '9服' }],
    })
    vi.spyOn(redeemCodesApi, 'batchRegisterRedeemCodes').mockResolvedValue({
      created: [entry],
      duplicates: [],
      createdCount: 1,
      duplicateCount: 0,
    })
    vi.spyOn(redeemCodesApi, 'updateRedeemCode').mockResolvedValue({ ...entry, note: '新备注' })
    vi.spyOn(redeemCodesApi, 'retryAccountRedeemCode').mockResolvedValue(entry)
    vi.spyOn(redeemCodesApi, 'deleteRedeemCode').mockResolvedValue({ deletedId: 11 })

    await loadRedeemCodes()
    expect(redeemCodesStore.redeemCodes).toEqual([entry])
    expect(consoleStore.redeemCodes).toEqual([entry])
    expect(consoleStore.ineligibleRedeemAccounts).toHaveLength(1)

    consoleStore.redeemDrawerOpen = true
    expect(redeemCodesStore.redeemDrawerOpen).toBe(true)

    await registerBatchRedeemCodes({ rawText: 'SEASALT2026', note: '测试礼包', enabled: true })
    expect(rolePollingStore.fastPollUntilMs).toBeGreaterThan(1_700_000_000_000)

    await patchRedeemCodeItem(11, { note: '新备注' })
    await retrySingleRoleRedeem(11, 1)
    await removeRedeemCodeItem(11)
    expect(listSpy).toHaveBeenCalledTimes(5)
  })
})
