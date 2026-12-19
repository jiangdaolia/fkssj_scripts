import { describe, expect, it } from 'vitest'
import {
  buildRoleMutationPayload,
  canPauseRole,
  cloneDefaultDesiredConfig,
  computeMovedRoleIds,
  createDeleteGuardState,
  deriveRoleStatusPresentation,
  formatDeleteConfirmButtonText,
  getStaticSchemaOverview,
  getStartupRemainingSeconds,
  isStartupGraceWaiting,
  tickDeleteGuardState,
} from '../engine/roleProfileDomain'
import type { RoleProfile } from '../types/console'

function makeRole(overrides: Partial<RoleProfile> = {}): RoleProfile {
  return {
    id: 1,
    nickname: '深海开拓者_一号',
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

describe('启动缓冲与人工退让状态', () => {
  it('使用服务端时间显示整秒，缓冲期间允许暂停，到期恢复运行态', () => {
    const role = makeRole({ isStarted: true, runStatus: 'starting', startupReadyAtMs: 20_000 })
    expect(getStartupRemainingSeconds(role, 10_000)).toBe(10)
    expect(getStartupRemainingSeconds(role, 17_001)).toBe(3)
    expect(getStartupRemainingSeconds(role, 19_999)).toBe(1)
    expect(getStartupRemainingSeconds(role, 20_000)).toBeNull()
    expect(canPauseRole(role, 10_000)).toBe(true)
    expect(deriveRoleStatusPresentation(role, 19_999)).toMatchObject({
      dotClass: 'syncing',
      statusText: '启动缓冲中 (1s)',
    })
    expect(deriveRoleStatusPresentation(role, 20_000).statusText).toBe('待同步 · 启动同步中...')
    expect(getStartupRemainingSeconds({ ...role, isStarted: false }, 10_000)).toBeNull()
    for (const runStatus of ['paused', 'stopping', 'error', 'offline', 'resting', 'yielding'] as const) {
      expect(getStartupRemainingSeconds({ ...role, runStatus }, 10_000)).toBeNull()
    }
  })

  it('直接显示人工退让原因，空白原因回退为普通状态', () => {
    const role = makeRole({ isStarted: true, runStatus: 'yielding' })
    expect(deriveRoleStatusPresentation({ ...role, yieldReason: '窗口失焦（Chrome）' }).statusText)
      .toBe('人工退让中 · 窗口失焦（Chrome）')
    expect(deriveRoleStatusPresentation({ ...role, yieldReason: ' ' }).statusText)
      .toBe('人工退让中')
  })

  it('启动缓冲归零进入撤手顺延时展示等待撤手提示且绝不卡 0s，非运行态自动失效', () => {
    const graceRole = makeRole({
      isStarted: true,
      runStatus: 'running',
      startupReadyAtMs: null,
      startupGraceWaiting: true,
    })
    expect(getStartupRemainingSeconds(graceRole, 20_000)).toBeNull()
    expect(isStartupGraceWaiting(graceRole)).toBe(true)
    expect(canPauseRole(graceRole, 20_000)).toBe(true)
    const pres = deriveRoleStatusPresentation(graceRole, 20_000)
    expect(pres.dotClass).toBe('syncing')
    expect(pres.statusText).toBe('启动缓冲 · 等待撤手（请松开键鼠）')
    expect(pres.statusText).not.toContain('0s')

    // 若缓冲倒计时刚到期（startupReadyAtMs <= now）且处于顺延等待，同样不展示 0s
    const expiredGraceRole = makeRole({
      isStarted: true,
      runStatus: 'running',
      startupReadyAtMs: 20_000,
      startupGraceWaiting: true,
    })
    expect(deriveRoleStatusPresentation(expiredGraceRole, 20_000).statusText).toBe(
      '启动缓冲 · 等待撤手（请松开键鼠）'
    )

    expect(isStartupGraceWaiting({ ...graceRole, isStarted: false })).toBe(false)
    for (const runStatus of ['paused', 'stopping', 'error', 'offline', 'resting', 'yielding', 'cooling'] as const) {
      expect(isStartupGraceWaiting({ ...graceRole, runStatus })).toBe(false)
    }
  })
})

describe('前端角色档案纯状态领域接缝 (roleProfileDomain)', () => {
  it('直接从只读静态 schema.json 加载 9 页签 68 分组 681 字段并克隆隔离的默认配置树', () => {
    const overview = getStaticSchemaOverview()
    expect(overview).toEqual({
      version: 1,
      tabCount: 9,
      groupCount: 68,
      fieldCount: 681,
      visibleFieldCount: 633,
      hiddenFieldCount: 48,
      skinAttribute: 'html[data-skin=sea-salt]',
    })

    const cfgA = cloneDefaultDesiredConfig()
    const cfgB = cloneDefaultDesiredConfig()
    expect(Object.keys(cfgA).sort()).toEqual([
      'activity',
      'antique',
      'basic',
      'battle',
      'gather',
      'guild',
      'hero',
      'island',
      'proxy',
      'shop',
      'welfare',
      'world',
    ])
    expect('engineBinding' in cfgA).toBe(false)
    expect('engine_binding' in cfgA).toBe(false)

    cfgA.island.factory.demandPriority.pop()
    expect(cfgB.island.factory.demandPriority).toHaveLength(12)
  })

  it('对已停止角色立即允许确认删除，对运行中/托管休息角色强制执行 20 秒倒计时保护', () => {
    const stoppedRole = makeRole({ id: 10, isStarted: false, runStatus: 'stopped' })
    const stoppedGuard = createDeleteGuardState(stoppedRole)
    expect(stoppedGuard).toEqual({
      roleId: 10,
      requiresCountdown: false,
      remainingSeconds: 0,
      canConfirm: true,
    })
    expect(formatDeleteConfirmButtonText(stoppedGuard)).toBe('确认级联删除')

    const runningRole = makeRole({ id: 20, isStarted: true, runStatus: 'running' })
    let guard = createDeleteGuardState(runningRole)
    expect(guard).toEqual({
      roleId: 20,
      requiresCountdown: true,
      remainingSeconds: 20,
      canConfirm: false,
    })
    expect(formatDeleteConfirmButtonText(guard)).toBe('确认级联删除 (20s)')

    for (let i = 0; i < 19; i++) {
      guard = tickDeleteGuardState(guard)
    }
    expect(guard.remainingSeconds).toBe(1)
    expect(guard.canConfirm).toBe(false)
    expect(formatDeleteConfirmButtonText(guard)).toBe('确认级联删除 (1s)')

    guard = tickDeleteGuardState(guard)
    expect(guard.remainingSeconds).toBe(0)
    expect(guard.canConfirm).toBe(true)
    expect(formatDeleteConfirmButtonText(guard)).toBe('确认级联删除')

    // 倒计时归零后继续 tick 保持幂等不越界
    guard = tickDeleteGuardState(guard)
    expect(guard.remainingSeconds).toBe(0)
    expect(guard.canConfirm).toBe(true)

    // 托管休息态同样受 20 秒倒计时保护
    const restingGuard = createDeleteGuardState(
      makeRole({ id: 30, isStarted: true, runStatus: 'resting' })
    )
    expect(restingGuard.requiresCountdown).toBe(true)
    expect(restingGuard.remainingSeconds).toBe(20)
    expect(restingGuard.canConfirm).toBe(false)
  })

  it('构建角色档案请求载荷时规范化外置 engineBinding 并调整排序顺序', () => {
    expect(() =>
      buildRoleMutationPayload({
        nickname: '   ',
        channel: '微信小游戏',
        serverName: '110服',
        serverNo: '',
        accountCode: '',
        engineType: 'mock',
        windowTitle: '',
        note: '',
      })
    ).toThrow('角色展示名称不能为空')

    const mockPayload = buildRoleMutationPayload({
      nickname: '  沧海领主  ',
      channel: ' 微信小游戏 ',
      serverName: ' 115服 ',
      serverNo: ' 115 ',
      accountCode: ' local_115 ',
      sortOrder: 30,
      engineType: 'mock',
      windowTitle: '不应写入Mock绑定',
      note: '  演示角色  ',
    })
    expect(mockPayload).toEqual({
      nickname: '沧海领主',
      channel: '微信小游戏',
      serverName: '115服',
      serverNo: '115',
      accountCode: 'local_115',
      sortOrder: 30,
      engineBinding: {
        engineType: 'mock',
        note: '演示角色',
      },
    })

    const visionPayload = buildRoleMutationPayload({
      nickname: '真机挂机号',
      channel: '微信小游戏',
      serverName: '120服',
      serverNo: '',
      accountCode: '',
      engineType: 'wechat_vision',
      windowTitle: '  WeChat.app · 疯狂水世界  ',
      note: '',
    })
    expect(visionPayload.engineBinding).toEqual({
      engineType: 'wechat_vision',
      windowTitle: 'WeChat.app · 疯狂水世界',
    })

    const roles = [makeRole({ id: 1 }), makeRole({ id: 2 }), makeRole({ id: 3 })]
    expect(computeMovedRoleIds(roles, 1, -1)).toBeNull()
    expect(computeMovedRoleIds(roles, 3, 1)).toBeNull()
    expect(computeMovedRoleIds(roles, 2, -1)).toEqual([2, 1, 3])
    expect(computeMovedRoleIds(roles, 2, 1)).toEqual([1, 3, 2])

    const mockStatus = deriveRoleStatusPresentation(
      makeRole({ isStarted: true, runStatus: 'resting', engineBinding: { engineType: 'mock' } })
    )
    expect(mockStatus.dotClass).toBe('resting')
    expect(mockStatus.statusText).toBe('托管休息中')
    expect(mockStatus.engineBadgeText).toBe('内置模拟运行')
  })
})
