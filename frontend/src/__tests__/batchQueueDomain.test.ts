import { describe, expect, it } from 'vitest'
import {
  createBatchCancellationToken,
  createIdleBatchQueueState,
  executeSerialBatchQueue,
  resolveBatchTargetRoles,
  summarizeBatchQueueCounts,
} from '../engine/batchQueueDomain'
import type { BatchQueueState, RoleProfile } from '../types/console'

function makeRole(id: number, nickname: string, isStarted: boolean): RoleProfile {
  return {
    id,
    nickname,
    accountCode: `local_${id}`,
    channel: '微信小游戏',
    serverName: `${100 + id}服`,
    serverNo: String(100 + id),
    sortOrder: id * 10,
    isStarted,
    runStatus: isStarted ? 'running' : 'stopped',
    isOnline: isStarted,
    engineBinding: { engineType: 'mock' },
    configRevision: 1,
    roleCard: {
      level: 20,
      powerText: '80万',
      diamondText: '1000',
      goldText: '10万',
      guildName: '沧澜同盟',
      arenaRank: 50,
      leagueRankText: '100',
      leagueScoreText: '2000',
      leagueDanText: '钻石',
      cargoRemainingText: '剩余 2/3',
      worldBossText: '未打',
      guildAidTimes: 5,
      guildOrderTimes: 2,
      season: 'S1',
      seasonRemainingText: '运行中',
      chipMineText: '--',
      updatedAtText: '12:00:00',
    },
  }
}

describe('可取消串行批量操作队列纯状态机 (batchQueueDomain)', () => {
  it('支持按选中角色子集或全量角色解析目标顺序，严格串行执行并汇总成功、跳过与失败计数', async () => {
    const roles = [
      makeRole(1, '一号已启', true),
      makeRole(2, '二号待启', false),
      makeRole(3, '三号异常', false),
      makeRole(4, '四号待启', false),
    ]

    // 传入选中子集时保持原角色列表排序权重顺序；未传或空数组时默认全量角色
    expect(resolveBatchTargetRoles(roles, [4, 2]).map((r) => r.id)).toEqual([2, 4])
    expect(resolveBatchTargetRoles(roles, []).map((r) => r.id)).toEqual([1, 2, 3, 4])

    const callLog: string[] = []
    let activeConcurrency = 0
    let maxObservedConcurrency = 0

    const finalState = await executeSerialBatchQueue({
      action: 'start',
      roles,
      executor: {
        getLatestRole: (id) => roles.find((r) => r.id === id),
        startRole: async (id) => {
          activeConcurrency += 1
          maxObservedConcurrency = Math.max(maxObservedConcurrency, activeConcurrency)
          callLog.push(`start:${id}`)
          await Promise.resolve()
          activeConcurrency -= 1
          if (id === 3) {
            throw new Error('本机游戏窗口句柄未就绪')
          }
          const target = roles.find((r) => r.id === id)!
          target.isStarted = true
          target.runStatus = 'running'
        },
        stopRole: async (id) => {
          callLog.push(`stop:${id}`)
        },
      },
    })

    // 严格串行：最大并发严格为 1，且 1 号角色因已启动被直接跳过未发起请求
    expect(maxObservedConcurrency).toBe(1)
    expect(callLog).toEqual(['start:2', 'start:3', 'start:4'])
    expect(finalState.running).toBe(false)
    expect(finalState.doneCount).toBe(4)
    expect(finalState.totalCount).toBe(4)
    expect(summarizeBatchQueueCounts(finalState.items)).toEqual({
      total: 4,
      done: 4,
      pending: 0,
      running: 0,
      success: 2,
      skipped: 1,
      failed: 1,
      cancelled: 0,
    })
    expect(finalState.items.map((item) => [item.id, item.status])).toEqual([
      [1, 'skipped'],
      [2, 'success'],
      [3, 'failed'],
      [4, 'success'],
    ])
    expect(finalState.items[2].reason).toContain('本机游戏窗口句柄未就绪')
  })

  it('在串行重启或停止中途请求取消时，完成当前已提交项并将尚未提交的剩余角色准确标记为 cancelled', async () => {
    const roles = [
      makeRole(10, '甲号运行中', true),
      makeRole(20, '乙号运行中', true),
      makeRole(30, '丙号已停止', false),
      makeRole(40, '丁号运行中', true),
    ]

    const token = createBatchCancellationToken()
    const callLog: string[] = []
    const snapshots: BatchQueueState[] = []

    let releaseSecondStart!: () => void
    const secondStartGate = new Promise<void>((resolve) => {
      releaseSecondStart = resolve
    })

    const queuePromise = executeSerialBatchQueue({
      action: 'restart',
      roles,
      cancellationToken: token,
      onStateChange: (snap) => {
        snapshots.push(snap)
      },
      executor: {
        getLatestRole: (id) => roles.find((r) => r.id === id),
        stopRole: async (id) => {
          callLog.push(`stop:${id}`)
          const r = roles.find((x) => x.id === id)!
          r.isStarted = false
          r.runStatus = 'stopped'
        },
        startRole: async (id) => {
          callLog.push(`start:${id}`)
          if (id === 20) {
            await secondStartGate
          }
          const r = roles.find((x) => x.id === id)!
          r.isStarted = true
          r.runStatus = 'running'
        },
      },
    })

    // 等待队列推进到第 2 个角色 (id=20) 的 start 阶段阻塞点
    await new Promise((resolve) => setTimeout(resolve, 10))
    expect(callLog).toEqual(['stop:10', 'start:10', 'stop:20', 'start:20'])

    // 中途点击取消尚未提交的剩余项（30 与 40）
    token.cancel()
    expect(token.isCancelled).toBe(true)

    // 放行当前正在执行的 20 号角色完成收尾
    releaseSecondStart()
    const finalState = await queuePromise

    // 30 与 40 号角色绝不提交任何 stop/start 调用
    expect(callLog).toEqual(['stop:10', 'start:10', 'stop:20', 'start:20'])
    expect(finalState.running).toBe(false)
    expect(finalState.cancelRequested).toBe(true)
    expect(finalState.items.map((item) => [item.id, item.status])).toEqual([
      [10, 'success'],
      [20, 'success'],
      [30, 'cancelled'],
      [40, 'cancelled'],
    ])
    expect(summarizeBatchQueueCounts(finalState.items)).toEqual({
      total: 4,
      done: 4,
      pending: 0,
      running: 0,
      success: 2,
      skipped: 0,
      failed: 0,
      cancelled: 2,
    })

    // 验证批量停止对已停止角色同样准确标记 skipped
    const idle = createIdleBatchQueueState()
    expect(idle.visible).toBe(false)
    const stopState = await executeSerialBatchQueue({
      action: 'stop',
      roles: [makeRole(1, '运行号', true), makeRole(2, '已停号', false)],
      executor: {
        getLatestRole: (id) =>
          id === 1 ? makeRole(1, '运行号', true) : makeRole(2, '已停号', false),
        startRole: async () => {},
        stopRole: async () => {},
      },
    })
    expect(stopState.items.map((x) => x.status)).toEqual(['success', 'skipped'])
  })
})
