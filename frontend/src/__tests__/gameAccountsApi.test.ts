import { describe, expect, it } from 'vitest'
import { createGameAccountsApi } from '../api/gameAccountsApi'

describe('同构角色档案 REST 客户端 (gameAccountsApi)', () => {
  it('按权威后端路由契约执行列表、新建、编辑、重排、启停与级联删除请求', async () => {
    const calls: Array<{ url: string; method: string; body?: unknown }> = []

    const fakeFetch: typeof fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      const body = init?.body ? JSON.parse(String(init.body)) : undefined
      calls.push({ url, method, body })

      if (url === '/api/game-accounts/list' && method === 'GET') {
        return new Response(JSON.stringify({ code: 200, success: true, data: [] }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        })
      }

      if (url === '/api/game-accounts' && method === 'POST') {
        return new Response(
          JSON.stringify({
            code: 200,
            success: true,
            data: { id: 7, ...(body as Record<string, unknown>), configRevision: 1 },
          }),
          { status: 201, headers: { 'Content-Type': 'application/json' } }
        )
      }

      if (url === '/api/game-accounts/reorder' && method === 'POST') {
        return new Response(JSON.stringify({ code: 200, success: true, data: [] }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        })
      }

      if (url === '/api/game-accounts/7' && method === 'DELETE') {
        return new Response(
          JSON.stringify({ code: 200, success: true, data: { deletedId: 7 } }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        )
      }

      return new Response(JSON.stringify({ detail: 'not found' }), {
        status: 404,
        headers: { 'Content-Type': 'application/json' },
      })
    }) as typeof fetch

    const api = createGameAccountsApi(fakeFetch)

    const list = await api.listAccounts()
    expect(list).toEqual([])

    const created = await api.createAccount({
      nickname: '深海先锋',
      channel: '微信小游戏',
      serverName: '110服',
      serverNo: '',
      accountCode: '',
      engineBinding: { engineType: 'mock' },
    })
    expect(created.id).toBe(7)

    await api.reorderAccounts([7])
    await api.deleteAccount(7)

    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual([
      'GET /api/game-accounts/list',
      'POST /api/game-accounts',
      'POST /api/game-accounts/reorder',
      'DELETE /api/game-accounts/7',
    ])

    await expect(api.deleteAccount(999)).rejects.toThrow('not found')
  })

  it('单任务暂停/恢复与解除降级端点严格按 { targetId, paused } 与 { taskId } 契约请求并解析 scheduler/revision', async () => {
    const calls: Array<{ url: string; method: string; body?: unknown }> = []

    const fakeFetch: typeof fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      const body = init?.body ? JSON.parse(String(init.body)) : undefined
      calls.push({ url, method, body })

      if (url === '/api/game-accounts/5/tasks/pause' && method === 'POST') {
        return new Response(
          JSON.stringify({
            code: 200,
            success: true,
            data: {
              accountId: 5,
              targetId: 'island.cargo',
              paused: true,
              affectedTaskIds: ['island.cargo:berth_1', 'island.cargo:berth_2', 'island.cargo:berth_3'],
              pausedTasks: ['island.cargo'],
              scheduler: { queueState: 'quiescent', tasks: [], bootstrapTasks: [] },
              revision: 12,
            },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        )
      }

      if (url === '/api/game-accounts/5/tasks/clear-degradation' && method === 'POST') {
        return new Response(
          JSON.stringify({
            code: 200,
            success: true,
            data: {
              accountId: 5,
              targetId: 'island.cargo:berth_2',
              cleared: true,
              clearedTaskIds: ['island.cargo:berth_2'],
              message: '已解除任务降级',
              scheduler: { queueState: 'draining', tasks: [], bootstrapTasks: [] },
              revision: 13,
            },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        )
      }

      if (url === '/api/game-accounts/5/tasks/trigger' && method === 'POST') {
        return new Response(
          JSON.stringify({
            code: 200,
            success: true,
            data: {
              accountId: 5,
              taskId: 'island.floater:scan',
              displayName: '外海漂浮物打捞',
              triggered: true,
              clearedDegraded: false,
              queued: false,
              message: '已触发「外海漂浮物打捞」立即执行',
              scheduler: { queueState: 'draining', tasks: [], bootstrapTasks: [] },
              revision: 14,
            },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        )
      }

      return new Response(JSON.stringify({ detail: 'unexpected route' }), {
        status: 404,
        headers: { 'Content-Type': 'application/json' },
      })
    }) as typeof fetch

    const api = createGameAccountsApi(fakeFetch)
    const pauseRes = await api.setTaskPaused(5, 'island.cargo', true)
    expect(pauseRes.targetId).toBe('island.cargo')
    expect(pauseRes.paused).toBe(true)
    expect(pauseRes.revision).toBe(12)
    expect(pauseRes.scheduler?.queueState).toBe('quiescent')

    const clearRes = await api.clearTaskDegradation(5, 'island.cargo:berth_2')
    expect(clearRes.cleared).toBe(true)
    expect(clearRes.clearedTaskIds).toEqual(['island.cargo:berth_2'])
    expect(clearRes.revision).toBe(13)

    const triggerRes = await api.triggerTaskNow(5, 'island.floater:scan')
    expect(triggerRes.triggered).toBe(true)
    expect(triggerRes.taskId).toBe('island.floater:scan')
    expect(triggerRes.revision).toBe(14)

    expect(calls).toEqual([
      {
        url: '/api/game-accounts/5/tasks/pause',
        method: 'POST',
        body: { targetId: 'island.cargo', paused: true },
      },
      {
        url: '/api/game-accounts/5/tasks/clear-degradation',
        method: 'POST',
        body: { taskId: 'island.cargo:berth_2' },
      },
      {
        url: '/api/game-accounts/5/tasks/trigger',
        method: 'POST',
        body: { taskId: 'island.floater:scan' },
      },
    ])
  })
})
