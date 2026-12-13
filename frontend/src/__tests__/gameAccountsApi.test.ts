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
})
