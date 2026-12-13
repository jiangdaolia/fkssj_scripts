import { describe, expect, it } from 'vitest'
import { createDesiredConfigApi, formatRevisionSourceLabel } from '../api/desiredConfigApi'

describe('期望配置与 20 版回滚环 REST 客户端 (desiredConfigApi)', () => {
  it('按权威后端路由契约执行配置读取、保存、能力获取、历史版本列表与一键回滚', async () => {
    const calls: Array<{ url: string; method: string; body?: unknown }> = []

    const fakeFetch: typeof fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      const body = init?.body ? JSON.parse(String(init.body)) : undefined
      calls.push({ url, method, body })

      if (url === '/api/game-config/options?accountId=3' && method === 'GET') {
        return new Response(
          JSON.stringify({
            code: 200,
            success: true,
            data: { catalogVersion: 1, options: {}, dynamicSubCatalogs: {} },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        )
      }
      if (url === '/api/game-accounts/3/capabilities' && method === 'GET') {
        return new Response(
          JSON.stringify({
            code: 200,
            success: true,
            data: {
              engineType: 'wechat_vision',
              modules: {},
              sections: {},
              demandSources: {},
              logCards: {},
              tabs: {},
            },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        )
      }
      if (url === '/api/game-accounts/3/config' && method === 'GET') {
        return new Response(
          JSON.stringify({
            code: 200,
            success: true,
            data: { accountId: 3, configRevision: 1, desiredConfig: {}, updatedAt: 100 },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        )
      }
      if (url === '/api/game-accounts/3/config' && method === 'PUT') {
        return new Response(
          JSON.stringify({
            code: 200,
            success: true,
            data: {
              accountId: 3,
              configRevision: 2,
              desiredConfig: (body as any).desiredConfig,
              updatedAt: 200,
              unknownCatalogRefs: [],
            },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        )
      }
      if (url === '/api/game-accounts/3/config/revisions' && method === 'GET') {
        return new Response(
          JSON.stringify({
            code: 200,
            success: true,
            data: { accountId: 3, currentRevision: 2, revisions: [] },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        )
      }
      if (url === '/api/game-accounts/3/config/rollback' && method === 'POST') {
        return new Response(
          JSON.stringify({
            code: 200,
            success: true,
            data: {
              accountId: 3,
              configRevision: 3,
              rolledBackFrom: 1,
              desiredConfig: {},
              updatedAt: 300,
            },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        )
      }
      return new Response(JSON.stringify({ detail: '校验未通过' }), {
        status: 422,
        headers: { 'Content-Type': 'application/json' },
      })
    }) as typeof fetch

    const api = createDesiredConfigApi(fakeFetch)
    await api.getOptions(3)
    await api.getAccountCapabilities(3)
    await api.getAccountConfig(3)
    const saved = await api.saveAccountConfig(3, { basic: { hostingTime: '' } })
    expect(saved.configRevision).toBe(2)
    await api.listConfigRevisions(3)
    const rolled = await api.rollbackAccountConfig(3, 1)
    expect(rolled.rolledBackFrom).toBe(1)

    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual([
      'GET /api/game-config/options?accountId=3',
      'GET /api/game-accounts/3/capabilities',
      'GET /api/game-accounts/3/config',
      'PUT /api/game-accounts/3/config',
      'GET /api/game-accounts/3/config/revisions',
      'POST /api/game-accounts/3/config/rollback',
    ])

    expect(formatRevisionSourceLabel('manual_save')).toBe('手动保存')
    expect(formatRevisionSourceLabel('rollback')).toBe('历史回滚')
    expect(formatRevisionSourceLabel('share_import')).toBe('分享导入')
    expect(formatRevisionSourceLabel('copy_from')).toBe('跨角色复制')
    expect(formatRevisionSourceLabel('init')).toBe('初始创建')
  })
})
