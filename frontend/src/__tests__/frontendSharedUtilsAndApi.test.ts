import { describe, expect, it } from 'vitest'
import { fetchAccountCapabilities } from '../api/accountCapabilitiesApi'
import { createDesiredConfigApi } from '../api/desiredConfigApi'
import { createRuntimeLogsApi } from '../api/runtimeLogsApi'
import { formatCapabilityBadgeText as capFormatBadge } from '../engine/capabilities'
import { formatCapabilityBadgeText as logFormatBadge } from '../engine/logDrawerDomain'
import {
  deepClone,
  formatLocalDateTime,
  readLocalStorageItem,
  writeLocalStorageItem,
} from '../utils/shared'

describe('前端共享基础工具与能力 API 单一实现收敛 (#372)', () => {
  it('deepClone 独立深拷贝嵌套对象与数组，互不污染引用', () => {
    const src = {
      nested: { count: 3, list: [{ id: 'a' }, { id: 'b' }] },
      flags: [true, false],
    }
    const cloned = deepClone(src)
    expect(cloned).toEqual(src)
    expect(cloned).not.toBe(src)
    expect(cloned.nested).not.toBe(src.nested)
    expect(cloned.nested.list[0]).not.toBe(src.nested.list[0])
    cloned.nested.list[0].id = 'mutated'
    expect(src.nested.list[0].id).toBe('a')
  })

  it('formatLocalDateTime 统一格式化有效时间戳并安全兜底空值与非法值', () => {
    const ts = Date.UTC(2026, 4, 15, 8, 30, 0)
    expect(formatLocalDateTime(ts)).toBe(new Date(ts).toLocaleString('zh-CN', { hour12: false }))
    expect(formatLocalDateTime(0)).toBe('--')
    expect(formatLocalDateTime(-1)).toBe('--')
    expect(formatLocalDateTime(null)).toBe('--')
    expect(formatLocalDateTime(undefined)).toBe('--')
    expect(formatLocalDateTime(Number.NaN)).toBe('--')
    expect(formatLocalDateTime(0, '尚未生成快照')).toBe('尚未生成快照')
  })

  it('readLocalStorageItem / writeLocalStorageItem 在正常、无存储与抛异常场景均安全可靠', () => {
    const backing = new Map<string, string>()
    const memStorage = {
      getItem: (k: string) => backing.get(k) ?? null,
      setItem: (k: string, v: string) => {
        backing.set(k, v)
      },
    }
    expect(readLocalStorageItem('missing', memStorage)).toBeNull()
    expect(writeLocalStorageItem('demo.key', '1', memStorage)).toBe(true)
    expect(readLocalStorageItem('demo.key', memStorage)).toBe('1')

    expect(readLocalStorageItem('demo.key', null)).toBeNull()
    expect(writeLocalStorageItem('demo.key', '2', null)).toBe(false)

    const throwingStorage = {
      getItem: () => {
        throw new Error('denied')
      },
      setItem: () => {
        throw new Error('quota')
      },
    }
    expect(readLocalStorageItem('demo.key', throwingStorage)).toBeNull()
    expect(writeLocalStorageItem('demo.key', '2', throwingStorage)).toBe(false)
  })

  it('formatCapabilityBadgeText 在 capabilities 与 logDrawerDomain 中收敛为单一实现', () => {
    expect(logFormatBadge).toBe(capFormatBadge)
  })

  it('desiredConfigApi 与 runtimeLogsApi 共享同一套 /capabilities 能力请求与归一化封装', async () => {
    const urls: string[] = []
    const fakeFetch: typeof fetch = (async (input: RequestInfo | URL) => {
      urls.push(String(input))
      return new Response(
        JSON.stringify({
          code: 200,
          success: true,
          data: {
            accountId: 7,
            engineType: 'wechat_vision',
            modules: { 'island.factory': 'connected' },
            sections: { 'island:工厂': 'connected' },
            demandSources: { trade: 'connected' },
            logCards: { 工厂: 'connected' },
            tabs: {},
          },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    }) as typeof fetch

    const direct = await fetchAccountCapabilities(7, fakeFetch)
    const fromDesired = await createDesiredConfigApi(fakeFetch).getAccountCapabilities(7)
    const fromRuntime = await createRuntimeLogsApi(fakeFetch).getCapabilities(7)

    expect(urls).toEqual([
      '/api/game-accounts/7/capabilities',
      '/api/game-accounts/7/capabilities',
      '/api/game-accounts/7/capabilities',
    ])
    expect(direct.logCards['工厂']).toBe('connected')
    expect(fromDesired.logCards['工厂']).toBe('connected')
    expect(fromRuntime.capabilities?.['工厂']).toBe('connected')
    expect(fromRuntime.logCards?.['工厂']).toBe('connected')
    expect(fromRuntime.engineType).toBe('wechat_vision')
  })
})
