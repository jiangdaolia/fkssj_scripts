import { describe, expect, it } from 'vitest'
import { createConfigShareApi } from '../api/configShareApi'
import {
  SHARE_SECTION_DEFINITIONS,
  applySharePreviewToDraft,
  buildFriendlyShareCopyText,
  buildJsonExportFilename,
  detectShareInputKind,
  extractFkssj1TokenFromText,
  summarizeBatchExecute,
  summarizeBatchPreview,
} from '../engine/shareDomain'

describe('shareDomain 纯逻辑接缝', () => {
  it('完整暴露 9 大玩法页签分享定义并支持从带自然语言前后缀文本中提取 fkssj1. 分享码', () => {
    expect(SHARE_SECTION_DEFINITIONS.map((s) => s.key)).toEqual([
      'island',
      'hero',
      'antique',
      'battle',
      'world',
      'guild',
      'activity',
      'welfare',
      'cityWar',
    ])

    const rawText = '兄弟们这是我调好的配置：\n  fkssj1.eJzLSM3JyVcozy_KSQEAGgsEXg  \n永久离线有效！'
    expect(extractFkssj1TokenFromText(rawText)).toBe('fkssj1.eJzLSM3JyVcozy_KSQEAGgsEXg')
    expect(detectShareInputKind(rawText)).toBe('fkssj1')
    expect(detectShareInputKind('{"v":1,"tabs":["island"],"delta":{}}')).toBe('json')
    expect(detectShareInputKind('   ')).toBe('empty')
    expect(detectShareInputKind('随便一段非分享码文本')).toBe('unknown')

    const friendly = buildFriendlyShareCopyText(
      'fkssj1.abc_123-XYZ',
      ['island', 'cityWar'],
      '测试大号'
    )
    expect(friendly).toContain('fkssj1.abc_123-XYZ')
    expect(friendly).toContain('基地')
    expect(friendly).toContain('城战')
    expect(extractFkssj1TokenFromText(friendly)).toBe('fkssj1.abc_123-XYZ')

    const filename = buildJsonExportFilename('测试/大号:01', ['island', 'guild'])
    expect(filename.endsWith('.json')).toBe(true)
    expect(filename).not.toContain('/')
    expect(filename).not.toContain(':')
  })

  it('将单角色预览确认结果独立写入新内存草稿而不污染原配置引用', () => {
    const originalDraft = {
      island: { factory: { keepStock: 80, produce: false } },
      guild: { aidMode: 'merit' },
    }
    const preview = {
      format: 'fkssj1' as const,
      schemaVersion: 1,
      tabs: ['island'],
      changeCount: 2,
      groups: [],
      strippedPaths: ['proxy.fishManager.baseUrl'],
      ignoredPaths: [],
      expandedPaths: [],
      unknownCatalogRefs: [{ path: 'hero.heroes', catalogKey: 'heroes', value: '新英雄999' }],
      mergedConfig: {
        island: { factory: { keepStock: 12, produce: true } },
        guild: { aidMode: 'merit' },
      },
    }

    const applied = applySharePreviewToDraft(originalDraft, preview)
    expect(applied.nextDraft).toEqual(preview.mergedConfig)
    expect(applied.nextDraft).not.toBe(preview.mergedConfig)
    // 原对象未被原地篡改
    expect(originalDraft.island.factory.keepStock).toBe(80)
    expect(applied.unknownCatalogRefs).toHaveLength(1)
  })

  it('配置分享码预览合并保持 basic.reconnectInterval、basic.taskPriorities 与 demandPriority 路径向后兼容', () => {
    const originalDraft = {
      basic: {
        reconnectInterval: 300000,
        taskPriorities: {},
      },
      island: {
        factory: { demandPriority: ['trade', 'guild', 'resident', 'factory'] },
        farm: { demandPriority: ['trade', 'guild', 'resident', 'factory'] },
      },
    }
    const preview = {
      format: 'fkssj1' as const,
      schemaVersion: 1,
      tabs: ['island'],
      changeCount: 3,
      groups: [],
      strippedPaths: [],
      ignoredPaths: [],
      expandedPaths: [],
      unknownCatalogRefs: [],
      mergedConfig: {
        basic: {
          reconnectInterval: 420000,
          taskPriorities: { P0: ['guild.order:recruit'], P1: ['island.cargo', 'island.resident:deliver'] },
        },
        island: {
          factory: { demandPriority: ['guild', 'trade', 'resident', 'factory'] },
          farm: { demandPriority: ['guild', 'trade', 'resident', 'factory'] },
        },
      },
    }

    const applied = applySharePreviewToDraft(originalDraft, preview)
    expect(applied.nextDraft.basic.reconnectInterval).toBe(420000)
    expect(applied.nextDraft.basic.taskPriorities).toEqual({
      P0: ['guild.order:recruit'],
      P1: ['island.cargo', 'island.resident:deliver'],
    })
    expect(applied.nextDraft.island.factory.demandPriority).toEqual([
      'guild',
      'trade',
      'resident',
      'factory',
    ])
    expect(applied.nextDraft.island.farm.demandPriority).toEqual([
      'guild',
      'trade',
      'resident',
      'factory',
    ])
  })

  it('准确汇总批量预检与批量隔离执行结果并提取失败重试角色 ID 列表', () => {
    const previewSummary = summarizeBatchPreview({
      format: 'json',
      schemaVersion: 1,
      tabs: ['hero'],
      strippedPaths: [],
      ignoredPaths: [],
      summary: { total: 3, readyCount: 2, conflictCount: 1, unchangedCount: 1 },
      results: [
        {
          accountId: 1,
          nickname: '号A',
          currentRevision: 2,
          status: 'ready',
          changeCount: 1,
          groups: [],
          unknownCatalogRefs: [],
          error: '',
        },
        {
          accountId: 2,
          nickname: '号B',
          currentRevision: 3,
          status: 'ready',
          changeCount: 0,
          groups: [],
          unknownCatalogRefs: [],
          error: '',
        },
        {
          accountId: 3,
          nickname: '号C',
          currentRevision: 4,
          status: 'conflict',
          changeCount: 0,
          groups: [],
          unknownCatalogRefs: [],
          error: 'retainMinLevel 不能大于 retainMaxLevel',
        },
      ],
    })
    expect(previewSummary.readyAccountIds).toEqual([1, 2])
    expect(previewSummary.conflictItems).toHaveLength(1)
    expect(previewSummary.conflictItems[0]?.accountId).toBe(3)

    const execSummary = summarizeBatchExecute({
      format: 'json',
      schemaVersion: 1,
      tabs: ['hero'],
      source: 'share_import',
      strippedPaths: [],
      ignoredPaths: [],
      summary: { total: 2, successCount: 1, failedCount: 1 },
      results: [
        {
          accountId: 1,
          nickname: '号A',
          success: true,
          previousRevision: 2,
          configRevision: 3,
          changeCount: 1,
          unknownCatalogRefs: [],
          notifiedEngine: true,
          error: '',
        },
        {
          accountId: 3,
          nickname: '号C',
          success: false,
          previousRevision: 4,
          configRevision: 4,
          changeCount: 0,
          unknownCatalogRefs: [],
          notifiedEngine: false,
          error: 'retainMinLevel 不能大于 retainMaxLevel',
        },
      ],
    })
    expect(execSummary.notifiedCount).toBe(1)
    expect(execSummary.failedAccountIds).toEqual([3])
  })
})

describe('configShareApi REST 契约接缝', () => {
  it('按规范路径与载荷调用导出、单角色预览、批量预检与批量执行接口', async () => {
    const calls: Array<{ url: string; method?: string; body?: any }> = []
    const mockFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      calls.push({
        url,
        method: init?.method,
        body: init?.body ? JSON.parse(String(init.body)) : undefined,
      })
      return new Response(
        JSON.stringify({
          code: 200,
          success: true,
          data: { ok: true, url },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    }) as typeof fetch

    const api = createConfigShareApi(mockFetch)
    await api.exportShare({ accountId: 1, tabs: ['island'] })
    await api.previewShare({ targetAccountId: 2, shareText: 'fkssj1.abc' })
    await api.previewBatchPatch({ targetAccountIds: [2, 3], shareText: 'fkssj1.abc' })
    await api.executeBatchPatch({
      sourceAccountId: 1,
      targetAccountIds: [2, 3],
      tabs: ['island'],
      source: 'copy_from',
    })

    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual([
      'POST /api/console/share/export',
      'POST /api/console/share/preview',
      'POST /api/console/batch-patch/preview',
      'POST /api/console/batch-patch',
    ])
    expect(calls[3]?.body).toMatchObject({
      sourceAccountId: 1,
      targetAccountIds: [2, 3],
      tabs: ['island'],
      source: 'copy_from',
    })
  })
})
