import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const SRC_ROOT = path.resolve(__dirname, '..')

function readSrc(relPath: string): string {
  return fs.readFileSync(path.join(SRC_ROOT, relPath), 'utf-8')
}

function listProductionSrcFiles(dir: string = SRC_ROOT): string[] {
  const out: string[] = []
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) {
      if (entry.name === '__tests__') continue
      out.push(...listProductionSrcFiles(full))
    } else if (/\.(ts|vue)$/.test(entry.name)) {
      out.push(path.relative(SRC_ROOT, full).replace(/\\/g, '/'))
    }
  }
  return out.sort()
}

function extractRelativeStoreImports(source: string): string[] {
  const matches: string[] = []
  const re = /from\s+['"]\.\/([a-zA-Z0-9_-]+)['"]/g
  let m: RegExpExecArray | null
  while ((m = re.exec(source)) !== null) {
    matches.push(m[1])
  }
  return matches
}

function findDirectedGraphCycles(graph: Map<string, string[]>): string[][] {
  const visited = new Set<string>()
  const onStack = new Set<string>()
  const stack: string[] = []
  const cycles: string[][] = []

  function dfs(node: string): void {
    visited.add(node)
    onStack.add(node)
    stack.push(node)
    for (const next of graph.get(node) ?? []) {
      if (!graph.has(next)) continue
      if (!visited.has(next)) {
        dfs(next)
      } else if (onStack.has(next)) {
        const idx = stack.indexOf(next)
        cycles.push([...stack.slice(idx), next])
      }
    }
    stack.pop()
    onStack.delete(node)
  }

  for (const node of graph.keys()) {
    if (!visited.has(node)) dfs(node)
  }
  return cycles
}

describe('前端静态架构守卫：拦截死托底编辑器、重复封装、硬编码回潮与 Store 环依赖 (#373)', () => {
  const prodFiles = listProductionSrcFiles()

  it('严禁已删除死托底编辑器在 ConfigFieldControl.vue 与 CityWarFleetOrdersSlot.vue 回潮', () => {
    const fieldControlSrc = readSrc('components/config/ConfigFieldControl.vue')
    const cityWarSlotSrc = readSrc('components/config/CityWarFleetOrdersSlot.vue')

    // 必须通过专用子编辑器注册表委派全部 5 类专用字段
    for (const key of ['hostingTime', 'taskPriorities', 'formations', 'supplyHeroes', 'trialPlans']) {
      expect(fieldControlSrc).toContain(`getDedicatedSubEditor('${key}')`)
    }

    // 拦截已被专用子编辑器替代的死托底类与脚本回潮
    const forbiddenFieldControlTokens = [
      'class="hosting-editor"',
      'class="trial-affix-list"',
      'class="plan-pill"',
      'class="formation-card"',
      'parseHostingTimeMask',
      'serializeHostingTimeMask',
      'moveTaskPriorityItem',
      'addFormationPlan',
      'addSupplyHero',
      'addTrialAffix',
    ]
    for (const token of forbiddenFieldControlTokens) {
      expect(
        fieldControlSrc,
        `ConfigFieldControl.vue 疑似回潮死托底编辑器特征: ${token}`
      ).not.toContain(token)
    }

    // CityWarFleetOrdersSlot.vue 须保持薄槽位包装
    expect(cityWarSlotSrc).toContain("getDedicatedSubEditor('cityWarOrders')")
    expect(cityWarSlotSrc.split('\n').length).toBeLessThanOrEqual(60)
  })

  it('严禁重复 /capabilities 端点封装、formatCapabilityBadgeText 与基础工具函数复制回潮', () => {
    const capabilitiesEndpointFiles = prodFiles.filter((rel) =>
      /\/api\/game-accounts\/[^'"`\s]+\/capabilities/.test(readSrc(rel))
    )
    expect(capabilitiesEndpointFiles).toEqual(['api/accountCapabilitiesApi.ts'])

    const badgeDefFiles = prodFiles.filter((rel) =>
      /\bfunction\s+formatCapabilityBadgeText\b/.test(readSrc(rel))
    )
    expect(badgeDefFiles).toEqual(['engine/capabilities.ts'])

    const deepCloneDefFiles = prodFiles.filter((rel) =>
      /\bfunction\s+deepClone\b/.test(readSrc(rel))
    )
    expect(deepCloneDefFiles).toEqual(['utils/shared.ts'])

    const formatLocalTimeDefFiles = prodFiles.filter((rel) =>
      /\bfunction\s+(formatLocalDateTime|formatTime)\s*\(/.test(readSrc(rel))
    )
    expect(formatLocalTimeDefFiles).toEqual(['utils/shared.ts'])

    // 410 Gone 游标回退仅收敛于 api/runtimeLogsApi.ts 与 api/httpClient.ts，组件不得重复捕获
    const cursorExpiredComponentFiles = prodFiles.filter(
      (rel) => rel.startsWith('components/') && readSrc(rel).includes('CursorExpiredError')
    )
    expect(cursorExpiredComponentFiles).toEqual([])
  })

  it('严禁硬编码任务映射、25 卡清单、需求源标签与零钻石红线清单回潮（须唯一源自 @assets/*.json）', () => {
    const schedulerSrc = readSrc('engine/schedulerOverviewDomain.ts')
    expect(schedulerSrc).toContain("from './capabilities'")
    expect(schedulerSrc).not.toContain('TASK_PREFIX_TO_MODULE_CARD')
    expect(schedulerSrc).not.toMatch(/const\s+DEMAND_SOURCE_LABELS\s*=/)

    const logDrawerDomainSrc = readSrc('engine/logDrawerDomain.ts')
    expect(logDrawerDomainSrc).toContain("from './capabilities'")
    expect(logDrawerDomainSrc).not.toMatch(/const\s+DEFAULT_LOG_CARD_MODULES\s*=\s*\[/)
    expect(logDrawerDomainSrc).not.toMatch(/const\s+CAPSULE_SHORT_LABELS\s*=\s*\{/)

    const configDisplaySrc = readSrc('engine/configDisplayDomain.ts')
    expect(configDisplaySrc).toContain("from './capabilities'")
    expect(configDisplaySrc).not.toMatch(/const\s+DEMAND_SOURCE_LABELS\s*=/)

    const capabilitiesSrc = readSrc('engine/capabilities.ts')
    expect(capabilitiesSrc).toContain("from '@assets/capabilities.json'")
    expect(capabilitiesSrc).toContain('CAPABILITIES_ASSET.zeroDiamondRedline')
    expect(capabilitiesSrc).not.toMatch(/ZERO_DIAMOND_REDLINE_EXACT_PATHS\s*=\s*new\s+Set\s*\(\s*\[/)

    const taskPrioritiesSrc = readSrc('engine/subEditors/taskPrioritiesDomain.ts')
    expect(taskPrioritiesSrc).toContain("from '@assets/editors.json'")
    expect(taskPrioritiesSrc).not.toContain('FALLBACK_DEFAULT_GROUPS')
  })

  it('LogDrawer.vue 保持薄容器编排且不直调接口，consoleStore 子 Store 严格单向无环且保持 WorldMapCanvas 内聚', () => {
    const logDrawerSrc = readSrc('components/logs/LogDrawer.vue')
    expect(logDrawerSrc.split('\n').length).toBeLessThanOrEqual(350)
    expect(logDrawerSrc).not.toContain('runtimeLogsApi')
    expect(logDrawerSrc).not.toContain('gameAccountsApi')
    expect(logDrawerSrc).toContain('useLogDrawerStreams')
    expect(logDrawerSrc).toContain('useLogDrawerCardPrefs')
    expect(logDrawerSrc).toContain('useLogDrawerTaskControls')
    expect(logDrawerSrc).toContain('LogDrawerHeader')

    // Out of Scope 边界保护：WorldMapCanvas 保持内聚完好
    expect(fs.existsSync(path.join(SRC_ROOT, 'components/logs/WorldMapCanvas.vue'))).toBe(true)

    // consoleStore 保持薄聚合门面，不含定时器/监听器或直调 API
    const consoleStoreSrc = readSrc('stores/consoleStore.ts')
    expect(consoleStoreSrc.split('\n').length).toBeLessThanOrEqual(120)
    expect(consoleStoreSrc).not.toContain('setInterval')
    expect(consoleStoreSrc).not.toContain('setTimeout')
    expect(consoleStoreSrc).not.toContain('addEventListener')
    expect(consoleStoreSrc).not.toMatch(/from\s+['"]\.\.\/api\//)

    // stores/ 下所有子 Store 严格无环，且禁止反向导入 consoleStore
    const subStoreNames = [
      'backendHealthStore',
      'rolePollingStore',
      'roleLifecycleStore',
      'redeemCodesStore',
    ]
    const storeGraph = new Map<string, string[]>()
    for (const name of [...subStoreNames, 'consoleStore']) {
      const src = readSrc(`stores/${name}.ts`)
      const deps = extractRelativeStoreImports(src)
      storeGraph.set(name, deps)
      if (name !== 'consoleStore') {
        expect(deps, `子 Store ${name}.ts 严禁反向导入 consoleStore`).not.toContain('consoleStore')
      }
    }
    expect(findDirectedGraphCycles(storeGraph)).toEqual([])
  })
})
