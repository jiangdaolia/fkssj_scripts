import { createRenderer, h, nextTick, type App as VueApp } from 'vue'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { message, Modal } from 'ant-design-vue'
import * as backendHealthApi from '../api/backendHealthApi'
import type { BackendRuntimeHealth } from '../api/backendHealthApi'
import {
  checkBackendHealthOnce,
  consoleStore,
  startBackendHealthChecks,
  stopBackendHealthChecks,
  stopHomePollingLoop,
} from '../stores/consoleStore'
import { gameAccountsApi } from '../api/gameAccountsApi'
import { redeemCodesApi } from '../api/redeemCodesApi'
import * as desiredConfigStoreModule from '../stores/desiredConfigStore'
import App from '../App.vue'

vi.mock('ant-design-vue', () => ({
  message: {
    error: vi.fn(),
    info: vi.fn(),
    success: vi.fn(),
    warning: vi.fn(),
  },
  Modal: {
    confirm: vi.fn(),
    info: vi.fn(),
    success: vi.fn(),
  },
}))

vi.mock('ant-design-vue/es/locale/zh_CN', () => ({
  default: {},
}))

vi.mock('../views/HomeView.vue', () => ({
  default: { name: 'HomeViewStub', render: () => h('div', { class: 'home-stub' }) },
}))
vi.mock('../views/ConfigCenterView.vue', () => ({
  default: { name: 'ConfigCenterViewStub', render: () => h('div', { class: 'config-stub' }) },
}))
vi.mock('../components/RoleFormModal.vue', () => ({
  default: { name: 'RoleFormModalStub', render: () => null },
}))
vi.mock('../components/RedeemCodeDrawer.vue', () => ({
  default: { name: 'RedeemCodeDrawerStub', render: () => null },
}))
vi.mock('../components/CatalogOverridesDrawer.vue', () => ({
  default: { name: 'CatalogOverridesDrawerStub', render: () => null },
}))
vi.mock('../components/logs/LogDrawer.vue', () => ({
  default: { name: 'LogDrawerStub', render: () => null },
}))

interface RenderNode {
  tag: string
  text: string
  props: Record<string, unknown>
  children: RenderNode[]
  parent: RenderNode | null
}

function renderNode(tag: string, text = ''): RenderNode {
  return { tag, text, props: {}, children: [], parent: null }
}

function removeNode(node: RenderNode): void {
  if (!node.parent) return
  const siblings = node.parent.children
  const idx = siblings.indexOf(node)
  if (idx >= 0) siblings.splice(idx, 1)
  node.parent = null
}

const renderer = createRenderer<RenderNode, RenderNode>({
  createElement: (tag) => renderNode(tag),
  createText: (text) => renderNode('#text', text),
  createComment: () => renderNode('#comment'),
  setText: (node, text) => {
    node.text = text
  },
  setElementText: (node, text) => {
    node.text = text
    node.children = []
  },
  patchProp: (node, key, _, value) => {
    node.props[key] = value
  },
  insert: (node, parent, anchor) => {
    removeNode(node)
    const index = anchor ? parent.children.indexOf(anchor) : parent.children.length
    parent.children.splice(index, 0, node)
    node.parent = parent
  },
  remove: removeNode,
  parentNode: (node) => node.parent,
  nextSibling: (node) => node.parent?.children[node.parent.children.indexOf(node) + 1] ?? null,
})

function allNodes(node: RenderNode): RenderNode[] {
  return [node, ...node.children.flatMap(allNodes)]
}

function collectText(node: RenderNode): string {
  return allNodes(node)
    .map((item) => item.text)
    .join(' ')
    .replace(/\s+/g, ' ')
    .trim()
}

function makeHealth(overrides: Partial<BackendRuntimeHealth> = {}): BackendRuntimeHealth {
  return {
    pid: 24680,
    startedAtMs: Date.UTC(2026, 11, 14, 14, 30, 5),
    bootGitHead: '007ccb4111111111111111111111111111111111',
    currentGitHead: '007ccb4111111111111111111111111111111111',
    stale: false,
    reasons: [],
    staleSummary: '',
    restartCommand: './scripts/restart_console.sh',
    ...overrides,
  }
}

class FakeEventTarget {
  private listeners = new Map<string, Set<() => void>>()
  addEventListener = vi.fn((event: string, listener: () => void) => {
    let set = this.listeners.get(event)
    if (!set) {
      set = new Set()
      this.listeners.set(event, set)
    }
    set.add(listener)
  })
  removeEventListener = vi.fn((event: string, listener: () => void) => {
    this.listeners.get(event)?.delete(listener)
  })
  dispatch(event: string): void {
    for (const listener of [...(this.listeners.get(event) ?? [])]) {
      listener()
    }
  }
  listenerCount(event: string): number {
    return this.listeners.get(event)?.size ?? 0
  }
}

let mountedApp: VueApp<RenderNode> | undefined

function mountApp(): RenderNode {
  const root = renderNode('root')
  const app = renderer.createApp(App)
  app.component('a-config-provider', (_, { slots }) => h('div', slots.default?.()))
  app.mount(root)
  mountedApp = app
  return root
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.setSystemTime(1_700_000_000_000)
  vi.clearAllMocks()
  consoleStore.backendRuntimeHealth = null
  consoleStore.roles = []
  consoleStore.redeemCodes = []
})

afterEach(() => {
  mountedApp?.unmount()
  mountedApp = undefined
  stopBackendHealthChecks()
  stopHomePollingLoop()
  consoleStore.backendRuntimeHealth = null
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  vi.useRealTimers()
})

describe('后端进程过期守护（consoleStore 轮询与事件驱动）', () => {
  it('getBackendRuntimeHealth 以 no-store 拉取 /api/health 并解析 data.runtime', async () => {
    const runtime = makeHealth({ stale: true, reasons: ['frontend_dist_rebuilt'] })
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ code: 200, success: true, data: { status: 'ok', runtime } }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    )
    vi.stubGlobal('fetch', fetchMock)

    const result = await backendHealthApi.getBackendRuntimeHealth()
    expect(fetchMock).toHaveBeenCalledWith('/api/health', { cache: 'no-store' })
    expect(result).toEqual(runtime)
  })

  it('支持首屏拉取、2s 节流防抖、focus/visibilitychange 触发、15s 轮询与卸载清理', async () => {
    const fakeWindow = new FakeEventTarget()
    const fakeDocument = Object.assign(new FakeEventTarget(), { hidden: false })
    vi.stubGlobal('window', fakeWindow)
    vi.stubGlobal('document', fakeDocument)

    const freshHealth = makeHealth({ stale: false })
    const staleHealth = makeHealth({
      stale: true,
      reasons: ['git_head_changed'],
      staleSummary: '仓库代码已切换到新提交（007ccb4 → abc1234），当前运行中的后端进程尚未重启',
    })
    const probeSpy = vi
      .spyOn(backendHealthApi, 'getBackendRuntimeHealth')
      .mockResolvedValueOnce(freshHealth)
      .mockResolvedValue(staleHealth)

    // 重复调用 startBackendHealthChecks 必须幂等，不重复绑定监听或创建多定时器
    startBackendHealthChecks()
    startBackendHealthChecks()
    await vi.advanceTimersByTimeAsync(0)

    expect(probeSpy).toHaveBeenCalledTimes(2) // 两次 start 的首屏 force 检查
    expect(fakeWindow.addEventListener).toHaveBeenCalledTimes(1)
    expect(fakeDocument.addEventListener).toHaveBeenCalledTimes(1)
    expect(fakeWindow.listenerCount('focus')).toBe(1)
    expect(fakeDocument.listenerCount('visibilitychange')).toBe(1)

    // 2s 内 focus 与 visibilitychange 应被节流防抖拦截
    fakeWindow.dispatch('focus')
    fakeDocument.dispatch('visibilitychange')
    await vi.advanceTimersByTimeAsync(0)
    expect(probeSpy).toHaveBeenCalledTimes(2)

    // 超过 2s 后 focus 触发一次复检
    vi.advanceTimersByTime(2_100)
    fakeWindow.dispatch('focus')
    await vi.advanceTimersByTimeAsync(0)
    expect(probeSpy).toHaveBeenCalledTimes(3)
    expect(consoleStore.backendRuntimeHealth?.stale).toBe(true)

    // 页面隐藏时 visibilitychange 不触发，切回可见且超过 2s 时触发
    vi.advanceTimersByTime(2_100)
    fakeDocument.hidden = true
    fakeDocument.dispatch('visibilitychange')
    await vi.advanceTimersByTimeAsync(0)
    expect(probeSpy).toHaveBeenCalledTimes(3)

    fakeDocument.hidden = false
    fakeDocument.dispatch('visibilitychange')
    await vi.advanceTimersByTimeAsync(0)
    expect(probeSpy).toHaveBeenCalledTimes(4)

    // 推进到 15s 轮询点触发一次周期复检
    await vi.advanceTimersByTimeAsync(11_000)
    expect(probeSpy).toHaveBeenCalledTimes(5)

    // 停止检查后清理监听与定时器，后续事件和计时均不再触发
    stopBackendHealthChecks()
    expect(fakeWindow.removeEventListener).toHaveBeenCalledTimes(1)
    expect(fakeDocument.removeEventListener).toHaveBeenCalledTimes(1)
    expect(fakeWindow.listenerCount('focus')).toBe(0)
    expect(fakeDocument.listenerCount('visibilitychange')).toBe(0)

    await vi.advanceTimersByTimeAsync(30_000)
    fakeWindow.dispatch('focus')
    fakeDocument.dispatch('visibilitychange')
    await vi.advanceTimersByTimeAsync(0)
    expect(probeSpy).toHaveBeenCalledTimes(5)
  })

  it('网络异常时静默降级不抛错，并在非浏览器/Node 环境下安全运行', async () => {
    vi.stubGlobal('window', undefined)
    vi.stubGlobal('document', undefined)

    const existing = makeHealth({ pid: 9999, stale: false })
    consoleStore.backendRuntimeHealth = existing

    const probeSpy = vi
      .spyOn(backendHealthApi, 'getBackendRuntimeHealth')
      .mockRejectedValue(new Error('network down'))

    await expect(checkBackendHealthOnce(true)).resolves.toBeUndefined()
    expect(consoleStore.backendRuntimeHealth).toEqual(existing)

    expect(() => startBackendHealthChecks()).not.toThrow()
    await vi.advanceTimersByTimeAsync(0)
    expect(probeSpy).toHaveBeenCalledTimes(2)
    expect(() => stopBackendHealthChecks()).not.toThrow()
  })
})

describe('App.vue 后端进程过期警示横幅', () => {
  beforeEach(() => {
    vi.spyOn(gameAccountsApi, 'listAccounts').mockResolvedValue([])
    vi.spyOn(gameAccountsApi, 'getPlayerRecords').mockResolvedValue([])
    vi.spyOn(redeemCodesApi, 'listRedeemCodes').mockResolvedValue({
      items: [],
      ineligibleAccounts: [],
    })
    vi.spyOn(desiredConfigStoreModule, 'loadCatalogOverrides').mockResolvedValue()
  })

  it('stale=false 时隐藏横幅，stale=true 时展示 PID、格式化启动时间、原因与命令代码块并支持复制提示', async () => {
    const staleHealth = makeHealth({
      pid: 51234,
      startedAtMs: Date.UTC(2026, 11, 14, 14, 30, 5),
      stale: true,
      reasons: ['git_head_changed', 'backend_code_modified'],
      staleSummary:
        '仓库代码已切换到新提交（007ccb4 → abc1234）、后端代码文件已修改，当前运行中的后端进程尚未重启',
      restartCommand: './scripts/restart_console.sh',
    })

    vi.spyOn(backendHealthApi, 'getBackendRuntimeHealth').mockResolvedValue(
      makeHealth({ stale: false })
    )

    const root = mountApp()
    await vi.advanceTimersByTimeAsync(0)
    await nextTick()

    // stale=false 时不展示警示横幅
    const initialAlert = allNodes(root).find((node) => node.props.role === 'alert')
    expect(initialAlert).toBeUndefined()

    // 切换为 stale=true 后展示完整横幅内容
    consoleStore.backendRuntimeHealth = staleHealth
    await nextTick()

    const alertNode = allNodes(root).find((node) => node.props.role === 'alert')
    expect(alertNode).toBeDefined()
    const alertText = collectText(alertNode!)
    const expectedStartedText = new Date(staleHealth.startedAtMs).toLocaleString('zh-CN', {
      hour12: false,
    })

    expect(alertText).toContain('后端进程版本过期，请重启服务')
    expect(alertText).toContain('PID 51234')
    expect(alertText).toContain(expectedStartedText)
    expect(alertText).toContain(staleHealth.staleSummary)

    const codeNode = allNodes(alertNode!).find((node) => node.tag === 'code')
    expect(codeNode).toBeDefined()
    expect(collectText(codeNode!)).toBe('./scripts/restart_console.sh')

    const copyBtn = allNodes(alertNode!).find(
      (node) => node.tag === 'button' && collectText(node).includes('复制重启命令')
    )
    expect(copyBtn).toBeDefined()

    // 剪贴板可用时复制成功并使用 message.success 轻提示，不弹阻断式 Modal.success
    const writeText = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal('navigator', { clipboard: { writeText } })
    await (copyBtn!.props.onClick as () => Promise<void>)()
    expect(writeText).toHaveBeenCalledWith('./scripts/restart_console.sh')
    expect(message.success).toHaveBeenCalledTimes(1)
    expect(Modal.success).not.toHaveBeenCalled()

    // 剪贴板写入抛错时优雅降级为 message.info
    writeText.mockRejectedValueOnce(new Error('permission denied'))
    await (copyBtn!.props.onClick as () => Promise<void>)()
    expect(message.info).toHaveBeenCalledTimes(1)

    // 无 clipboard API 时同样降级为 message.info
    vi.stubGlobal('navigator', {})
    await (copyBtn!.props.onClick as () => Promise<void>)()
    expect(message.info).toHaveBeenCalledTimes(2)
    expect(Modal.info).not.toHaveBeenCalled()

    // 卸载 App.vue 时应清理轮询与定时器
    mountedApp?.unmount()
    mountedApp = undefined
    expect(vi.getTimerCount()).toBe(0)
  })
})
