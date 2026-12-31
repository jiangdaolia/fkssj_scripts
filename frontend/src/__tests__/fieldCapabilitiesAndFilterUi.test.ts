import { createRenderer, defineComponent, h, nextTick, type App, type Component } from 'vue'
import { afterEach, describe, expect, it, vi } from 'vitest'
import ConfigFieldControl from '../components/config/ConfigFieldControl.vue'
import ConfigSearchModal from '../components/config/ConfigSearchModal.vue'
import CardManagerModal from '../components/logs/CardManagerModal.vue'
import LogModuleCard from '../components/logs/LogModuleCard.vue'
import ConfigCenterView from '../views/ConfigCenterView.vue'
import {
  ONLY_IMPLEMENTED_STORAGE_KEY,
  deriveAccountCapabilitiesFromModules,
  getFieldCapability,
  getFieldCapabilityTooltip,
  getSectionProgress,
  isFieldImplementedOrPartial,
  isZeroDiamondRedlineField,
  loadOnlyImplementedFilter,
  saveOnlyImplementedFilter,
} from '../engine/capabilities'
import { projectModuleCards, sanitizeCardPreferences, createEmptyRuntimeProjectionState } from '../engine/logDrawerDomain'
import {
  DEFAULT_SEED_CATALOG,
  FIELD_BY_PATH,
  SCHEMA_TABS,
  cloneDefaultDesiredConfig,
} from '../engine/schemaEngine'
import { consoleStore } from '../stores/consoleStore'
import { desiredConfigStore } from '../stores/desiredConfigStore'
import type { AccountCapabilitiesPayload, SearchHit } from '../types/desiredConfig'

vi.mock('ant-design-vue', () => ({
  message: { error: vi.fn(), info: vi.fn(), success: vi.fn(), warning: vi.fn() },
  Modal: { confirm: vi.fn() },
}))

interface RenderNode {
  tag: string
  text: string
  props: Record<string, unknown>
  style: Record<string, string>
  children: RenderNode[]
  parent: RenderNode | null
}

function createMemoryNode(tag: string, text = ''): RenderNode {
  return { tag, text, props: {}, style: {}, children: [], parent: null }
}

function removeMemoryNode(node: RenderNode): void {
  if (!node.parent) return
  const idx = node.parent.children.indexOf(node)
  if (idx >= 0) node.parent.children.splice(idx, 1)
  node.parent = null
}

const memoryRenderer = createRenderer<RenderNode, RenderNode>({
  createElement: (tag) => createMemoryNode(tag),
  createText: (text) => createMemoryNode('#text', text),
  createComment: () => createMemoryNode('#comment'),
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
    removeMemoryNode(node)
    const index = anchor ? parent.children.indexOf(anchor) : parent.children.length
    parent.children.splice(index, 0, node)
    node.parent = parent
  },
  remove: removeMemoryNode,
  parentNode: (node) => node.parent,
  nextSibling: (node) => node.parent?.children[node.parent.children.indexOf(node) + 1] ?? null,
})

function collectNodes(node: RenderNode): RenderNode[] {
  return [node, ...node.children.flatMap(collectNodes)]
}

function collectText(node: RenderNode): string {
  return collectNodes(node)
    .map((item) => item.text)
    .join('')
    .replace(/\s+/g, ' ')
    .trim()
}

function registerAntStubs(app: App<RenderNode>): void {
  const passThrough = (name: string, tag: string) =>
    defineComponent({
      name,
      inheritAttrs: false,
      setup(_, { attrs, slots }) {
        return () =>
          h(
            tag,
            attrs,
            [
              slots.title?.(),
              slots.default?.(),
              slots.content?.(),
              slots.footer?.(),
            ].filter(Boolean)
          )
      },
    })

  app.component(
    'ASwitch',
    defineComponent({
      name: 'ASwitch',
      inheritAttrs: false,
      props: {
        checked: Boolean,
        disabled: Boolean,
        checkedChildren: String,
        unCheckedChildren: String,
      },
      emits: ['change'],
      setup(props, { attrs, emit }) {
        return () =>
          h('stub-switch', {
            ...attrs,
            checked: props.checked,
            disabled: props.disabled,
            onTriggerChange: (nextVal: boolean) => emit('change', nextVal),
          })
      },
    })
  )

  app.component(
    'ACheckbox',
    defineComponent({
      name: 'ACheckbox',
      inheritAttrs: false,
      props: { checked: Boolean },
      emits: ['update:checked', 'change'],
      setup(props, { attrs, emit, slots }) {
        return () =>
          h(
            'stub-checkbox',
            {
              ...attrs,
              checked: props.checked,
              onToggle: (nextVal: boolean) => {
                emit('update:checked', nextVal)
                emit('change', { target: { checked: nextVal } })
              },
            },
            slots.default?.()
          )
      },
    })
  )

  app.component(
    'AButton',
    defineComponent({
      name: 'AButton',
      inheritAttrs: false,
      setup(_, { attrs, slots }) {
        return () => h('button', attrs, slots.default?.())
      },
    })
  )

  app.component(
    'AModal',
    defineComponent({
      name: 'AModal',
      props: { open: Boolean, title: String },
      setup(props, { slots }) {
        return () =>
          props.open
            ? h('div', { class: 'stub-modal' }, [
                props.title ? h('div', { class: 'stub-modal-title' }, props.title) : null,
                slots.default?.(),
                slots.footer?.(),
              ])
            : null
      },
    })
  )

  app.component(
    'AInput',
    defineComponent({
      name: 'AInput',
      inheritAttrs: false,
      props: { value: [String, Number], placeholder: String },
      emits: ['update:value', 'change'],
      setup(props, { attrs, emit }) {
        return () =>
          h('input', {
            ...attrs,
            value: props.value,
            placeholder: props.placeholder,
            onSetInput: (val: string) => {
              emit('update:value', val)
              emit('change', { target: { value: val } })
            },
          })
      },
    })
  )

  app.component(
    'ATooltip',
    defineComponent({
      name: 'ATooltip',
      props: { title: String },
      setup(props, { slots }) {
        return () => h('stub-tooltip', { title: props.title }, slots.default?.())
      },
    })
  )

  app.component(
    'AEmpty',
    defineComponent({
      name: 'AEmpty',
      props: { description: String },
      setup(props) {
        return () => h('div', { class: 'stub-empty' }, props.description || '')
      },
    })
  )

  app.component(
    'AAlert',
    defineComponent({
      name: 'AAlert',
      props: { message: String, description: String },
      setup(props, { slots }) {
        return () =>
          h('div', { class: 'stub-alert' }, [
            props.message || '',
            props.description || '',
            slots.message?.(),
            slots.default?.(),
          ])
      },
    })
  )

  for (const [name, tag] of [
    ['ASpin', 'div'],
    ['ASelect', 'select'],
    ['AInputNumber', 'input'],
    ['ATag', 'span'],
    ['ACheckableTag', 'span'],
    ['ARadio', 'label'],
    ['ARadioGroup', 'div'],
    ['ARadioButton', 'label'],
    ['ACheckboxGroup', 'div'],
    ['APopover', 'div'],
    ['APopconfirm', 'div'],
    ['ATabs', 'div'],
    ['ATabPane', 'div'],
    ['ADrawer', 'div'],
    ['ATextarea', 'textarea'],
    ['AForm', 'form'],
    ['AFormItem', 'div'],
    ['ARow', 'div'],
    ['ACol', 'div'],
  ] as const) {
    app.component(name, passThrough(name, tag))
  }
}

const mountedApps: App<RenderNode>[] = []

async function mountComponent(component: Component, props: Record<string, any> = {}) {
  const root = createMemoryNode('root')
  const app = memoryRenderer.createApp({
    render: () => h(component, props),
  })
  registerAntStubs(app)
  app.mount(root)
  mountedApps.push(app)
  await nextTick()
  return { root, app }
}

function buildSampleCapabilities(engineType: 'wechat_vision' | 'mock'): AccountCapabilitiesPayload {
  return deriveAccountCapabilitiesFromModules(
    engineType,
    {
      'island.basic': 'connected',
      'island.building': 'connected',
      'island.farm': 'connected',
      'island.cargo': 'connected',
      'hero.freeRecruit': 'connected',
      'battle.trial': 'connected',
    },
    [
      'basic.reconnectInterval',
      'basic.hostingTime',
      'basic.taskPriorities',
      'island.building.enabled',
      'island.building.collect',
      'island.farm.enabled',
      'island.farm.harvest',
      'island.farm.plantingEnabled',
      'island.farm.plantMode',
      'island.farm.demandPriority',
      'island.farm.cropSettings',
      'island.farm.seedFactory',
      'island.cargo',
      'island.cargoDailyLoadLimit',
      'hero.recruit.enabled',
      'battle.trial.enabled',
    ]
  )
}

function createMemoryStorage(): Storage {
  const map = new Map<string, string>()
  return {
    get length() {
      return map.size
    },
    clear: () => map.clear(),
    getItem: (k: string) => (map.has(k) ? map.get(k)! : null),
    key: (i: number) => Array.from(map.keys())[i] ?? null,
    removeItem: (k: string) => {
      map.delete(k)
    },
    setItem: (k: string, v: string) => {
      map.set(k, String(v))
    },
  }
}

const originalLocalStorage = globalThis.localStorage
const originalWindow = (globalThis as any).window

afterEach(() => {
  while (mountedApps.length > 0) {
    mountedApps.pop()?.unmount()
  }
  Object.defineProperty(globalThis, 'localStorage', {
    value: originalLocalStorage,
    configurable: true,
    writable: true,
  })
  Object.defineProperty(globalThis, 'window', {
    value: originalWindow,
    configurable: true,
    writable: true,
  })
  vi.restoreAllMocks()
})

describe('字段级能力工具与本地筛选持久化 (ADR-0029 / #222)', () => {
  it('mock 与 wechat_vision 角色在字段级、分组进度与页签上同口径，仅 logCards 保留 mock 标识', () => {
    const realCaps = buildSampleCapabilities('wechat_vision')
    const mockCaps = buildSampleCapabilities('mock')

    expect(getFieldCapability(realCaps, 'island.building.collect')).toBe('connected')
    expect(getFieldCapability(realCaps, 'island.building.build')).toBe('unimplemented')
    expect(getFieldCapability(realCaps, '@recruit')).toBe('partial')

    // mock 角色字段状态绝不覆盖成 'mock'，始终反映真实引擎实现状态
    expect(getFieldCapability(mockCaps, 'island.building.collect', 'mock')).toBe('connected')
    expect(getFieldCapability(mockCaps, 'island.building.build', 'mock')).toBe('unimplemented')
    expect(getFieldCapability(mockCaps, '@recruit', 'mock')).toBe('partial')
    expect(mockCaps.logCards['工厂']).toBe('mock')
    expect(realCaps.logCards['建筑']).toBe('partial')
    expect(realCaps.logCards['贸易港口']).toBe('connected')

    expect(getSectionProgress(realCaps, 'island', '建筑')).toEqual({
      status: 'partial',
      implementedCount: 2,
      totalCount: 8,
      label: '部分实现 2/8',
    })
    expect(getSectionProgress(mockCaps, 'island', '建筑', 'mock')).toEqual({
      status: 'partial',
      implementedCount: 2,
      totalCount: 8,
      label: '部分实现 2/8',
    })
    expect(isFieldImplementedOrPartial('connected')).toBe(true)
    expect(isFieldImplementedOrPartial('partial')).toBe(true)
    expect(isFieldImplementedOrPartial('unimplemented')).toBe(false)
    expect(isFieldImplementedOrPartial('mock')).toBe(false)
  })

  it('红线开关中文提示准确覆盖零钻石/零付费说明，且本地筛选容错无 localStorage 环境', () => {
    for (const redlinePath of [
      'basic.diamondThreshold',
      'basic.diamondDailyLimit',
      'island.homeland.workshop.buyDiamonds',
      'island.dailyGold.enabled',
      'island.dailyGold.times',
      'island.discountShop.enabled',
      'island.discountShop.discounts',
      'island.discountShop.products',
      'island.discountShop.dailyTaskOnly',
      'battle.arena.buyTickets.enabled',
      'battle.arena.buyTickets.weekdays',
      'battle.arena.buyTickets.quantity',
      'battle.trial.heroExp.rubySweep',
      'battle.trial.forge.rubySweep',
      'battle.trial.petExp.rubySweep',
      'world.weekOrder.buyMissing',
      'world.trade.buySpeedItem',
      'activity.riverWaves.buyEnergyDrinks',
      'activity.riverWaves.buyDailyLimit',
      'activity.cardGame.pvpDiamondDailyLimit',
      'welfare.weekLottery.prize',
      'welfare.uniqueLottery.prize',
      'welfare.uniqueLottery.buyTickets',
    ]) {
      expect(isZeroDiamondRedlineField(redlinePath), `红线路径 ${redlinePath} 必须被识别`).toBe(true)
      const tip = getFieldCapabilityTooltip(redlinePath, 'unimplemented')
      expect(tip).toContain('本项目严守零钻石/零付费红线')
    }

    expect(isZeroDiamondRedlineField('island.building.build')).toBe(false)
    expect(getFieldCapabilityTooltip('island.building.build', 'unimplemented')).not.toContain(
      '零钻石'
    )
    expect(getFieldCapabilityTooltip('island.building.collect', 'connected')).toBe(
      '真实执行引擎已接入该配置项'
    )
    expect(getFieldCapabilityTooltip('@recruit', 'partial')).toContain('包含已实现与尚未实现的子开关')

    // 无 localStorage 时安全兜底 false
    expect(loadOnlyImplementedFilter(null)).toBe(false)
    expect(() => saveOnlyImplementedFilter(true, null)).not.toThrow()

    const mem = createMemoryStorage()
    expect(loadOnlyImplementedFilter(mem)).toBe(false)
    saveOnlyImplementedFilter(true, mem)
    expect(mem.getItem(ONLY_IMPLEMENTED_STORAGE_KEY)).toBe('1')
    expect(loadOnlyImplementedFilter(mem)).toBe(true)
  })
})

describe('ConfigFieldControl 去 cf-path-tag、字段级徽标、红线提示与未实现弱化可编辑 (#222)', () => {
  it('彻底移除 cf-path-tag、挂载不可见 data-field-path、同行渲染三态徽标且未实现行可自由切换', async () => {
    const caps = buildSampleCapabilities('wechat_vision')
    const cfg = cloneDefaultDesiredConfig()
    cfg.island.building.enabled = true
    cfg.island.building.build = false

    // 1. 已实现字段：island.building.collect
    const { root: connRoot } = await mountComponent(ConfigFieldControl, {
      field: FIELD_BY_PATH.get('island.building.collect')!,
      config: cfg,
      catalog: DEFAULT_SEED_CATALOG,
      capabilities: caps,
    })
    const connText = collectText(connRoot)
    expect(connText).toContain('自动领取产出')
    expect(connText).toContain('已实现')
    expect(connText).not.toContain('island.building.collect')
    const connRow = collectNodes(connRoot).find((n) =>
      String(n.props.class || '').includes('config-field-row')
    )!
    expect(connRow.props['data-field-path']).toBe('island.building.collect')
    expect(String(connRow.props.class || '')).not.toContain('is-unimplemented')
    expect(
      collectNodes(connRoot).some((n) => String(n.props.class || '').includes('cf-path-tag'))
    ).toBe(false)

    // 2. 虚拟折叠父开关：@recruit -> 部分实现
    const { root: partialRoot } = await mountComponent(ConfigFieldControl, {
      field: FIELD_BY_PATH.get('@recruit')!,
      config: cfg,
      catalog: DEFAULT_SEED_CATALOG,
      capabilities: caps,
    })
    const partialText = collectText(partialRoot)
    expect(partialText).toContain('部分实现')
    expect(partialText).not.toContain('@recruit')
    const partialBadge = collectNodes(partialRoot).find((n) =>
      String(n.props.class || '').includes('ss-cap-badge')
    )!
    expect(String(partialBadge.props.title || '')).toContain('包含已实现与尚未实现的子开关')

    // 3. 未实现字段：island.building.build -> 轻度弱化但绝不禁用，可正常点击切换
    let changeCount = 0
    const { root: unimplRoot } = await mountComponent(ConfigFieldControl, {
      field: FIELD_BY_PATH.get('island.building.build')!,
      config: cfg,
      catalog: DEFAULT_SEED_CATALOG,
      capabilities: caps,
      onChange: () => {
        changeCount += 1
      },
    })
    const unimplRow = collectNodes(unimplRoot).find((n) =>
      String(n.props.class || '').includes('config-field-row')
    )!
    expect(unimplRow.props['data-field-path']).toBe('island.building.build')
    expect(String(unimplRow.props.class || '')).toContain('is-unimplemented')
    expect(collectText(unimplRoot)).toContain('尚未实现')
    expect(collectText(unimplRoot)).not.toContain('island.building.build')

    const switchNode = collectNodes(unimplRoot).find((n) => n.tag === 'stub-switch')!
    expect(switchNode.props.disabled).toBe(false)
    ;(switchNode.props.onTriggerChange as (v: boolean) => void)(true)
    await nextTick()
    expect(changeCount).toBe(1)
    expect(cfg.island.building.build).toBe(true)

    // 4. 零钻石红线开关：battle.trial.heroExp.rubySweep -> 悬停说明含红线文案
    const { root: redlineRoot } = await mountComponent(ConfigFieldControl, {
      field: FIELD_BY_PATH.get('battle.trial.heroExp.rubySweep')!,
      config: cfg,
      catalog: DEFAULT_SEED_CATALOG,
      capabilities: caps,
    })
    const redlineBadge = collectNodes(redlineRoot).find((n) =>
      String(n.props.class || '').includes('ss-cap-badge')
    )!
    expect(String(redlineBadge.props.title || '')).toContain('本项目严守零钻石/零付费红线')

    // 5. 模拟运行角色（mock）下，已实现字段依然显示「已实现」而非「尚未实现（当前为模拟数据）」
    const mockCaps = buildSampleCapabilities('mock')
    const { root: mockFieldRoot } = await mountComponent(ConfigFieldControl, {
      field: FIELD_BY_PATH.get('island.building.collect')!,
      config: cfg,
      catalog: DEFAULT_SEED_CATALOG,
      capabilities: mockCaps,
    })
    expect(collectText(mockFieldRoot)).toContain('已实现')
    expect(collectText(mockFieldRoot)).not.toContain('模拟数据')
  })
})

describe('ConfigCenterView 静态分组进度与「仅看已实现」筛选持久化 (#222)', () => {
  function setupConfigStore(engineType: 'wechat_vision' | 'mock' = 'wechat_vision') {
    const caps = buildSampleCapabilities(engineType)
    const cfg = cloneDefaultDesiredConfig()
    cfg.island.building.enabled = true
    cfg.island.farm.enabled = true

    consoleStore.roles = [
      {
        id: 1,
        nickname: '主号',
        serverName: '101服',
        engineBinding: { engineType },
      } as any,
    ]
    desiredConfigStore.activeAccountId = 1
    desiredConfigStore.activeTabKey = 'island'
    desiredConfigStore.loading = false
    desiredConfigStore.configDraft = cfg
    desiredConfigStore.capabilities = caps
    desiredConfigStore.catalog = DEFAULT_SEED_CATALOG
    desiredConfigStore.dirtyTick = 0

    Object.defineProperty(globalThis, 'window', {
      value: {
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        setTimeout: globalThis.setTimeout.bind(globalThis),
      },
      configurable: true,
      writable: true,
    })
  }

  it('展示静态分组进度不随开关切换跳数，支持「仅看已实现」默认关闭、持久化、保留 9 页签与全空页签切回全量', async () => {
    const memStorage = createMemoryStorage()
    Object.defineProperty(globalThis, 'localStorage', {
      value: memStorage,
      configurable: true,
      writable: true,
    })
    setupConfigStore('mock')

    const { root } = await mountComponent(ConfigCenterView)
    const initialText = collectText(root)

    // 顶栏清晰标注内置模拟运行，分组进度显示精准静态进度
    expect(initialText).toContain('内置模拟运行')
    expect(initialText).toContain('部分实现 2/8')
    expect(initialText).toContain('部分实现 7/8')

    // 把建筑总开关关掉后，分组标题静态进度仍必须保持「部分实现 2/8」绝不跳数
    desiredConfigStore.configDraft.island.building.enabled = false
    desiredConfigStore.dirtyTick += 1
    await nextTick()
    expect(collectText(root)).toContain('部分实现 2/8')

    // 恢复建筑总开关开启以便检查组内字段过滤
    desiredConfigStore.configDraft.island.building.enabled = true
    desiredConfigStore.dirtyTick += 1
    await nextTick()

    // 默认关闭「仅看已实现」：未实现字段（自动建造）与全未实现分组（博物馆）均可见
    const onlyImplLabel = collectNodes(root).find((n) =>
      String(n.props.class || '').includes('only-impl-toggle')
    )!
    const onlyImplSwitch = collectNodes(onlyImplLabel).find((n) => n.tag === 'stub-switch')!
    expect(onlyImplSwitch.props.checked).toBe(false)
    expect(collectText(root)).toContain('自动建造')
    expect(collectText(root)).toContain('博物馆')

    // 开启「仅看已实现」-> 持久化到 localStorage、隐藏未实现字段与全空分组、保留全部 9 个页签
    ;(onlyImplSwitch.props.onTriggerChange as (v: boolean) => void)(true)
    await nextTick()
    expect(memStorage.getItem(ONLY_IMPLEMENTED_STORAGE_KEY)).toBe('1')

    const filteredText = collectText(root)
    expect(filteredText).toContain('自动领取产出')
    expect(filteredText).not.toContain('自动建造')

    const visibleSectionTitles = collectNodes(root)
      .filter((n) => String(n.props.class || '').includes('cs-title'))
      .map((n) => collectText(n))
    expect(visibleSectionTitles).toEqual(['基础设置', '建筑', '农田', '贸易港口'])
    expect(visibleSectionTitles).not.toContain('博物馆')

    const tabButtons = collectNodes(root).filter((n) =>
      String(n.props.class || '').includes('config-tab-btn')
    )
    expect(tabButtons).toHaveLength(SCHEMA_TABS.length)
    expect(tabButtons).toHaveLength(9)

    // 切至全部未实现的「活动」页签 -> 展示温和空态提示与一键「显示全部配置」按钮
    desiredConfigStore.activeTabKey = 'activity'
    await nextTick()
    const emptyTabText = collectText(root)
    expect(emptyTabText).toContain('暂无已实现配置项')
    expect(emptyTabText).toContain('显示全部配置')

    // 点击「显示全部配置」-> 关闭筛选、更新 localStorage 并立即恢复展示活动分组
    const showAllBtn = collectNodes(root).find(
      (n) => n.tag === 'button' && collectText(n).includes('显示全部配置')
    )!
    ;(showAllBtn.props.onClick as () => void)()
    await nextTick()
    expect(memStorage.getItem(ONLY_IMPLEMENTED_STORAGE_KEY)).toBe('0')
    expect(collectText(root)).not.toContain('暂无已实现配置项')
    expect(
      collectNodes(root).filter((n) =>
        String(n.props.class || '').includes('config-section-block')
      ).length
    ).toBeGreaterThan(0)
  })
})

describe('ConfigSearchModal 去路径、字段级徽标与折叠已实现项搜索解锁 (#222)', () => {
  it('不渲染代码路径、修正自动建造假绿，且开启「仅看已实现」仍可搜出折叠的自动收割并一键解锁', async () => {
    const caps = buildSampleCapabilities('wechat_vision')
    const cfg = cloneDefaultDesiredConfig()
    cfg.island.building.enabled = true
    // 故意关闭农田总开关，使「自动收割」处于前置折叠状态
    cfg.island.farm.enabled = false

    const unlockedHits: SearchHit[] = []
    const { root } = await mountComponent(ConfigSearchModal, {
      open: true,
      config: cfg,
      catalog: DEFAULT_SEED_CATALOG,
      capabilities: caps,
      'onUnlock-and-jump': (hit: SearchHit) => unlockedHits.push(hit),
    })

    const searchInput = collectNodes(root).find((n) => n.tag === 'input')!
    const setInput = searchInput.props.onSetInput as (val: string) => void

    // 1. 搜索「自动建造」：零代码路径展示、字段级徽标为「尚未实现」（彻底修正旧分组假绿）
    setInput('自动建造')
    await nextTick()
    const buildText = collectText(root)
    expect(buildText).toContain('自动建造')
    expect(buildText).toContain('尚未实现')
    expect(buildText).not.toContain('island.building.build')
    expect(
      collectNodes(root).some((n) => String(n.props.class || '').includes('sh-path'))
    ).toBe(false)
    const buildHitNode = collectNodes(root).find(
      (n) => n.props['data-field-path'] === 'island.building.build'
    )!
    expect(buildHitNode).toBeTruthy()
    const buildBadge = collectNodes(buildHitNode).find((n) =>
      String(n.props.class || '').includes('ss-cap-badge')
    )!
    expect(collectText(buildBadge)).toBe('尚未实现')

    // 2. 勾选「仅看已实现」：过滤掉「自动建造」
    const onlyImplCheck = collectNodes(root).find((n) => n.tag === 'stub-checkbox')!
    ;(onlyImplCheck.props.onToggle as (v: boolean) => void)(true)
    await nextTick()
    expect(
      collectNodes(root).some((n) => n.props['data-field-path'] === 'island.building.build')
    ).toBe(false)
    expect(collectText(root)).toContain('「仅看已实现」筛选下暂无匹配项')

    // 3. 在「仅看已实现」开启状态下搜索「自动收割」：仍可搜到被农田总开关折叠的已实现项，并可一键解锁
    setInput('自动收割')
    await nextTick()
    const harvestHitNode = collectNodes(root).find(
      (n) => n.props['data-field-path'] === 'island.farm.harvest'
    )!
    expect(harvestHitNode).toBeTruthy()
    const harvestText = collectText(harvestHitNode)
    expect(harvestText).toContain('自动收割')
    expect(harvestText).toContain('已实现')
    expect(harvestText).toContain('一键开启前置并跳转定位')
    expect(harvestText).not.toContain('island.farm.harvest')

    const unlockBtn = collectNodes(harvestHitNode).find(
      (n) => n.tag === 'button' && collectText(n).includes('一键开启前置并跳转定位')
    )!
    ;(unlockBtn.props.onClick as () => void)()
    await nextTick()
    expect(cfg.island.farm.enabled).toBe(true)
    expect(unlockedHits).toHaveLength(1)
    expect(unlockedHits[0]?.field.path).toBe('island.farm.harvest')
  })

  it('缺失前置条件中的枚举值全部转译为中文选项标签，绝不暴露 demand / custom 等原始代码值', async () => {
    const caps = buildSampleCapabilities('wechat_vision')
    const cfg = cloneDefaultDesiredConfig()
    cfg.island.farm.enabled = true
    cfg.island.farm.plantingEnabled = true
    // 自动种植模式下：农田需求优先级（需 demand）与种子自动加工（需 demand|custom）均因前置未满足被折叠
    cfg.island.farm.plantMode = 'automatic'

    const { root } = await mountComponent(ConfigSearchModal, {
      open: true,
      config: cfg,
      catalog: DEFAULT_SEED_CATALOG,
      capabilities: caps,
    })

    const searchInput = collectNodes(root).find((n) => n.tag === 'input')!
    const setInput = searchInput.props.onSetInput as (val: string) => void

    // 1. 单值前置：农田需求优先级（island.farm.plantMode:demand）
    setInput('农田需求优先级')
    await nextTick()
    const demandPriorityHit = collectNodes(root).find(
      (n) => n.props['data-field-path'] === 'island.farm.demandPriority'
    )!
    expect(demandPriorityHit).toBeTruthy()
    const demandText = collectText(demandPriorityHit)
    expect(demandText).toContain('按需求优先级种植')
    expect(demandText).not.toContain('demand')

    // 2. 多值前置：缺种子时启用选种厂（island.farm.plantMode:demand|custom）
    setInput('选种厂')
    await nextTick()
    const seedFactoryHit = collectNodes(root).find(
      (n) => n.props['data-field-path'] === 'island.farm.seedFactory'
    )!
    expect(seedFactoryHit).toBeTruthy()
    const seedText = collectText(seedFactoryHit)
    expect(seedText).toContain('按需求优先级种植/自定义种植')
    expect(seedText).not.toContain('demand')
    expect(seedText).not.toContain('custom')
  })
})

describe('日志卡片与卡片管理弹窗能力口径核对 (#222)', () => {
  it('LogModuleCard 与 CardManagerModal 准确呈现 partial / connected / mock 口径', async () => {
    const realCaps = buildSampleCapabilities('wechat_vision')
    const realCards = projectModuleCards({
      engineType: 'wechat_vision',
      capabilities: realCaps.logCards,
      projectionState: createEmptyRuntimeProjectionState('wechat_vision'),
      cardPrefs: sanitizeCardPreferences(null),
    })

    const buildingCard = realCards.find((c) => c.module === '建筑')!
    const cargoCard = realCards.find((c) => c.module === '贸易港口')!
    expect(buildingCard.capability).toBe('partial')
    expect(cargoCard.capability).toBe('connected')

    const { root: partialCardRoot } = await mountComponent(LogModuleCard, {
      card: buildingCard,
      nowMs: Date.now(),
      snapshotUpdatedAtMs: Date.now(),
      online: true,
      runStatus: 'running',
      moduleEvents: [],
      moduleEventCount: 0,
    })
    expect(collectText(partialCardRoot)).toContain('部分实现')
    const partialBadge = collectNodes(partialCardRoot).find((n) =>
      String(n.props.class || '').includes('ec-cap-badge')
    )!
    expect(String(partialBadge.props.class || '')).toContain('partial')
    expect(String(partialBadge.props.title || '')).toContain('部分配置项')

    // CardManagerModal 保留 partial 而不误降级为 unimplemented
    const { root: cmRoot } = await mountComponent(CardManagerModal, {
      open: true,
      prefs: sanitizeCardPreferences(null),
      capabilities: realCaps.logCards,
      isMockEngine: false,
    })
    const cmText = collectText(cmRoot)
    expect(cmText).toContain('部分实现')
    expect(cmText).toContain('已实现')

    // 模拟角色卡片展示模拟数据提示
    const mockCards = projectModuleCards({
      engineType: 'mock',
      capabilities: buildSampleCapabilities('mock').logCards,
      projectionState: createEmptyRuntimeProjectionState('mock'),
      cardPrefs: sanitizeCardPreferences(null),
    })
    const { root: mockCardRoot } = await mountComponent(LogModuleCard, {
      card: mockCards.find((c) => c.module === '建筑')!,
      nowMs: Date.now(),
      snapshotUpdatedAtMs: Date.now(),
      online: true,
      runStatus: 'running',
      moduleEvents: [],
      moduleEventCount: 0,
    })
    expect(collectText(mockCardRoot)).toContain('尚未实现（当前为模拟数据）')
    const mockBadge = collectNodes(mockCardRoot).find((n) =>
      String(n.props.class || '').includes('ec-cap-badge')
    )!
    expect(String(mockBadge.props.title || '')).toContain('内置模拟运行')
  })

  it('不差钱商人 (activity.weekOrder) 精准聚合活动页签、分组 1/2、demandSources.weekOrder、活动卡片与零钻石红线', () => {
    const caps = deriveAccountCapabilitiesFromModules(
      'wechat_vision',
      { 'activity.weekOrder': 'connected' },
      ['world.weekOrder.enabled']
    )
    expect(caps.fields?.['world.weekOrder.enabled']).toBe('connected')
    expect(caps.fields?.['world.weekOrder.buyMissing']).toBe('unimplemented')
    expect(isZeroDiamondRedlineField('world.weekOrder.buyMissing')).toBe(true)
    expect(getFieldCapabilityTooltip('world.weekOrder.buyMissing', 'unimplemented')).toContain(
      '零钻石/零付费红线'
    )
    expect(caps.sectionProgress?.['activity:不差钱商人']).toEqual({
      status: 'partial',
      implementedCount: 1,
      totalCount: 2,
      label: '部分实现 1/2',
    })
    expect(caps.demandSources.weekOrder).toBe('connected')
    expect(caps.logCards['活动']).toBe('partial')
    expect(caps.tabs.activity).toEqual({
      status: 'partial',
      label: '部分实现 1/16',
      connectedCount: 1,
      totalCount: 16,
    })
  })
})
