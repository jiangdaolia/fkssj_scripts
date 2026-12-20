import { createRenderer, defineComponent, h, nextTick, type App, type Component } from 'vue'
import { afterEach, describe, expect, it, vi } from 'vitest'
import CatalogOverridesDrawer from '../components/CatalogOverridesDrawer.vue'
import RedeemCodeDrawer from '../components/RedeemCodeDrawer.vue'
import RoleFormModal from '../components/RoleFormModal.vue'
import CityWarFleetOrdersSlot from '../components/config/CityWarFleetOrdersSlot.vue'
import ConfigRevisionsModal from '../components/config/ConfigRevisionsModal.vue'
import ConfigShareModal from '../components/config/ConfigShareModal.vue'
import UnknownCatalogRefPills from '../components/config/UnknownCatalogRefPills.vue'
import CityWarFleetsSubEditor from '../components/config/editors/CityWarFleetsSubEditor.vue'
import FormationPlansSubEditor from '../components/config/editors/FormationPlansSubEditor.vue'
import HeroSupplyPuzzleSubEditor from '../components/config/editors/HeroSupplyPuzzleSubEditor.vue'
import TaskPrioritiesSubEditor from '../components/config/editors/TaskPrioritiesSubEditor.vue'
import UltraTrialSubEditor from '../components/config/editors/UltraTrialSubEditor.vue'
import { configShareApi } from '../api/configShareApi'
import { desiredConfigApi } from '../api/desiredConfigApi'
import {
  CATALOG_KEY_LABELS as OVERRIDES_CATALOG_KEY_LABELS,
  formatCatalogKeyLabel,
} from '../engine/catalogOverridesDomain'
import {
  CATALOG_KEY_LABELS,
  buildHumanReadableShareDiff,
  formatDemandSourceLabel,
  formatHumanCatalogKeyLabel,
  formatSubCatalogLabel,
  formatUnmetPrerequisiteText,
  summarizeDesiredConfigSnapshot,
  translateConfigFieldPath,
} from '../engine/configDisplayDomain'
import { DEFAULT_SEED_CATALOG, cloneDefaultDesiredConfig } from '../engine/schemaEngine'
import { consoleStore } from '../stores/consoleStore'
import { desiredConfigStore } from '../stores/desiredConfigStore'

vi.mock('ant-design-vue', () => ({
  message: { error: vi.fn(), info: vi.fn(), success: vi.fn(), warning: vi.fn() },
  Modal: { confirm: vi.fn() },
}))

interface RenderNode {
  tag: string
  text: string
  props: Record<string, unknown>
  children: RenderNode[]
  parent: RenderNode | null
}

function createMemoryNode(tag: string, text = ''): RenderNode {
  return { tag, text, props: {}, children: [], parent: null }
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
    'AAlert',
    defineComponent({
      name: 'AAlert',
      props: { message: String, description: String },
      setup(props, { slots }) {
        return () =>
          h('div', { class: 'stub-alert' }, [
            props.message || '',
            props.description || '',
            slots.default?.(),
          ])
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
                slots.title?.(),
                slots.default?.(),
                slots.footer?.(),
              ])
            : null
      },
    })
  )
  app.component(
    'ADrawer',
    defineComponent({
      name: 'ADrawer',
      props: { open: Boolean, title: String },
      setup(props, { slots }) {
        return () =>
          props.open
            ? h('div', { class: 'stub-drawer' }, [
                props.title ? h('div', { class: 'stub-drawer-title' }, props.title) : null,
                slots.default?.(),
              ])
            : null
      },
    })
  )
  app.component(
    'ATabPane',
    defineComponent({
      name: 'ATabPane',
      props: { tab: String },
      setup(props, { slots }) {
        return () =>
          h('div', { class: 'stub-tab-pane' }, [
            props.tab ? h('div', { class: 'stub-tab-label' }, props.tab) : null,
            slots.default?.(),
          ])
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
    'ATextarea',
    defineComponent({
      name: 'ATextarea',
      inheritAttrs: false,
      props: { value: String },
      setup(props, { attrs }) {
        return () => h('textarea', { ...attrs, value: props.value })
      },
    })
  )
  app.component(
    'AInput',
    defineComponent({
      name: 'AInput',
      inheritAttrs: false,
      props: { value: [String, Number], placeholder: String },
      setup(props, { attrs }) {
        return () => h('input', { ...attrs, value: props.value, placeholder: props.placeholder })
      },
    })
  )
  app.component(
    'AInputSearch',
    defineComponent({
      name: 'AInputSearch',
      inheritAttrs: false,
      props: { value: [String, Number], placeholder: String },
      setup(props, { attrs }) {
        return () => h('input', { ...attrs, value: props.value, placeholder: props.placeholder })
      },
    })
  )
  app.component(
    'AInputNumber',
    defineComponent({
      name: 'AInputNumber',
      inheritAttrs: false,
      props: { value: [String, Number], placeholder: String, addonBefore: String },
      setup(props, { attrs }) {
        return () =>
          h('input', {
            ...attrs,
            value: props.value,
            placeholder: props.placeholder,
            'data-addon-before': props.addonBefore,
          })
      },
    })
  )
  app.component(
    'ASelect',
    defineComponent({
      name: 'ASelect',
      inheritAttrs: false,
      props: { options: Array, placeholder: String },
      setup(props, { attrs }) {
        return () => h('select', { ...attrs, options: props.options, placeholder: props.placeholder })
      },
    })
  )
  app.component(
    'AFormItem',
    defineComponent({
      name: 'AFormItem',
      props: { label: String },
      setup(props, { slots }) {
        return () =>
          h('div', { class: 'stub-form-item' }, [
            props.label ? h('label', {}, props.label) : null,
            slots.default?.(),
          ])
      },
    })
  )

  for (const [name, tag] of [
    ['ASpin', 'div'],
    ['ATabs', 'div'],
    ['ATag', 'span'],
    ['ACheckableTag', 'span'],
    ['APopover', 'div'],
    ['APopconfirm', 'div'],
    ['ASwitch', 'input'],
    ['ACheckbox', 'label'],
    ['ACheckboxGroup', 'div'],
    ['ARadio', 'label'],
    ['ARadioGroup', 'div'],
    ['ARadioButton', 'label'],
    ['AForm', 'form'],
    ['ARow', 'div'],
    ['ACol', 'div'],
    ['AAutoComplete', 'input'],
    ['ATooltip', 'span'],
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

afterEach(() => {
  while (mountedApps.length > 0) {
    mountedApps.pop()?.unmount()
  }
  vi.restoreAllMocks()
})

describe('configDisplayDomain 纯展示翻译与兼容折叠', () => {
  it('将需求来源、词典组与子目录键翻译为纯中文且不带英文后缀', () => {
    expect(formatDemandSourceLabel('trade', DEFAULT_SEED_CATALOG)).toBe('贸易港口/货船')
    expect(formatDemandSourceLabel('guild', DEFAULT_SEED_CATALOG)).toBe('联盟募兵')
    expect(formatDemandSourceLabel('resident', DEFAULT_SEED_CATALOG)).toBe('居民订单')

    expect(formatHumanCatalogKeyLabel('heroes')).toBe('英雄名录')
    expect(formatHumanCatalogKeyLabel('cities')).toBe('城战赛季城池')
    expect(formatHumanCatalogKeyLabel('heroes')).not.toContain('heroes')
    expect(formatHumanCatalogKeyLabel('riverWavesItems')).toBe('走江踏浪道具')

    // 词典标签单一真值源：catalogOverridesDomain 与 configDisplayDomain 共用同一份纯中文表，无英文后缀且无分叉
    expect(OVERRIDES_CATALOG_KEY_LABELS).toBe(CATALOG_KEY_LABELS)
    expect(formatCatalogKeyLabel('riverWavesItems')).toBe('走江踏浪道具')
    expect(formatCatalogKeyLabel('materials')).toBe('工厂与通用物资')
    expect(formatCatalogKeyLabel('merchantMaterials')).toBe('联盟商船物资')
    for (const [key, label] of Object.entries(CATALOG_KEY_LABELS)) {
      expect(label, `词典键 ${key} 不应包含英文括号后缀`).not.toContain(`(${key})`)
      expect(label, `词典键 ${key} 应为纯中文标签`).not.toMatch(/[A-Za-z]/)
    }

    expect(formatSubCatalogLabel('cityWar')).toBe('城战地图')
    expect(formatSubCatalogLabel('ultraTrial')).toBe('极限试炼')
    expect(formatSubCatalogLabel('formationAndEntities')).toBe('阵型与实体名录')

    // 缺失前置条件值转译：查得选项时显示中文标签，缺失选项时安全兜底
    expect(
      formatUnmetPrerequisiteText(
        {
          clause: 'island.farm.plantMode:demand|custom',
          path: 'island.farm.plantMode',
          label: '农田 › 种植模式',
          expectedValues: ['demand', 'custom'],
          invert: false,
        },
        DEFAULT_SEED_CATALOG.options
      )
    ).toBe('农田 › 种植模式 = 按需求优先级种植/自定义种植')
    expect(
      formatUnmetPrerequisiteText(
        {
          clause: 'island.farm.plantMode:unknownMode',
          path: 'island.farm.plantMode',
          label: '农田 › 种植模式',
          expectedValues: ['unknownMode'],
          invert: false,
        },
        DEFAULT_SEED_CATALOG.options
      )
    ).toBe('农田 › 种植模式 = unknownMode')
  })

  it('将可见 schema 路径翻译为中文面包屑，并将 hidden 与未知路径合并折叠为底层兼容配置变更', () => {
    const visible = translateConfigFieldPath('island.building.collect')
    expect(visible?.isVisible).toBe(true)
    expect(visible?.breadcrumb).toBe('基地 › 建筑 › 自动领取产出')

    const hidden = translateConfigFieldPath('island.factory.demandSpeedUp')
    expect(hidden?.isVisible).toBe(false)

    const unknown = translateConfigFieldPath('legacy.unknown.internalFlag')
    expect(unknown).toBeNull()

    const diffView = buildHumanReadableShareDiff([
      {
        tabKey: 'island',
        tabLabel: '基地',
        sectionLabel: '建筑',
        changes: [
          {
            path: 'island.building.collect',
            label: '自动领取产出',
            oldValue: false,
            newValue: true,
            oldText: '关闭',
            newText: '开启',
            isResetToDefault: false,
          },
          {
            path: 'island.factory.demandSpeedUp',
            label: '旧任务补料加速（兼容存储）',
            oldValue: false,
            newValue: true,
            oldText: '关闭',
            newText: '开启',
            isResetToDefault: false,
          },
          {
            path: 'legacy.unknown.internalFlag',
            label: 'legacy.unknown.internalFlag',
            oldValue: 0,
            newValue: 1,
            oldText: '0',
            newText: '1',
            isResetToDefault: false,
          },
        ],
      },
    ])

    expect(diffView.visibleChangeCount).toBe(1)
    expect(diffView.visibleGroups).toHaveLength(1)
    expect(diffView.visibleGroups[0]?.changes[0]?.breadcrumb).toBe('基地 › 建筑 › 自动领取产出')
    expect(diffView.compatChangeCount).toBe(2)
    expect(diffView.compatPaths).toEqual([
      'island.factory.demandSpeedUp',
      'legacy.unknown.internalFlag',
    ])
  })

  it('为历史修订生成可读中文概要而不暴露原始代码路径', () => {
    const cfg = cloneDefaultDesiredConfig()
    cfg.island.building.collect = !cfg.island.building.collect
    const summary = summarizeDesiredConfigSnapshot(cfg, DEFAULT_SEED_CATALOG)
    expect(summary.totalVisibleCustomized).toBeGreaterThanOrEqual(1)
    expect(summary.highlights.some((h) => h.breadcrumb === '基地 › 建筑 › 自动领取产出')).toBe(true)
  })
})

describe('控制台前端代码对象清理与高级 JSON 默认折叠回归 (#223)', () => {
  it('TaskPrioritiesSubEditor 保留 P0-P3 与不可见 data-task-id，隐藏任务 ID、demandPriority 与稀疏空对象', async () => {
    const cfg = cloneDefaultDesiredConfig()
    cfg.island.factory.demandPriority = ['trade', 'guild']
    const { root } = await mountComponent(TaskPrioritiesSubEditor, {
      config: cfg,
      catalog: DEFAULT_SEED_CATALOG,
    })

    const text = collectText(root)
    expect(text).toContain('默认调度顺序')
    expect(text).toContain('P0')
    expect(text).toContain('P1')
    expect(text).toContain('P2')
    expect(text).toContain('P3')
    expect(text).toContain('联动需求优先级：贸易港口/货船')
    expect(text).toContain('联动需求优先级：联盟募兵')
    expect(text).toContain('已移出需求优先级 · 仅按表礼让消费')

    for (const forbidden of [
      'cf-path-tag',
      'demandPriority',
      '稀疏空对象',
      'island.cargo',
      'guild.order:recruit',
      'island.resident:deliver',
    ]) {
      expect(text).not.toContain(forbidden)
    }

    const nodes = collectNodes(root)
    const taskIdAttrs = nodes
      .map((n) => n.props['data-task-id'])
      .filter((v): v is string => typeof v === 'string')
    expect(taskIdAttrs).toContain('island.cargo')
    expect(taskIdAttrs).toContain('guild.order:recruit')
    expect(nodes.some((n) => n.tag === 'code')).toBe(false)
  })

  it('城战、阵型、英雄补给、兑换码、角色弹窗与未收录词典胶囊不暴露内部代码字段名', async () => {
    // 1. 城战：显式空指令 + 历史兼容态
    const cwEmptyCfg = cloneDefaultDesiredConfig()
    cwEmptyCfg.world.cityWar.fleets[0].orders = []
    const { root: cwSlotRoot } = await mountComponent(CityWarFleetOrdersSlot, {
      fleetIndex: 0,
      config: cwEmptyCfg,
      catalog: DEFAULT_SEED_CATALOG,
    })
    const { root: cwSubRoot } = await mountComponent(CityWarFleetsSubEditor, {
      fleetIndex: 0,
      config: cwEmptyCfg,
      catalog: DEFAULT_SEED_CATALOG,
    })
    const cwLegacyCfg = cloneDefaultDesiredConfig()
    cwLegacyCfg.world.cityWar.fleets[0].roles = ['defend', 'goto']
    cwLegacyCfg.world.cityWar.fleets[0].gotoCityId = 12
    const { root: cwLegacyRoot } = await mountComponent(CityWarFleetsSubEditor, {
      fleetIndex: 0,
      config: cwLegacyCfg,
      catalog: DEFAULT_SEED_CATALOG,
    })

    for (const cwText of [
      collectText(cwSlotRoot),
      collectText(cwSubRoot),
      collectText(cwLegacyRoot),
    ]) {
      expect(cwText).not.toContain('orders: []')
      expect(cwText).not.toContain('gotoCityId')
      expect(cwText).not.toContain('roles / gotoCityId')
    }
    expect(collectText(cwSubRoot)).toContain('本舰队当前未配置城市指令')

    // 2. 队伍阵型
    const formCfg = cloneDefaultDesiredConfig()
    const { root: formRoot } = await mountComponent(FormationPlansSubEditor, {
      config: formCfg,
      catalog: DEFAULT_SEED_CATALOG,
    })
    // 打开模态框触发「当前队伍」页签渲染
    const openBtn = collectNodes(formRoot).find(
      (n) => n.tag === 'button' && collectText(n).includes('打开队伍阵型棋盘编辑器')
    )
    expect(openBtn).toBeTruthy()
    ;(openBtn!.props.onClick as () => void)()
    await nextTick()
    const formText = collectText(formRoot)
    expect(formText).toContain('读取当前角色运行快照中的现有阵容')
    expect(formText).not.toContain('roleEntities.currentTeams')

    // 3. 英雄补给（空名单全保留 + 限定属性两种分支）
    const supplyEmptyCfg = cloneDefaultDesiredConfig()
    supplyEmptyCfg.hero.supply.puzzle.heroes = []
    const { root: supplyEmptyRoot } = await mountComponent(HeroSupplyPuzzleSubEditor, {
      config: supplyEmptyCfg,
      catalog: DEFAULT_SEED_CATALOG,
    })
    const supplyBoundedCfg = cloneDefaultDesiredConfig()
    supplyBoundedCfg.hero.supply.puzzle.heroes = [
      { heroId: '101', attributes: [42], thresholds: {} },
    ]
    const { root: supplyBoundedRoot } = await mountComponent(HeroSupplyPuzzleSubEditor, {
      config: supplyBoundedCfg,
      catalog: DEFAULT_SEED_CATALOG,
    })
    for (const sText of [collectText(supplyEmptyRoot), collectText(supplyBoundedRoot)]) {
      expect(sText).not.toContain('@supplyRetained')
    }
    expect(collectText(supplyEmptyRoot)).toContain('自动合成将保留全部属性')

    // 4. 兑换码抽屉（去除 welfare.redeemCode，保留真实游戏口令）
    consoleStore.ineligibleRedeemAccounts = [
      { id: 2, nickname: '小号甲', serverName: '110服' } as any,
    ]
    consoleStore.redeemCodes = [
      {
        id: 1,
        code: 'WATER2026VIP',
        note: '周年礼包',
        enabled: true,
        globalStatus: 'active',
        createdAt: Date.now(),
        updatedAt: Date.now(),
        ledger: [],
        summary: {
          pending: 0,
          redeemed: 0,
          skipped_expired: 0,
          skipped_claimed: 0,
          failed: 0,
        },
      },
    ]
    const { root: redeemRoot } = await mountComponent(RedeemCodeDrawer, { open: true })
    const redeemText = collectText(redeemRoot)
    expect(redeemText).toContain('未开启「兑换码领取」开关的角色暂不纳入台账')
    expect(redeemText).toContain('WATER2026VIP')
    expect(redeemText).not.toContain('welfare.redeemCode')

    // 5. 角色表单弹窗
    const { root: roleRoot } = await mountComponent(RoleFormModal, {
      open: true,
      editingRole: null,
      deletingRole: null,
      deleteOpen: false,
    })
    const roleText = collectText(roleRoot)
    expect(roleText).toContain('运行引擎绑定信息独立保存，不影响角色的九大玩法期望配置')
    expect(roleText).not.toContain('engine_binding')
    expect(roleText).not.toContain('MockEngine')

    // 6. 未收录词典胶囊
    const { root: pillRoot } = await mountComponent(UnknownCatalogRefPills, {
      refs: [{ path: 'world.cityWar.fleets.0.orders.0.cityIds', catalogKey: 'cities', value: 99001 }],
    })
    const pillText = collectText(pillRoot)
    expect(pillText).toContain('未收录 (99001)')
    expect(pillText).toContain('实体编号：99001（仅更新本地候选词典，不影响角色配置修订记录）')
    expect(pillText).not.toContain('修订回滚环')
    expect(pillText).not.toContain('(cities)')
  })

  it('ConfigShareModal 差异预览输出中文面包屑，合并隐藏/未知字段为「底层兼容配置变更」，且不暴露代码路径', async () => {
    desiredConfigStore.activeAccountId = 1
    desiredConfigStore.configDraft = cloneDefaultDesiredConfig()

    vi.spyOn(configShareApi, 'previewShare').mockResolvedValue({
      format: 'fkssj1',
      schemaVersion: 1,
      tabs: ['island'],
      changeCount: 3,
      groups: [
        {
          tabKey: 'island',
          tabLabel: '基地',
          sectionLabel: '建筑',
          changes: [
            {
              path: 'island.building.collect',
              label: '自动领取产出',
              oldValue: false,
              newValue: true,
              oldText: '关闭',
              newText: '开启',
              isResetToDefault: false,
            },
            {
              path: 'island.factory.demandSpeedUp',
              label: '旧任务补料加速（兼容存储）',
              oldValue: false,
              newValue: true,
              oldText: '关闭',
              newText: '开启',
              isResetToDefault: false,
            },
            {
              path: 'legacy.unknown.flag',
              label: 'legacy.unknown.flag',
              oldValue: false,
              newValue: true,
              oldText: '关闭',
              newText: '开启',
              isResetToDefault: false,
            },
          ],
        },
      ],
      strippedPaths: ['proxy.fishManager.baseUrl', 'engine_binding'],
      ignoredPaths: ['world.unknown.extra'],
      expandedPaths: [],
      unknownCatalogRefs: [{ path: 'hero.heroes', catalogKey: 'heroes', value: 99001 }],
      mergedConfig: cloneDefaultDesiredConfig(),
    })

    const { root } = await mountComponent(ConfigShareModal, {
      open: true,
      mode: 'full',
      initialTab: 'import',
    })

    // 写入分享码并点击预览按钮
    const textarea = collectNodes(root).find((n) => n.tag === 'textarea')
    expect(textarea).toBeTruthy()
    const onUpdateValue = textarea!.props['onUpdate:value'] as ((v: string) => void) | undefined
    onUpdateValue?.('fkssj1.mockpayload')
    await nextTick()

    const previewBtn = collectNodes(root).find(
      (n) => n.tag === 'button' && collectText(n).includes('解析并预览字段级差异')
    )
    expect(previewBtn).toBeTruthy()
    await (previewBtn!.props.onClick as () => Promise<void>)()
    await nextTick()

    const text = collectText(root)
    expect(text).toContain('基地 › 建筑 › 自动领取产出')
    expect(text).toContain('底层兼容配置变更（共 2 项）')
    expect(text).not.toContain('island.building.collect')
    expect(text).not.toContain('island.factory.demandSpeedUp')
    expect(text).not.toContain('legacy.unknown.flag')
    expect(text).not.toContain('proxy.fishManager.baseUrl')
    expect(text).not.toContain('engine_binding')
    expect(text).not.toContain('world.unknown.extra')

    const diffRowWithAttr = collectNodes(root).find(
      (n) => n.props['data-field-path'] === 'island.building.collect'
    )
    expect(diffRowWithAttr).toBeTruthy()
  })

  it('ConfigRevisionsModal 默认以中文概要展示修订详情，原始 JSON 默认折叠、点击「查看原始数据」后展开', async () => {
    desiredConfigStore.activeAccountId = 1
    desiredConfigStore.configRevision = 2
    desiredConfigStore.revisionsLoading = false
    desiredConfigStore.revisions = [
      {
        revision: 2,
        source: 'manual',
        note: '开启自动领取',
        createdAt: Date.now(),
      } as any,
    ]

    const snapCfg = cloneDefaultDesiredConfig()
    snapCfg.island.building.collect = !snapCfg.island.building.collect
    vi.spyOn(desiredConfigApi, 'getConfigRevisionDetail').mockResolvedValue({
      revision: 2,
      source: 'manual',
      note: '开启自动领取',
      createdAt: Date.now(),
      desiredConfig: snapCfg,
    } as any)

    const { root } = await mountComponent(ConfigRevisionsModal, { open: true })

    const inspectBtn = collectNodes(root).find(
      (n) => n.tag === 'button' && collectText(n).includes('查看快照')
    )
    expect(inspectBtn).toBeTruthy()
    await (inspectBtn!.props.onClick as () => Promise<void>)()
    await nextTick()

    // 默认折叠原始 JSON，展示中文概要
    expect(collectNodes(root).some((n) => n.tag === 'pre')).toBe(false)
    const defaultText = collectText(root)
    expect(defaultText).toContain('基地 › 建筑 › 自动领取产出')
    expect(defaultText).toContain('查看原始数据（高级 JSON）')

    // 点击「查看原始数据（高级 JSON）」展开原始 JSON
    const rawToggleBtn = collectNodes(root).find(
      (n) => n.tag === 'button' && collectText(n).includes('查看原始数据')
    )
    expect(rawToggleBtn).toBeTruthy()
    ;(rawToggleBtn!.props.onClick as () => void)()
    await nextTick()

    const preNode = collectNodes(root).find((n) => n.tag === 'pre')
    expect(preNode).toBeTruthy()
    expect(collectText(preNode!)).toContain('"building"')
  })

  it('CatalogOverridesDrawer 清理黑话且原始 JSON 编辑区默认折叠、点击「查看原始数据」后展开', async () => {
    desiredConfigStore.catalogOverridesLoading = false
    desiredConfigStore.catalogOverrides = { options: {}, dynamicSubCatalogs: {} }
    desiredConfigStore.catalogOverridesStats = {
      optionGroupCount: 82,
      subCatalogCount: 6,
      overriddenOptionEntries: 0,
      overriddenSubCatalogs: ['cityWar', 'ultraTrial'],
    }

    const { root } = await mountComponent(CatalogOverridesDrawer, { open: true })

    const defaultText = collectText(root)
    expect(defaultText).toContain('城战地图、极限试炼')
    expect(defaultText).toContain('城池编号')
    expect(defaultText).toContain('词条星级')
    expect(defaultText).toContain('高级原始数据（JSON）')
    expect(defaultText).toContain('查看原始数据')

    for (const forbidden of [
      'dynamicSubCatalogs',
      'levels[].id',
      'options-overrides.json',
      'homeland',
      'discountShop',
      'heroSupply',
      'formationAndEntities',
      'mtime',
    ]) {
      expect(defaultText).not.toContain(forbidden)
    }

    // 默认不渲染原始 JSON 编辑框
    expect(
      collectNodes(root).some(
        (n) => n.tag === 'textarea' && String(n.props.class || '').includes('raw-json-textarea')
      )
    ).toBe(false)

    // 点击「查看原始数据」后展开原始 JSON 编辑框
    const toggleBtn = collectNodes(root).find(
      (n) => n.tag === 'button' && collectText(n).includes('查看原始数据')
    )
    expect(toggleBtn).toBeTruthy()
    ;(toggleBtn!.props.onClick as () => void)()
    await nextTick()

    const expandedTextarea = collectNodes(root).find(
      (n) => n.tag === 'textarea' && String(n.props.class || '').includes('raw-json-textarea')
    )
    expect(expandedTextarea).toBeTruthy()
    expect(collectText(root)).not.toContain('dynamicSubCatalogs')
  })

  it('UltraTrialSubEditor 在线锁关与离线预览均使用纯中文关卡与渐进尝试文案，不暴露 raidId/incremental 等代码变量名', async () => {
    const cfg = cloneDefaultDesiredConfig()

    // 1. 离线预览态：下拉选项显示「关卡 #」，复选框显示纯中文「渐进尝试」
    desiredConfigStore.runtimeSnapshotContext = {
      online: false,
      roleEntities: null,
      onlineUltraTrialRaidId: null,
    }
    const { root: offlineRoot } = await mountComponent(UltraTrialSubEditor, {
      config: cfg,
      catalog: DEFAULT_SEED_CATALOG,
    })
    const offlineText = collectText(offlineRoot)
    expect(offlineText).toContain('渐进尝试')
    for (const forbidden of ['raidId', 'incremental', 'affixIds', 'groupIds']) {
      expect(offlineText).not.toContain(forbidden)
    }

    const previewSelect = collectNodes(offlineRoot).find((n) => n.tag === 'select')
    expect(previewSelect).toBeTruthy()
    const selectOptions = (previewSelect!.props.options as Array<{ label: string }>) || []
    expect(selectOptions.length).toBeGreaterThan(1)
    for (const opt of selectOptions) {
      expect(opt.label).not.toContain('raidId')
    }
    expect(selectOptions.slice(1).some((opt) => opt.label.includes('关卡 #'))).toBe(true)

    // 2. 在线快照锁关态：锁关徽标显示「关卡 #1001」，绝不出现 raidId
    desiredConfigStore.runtimeSnapshotContext = {
      online: true,
      roleEntities: null,
      onlineUltraTrialRaidId: 1001,
    }
    const { root: onlineRoot } = await mountComponent(UltraTrialSubEditor, {
      config: cfg,
      catalog: DEFAULT_SEED_CATALOG,
    })
    const onlineText = collectText(onlineRoot)
    expect(onlineText).toContain('在线快照已自动锁关：关卡 #1001')
    for (const forbidden of ['raidId', 'incremental', 'affixIds', 'groupIds']) {
      expect(onlineText).not.toContain(forbidden)
    }
  })
})
