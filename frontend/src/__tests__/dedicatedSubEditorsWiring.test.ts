import { createRenderer, h, nextTick, type App, type Component } from 'vue'
import { afterEach, describe, expect, it, vi } from 'vitest'
import CityWarFleetOrdersSlot from '../components/config/CityWarFleetOrdersSlot.vue'
import ConfigFieldControl from '../components/config/ConfigFieldControl.vue'
import {
  DEFAULT_SEED_CATALOG,
  FIELD_BY_PATH,
  cloneDefaultDesiredConfig,
} from '../engine/schemaEngine'

vi.mock('ant-design-vue', () => ({
  message: { error: vi.fn(), info: vi.fn(), success: vi.fn(), warning: vi.fn() },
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
    .join(' ')
    .replace(/\s+/g, ' ')
    .trim()
}

const mountedApps: App<RenderNode>[] = []

async function mountComponent(component: Component, props: Record<string, unknown>) {
  const root = createMemoryNode('root')
  const app = memoryRenderer.createApp({
    render: () => h(component, props),
  })
  for (const tag of [
    'ASwitch',
    'ATooltip',
    'AModal',
    'AButton',
    'AInput',
    'AInputSearch',
    'AInputNumber',
    'ASelect',
    'ARadioGroup',
    'ARadioButton',
    'ARadio',
    'ACheckbox',
    'ACheckboxGroup',
    'ACheckableTag',
    'ATag',
    'AAlert',
    'APopover',
    'AEmpty',
    'ATabs',
    'ATabPane',
  ]) {
    app.component(tag, (_, { slots }) => h(tag.toLowerCase(), {}, slots.default?.()))
  }
  app.mount(root)
  mountedApps.push(app)
  await nextTick()
  return { root }
}

afterEach(() => {
  while (mountedApps.length > 0) {
    mountedApps.pop()?.unmount()
  }
})

describe('ConfigFieldControl 与 CityWarFleetOrdersSlot 专用子编辑器直连与清零死托底 (#372)', () => {
  it('无需预先手动注册，ConfigFieldControl 对全部 5 类专用字段直接渲染专用子编辑器而非内联死托底', async () => {
    const cfg = cloneDefaultDesiredConfig()

    const cases: Array<{ path: string; expectedText: string; forbiddenClass?: string }> = [
      { path: 'basic.hostingTime', expectedText: '全天', forbiddenClass: 'hosting-editor' },
      { path: 'basic.taskPriorities', expectedText: '默认调度顺序' },
      {
        path: 'battle.formationPlans',
        expectedText: '已编排 0 / 10 套队伍阵型方案',
        forbiddenClass: 'plan-pill',
      },
      {
        path: 'hero.supply.puzzle.heroes',
        expectedText: '自动合成将保留全部属性',
        forbiddenClass: 'formation-card',
      },
      {
        path: 'activity.ultraTrial.manual.difficulties',
        expectedText: '简单',
        forbiddenClass: 'trial-affix-list',
      },
    ]

    for (const item of cases) {
      const field = FIELD_BY_PATH.get(item.path)
      expect(field, `缺少字段 ${item.path}`).toBeTruthy()
      const { root } = await mountComponent(ConfigFieldControl, {
        field: field!,
        config: cfg,
        catalog: DEFAULT_SEED_CATALOG,
      })
      const text = collectText(root)
      const classes = collectNodes(root).map((n) => String(n.props.class || ''))
      expect(
        text,
        `字段 ${item.path} 应直接渲染专用子编辑器 (${item.expectedText})`
      ).toContain(item.expectedText)
      if (item.forbiddenClass) {
        expect(
          classes.some((c) => c.includes(item.forbiddenClass!)),
          `字段 ${item.path} 不应渲染旧内联死托底 (${item.forbiddenClass})`
        ).toBe(false)
      }
    }
  })

  it('CityWarFleetOrdersSlot 直接渲染 CityWarFleetsSubEditor，彻底移除旧内联死托底', async () => {
    const cfg = cloneDefaultDesiredConfig()
    cfg.world.cityWar.fleets[0].orders = []

    const { root } = await mountComponent(CityWarFleetOrdersSlot, {
      fleetIndex: 0,
      config: cfg,
      catalog: DEFAULT_SEED_CATALOG,
    })

    const classes = collectNodes(root).map((n) => String(n.props.class || ''))
    expect(classes.some((c) => c.includes('cw-editor-panel'))).toBe(true)
    expect(classes.some((c) => c.includes('cw-orders-box'))).toBe(false)
    expect(collectText(root)).toContain('本舰队当前未配置城市指令')
  })
})
