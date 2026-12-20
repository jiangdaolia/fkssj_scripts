import { createRenderer, defineComponent, h, nextTick, type App } from 'vue'
import { afterEach, describe, expect, it, vi } from 'vitest'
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
    .join('')
    .replace(/\s+/g, ' ')
    .trim()
}

const StubSwitch = defineComponent({
  name: 'ASwitch',
  props: {
    checked: Boolean,
    disabled: Boolean,
    checkedChildren: String,
    unCheckedChildren: String,
  },
  emits: ['change'],
  setup(props, { emit }) {
    return () =>
      h('stub-switch', {
        checked: props.checked,
        disabled: props.disabled,
        onTriggerChange: (nextVal: boolean) => emit('change', nextVal),
      })
  },
})

const StubTooltip = defineComponent({
  name: 'ATooltip',
  props: { title: String },
  setup(props, { slots }) {
    return () => h('stub-tooltip', { title: props.title }, slots.default?.())
  },
})

describe('ConfigFieldControl 工厂锁定开关渲染与防关闭拦截 (ADR-0024)', () => {
  let mounted: App<RenderNode> | undefined

  afterEach(() => {
    mounted?.unmount()
    mounted = undefined
  })

  async function mountField(path: string, config: Record<string, any>) {
    const field = FIELD_BY_PATH.get(path)
    expect(field, `schema 中未找到字段 ${path}`).toBeTruthy()
    const root = createMemoryNode('root')
    let changeCount = 0
    const app = memoryRenderer.createApp({
      render: () =>
        h(ConfigFieldControl, {
          field: field!,
          config,
          catalog: DEFAULT_SEED_CATALOG,
          onChange: () => {
            changeCount += 1
          },
        }),
    })
    app.component('ASwitch', StubSwitch)
    app.component('ATooltip', StubTooltip)
    for (const tag of [
      'AModal',
      'AButton',
      'AInput',
      'AInputNumber',
      'ASelect',
      'ARadioGroup',
      'ARadioButton',
      'ARadio',
      'ACheckbox',
      'ACheckboxGroup',
      'ATag',
      'AAlert',
    ]) {
      app.component(tag, () => null)
    }
    app.mount(root)
    mounted = app
    await nextTick()
    return {
      root,
      getChangeCount: () => changeCount,
    }
  }

  it.each([
    ['island.factory.gain', 'gain'],
    ['island.factory.produce', 'produce'],
  ] as const)(
    '%s 恒定渲染为开启且禁用不可关闭，并拦截任何关闭事件写入',
    async (path, propKey) => {
      const cfg = cloneDefaultDesiredConfig()
      cfg.island.factory.enabled = true
      // 模拟旧档案传入 false，UI 仍必须强制展示开启并禁用
      cfg.island.factory[propKey] = false

      const { root, getChangeCount } = await mountField(path, cfg)
      const switchNode = collectNodes(root).find((n) => n.tag === 'stub-switch')
      expect(switchNode).toBeTruthy()
      expect(switchNode!.props.checked).toBe(true)
      expect(switchNode!.props.disabled).toBe(true)

      const text = collectText(root)
      expect(text).toContain('已锁定开启')
      expect(text).toContain('原子工厂')
      expect(text).not.toContain(path)
      expect(
        collectNodes(root).some((n) => n.props['data-field-path'] === path)
      ).toBe(true)

      // 即使强行触发 switch change(false)，也必须被拦截，绝不写入或触发 change
      const triggerChange = switchNode!.props.onTriggerChange as (v: boolean) => void
      cfg.island.factory[propKey] = true
      await nextTick()
      triggerChange(false)
      await nextTick()
      expect(getChangeCount()).toBe(0)
      expect(cfg.island.factory[propKey]).toBe(true)
    }
  )

  it('island.factory.enabled 保持未锁定并可自由切换', async () => {
    const cfg = cloneDefaultDesiredConfig()
    cfg.island.factory.enabled = false

    const { root, getChangeCount } = await mountField('island.factory.enabled', cfg)
    const switchNode = collectNodes(root).find((n) => n.tag === 'stub-switch')
    expect(switchNode).toBeTruthy()
    expect(switchNode!.props.checked).toBe(false)
    expect(switchNode!.props.disabled).toBe(false)

    const triggerChange = switchNode!.props.onTriggerChange as (v: boolean) => void
    triggerChange(true)
    await nextTick()
    expect(getChangeCount()).toBe(1)
    expect(cfg.island.factory.enabled).toBe(true)
  })

  it('lockedValue 为 false 时渲染未选中禁用开关并展示「已锁定关闭」徽标且拦截开启事件', async () => {
    const cfg = cloneDefaultDesiredConfig()
    cfg.island.factory.enabled = true
    const lockedOffField = {
      ...FIELD_BY_PATH.get('island.factory.gain')!,
      path: 'island.factory.enabled',
      locked: true,
      lockedValue: false,
    }
    const root = createMemoryNode('root')
    let changeCount = 0
    const app = memoryRenderer.createApp({
      render: () =>
        h(ConfigFieldControl, {
          field: lockedOffField,
          config: cfg,
          catalog: DEFAULT_SEED_CATALOG,
          onChange: () => {
            changeCount += 1
          },
        }),
    })
    app.component('ASwitch', StubSwitch)
    app.component('ATooltip', StubTooltip)
    for (const tag of [
      'AModal',
      'AButton',
      'AInput',
      'AInputNumber',
      'ASelect',
      'ARadioGroup',
      'ARadioButton',
      'ARadio',
      'ACheckbox',
      'ACheckboxGroup',
      'ATag',
      'AAlert',
    ]) {
      app.component(tag, () => null)
    }
    app.mount(root)
    mounted = app
    await nextTick()

    const switchNode = collectNodes(root).find((n) => n.tag === 'stub-switch')
    expect(switchNode).toBeTruthy()
    expect(switchNode!.props.checked).toBe(false)
    expect(switchNode!.props.disabled).toBe(true)

    const text = collectText(root)
    expect(text).toContain('已锁定关闭')
    expect(text).not.toContain('已锁定开启')

    const triggerChange = switchNode!.props.onTriggerChange as (v: boolean) => void
    triggerChange(true)
    await nextTick()
    expect(changeCount).toBe(0)
    expect(cfg.island.factory.enabled).toBe(true)
  })
})
