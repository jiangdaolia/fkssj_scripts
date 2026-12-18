import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { createRenderer, h, nextTick, type App } from 'vue'
import { afterEach, describe, expect, it } from 'vitest'
import LogModuleCard from '../components/logs/LogModuleCard.vue'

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

describe('贸易港口卡片与主页角色卡规范术语契约 (ADR-0022)', () => {
  let mounted: App<RenderNode> | undefined

  afterEach(() => {
    mounted?.unmount()
    mounted = undefined
  })

  it('LogModuleCard 渲染贸易港口净缺口 chip 时标红且隐藏空货箱行', async () => {
    const nowMs = 1_700_000_000_000
    const root = createMemoryNode('root')
    const app = memoryRenderer.createApp({
      render: () =>
        h(LogModuleCard, {
          accountId: 1,
          online: true,
          runStatus: 'running',
          nowMs,
          snapshotUpdatedAtMs: nowMs,
          moduleEvents: [],
          moduleEventCount: 0,
          card: {
            module: '贸易港口',
            shortLabel: '贸易港口',
            capability: 'connected',
            badgeText: '',
            isStaticUnimplemented: false,
            userHidden: false,
            standaloneActive: false,
            standaloneNote: '',
            updatedAt: nowMs,
            latest: {
              ts: nowMs,
              status: 'running',
              title: '贸易港口本轮装船 0 箱（今日批量 0 次）',
              desc: '缺口：面包×2',
            },
            layout: {
              headerStats: [{ label: '今日装货', value: '0/10', color: 'blue' }],
              overview: {
                schemaVersion: 1,
                kind: 'cargo',
                serverTime: Math.floor(nowMs / 1000),
                ships: [
                  {
                    id: 'berth_1',
                    state: 'docked',
                    stateName: '在港装船（缺 1 箱）',
                    arrivalAt: null,
                    products: [{ name: '缺:面包', count: 2, filled: false, isShortage: true, color: 'red' }],
                  },
                  {
                    id: 'berth_2',
                    state: 'returning',
                    stateName: '返航途中',
                    arrivalAt: nowMs + 600_000,
                    products: [],
                  },
                ],
              },
              kvList: [],
            },
            world: null,
            chat: null,
          },
        }),
    })
    app.component('a-tag', (props: Record<string, unknown>, { slots }) =>
      h('span', { class: 'a-tag-stub', color: props.color }, slots.default?.())
    )
    app.component('a-alert', (props: Record<string, unknown>) =>
      h('div', { class: 'a-alert-stub', message: props.message })
    )
    app.mount(root)
    mounted = app
    await nextTick()

    const allNodes = collectNodes(root)
    const reqRows = allNodes.filter((n) => n.props.class === 'ov-order-reqs')
    expect(reqRows).toHaveLength(1)
    expect(collectText(reqRows[0])).toBe('缺:面包×2')

    const shortageChip = allNodes.find((n) => {
      const cls = n.props.class
      if (typeof cls === 'string') return cls.includes('is-shortage')
      if (Array.isArray(cls)) {
        return cls.some(
          (item) =>
            (typeof item === 'string' && item.includes('is-shortage')) ||
            (typeof item === 'object' && item !== null && Boolean((item as Record<string, unknown>)['is-shortage']))
        )
      }
      return false
    })
    expect(shortageChip, '净缺口 chip 应携带 is-shortage 红色高亮类').toBeTruthy()
  })

  it('HomeView 角色卡使用「贸易港口：」规范术语且不再残留「搁浅货轮」', () => {
    const homeViewSrc = readFileSync(resolve(__dirname, '../views/HomeView.vue'), 'utf8')
    expect(homeViewSrc).toContain('贸易港口：')
    expect(homeViewSrc).not.toContain('搁浅货轮')
  })
})
