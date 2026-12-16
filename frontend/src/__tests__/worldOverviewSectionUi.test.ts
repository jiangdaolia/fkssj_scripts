import { createRenderer, h, nextTick, type App } from 'vue'
import { afterEach, describe, expect, it } from 'vitest'
import WorldOverviewSection from '../components/logs/WorldOverviewSection.vue'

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

/** 按面板标题定位 9 个世界子面板之一，返回该面板的纯文本。 */
function sectionText(root: RenderNode, title: string): string {
  const section = collectNodes(root).find(
    (n) => n.tag === 'section' && collectText(n).startsWith(title)
  )
  expect(section, `未找到世界子面板「${title}」`).toBeTruthy()
  return collectText(section!)
}

const NOW_MS = 1_700_000_000_000

describe('WorldOverviewSection 世界总览「联盟情报」与「舰队」展示契约', () => {
  let mounted: App<RenderNode> | undefined

  afterEach(() => {
    mounted?.unmount()
    mounted = undefined
  })

  async function render(world: Record<string, any>): Promise<RenderNode> {
    const root = createMemoryNode('root')
    const app = memoryRenderer.createApp({
      render: () =>
        h(WorldOverviewSection, {
          world,
          nowMs: NOW_MS,
          snapshotUpdatedAtMs: NOW_MS,
          online: true,
          runStatus: 'running',
        }),
    })
    app.mount(root)
    mounted = app
    await nextTick()
    return root
  }

  it('联盟情报面板以规范术语展示情报等级、升级进度、nextRefreshAt 倒计时、待领奖数与图钉条目', async () => {
    const root = await render({
      radar: {
        known: true,
        data: {
          level: 5,
          levelProgress: { current: 28, max: 50 },
          nextRefreshAt: NOW_MS + 20 * 60_000,
          claimableCount: 2,
          items: [
            {
              id: 'pin-1',
              title: '打捞宝箱',
              quality: 'purple',
              state: 'in_progress',
              stateName: '进行中',
              endsAt: NOW_MS + 90_000,
            },
            { id: 'pin-2', title: '收集资源', quality: 'orange', state: 'idle', stateName: '可派' },
          ],
        },
      },
    })

    const text = sectionText(root, '7. 联盟情报')
    expect(text).toContain('联盟情报 Lv.5')
    expect(text).not.toContain('雷达')
    expect(text).toContain('升级进度 28/50')
    expect(text).toContain('下次刷新: 20:00')
    expect(text).toContain('待领奖 2')
    expect(text).toContain('打捞宝箱')
    expect(text).toContain('进行中')
    expect(text).toContain('01:30')
    expect(text).toContain('收集资源')
    expect(text).toContain('可派')
  })

  it('联盟情报未查看字段留空时优雅降级为 --，不渲染 undefined / NaN / null', async () => {
    const root = await render({ radar: { known: true, data: { items: [{ id: 'pin-x' }] } } })

    const text = sectionText(root, '7. 联盟情报')
    expect(text).toContain('联盟情报 Lv.--')
    expect(text).toContain('升级进度 --')
    expect(text).toContain('下次刷新: --')
    expect(text).not.toMatch(/undefined|NaN|null/)
  })

  it('舰队耐久缺失或未知时展示 --，有值时保持「当前/上限」原格式', async () => {
    const root = await render({
      fleet: {
        known: true,
        data: {
          current: [
            {
              id: 'f1',
              name: '舰队一',
              powerText: '150.16万',
              durability: 820,
              maxDurability: 1000,
              state: '空闲中',
            },
            { id: 'f2', name: '舰队二', powerText: '98.5万', state: '空闲中' },
            { id: 'f3', name: '舰队三', durability: null, maxDurability: null, state: '行军中' },
          ],
        },
      },
    })

    const text = sectionText(root, '1. 舰队')
    expect(text).toContain('舰队一')
    expect(text).toContain('耐久 820/1000')
    expect(text).toContain('舰队二')
    expect(text).toContain('舰队三')
    expect(text.match(/耐久 --/g)).toHaveLength(2)
    expect(text).toContain('战力 --')
    expect(text).not.toMatch(/undefined|NaN|null/)
  })
})
