import type { Component } from 'vue'

export type DedicatedSubEditorKey =
  | 'hostingTime'
  | 'taskPriorities'
  | 'formations'
  | 'supplyHeroes'
  | 'cityWarOrders'
  | 'trialPlans'

/**
 * 六大专用可视化子编辑器注册表（hostingTime / taskPriorities / formations / supplyHeroes / cityWarOrders / trialPlans）。
 */
const registry: Partial<Record<DedicatedSubEditorKey, Component>> = {}

export function registerDedicatedSubEditor(key: DedicatedSubEditorKey, component: Component): void {
  registry[key] = component
}

export function getDedicatedSubEditor(key: DedicatedSubEditorKey): Component | undefined {
  return registry[key]
}
