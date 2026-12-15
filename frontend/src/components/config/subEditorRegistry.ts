import type { Component } from 'vue'

export type DedicatedSubEditorKey =
  | 'hostingTime'
  | 'taskPriorities'
  | 'formations'
  | 'supplyHeroes'
  | 'cityWarOrders'
  | 'trialPlans'

/**
 * 五大专用可视化子编辑器可插拔注册表（为下游 Ticket #24 预留零侵入扩展接缝）。
 * 当未注册外部高级编辑器组件时，ConfigFieldControl / ConfigCenterView 自动使用内置合规编辑器托底。
 */
const registry: Partial<Record<DedicatedSubEditorKey, Component>> = {}

export function registerDedicatedSubEditor(key: DedicatedSubEditorKey, component: Component): void {
  registry[key] = component
}

export function getDedicatedSubEditor(key: DedicatedSubEditorKey): Component | undefined {
  return registry[key]
}
