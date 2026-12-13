<script setup lang="ts">
import { computed } from 'vue'
import type { CapabilityStatus, TabAggregateStatus } from '../types/console'

const props = defineProps<{
  status: CapabilityStatus | TabAggregateStatus
  customLabel?: string
  compact?: boolean
}>()

const meta = computed(() => {
  switch (props.status) {
    case 'connected':
      return {
        text: props.customLabel || '已接入真实引擎',
        cls: 'cap-connected',
        dot: '#10b981',
        tip: '该模块已绑定真实视觉执行引擎（如 macOS WeChat.app），运行快照与事件来自真实执行器。',
      }
    case 'partial':
      return {
        text: props.customLabel || '部分接入',
        cls: 'cap-partial',
        dot: '#0284c7',
        tip: '该页签下部分分组已接入真实执行引擎，未接入分组在下方分组头部单独标注「待接入执行」，严格零 Mock 数据混入。',
      }
    case 'unimplemented':
      return {
        text: props.customLabel || '待接入执行',
        cls: 'cap-unimplemented',
        dot: '#94a3b8',
        tip: '当前角色绑定真实引擎，但该子模块尚未接入自动化执行；期望配置可先行编辑保存，运行快照严格不混入 Mock 模拟数据。',
      }
    case 'mock':
    default:
      return {
        text: props.customLabel || 'Mock 演示',
        cls: 'cap-mock',
        dot: '#6366f1',
        tip: '当前角色由内置确定性 MockEngine 模拟运行器驱动，完整响应期望配置联动与托管时间窗。',
      }
  }
})
</script>

<template>
  <a-tooltip :title="meta.tip">
    <span class="cap-badge" :class="[meta.cls, { compact: props.compact }]">
      <span class="cap-dot" :style="{ backgroundColor: meta.dot }" />
      <span>{{ meta.text }}</span>
    </span>
  </a-tooltip>
</template>

<style scoped>
.cap-badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 1px 8px;
  border-radius: 999px;
  font-size: 11.5px;
  line-height: 18px;
  font-weight: 500;
  white-space: nowrap;
  user-select: none;
  border: 1px solid transparent;
  vertical-align: middle;
}

.cap-badge.compact {
  padding: 0 6px;
  font-size: 10.5px;
  line-height: 16px;
  gap: 4px;
}

.cap-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  flex-shrink: 0;
}

.cap-connected {
  background: #ecfdf5;
  color: #047857;
  border-color: #a7f3d0;
}

.cap-partial {
  background: #e0f2fe;
  color: #0369a1;
  border-color: #bae6fd;
}

.cap-mock {
  background: #eef2ff;
  color: #4338ca;
  border-color: #c7d2fe;
}

.cap-unimplemented {
  background: #f1f5f9;
  color: #64748b;
  border-color: #cbd5e1;
  border-style: dashed;
}
</style>
