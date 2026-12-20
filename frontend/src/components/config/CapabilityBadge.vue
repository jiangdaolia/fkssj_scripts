<script setup lang="ts">
import { computed } from 'vue'
import type { CapabilityStatus } from '../../types/console'
import type { TabCapabilityAggregateStatus } from '../../types/desiredConfig'
import { formatCapabilityBadgeText } from '../../engine/capabilities'

const props = defineProps<{
  status: CapabilityStatus | TabCapabilityAggregateStatus
  customLabel?: string
  tooltip?: string
  compact?: boolean
}>()

const displayLabel = computed(() => {
  if (props.customLabel) return props.customLabel
  if (props.status === 'partial') return '部分实现'
  return formatCapabilityBadgeText(props.status)
})
</script>

<template>
  <span
    class="ss-cap-badge"
    :class="[`is-${props.status}`, { 'is-compact': props.compact }]"
    :title="props.tooltip || displayLabel"
  >
    {{ displayLabel }}
  </span>
</template>

<style scoped>
.ss-cap-badge {
  display: inline-flex;
  align-items: center;
  border-radius: 999px;
  padding: 2px 9px;
  font-size: 12px;
  font-weight: 500;
  line-height: 1.4;
  white-space: nowrap;
  border: 1px solid transparent;
}

.ss-cap-badge.is-compact {
  padding: 1px 7px;
  font-size: 11px;
}

.ss-cap-badge.is-connected {
  background: #e2f5ea;
  border-color: #b7e2c8;
  color: #1b6e46;
}

.ss-cap-badge.is-partial {
  background: #e6f2fa;
  border-color: #bcd9ee;
  color: #1f6492;
}

.ss-cap-badge.is-unimplemented {
  background: #fff3e6;
  border-color: #f7cfa6;
  color: #b55400;
}

.ss-cap-badge.is-mock {
  background: #fef8e7;
  border-color: #f3dc9c;
  color: #946200;
}
</style>
