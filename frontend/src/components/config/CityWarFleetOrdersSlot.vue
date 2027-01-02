<script setup lang="ts">
import { computed } from 'vue'
import type {
  AccountCapabilitiesPayload,
  CatalogPayload,
  UnknownCatalogRef,
} from '../../types/desiredConfig'
import { registerAllDedicatedSubEditors } from './editors/registerDedicatedSubEditors'
import { getDedicatedSubEditor } from './subEditorRegistry'

registerAllDedicatedSubEditors()

const props = defineProps<{
  fleetIndex: 0 | 1 | 2
  config: Record<string, any>
  catalog: CatalogPayload
  capabilities?: AccountCapabilitiesPayload | null
  unknownCatalogRefs?: UnknownCatalogRef[]
}>()

const emit = defineEmits<{
  (e: 'change'): void
}>()

const customEditor = computed(() => getDedicatedSubEditor('cityWarOrders'))
</script>

<template>
  <component
    :is="customEditor"
    v-if="customEditor"
    :fleet-index="props.fleetIndex"
    :config="props.config"
    :catalog="props.catalog"
    :unknown-catalog-refs="props.unknownCatalogRefs"
    @change="emit('change')"
  />
</template>
