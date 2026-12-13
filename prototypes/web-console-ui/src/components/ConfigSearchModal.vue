<script setup lang="ts">
import { ref, computed, watch } from 'vue'
import type { EngineType } from '../types/console'
import {
  searchSchemaFields,
  satisfyPrerequisites,
  type SearchHit,
} from '../state/schemaEngine'
import { getSectionCapability } from '../state/capabilities'
import CapabilityBadge from './CapabilityBadge.vue'

const props = defineProps<{
  open: boolean
  config: Record<string, any>
  engineType: EngineType
}>()

const emit = defineEmits<{
  (e: 'update:open', val: boolean): void
  (e: 'jump', hit: SearchHit): void
  (e: 'unlock-and-jump', hit: SearchHit): void
}>()

const keyword = ref('货轮')

watch(
  () => props.open,
  (isOpen) => {
    if (isOpen && !keyword.value) {
      keyword.value = '货轮'
    }
  }
)

const results = computed(() => searchSchemaFields(keyword.value, props.config))

function handleSelect(hit: SearchHit) {
  emit('jump', hit)
  emit('update:open', false)
}

function handleUnlockAndSelect(hit: SearchHit) {
  satisfyPrerequisites(hit.field, props.config)
  emit('unlock-and-jump', hit)
  emit('update:open', false)
}
</script>

<template>
  <a-modal
    :open="props.open"
    title="搜索设置项（跨九大页签 624 项可检索配置）"
    :width="620"
    :footer="null"
    @cancel="emit('update:open', false)"
  >
    <a-input
      v-model:value="keyword"
      allow-clear
      size="large"
      placeholder="输入关键词检索（例如：货轮、硅矿、备货、互刷、托管时间、词条）"
      style="margin-bottom: 10px"
    />

    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; font-size: 13px; color: #64748b">
      <span>
        <template v-if="keyword.trim()">找到 <b>{{ results.length }}</b> 项设置</template>
        <template v-else>快捷热词：</template>
      </span>
      <div style="display: flex; gap: 6px; flex-wrap: wrap">
        <a-tag
          v-for="tag in ['货轮', '备货水位', '需求优先级', '互刷', '极限试炼', '托管时间']"
          :key="tag"
          style="cursor: pointer"
          @click="keyword = tag"
        >
          {{ tag }}
        </a-tag>
      </div>
    </div>

    <div class="search-hit-list">
      <div
        v-for="hit in results.slice(0, 80)"
        :key="hit.field.path"
        class="search-hit-item"
        @click="handleSelect(hit)"
      >
        <div class="sh-top">
          <strong class="sh-title">{{ hit.field.label }}</strong>
          <CapabilityBadge
            :status="getSectionCapability(props.engineType, hit.field.tab, hit.field.section)"
            compact
          />
        </div>
        <div class="sh-crumb">
          {{ hit.breadcrumb }}
          <span class="sh-path">({{ hit.field.path }})</span>
        </div>

        <div v-if="!hit.visibleNow && hit.unmet.length > 0" class="sh-unmet" @click.stop>
          <span>
            当前受联动折叠（需先开启：{{ hit.unmet.map((u) => u.label).join('、') }}）
          </span>
          <a-button size="small" type="link" @click="handleUnlockAndSelect(hit)">
            一键开启前置并跳转定位 →
          </a-button>
        </div>
      </div>
      <a-empty v-if="keyword.trim() && results.length === 0" description="未找到匹配的期望配置项" />
    </div>
  </a-modal>
</template>

<style scoped>
.search-hit-list {
  max-height: 440px;
  overflow-y: auto;
  border-top: 1px solid #e5edf3;
}

.search-hit-item {
  padding: 11px 10px;
  border-bottom: 1px solid #edf2f7;
  cursor: pointer;
  transition: background 0.14s ease;
}

.search-hit-item:hover {
  background: #f0f8fd;
}

.sh-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.sh-title {
  font-size: 14.5px;
  color: #263d4b;
}

.sh-crumb {
  font-size: 12.5px;
  color: #6b7f8c;
  margin-top: 3px;
}

.sh-path {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px;
  color: #94a3b8;
  margin-left: 4px;
}

.sh-unmet {
  margin-top: 5px;
  background: #fffbeb;
  border: 1px solid #fde68a;
  border-radius: 6px;
  padding: 3px 8px;
  font-size: 12px;
  color: #92400e;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
}
</style>
