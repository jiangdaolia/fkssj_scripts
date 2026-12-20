<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import {
  getFieldCapability,
  getFieldCapabilityTooltip,
  isFieldImplementedOrPartial,
} from '../../engine/capabilities'
import {
  VISIBLE_SCHEMA_FIELD_COUNT,
  satisfyPrerequisites,
  searchSchemaFields,
} from '../../engine/schemaEngine'
import type {
  AccountCapabilitiesPayload,
  CatalogPayload,
  SearchHit,
} from '../../types/desiredConfig'
import CapabilityBadge from './CapabilityBadge.vue'

const props = defineProps<{
  open: boolean
  config: Record<string, any>
  catalog: CatalogPayload
  capabilities?: AccountCapabilitiesPayload | null
  dirtyTick?: number
  onlyImplemented?: boolean
}>()

const emit = defineEmits<{
  (e: 'update:open', val: boolean): void
  (e: 'jump', hit: SearchHit): void
  (e: 'unlock-and-jump', hit: SearchHit): void
}>()

const keyword = ref('')
const localOnlyImplemented = ref<boolean>(Boolean(props.onlyImplemented))

watch(
  () => [props.open, props.onlyImplemented] as const,
  ([isOpen, parentOnly]) => {
    if (isOpen || parentOnly !== undefined) {
      localOnlyImplemented.value = Boolean(parentOnly)
    }
  }
)

const rawResults = computed<SearchHit[]>(() => {
  void props.dirtyTick
  return searchSchemaFields(keyword.value, props.config, props.catalog.options)
})

const results = computed<SearchHit[]>(() => {
  if (!localOnlyImplemented.value) return rawResults.value
  return rawResults.value.filter((hit) =>
    isFieldImplementedOrPartial(getFieldCapability(props.capabilities, hit.field.path))
  )
})

function resolveHitCapability(path: string) {
  return getFieldCapability(props.capabilities, path)
}

function handleSelectHit(hit: SearchHit) {
  if (!hit.visibleNow && hit.unmet.length > 0) {
    handleUnlockAndSelect(hit)
    return
  }
  emit('jump', hit)
  emit('update:open', false)
}

function handleUnlockAndSelect(hit: SearchHit) {
  satisfyPrerequisites(hit.field, props.config, props.catalog.options)
  emit('unlock-and-jump', hit)
  emit('update:open', false)
}
</script>

<template>
  <a-modal
    :open="props.open"
    :title="`跨页签搜索期望配置（${VISIBLE_SCHEMA_FIELD_COUNT} 项可见交互字段 · NFKC 分词检索）`"
    :width="650"
    :footer="null"
    @cancel="emit('update:open', false)"
  >
    <a-input
      v-model:value="keyword"
      allow-clear
      size="large"
      :maxlength="100"
      placeholder="输入关键词检索（空格分词，例如：货轮 避战、需求优先级、帮助谁、托管时间、极限试炼）"
      style="margin-bottom: 10px"
    />

    <div class="search-meta-bar">
      <div class="search-meta-left">
        <span>
          <template v-if="keyword.trim()">
            共匹配 <b>{{ results.length }}</b> 项设置
          </template>
          <template v-else>推荐检索词：</template>
        </span>
        <a-checkbox v-model:checked="localOnlyImplemented" class="search-only-impl-check">
          仅看已实现
        </a-checkbox>
      </div>
      <div style="display: flex; gap: 6px; flex-wrap: wrap">
        <a-tag
          v-for="tag in ['需求优先级', '搁浅的货轮', '帮助谁', '托管时间', '备货水位', '极限试炼']"
          :key="tag"
          style="cursor: pointer"
          @click="keyword = tag"
        >
          {{ tag }}
        </a-tag>
      </div>
    </div>

    <div class="search-hit-list">
      <!-- data-field-path 仅供开发排障与自动化测试定位使用，前端搜索结果严禁暴露内部代码路径 -->
      <div
        v-for="hit in results.slice(0, 100)"
        :key="hit.field.path"
        :data-field-path="hit.field.path"
        class="search-hit-item"
        :class="{ 'is-unimplemented': resolveHitCapability(hit.field.path) === 'unimplemented' }"
        @click="handleSelectHit(hit)"
      >
        <div class="sh-top">
          <strong class="sh-title">{{ hit.field.label }}</strong>
          <CapabilityBadge
            :status="resolveHitCapability(hit.field.path)"
            :tooltip="getFieldCapabilityTooltip(hit.field.path, resolveHitCapability(hit.field.path))"
            compact
          />
        </div>

        <div class="sh-crumb">
          {{ hit.breadcrumb }}
        </div>

        <div v-if="!hit.visibleNow && hit.unmet.length > 0" class="sh-unmet" @click.stop>
          <div class="sh-unmet-text">
            当前受前置条件折叠隐藏，缺失前置：
            <b>
              {{
                hit.unmet
                  .map((u) =>
                    u.expectedValues
                      ? `${u.label} = ${u.expectedValues.join('/')}`
                      : u.invert
                        ? `关闭 ${u.label}`
                        : u.label
                  )
                  .join('、')
              }}
            </b>
          </div>
          <a-button size="small" type="primary" ghost @click="handleUnlockAndSelect(hit)">
            一键开启前置并跳转定位 →
          </a-button>
        </div>
      </div>

      <div
        v-if="keyword.trim() && results.length === 0 && localOnlyImplemented && rawResults.length > 0"
        class="search-filtered-empty"
      >
        <div>
          「仅看已实现」筛选下暂无匹配项（全量配置中共有 {{ rawResults.length }} 项尚未实现配置匹配）
        </div>
        <a-button size="small" type="primary" ghost @click="localOnlyImplemented = false">
          查看全部匹配项
        </a-button>
      </div>

      <a-empty
        v-else-if="keyword.trim() && results.length === 0"
        description="未找到匹配的期望配置字段"
      />
    </div>
  </a-modal>
</template>

<style scoped>
.search-meta-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 10px;
  font-size: 13px;
  color: #64748b;
}

.search-meta-left {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.search-only-impl-check {
  font-size: 12.5px;
  color: #263d4b;
}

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

.search-hit-item.is-unimplemented {
  background: rgba(244, 248, 251, 0.55);
}

.search-hit-item.is-unimplemented .sh-title {
  color: #5c7080;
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

.sh-unmet {
  margin-top: 6px;
  background: #fffbeb;
  border: 1px solid #fde68a;
  border-radius: 6px;
  padding: 6px 10px;
  font-size: 12px;
  color: #92400e;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}

.sh-unmet-text {
  flex: 1;
  min-width: 220px;
}

.search-filtered-empty {
  padding: 24px 12px;
  text-align: center;
  color: #64748b;
  font-size: 13px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
}
</style>
