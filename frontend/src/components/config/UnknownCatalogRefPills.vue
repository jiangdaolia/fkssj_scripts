<script setup lang="ts">
import { computed, reactive } from 'vue'
import { formatHumanCatalogKeyLabel } from '../../engine/configDisplayDomain'
import {
  desiredConfigStore,
  quickRegisterUnknownCatalogRef,
} from '../../stores/desiredConfigStore'
import type { UnknownCatalogRef } from '../../types/desiredConfig'

const props = defineProps<{
  refs: UnknownCatalogRef[]
  compact?: boolean
}>()

// 按 (catalogKey, value) 去重展示，防止同一实体在多处出现重复胶囊
const uniqueRefs = computed<UnknownCatalogRef[]>(() => {
  const seen = new Set<string>()
  const out: UnknownCatalogRef[] = []
  for (const r of props.refs || []) {
    const k = `${r.catalogKey}::${r.value}`
    if (!seen.has(k)) {
      seen.add(k)
      out.push(r)
    }
  }
  return out
})

const popOpen = reactive<Record<string, boolean>>({})
const labelDraft = reactive<Record<string, string>>({})

function refKey(r: UnknownCatalogRef): string {
  return `${r.catalogKey}::${r.value}`
}

function openQuickRegister(r: UnknownCatalogRef) {
  const k = refKey(r)
  if (!labelDraft[k]) {
    labelDraft[k] = String(r.value)
  }
  popOpen[k] = true
}

async function submitQuickRegister(r: UnknownCatalogRef) {
  const k = refKey(r)
  const ok = await quickRegisterUnknownCatalogRef(r, labelDraft[k])
  if (ok) {
    popOpen[k] = false
  }
}
</script>

<template>
  <div v-if="uniqueRefs.length > 0" class="unknown-pills-wrap" :class="{ compact: props.compact }">
    <div v-for="item in uniqueRefs" :key="refKey(item)" class="unknown-ref-pill">
      <span class="urp-text">⚠️ 未收录 ({{ item.value }})</span>
      <span v-if="!props.compact" class="urp-cat">[{{ formatHumanCatalogKeyLabel(item.catalogKey) }}]</span>

      <a-popover
        :open="Boolean(popOpen[refKey(item)])"
        trigger="click"
        placement="bottomLeft"
        @open-change="(v: boolean) => (popOpen[refKey(item)] = v)"
      >
        <template #content>
          <div style="width: 260px; display: flex; flex-direction: column; gap: 8px">
            <div style="font-size: 12.5px; font-weight: 600; color: #263d4b">
              登记到本地候选词典 · {{ formatHumanCatalogKeyLabel(item.catalogKey) }}
            </div>
            <div style="font-size: 11.5px; color: #64748b">
              实体编号：<code>{{ item.value }}</code>（仅更新本地候选词典，不影响角色配置修订记录）
            </div>
            <a-input
              v-model:value="labelDraft[refKey(item)]"
              size="small"
              placeholder="输入游戏内展示名称（默认使用实体编号）"
              @press-enter="submitQuickRegister(item)"
            />
            <div style="display: flex; justify-content: flex-end; gap: 6px">
              <a-button size="small" @click="popOpen[refKey(item)] = false">取消</a-button>
              <a-button
                size="small"
                type="primary"
                :loading="desiredConfigStore.catalogOverridesSaving"
                @click="submitQuickRegister(item)"
              >
                确认登记
              </a-button>
            </div>
          </div>
        </template>
        <button type="button" class="urp-btn" @click="openQuickRegister(item)">
          + 登记到本地词典
        </button>
      </a-popover>
    </div>
  </div>
</template>

<style scoped>
.unknown-pills-wrap {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 6px;
}

.unknown-pills-wrap.compact {
  margin-top: 4px;
}

.unknown-ref-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: #fff7ed;
  border: 1px solid #fdba74;
  color: #9a3412;
  border-radius: 999px;
  padding: 2px 8px 2px 10px;
  font-size: 12px;
  line-height: 1.4;
}

.urp-text {
  font-weight: 600;
}

.urp-cat {
  font-size: 11px;
  color: #c2410c;
  opacity: 0.85;
}

.urp-btn {
  border: 1px solid #fb923c;
  background: #ffedd5;
  color: #9a3412;
  border-radius: 999px;
  padding: 1px 8px;
  font-size: 11.5px;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.15s ease;
}

.urp-btn:hover {
  background: #fed7aa;
}
</style>
