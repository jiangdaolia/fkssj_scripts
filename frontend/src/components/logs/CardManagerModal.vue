<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type { CapabilityStatus } from '../../types/console'
import type { CardPreferences } from '../../types/logDrawer'
import {
  CAPSULE_SHORT_LABELS,
  DEFAULT_LOG_CARD_MODULES,
  formatCapabilityBadgeText,
  moveCardPreferenceStep,
  reorderCardPreferences,
  sanitizeCardPreferences,
  toggleCardVisibility,
} from '../../engine/logDrawerDomain'

const props = defineProps<{
  open: boolean
  prefs: CardPreferences
  capabilities: Record<string, CapabilityStatus>
  isMockEngine: boolean
}>()

const emit = defineEmits<{
  (e: 'update:open', val: boolean): void
  (e: 'save', next: CardPreferences): void
}>()

const draftPrefs = ref<CardPreferences>(sanitizeCardPreferences(null))
const draggingModule = ref<string | null>(null)

watch(
  () => props.open,
  (isOpen) => {
    if (isOpen) {
      draftPrefs.value = sanitizeCardPreferences(props.prefs)
    }
  },
  { immediate: true }
)

const hiddenSet = computed(() => new Set(draftPrefs.value.hidden))

function getCapStatus(mod: string): CapabilityStatus {
  if (props.isMockEngine) return 'mock'
  const declared = props.capabilities[mod]
  return declared === 'connected' || declared === 'partial' ? declared : 'unimplemented'
}

function handleMove(idx: number, delta: -1 | 1) {
  draftPrefs.value = moveCardPreferenceStep(draftPrefs.value, idx, delta)
}

function handleToggle(mod: string, visible: boolean) {
  draftPrefs.value = toggleCardVisibility(draftPrefs.value, mod, visible)
}

function handleShowAll() {
  draftPrefs.value = {
    version: 1,
    order: [...draftPrefs.value.order],
    hidden: [],
  }
}

function handleRestoreDefault() {
  draftPrefs.value = {
    version: 1,
    order: [...DEFAULT_LOG_CARD_MODULES],
    hidden: [],
  }
}

function onDragStart(mod: string) {
  draggingModule.value = mod
}

function onDrop(targetMod: string) {
  if (!draggingModule.value || draggingModule.value === targetMod) return
  draftPrefs.value = reorderCardPreferences(draftPrefs.value, draggingModule.value, targetMod)
  draggingModule.value = null
}

function handleSave() {
  emit('save', sanitizeCardPreferences(draftPrefs.value))
  emit('update:open', false)
}
</script>

<template>
  <a-modal
    :open="props.open"
    title="卡片管理（25 类模块排序与显隐）"
    :width="540"
    @cancel="emit('update:open', false)"
  >
    <p style="font-size: 13px; color: #5b7080; margin: 0 0 10px">
      拖动手柄或点击上下箭头调整卡片展示顺序。隐藏仅改变当前角色在抽屉中的显示，不会停用后台自动化配置；25 类默认模块全量保留可随时恢复显示。
    </p>

    <div
      style="
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
        font-size: 13px;
      "
    >
      <span style="color: #497b96">
        共 <b>{{ draftPrefs.order.length }}</b> 张卡片 · 已隐藏 <b>{{ hiddenSet.size }}</b> 张
      </span>
      <a @click="handleShowAll">全部显示</a>
    </div>

    <div class="cm-list">
      <div
        v-for="(mod, idx) in draftPrefs.order"
        :key="mod"
        class="cm-row"
        draggable="true"
        @dragstart="onDragStart(mod)"
        @dragover.prevent
        @drop="onDrop(mod)"
      >
        <div class="cm-left">
          <span class="cm-handle" title="拖拽调整卡片顺序">⋮⋮</span>
          <span class="cm-idx">{{ idx + 1 }}</span>
          <span class="cm-name">{{ mod }}</span>
          <span v-if="CAPSULE_SHORT_LABELS[mod] && CAPSULE_SHORT_LABELS[mod] !== mod" class="cm-short">
            ({{ CAPSULE_SHORT_LABELS[mod] }})
          </span>
          <span class="cm-cap-tag" :class="getCapStatus(mod)">
            {{ formatCapabilityBadgeText(getCapStatus(mod)) }}
          </span>
        </div>
        <div class="cm-right">
          <button
            type="button"
            class="cm-arrow"
            :disabled="idx === 0"
            title="上移"
            @click="handleMove(idx, -1)"
          >
            ↑
          </button>
          <button
            type="button"
            class="cm-arrow"
            :disabled="idx === draftPrefs.order.length - 1"
            title="下移"
            @click="handleMove(idx, 1)"
          >
            ↓
          </button>
          <a-switch
            size="small"
            :checked="!hiddenSet.has(mod)"
            checked-children="显示"
            un-checked-children="隐藏"
            @change="(checked: any) => handleToggle(mod, Boolean(checked))"
          />
        </div>
      </div>
    </div>

    <template #footer>
      <div style="display: flex; justify-content: space-between; align-items: center; width: 100%">
        <a-button @click="handleRestoreDefault">恢复默认顺序</a-button>
        <div style="display: flex; gap: 8px">
          <a-button @click="emit('update:open', false)">取消</a-button>
          <a-button type="primary" @click="handleSave">保 存</a-button>
        </div>
      </div>
    </template>
  </a-modal>
</template>

<style scoped>
.cm-list {
  max-height: 420px;
  overflow-y: auto;
  border-top: 1px solid #e5edf3;
}

.cm-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 6px;
  border-bottom: 1px solid #edf2f6;
  background: #fff;
  cursor: grab;
}

.cm-row:hover {
  background: #f5fafe;
}

.cm-left {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 7px;
  min-width: 0;
}

.cm-handle {
  color: #6b88a2;
  font-weight: 700;
  letter-spacing: -1px;
  user-select: none;
}

.cm-idx {
  width: 20px;
  font-size: 12px;
  color: #94a3b8;
}

.cm-name {
  font-size: 13.5px;
  color: #263d4b;
  font-weight: 500;
}

.cm-short {
  font-size: 11.5px;
  color: #8296a6;
}

.cm-cap-tag {
  font-size: 11px;
  padding: 1px 6px;
  border-radius: 999px;
  background: #f1f5f9;
  color: #64748b;
  border: 1px solid #e2e8f0;
}

.cm-cap-tag.connected {
  background: #e6f7ef;
  color: #1f6f4a;
  border-color: #b7e3cc;
}

.cm-cap-tag.partial {
  background: #e6f2fa;
  color: #1f6492;
  border-color: #bcd9ee;
}

.cm-cap-tag.mock {
  background: #edf6fb;
  color: #287eae;
  border-color: #c8dfee;
}

.cm-right {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
}

.cm-arrow {
  width: 25px;
  height: 25px;
  border-radius: 6px;
  border: 1px solid #dce6ee;
  background: #f8fbfd;
  color: #497b96;
  cursor: pointer;
}

.cm-arrow:disabled {
  opacity: 0.3;
  cursor: not-allowed;
}
</style>
