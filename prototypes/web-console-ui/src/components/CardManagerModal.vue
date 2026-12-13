<script setup lang="ts">
import { ref, watch } from 'vue'
import type { CardPrefs } from '../types/console'
import { DEFAULT_CARD_CATEGORIES, CAPSULE_SHORT_LABELS } from '../state/mockSnapshots'

const props = defineProps<{
  open: boolean
  prefs: CardPrefs
}>()

const emit = defineEmits<{
  (e: 'update:open', val: boolean): void
  (e: 'save', next: CardPrefs): void
}>()

const localOrder = ref<string[]>([])
const localHidden = ref<Set<string>>(new Set())
const dragIndex = ref<number | null>(null)

watch(
  () => props.open,
  (isOpen) => {
    if (!isOpen) return
    localOrder.value = [...props.prefs.order]
    localHidden.value = new Set(props.prefs.hidden)
  },
  { immediate: true }
)

function moveItem(idx: number, delta: -1 | 1) {
  const target = idx + delta
  if (target < 0 || target >= localOrder.value.length) return
  const arr = [...localOrder.value]
  const [it] = arr.splice(idx, 1)
  arr.splice(target, 0, it)
  localOrder.value = arr
}

function toggleVisible(cat: string, visible: boolean) {
  const next = new Set(localHidden.value)
  if (visible) next.delete(cat)
  else next.add(cat)
  localHidden.value = next
}

function showAll() {
  localHidden.value = new Set()
}

function restoreDefault() {
  localOrder.value = [...DEFAULT_CARD_CATEGORIES]
  localHidden.value = new Set()
}

function onDragStart(idx: number) {
  dragIndex.value = idx
}

function onDrop(targetIdx: number) {
  if (dragIndex.value === null || dragIndex.value === targetIdx) return
  const arr = [...localOrder.value]
  const [moved] = arr.splice(dragIndex.value, 1)
  arr.splice(targetIdx, 0, moved)
  localOrder.value = arr
  dragIndex.value = null
}

function handleSave() {
  emit('save', {
    version: 1,
    order: [...localOrder.value],
    hidden: Array.from(localHidden.value),
  })
  emit('update:open', false)
}
</script>

<template>
  <a-modal
    :open="props.open"
    title="卡片管理"
    :width="500"
    @cancel="emit('update:open', false)"
  >
    <p style="font-size: 13px; color: #5b7080; margin-bottom: 10px">
      选择显示或隐藏卡片，拖动手柄或点击箭头调整顺序。隐藏只影响页面显示，不会停止助手功能。保存后仅对当前角色生效。
    </p>

    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; font-size: 13px">
      <span style="color: #497b96">已隐藏 <b>{{ localHidden.size }}</b> 张</span>
      <a @click="showAll">全部显示</a>
    </div>

    <div class="cm-list">
      <div
        v-for="(cat, idx) in localOrder"
        :key="cat"
        class="cm-row"
        draggable="true"
        @dragstart="onDragStart(idx)"
        @dragover.prevent
        @drop="onDrop(idx)"
      >
        <div class="cm-left">
          <span class="cm-handle" title="拖拽调整卡片顺序">⋮⋮</span>
          <span class="cm-idx">{{ idx + 1 }}</span>
          <span class="cm-name">{{ CAPSULE_SHORT_LABELS[cat] || cat }}</span>
          <span v-if="cat === '海商王'" class="cm-sub">已开启</span>
        </div>
        <div class="cm-right">
          <button type="button" class="cm-arrow" :disabled="idx === 0" @click="moveItem(idx, -1)">↑</button>
          <button
            type="button"
            class="cm-arrow"
            :disabled="idx === localOrder.length - 1"
            @click="moveItem(idx, 1)"
          >
            ↓
          </button>
          <a-switch
            :checked="!localHidden.has(cat)"
            checked-children="显示"
            un-checked-children="隐藏"
            @change="(v: boolean) => toggleVisible(cat, v)"
          />
        </div>
      </div>
    </div>

    <template #footer>
      <div style="display: flex; justify-content: space-between; align-items: center; width: 100%">
        <a-button @click="restoreDefault">恢复默认</a-button>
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
  max-height: 410px;
  overflow-y: auto;
  border-top: 1px solid #e5edf3;
}

.cm-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 10px 6px;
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
  gap: 10px;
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
  font-size: 14px;
  color: #263d4b;
  font-weight: 500;
}

.cm-sub {
  font-size: 11.5px;
  color: #94a3b8;
}

.cm-right {
  display: flex;
  align-items: center;
  gap: 8px;
}

.cm-arrow {
  width: 26px;
  height: 26px;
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
