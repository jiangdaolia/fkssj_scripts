<script setup lang="ts">
import { computed, onMounted, onUnmounted } from 'vue'
import { consoleStore, currentRole, getRoleCardPrefs, setVariant } from '../state/consoleStore'
import type { VariantKey } from '../types/console'
import { countNonDefaultFields } from '../state/schemaEngine'

const isDev = import.meta.env.DEV

const VARIANTS: Array<{ key: VariantKey; name: string }> = [
  { key: 'A', name: '1:1 浅海蓝经典复刻' },
  { key: 'B', name: '左栏常驻双栏工作台' },
  { key: 'C', name: '高密度总控与多列看板' },
]

const currentIndex = computed(() =>
  Math.max(
    0,
    VARIANTS.findIndex((v) => v.key === consoleStore.variant)
  )
)

const currentMeta = computed(() => VARIANTS[currentIndex.value])

const stateSummary = computed(() => {
  const role = currentRole.value
  if (!role) return ''
  const statusMap: Record<string, string> = {
    running: '运行中',
    resting: '托管休息中',
    stopped: '已停止/离线',
    starting: '启动同步中',
    stopping: '停机收尾中',
  }
  const nonDef = countNonDefaultFields(
    consoleStore.activeView === 'config' ? consoleStore.configDraft : role.desiredConfig
  )
  const prefs = getRoleCardPrefs(role.id)
  const visCards = 25 - prefs.hidden.length
  return `${role.nickname} · ${
    role.engineBinding.engineType === 'wechat_vision' ? '真实视觉引擎' : 'Mock引擎'
  } · ${statusMap[role.runStatus] || role.runStatus} · 自定义项 ${nonDef} · 日志卡 ${visCards}/25`
})

function cycle(delta: -1 | 1) {
  const nextIdx = (currentIndex.value + delta + VARIANTS.length) % VARIANTS.length
  setVariant(VARIANTS[nextIdx].key)
}

function onKeydown(e: KeyboardEvent) {
  const el = e.target as HTMLElement | null
  if (el) {
    const tag = el.tagName
    if (
      tag === 'INPUT' ||
      tag === 'TEXTAREA' ||
      tag === 'SELECT' ||
      el.isContentEditable ||
      el.closest('.ant-select') ||
      el.closest('.ant-modal')
    ) {
      return
    }
  }
  if (e.key === 'ArrowLeft') {
    e.preventDefault()
    cycle(-1)
  } else if (e.key === 'ArrowRight') {
    e.preventDefault()
    cycle(1)
  }
}

onMounted(() => window.addEventListener('keydown', onKeydown))
onUnmounted(() => window.removeEventListener('keydown', onKeydown))
</script>

<template>
  <div v-if="isDev" class="proto-switcher" role="region" aria-label="UI 原型变体切换栏">
    <button class="ps-arrow" title="上一布局变体 (←)" @click="cycle(-1)">←</button>
    <div class="ps-center">
      <div class="ps-variant-line">
        <span class="ps-tag">PROTOTYPE #18</span>
        <strong>{{ currentMeta.key }} ({{ currentMeta.name }})</strong>
        <span class="ps-dots">
          <button
            v-for="v in VARIANTS"
            :key="v.key"
            class="ps-dot-btn"
            :class="{ active: v.key === consoleStore.variant }"
            @click="setVariant(v.key)"
          >
            {{ v.key }}
          </button>
        </span>
      </div>
      <div class="ps-state-line">{{ stateSummary }}</div>
    </div>
    <button class="ps-arrow" title="下一布局变体 (→)" @click="cycle(1)">→</button>
  </div>
</template>

<style scoped>
.proto-switcher {
  position: fixed;
  left: 50%;
  bottom: 14px;
  transform: translateX(-50%);
  z-index: 999;
  background: rgba(15, 23, 42, 0.92);
  backdrop-filter: blur(10px);
  color: #f8fafc;
  border: 1px solid rgba(148, 163, 184, 0.35);
  border-radius: 999px;
  padding: 6px 10px;
  display: flex;
  align-items: center;
  gap: 10px;
  box-shadow: 0 10px 30px rgba(15, 23, 42, 0.35);
  max-width: calc(100vw - 24px);
}

.ps-arrow {
  width: 30px;
  height: 30px;
  border-radius: 50%;
  border: 1px solid rgba(148, 163, 184, 0.35);
  background: rgba(30, 41, 59, 0.9);
  color: #e2e8f0;
  cursor: pointer;
  font-size: 14px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  transition: all 0.15s ease;
}

.ps-arrow:hover {
  background: #287eae;
  border-color: #38bdf8;
  color: #fff;
}

.ps-center {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 0 4px;
  min-width: 0;
}

.ps-variant-line {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12.5px;
  white-space: nowrap;
}

.ps-tag {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.5px;
  padding: 1px 6px;
  border-radius: 4px;
  background: #287eae;
  color: #fff;
}

.ps-dots {
  display: inline-flex;
  gap: 3px;
}

.ps-dot-btn {
  border: none;
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 11px;
  cursor: pointer;
  background: rgba(255, 255, 255, 0.12);
  color: #cbd5e1;
}

.ps-dot-btn.active {
  background: #38bdf8;
  color: #0f172a;
  font-weight: 700;
}

.ps-state-line {
  font-size: 11px;
  color: #94a3b8;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  max-width: 68vw;
}
</style>
