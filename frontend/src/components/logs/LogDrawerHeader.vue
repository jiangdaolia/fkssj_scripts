<script setup lang="ts">
import type { EngineType, RoleProfile } from '../../types/console'
import type { ProjectedModuleCard } from '../../types/logDrawer'

const props = defineProps<{
  roles: RoleProfile[]
  activeRole: RoleProfile | null
  effectiveEngineType: EngineType
  epoch: string | null
  revision: number | null
  activeRoleBusy: boolean
  canPause: boolean
  canResume: boolean
  autoRefreshEnabled: boolean
  adaptivePollCaption: string
  hiddenCardCount: number
  showHiddenPreview: boolean
  selectedCategory: string
  visibleNavCards: ProjectedModuleCard[]
  moduleCounts: Record<string, number>
  onManualRefresh?: () => Promise<void> | void
  onPauseOrResume?: (action: 'pause' | 'resume') => Promise<void> | void
}>()

const emit = defineEmits<{
  (e: 'close'): void
  (e: 'switch-role', roleId: number): void
  (e: 'update:autoRefreshEnabled', val: boolean): void
  (e: 'open-card-manager'): void
  (e: 'select-category', category: string): void
  (e: 'toggle-hidden-preview'): void
}>()

function handleManualRefreshClick() {
  return props.onManualRefresh?.()
}

function handlePauseOrResumeClick(action: 'pause' | 'resume') {
  return props.onPauseOrResume?.(action)
}
</script>

<template>
  <!-- 吸顶头部：返回按钮 + 角色档案就地切换 + 可见性感知自动刷新 + 25类模块胶囊栏 -->
  <header class="logs-header">
    <div class="lh-top">
      <div class="lh-left">
        <a-button size="small" @click="emit('close')">← 返回首页</a-button>

        <a-select
          v-if="props.activeRole"
          :value="props.activeRole.id"
          size="small"
          style="min-width: 220px"
          :options="
            props.roles.map((r) => ({
              value: r.id,
              label: `${r.nickname} · ${r.serverName || '未填区服'} (${
                r.engineBinding.engineType === 'wechat_vision' ? '真实引擎' : '模拟运行'
              })`,
            }))
          "
          @change="(val: any) => emit('switch-role', Number(val))"
        />

        <span
          class="ss-engine-badge"
          :class="{ real: props.effectiveEngineType === 'wechat_vision' }"
        >
          {{
            props.effectiveEngineType === 'wechat_vision'
              ? '真实执行引擎 · 未实现模块零假数据污染'
              : '内置模拟运行 · 25 类模块模拟快照演示'
          }}
        </span>

        <span v-if="props.epoch" class="lh-meta-text">
          会话 {{ props.epoch }} · 修订 #{{ props.revision ?? 0 }}
        </span>
      </div>

      <div class="lh-right">
        <a-button
          v-if="props.activeRole && props.canResume"
          size="small"
          type="primary"
          :loading="props.activeRoleBusy"
          @click="handlePauseOrResumeClick('resume')"
        >
          继续运行
        </a-button>
        <a-button
          v-else-if="props.activeRole && props.canPause"
          size="small"
          :loading="props.activeRoleBusy"
          @click="handlePauseOrResumeClick('pause')"
        >
          手动暂停
        </a-button>
        <a-checkbox
          :checked="props.autoRefreshEnabled"
          @update:checked="(val: boolean) => emit('update:autoRefreshEnabled', Boolean(val))"
        >
          <span style="font-size: 12.5px">{{ props.adaptivePollCaption }}</span>
        </a-checkbox>
        <a-button size="small" @click="emit('open-card-manager')">
          卡片管理 ({{ 25 - props.hiddenCardCount }}/25)
        </a-button>
        <a-button size="small" type="primary" @click="handleManualRefreshClick">立即刷新</a-button>
      </div>
    </div>

    <!-- 25 类分类胶囊筛选栏 -->
    <div class="capsule-scroll">
      <button
        type="button"
        class="module-capsule"
        :class="{ active: props.selectedCategory === '全部' }"
        @click="emit('select-category', '全部')"
      >
        全部 ({{ props.visibleNavCards.length }})
      </button>

      <button
        v-for="card in props.visibleNavCards"
        :key="card.module"
        type="button"
        class="module-capsule"
        :class="{
          active: props.selectedCategory === card.module,
          unimpl: card.isStaticUnimplemented,
        }"
        @click="emit('select-category', card.module)"
      >
        <span>{{ card.shortLabel }}</span>
        <span v-if="props.moduleCounts[card.module]" class="cap-count">
          {{ props.moduleCounts[card.module] }}
        </span>
      </button>

      <button
        v-if="props.hiddenCardCount > 0"
        type="button"
        class="module-capsule hidden-toggle"
        @click="emit('toggle-hidden-preview')"
      >
        {{ props.showHiddenPreview ? '收起已隐藏卡片' : `临时展开已隐藏 (${props.hiddenCardCount})` }}
      </button>
    </div>
  </header>
</template>

<style scoped>
.logs-header {
  position: sticky;
  top: 0;
  z-index: 30;
  background: var(--ss-card, #fcfeff);
  border-bottom: 1px solid var(--ss-border, #d3e3ed);
  box-shadow: 0 2px 10px rgba(35, 78, 104, 0.06);
  padding: 10px 20px;
}

.lh-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 8px;
}

.lh-left,
.lh-right {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.lh-meta-text {
  font-size: 12px;
  color: #6b8192;
}

.capsule-scroll {
  display: flex;
  align-items: center;
  gap: 6px;
  overflow-x: auto;
  padding-bottom: 3px;
}

.module-capsule {
  border: 1px solid #d2e2ed;
  background: #f2f8fc;
  color: #325066;
  border-radius: 999px;
  padding: 4px 12px;
  font-size: 12.5px;
  white-space: nowrap;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  transition: all 0.15s ease;
}

.module-capsule:hover {
  background: #e4f1f9;
}

.module-capsule.active {
  background: var(--ss-accent, #287eae);
  border-color: var(--ss-accent, #287eae);
  color: #fff;
  font-weight: 500;
}

.module-capsule.unimpl:not(.active) {
  background: #f4f6f8;
  color: #718596;
}

.module-capsule.hidden-toggle {
  border-style: dashed;
  color: #497b96;
}

.cap-count {
  font-size: 11px;
  opacity: 0.78;
}
</style>
