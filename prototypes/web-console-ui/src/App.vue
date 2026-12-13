<script setup lang="ts">
import { ref, computed } from 'vue'
import zhCN from 'ant-design-vue/es/locale/zh_CN'
import type { RoleProfile } from './types/console'
import {
  consoleStore,
  currentRole,
  openConfigForRole,
  openLogsForRole,
  runBatchQueue,
  startSingleRole,
  stopSingleRole,
  switchRoleInPlace,
} from './state/consoleStore'
import HomeView from './components/HomeView.vue'
import ConfigCenterView from './components/ConfigCenterView.vue'
import LogsDrawerView from './components/LogsDrawerView.vue'
import RoleFormModal from './components/RoleFormModal.vue'
import RedeemCodeModal from './components/RedeemCodeModal.vue'
import PrototypeSwitcher from './components/PrototypeSwitcher.vue'

/**
 * UI Prototype Plan (Issue #18 · wayfinder:prototype):
 * Three structurally distinct variants of the 《疯狂水世界》 Sea-Salt Web Hosting Console,
 * switchable via `?variant=A|B|C` (or ← / → keys) on the root route.
 * - Variant A: 1:1 Classic Reference (card grid -> full-page 9-tab schema form -> full-screen logs overlay)
 * - Variant B: Master-Detail Split Workbench (persistent left role rail + right tabbed workspace)
 * - Variant C: High-Density Command Deck (batch-checkable ops table + 2-column masonry config & logs)
 */

const roleModalOpen = ref(false)
const editingRole = ref<RoleProfile | null>(null)
const deleteModalOpen = ref(false)
const deletingRole = ref<RoleProfile | null>(null)
const redeemModalOpen = ref(false)

const antTheme = {
  token: {
    colorPrimary: '#287eae',
    borderRadius: 8,
    colorText: '#263d4b',
  },
}

const runningSummary = computed(() => {
  const running = consoleStore.roles.filter((r) => r.runStatus === 'running').length
  const resting = consoleStore.roles.filter((r) => r.runStatus === 'resting').length
  return `运行 ${running} · 休息 ${resting} / 共 ${consoleStore.roles.length} 角色`
})

function handleCreateRole() {
  editingRole.value = null
  roleModalOpen.value = true
}

function handleEditRole(role: RoleProfile) {
  editingRole.value = role
  roleModalOpen.value = true
}

function handleDeleteRole(role: RoleProfile) {
  deletingRole.value = role
  deleteModalOpen.value = true
}

function dotClass(role: RoleProfile): string {
  if (role.runStatus === 'starting' || role.runStatus === 'stopping') return 'syncing'
  if (role.runStatus === 'running') return 'running'
  if (role.runStatus === 'resting') return 'resting'
  return 'stopped'
}
</script>

<template>
  <a-config-provider :locale="zhCN" :theme="antTheme">
    <!-- VARIANT B: Persistent Left Role Rail + Right Tabbed Detail Workbench -->
    <div v-if="consoleStore.variant === 'B'" class="vb-shell">
      <aside class="vb-left-rail">
        <div class="vb-brand">
          <span>🌊 疯狂水世界 · 托管台</span>
          <a-button size="small" type="primary" ghost @click="handleCreateRole">+ 新建</a-button>
        </div>

        <div class="vb-batch-strip">
          <a-button size="small" @click="runBatchQueue('start')">全启</a-button>
          <a-button size="small" danger @click="runBatchQueue('stop')">全停</a-button>
          <a-button size="small" @click="runBatchQueue('restart')">全重启</a-button>
          <a-button size="small" @click="redeemModalOpen = true">兑换码</a-button>
        </div>

        <div class="vb-role-list">
          <div
            v-for="role in consoleStore.roles"
            :key="role.id"
            class="vb-role-item"
            :class="{ active: role.id === currentRole.id }"
            @click="switchRoleInPlace(role.id)"
          >
            <div style="display: flex; justify-content: space-between; align-items: center">
              <div style="display: flex; align-items: center; gap: 7px">
                <span class="status-dot" :class="dotClass(role)" />
                <strong>{{ role.nickname }}</strong>
              </div>
              <span style="font-size: 11.5px; color: #64748b">{{ role.serverName }}</span>
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 6px; font-size: 11.5px; color: #5b7083">
              <span>
                {{ role.engineBinding.engineType === 'wechat_vision' ? '真实视觉引擎' : 'MockEngine' }}
                · Lv.{{ role.roleCard.level }}
              </span>
              <div style="display: flex; gap: 4px" @click.stop>
                <a-button
                  v-if="!role.isStarted"
                  size="small"
                  style="font-size: 11px; height: 22px; padding: 0 7px"
                  @click="startSingleRole(role.id)"
                >
                  启动
                </a-button>
                <a-button
                  v-else
                  size="small"
                  danger
                  style="font-size: 11px; height: 22px; padding: 0 7px"
                  @click="stopSingleRole(role.id)"
                >
                  停止
                </a-button>
              </div>
            </div>
          </div>
        </div>
      </aside>

      <main class="vb-main">
        <div class="vb-workspace-switcher">
          <button
            type="button"
            class="ss-nav-tab"
            :class="{ active: consoleStore.activeView === 'home' }"
            @click="consoleStore.activeView = 'home'"
          >
            角色总览栅格
          </button>
          <button
            type="button"
            class="ss-nav-tab"
            :class="{ active: consoleStore.activeView === 'config' }"
            @click="openConfigForRole(currentRole.id)"
          >
            九大玩法期望配置 ({{ currentRole.nickname }})
          </button>
          <button
            type="button"
            class="ss-nav-tab"
            :class="{ active: consoleStore.activeView === 'logs' }"
            @click="openLogsForRole(currentRole.id)"
          >
            25模块运行快照与日志 ({{ currentRole.nickname }})
          </button>
        </div>

        <HomeView
          v-if="consoleStore.activeView === 'home'"
          @create-role="handleCreateRole"
          @edit-role="handleEditRole"
          @delete-role="handleDeleteRole"
          @open-redeem="redeemModalOpen = true"
        />
        <ConfigCenterView v-else-if="consoleStore.activeView === 'config'" />
        <LogsDrawerView v-else />
      </main>
    </div>

    <!-- VARIANT A (1:1 Reference Classic) & VARIANT C (High-Density Command Deck) -->
    <template v-else>
      <div v-if="consoleStore.activeView === 'home'" class="sea-salt-shell">
        <header class="ss-navbar">
          <div class="ss-nav-left">
            <div class="ss-nav-tabs">
              <button type="button" class="ss-nav-tab active">首页</button>
              <button type="button" class="ss-nav-tab" @click="redeemModalOpen = true">
                游戏兑换码池 ({{ consoleStore.redeemCodes.length }})
              </button>
              <button type="button" class="ss-nav-tab" @click="openConfigForRole(currentRole.id)">
                期望配置中心
              </button>
              <button type="button" class="ss-nav-tab" @click="openLogsForRole(currentRole.id)">
                运行日志抽屉
              </button>
            </div>
          </div>

          <div style="display: flex; align-items: center; gap: 10px">
            <div class="ss-pill-stat">
              <span class="status-dot running" style="margin: 0" />
              <span>{{ runningSummary }}</span>
            </div>
            <div class="ss-pill-stat clickable" @click="handleCreateRole">
              <span>+ 添加角色档案</span>
            </div>
          </div>
        </header>

        <HomeView
          @create-role="handleCreateRole"
          @edit-role="handleEditRole"
          @delete-role="handleDeleteRole"
          @open-redeem="redeemModalOpen = true"
        />
      </div>

      <ConfigCenterView v-else-if="consoleStore.activeView === 'config'" />
      <LogsDrawerView v-else />
    </template>

    <!-- Shared Modals -->
    <RoleFormModal
      v-model:open="roleModalOpen"
      v-model:delete-open="deleteModalOpen"
      :editing-role="editingRole"
      :deleting-role="deletingRole"
    />
    <RedeemCodeModal v-model:open="redeemModalOpen" />

    <!-- Bottom Floating UI Prototype Switcher (?variant=A|B|C) -->
    <PrototypeSwitcher />
  </a-config-provider>
</template>

<style scoped>
.vb-shell {
  display: grid;
  grid-template-columns: 280px minmax(0, 1fr);
  min-height: 100dvh;
  background: var(--ss-bg);
}

.vb-left-rail {
  background: #fcfeff;
  border-right: 1px solid var(--ss-border);
  padding: 14px 12px 80px;
  position: sticky;
  top: 0;
  height: 100dvh;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.vb-brand {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-weight: 700;
  color: var(--ss-accent);
  font-size: 14.5px;
}

.vb-batch-strip {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 4px;
}

.vb-role-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.vb-role-item {
  border: 1px solid #d9e6ef;
  border-radius: 10px;
  padding: 9px 10px;
  background: #f9fcfe;
  cursor: pointer;
  transition: all 0.15s ease;
}

.vb-role-item:hover {
  border-color: #8ab8d6;
}

.vb-role-item.active {
  background: #e6f3fb;
  border-color: #287eae;
}

.vb-main {
  min-width: 0;
}

.vb-workspace-switcher {
  height: 56px;
  background: #fcfeff;
  border-bottom: 1px solid var(--ss-border);
  padding: 0 20px;
  display: flex;
  align-items: center;
  gap: 8px;
}

@media (max-width: 900px) {
  .vb-shell {
    grid-template-columns: 1fr;
  }
  .vb-left-rail {
    position: static;
    height: auto;
    padding-bottom: 14px;
  }
}
</style>
