<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import zhCN from 'ant-design-vue/es/locale/zh_CN'
import RedeemCodeDrawer from './components/RedeemCodeDrawer.vue'
import RoleFormModal from './components/RoleFormModal.vue'
import LogDrawer from './components/logs/LogDrawer.vue'
import {
  consoleStore,
  loadRedeemCodes,
  loadRoles,
  startHomePollingLoop,
  stopHomePollingLoop,
} from './stores/consoleStore'
import type { RoleProfile } from './types/console'
import HomeView from './views/HomeView.vue'

const roleModalOpen = ref(false)
const editingRole = ref<RoleProfile | null>(null)
const deleteModalOpen = ref(false)
const deletingRole = ref<RoleProfile | null>(null)
const logsDrawerOpen = ref(false)
const activeLogsRoleId = ref<number | null>(null)

const antTheme = {
  token: {
    colorPrimary: '#287eae',
    borderRadius: 8,
    colorText: '#263d4b',
  },
}

const runningSummary = computed(() => {
  const total = consoleStore.roles.length
  const running = consoleStore.roles.filter(
    (r) => r.isStarted && r.runStatus !== 'resting'
  ).length
  const resting = consoleStore.roles.filter((r) => r.runStatus === 'resting').length
  return `运行 ${running} · 休息 ${resting} / 共 ${total} 角色`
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

function handleOpenLogs(role: RoleProfile) {
  activeLogsRoleId.value = role.id
  logsDrawerOpen.value = true
}

onMounted(() => {
  void loadRoles()
  void loadRedeemCodes()
  startHomePollingLoop()
})

onBeforeUnmount(() => {
  stopHomePollingLoop()
})
</script>

<template>
  <a-config-provider :locale="zhCN" :theme="antTheme">
    <div class="sea-salt-shell">
      <header class="ss-navbar">
        <div class="ss-nav-left">
          <div class="ss-brand">
            <span>疯狂水世界 · 托管控制台</span>
          </div>
          <nav class="ss-nav-tabs" aria-label="主导航">
            <button type="button" class="ss-nav-tab active">首页角色总览</button>
            <button
              type="button"
              class="ss-nav-tab"
              @click="consoleStore.redeemDrawerOpen = true"
            >
              游戏兑换码 ({{ consoleStore.redeemCodes.length }})
            </button>
          </nav>
        </div>

        <div style="display: flex; align-items: center; gap: 10px">
          <div class="ss-pill-stat">
            <span class="status-dot running" style="margin: 0" />
            <span>{{ runningSummary }}</span>
          </div>
          <button
            type="button"
            class="ss-pill-stat clickable"
            style="background: var(--ss-pill-bg)"
            @click="handleCreateRole"
          >
            <span>+ 添加角色档案</span>
          </button>
        </div>
      </header>

      <HomeView
        @create-role="handleCreateRole"
        @edit-role="handleEditRole"
        @delete-role="handleDeleteRole"
        @open-redeem="consoleStore.redeemDrawerOpen = true"
        @open-logs="handleOpenLogs"
      />
    </div>

    <RoleFormModal
      v-model:open="roleModalOpen"
      v-model:delete-open="deleteModalOpen"
      :editing-role="editingRole"
      :deleting-role="deletingRole"
    />
    <RedeemCodeDrawer v-model:open="consoleStore.redeemDrawerOpen" />
    <LogDrawer
      v-model:open="logsDrawerOpen"
      v-model:role-id="activeLogsRoleId"
      :roles="consoleStore.roles"
    />
  </a-config-provider>
</template>
