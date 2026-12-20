<script setup lang="ts">
import { computed, reactive } from 'vue'
import { getUnknownRefsForFieldPath } from '../../../engine/catalogOverridesDomain'
import { getByPath, setByPath } from '../../../engine/schemaEngine'
import {
  CITY_WAR_ROLES,
  CITY_WAR_TARGET_MODES,
  type CityWarOrderItem,
  createDefaultCityWarOrder,
  getCityOptionsForScenario,
  inspectFleetOrdersState,
  sanitizeCityWarOrder,
  setFleetOrdersExplicitEmpty,
  upgradeLegacyFleetOrders,
} from '../../../engine/subEditors/cityWarFleetsDomain'
import type { CatalogPayload, UnknownCatalogRef } from '../../../types/desiredConfig'
import UnknownCatalogRefPills from '../UnknownCatalogRefPills.vue'

const props = defineProps<{
  fleetIndex?: number
  config: Record<string, any>
  catalog: CatalogPayload
  unknownCatalogRefs?: UnknownCatalogRef[]
}>()

const emit = defineEmits<{
  (e: 'change'): void
}>()

const resolvedFleetIdx = computed(() => Number(props.fleetIndex ?? 0))
const fleetPath = computed(() => `world.cityWar.fleets.${resolvedFleetIdx.value}`)
const fleetObj = computed<Record<string, any>>(
  () => getByPath(props.config, fleetPath.value) || {}
)
const lifecycleState = computed(() => inspectFleetOrdersState(fleetObj.value))
const ordersList = computed<CityWarOrderItem[]>(() =>
  Array.isArray(fleetObj.value.orders) ? fleetObj.value.orders : []
)

const scenarioId = computed<number>(() =>
  Number(getByPath(props.config, 'world.cityWar.mapScenarioId') || 1) === 2 ? 2 : 1
)
const baseCityOptions = computed(() => getCityOptionsForScenario(props.catalog, scenarioId.value))
const knownCityIdSet = computed(() => new Set(baseCityOptions.value.map((c) => c.value)))

const ROLE_DISPLAY_LABELS: Record<string, string> = {
  attack: '进攻',
  defend: '驻防',
  assemble: '跟随集结',
  goto: '定点前往',
}

const TARGET_MODE_DISPLAY_LABELS: Record<string, string> = {
  conditions: '按条件选城',
  cities: '指定城池',
  follow: '跟随玩家',
}

const roleSelectOptions = CITY_WAR_ROLES.map((item) => ({
  value: item.value,
  label: ROLE_DISPLAY_LABELS[item.value] || item.label,
}))

const targetModeSelectOptions = CITY_WAR_TARGET_MODES.map((item) => ({
  value: item.value,
  label: TARGET_MODE_DISPLAY_LABELS[item.value] || item.label,
}))

const legacyRolesText = computed(() => {
  const rawRoles = Array.isArray(fleetObj.value.roles) ? fleetObj.value.roles : []
  if (rawRoles.length === 0) return '无'
  return rawRoles.map((r: unknown) => ROLE_DISPLAY_LABELS[String(r)] || String(r)).join('、')
})

const customCityInput = reactive<Record<string, number | null>>({})

const fleetUnknownRefs = computed(() =>
  getUnknownRefsForFieldPath(props.unknownCatalogRefs || [], fleetPath.value)
)

function buildCityOptionsWithUnknowns(selectedIds: number[] | undefined) {
  const opts = baseCityOptions.value.map((c) => ({ value: c.value, label: c.label }))
  const seen = new Set<number>(knownCityIdSet.value)
  for (const rawId of selectedIds || []) {
    const cid = Number(rawId)
    if (Number.isFinite(cid) && cid > 0 && !seen.has(cid)) {
      seen.add(cid)
      opts.push({
        value: cid,
        label: `未收录 (${cid})`,
      })
    }
  }
  return opts
}

function writeOrders(nextOrders: CityWarOrderItem[]) {
  const cleaned = nextOrders.map((o) => sanitizeCityWarOrder(o))
  setByPath(props.config, `${fleetPath.value}.orders`, JSON.parse(JSON.stringify(cleaned)))
  emit('change')
}

function handleUpgradeLegacy() {
  const globalReattack = Boolean(getByPath(props.config, 'world.cityWar.reattack') ?? true)
  const upgraded = upgradeLegacyFleetOrders(fleetObj.value, globalReattack)
  setByPath(props.config, fleetPath.value, upgraded)
  emit('change')
}

function handleSetExplicitEmpty() {
  const updated = setFleetOrdersExplicitEmpty(fleetObj.value)
  setByPath(props.config, fleetPath.value, updated)
  emit('change')
}

function handleAddOrder() {
  writeOrders([...ordersList.value, createDefaultCityWarOrder()])
}

function handlePatchOrder(idx: number, patch: Partial<CityWarOrderItem>) {
  const next = JSON.parse(JSON.stringify(ordersList.value)) as CityWarOrderItem[]
  next[idx] = sanitizeCityWarOrder({ ...next[idx], ...patch })
  writeOrders(next)
}

function handleAppendCustomCityId(
  idx: number,
  fieldKey: 'cityIds' | 'excludeCityIds'
) {
  const inputKey = `${idx}:${fieldKey}`
  const cid = Math.trunc(Number(customCityInput[inputKey] || 0))
  if (!Number.isFinite(cid) || cid <= 0) return
  const cur = Array.isArray(ordersList.value[idx]?.[fieldKey])
    ? [...ordersList.value[idx][fieldKey]]
    : []
  if (!cur.includes(cid)) {
    cur.push(cid)
    handlePatchOrder(idx, { [fieldKey]: cur })
  }
  customCityInput[inputKey] = null
}

function handleMoveOrder(idx: number, delta: -1 | 1) {
  const next = JSON.parse(JSON.stringify(ordersList.value)) as CityWarOrderItem[]
  const target = idx + delta
  if (target < 0 || target >= next.length) return
  const [moved] = next.splice(idx, 1)
  next.splice(target, 0, moved)
  writeOrders(next)
}

function handleRemoveOrder(idx: number) {
  const next = JSON.parse(JSON.stringify(ordersList.value)) as CityWarOrderItem[]
  next.splice(idx, 1)
  writeOrders(next)
}
</script>

<template>
  <div class="cw-editor-panel">
    <div class="cw-head">
      <div>
        <strong>舰队 {{ resolvedFleetIdx + 1 }} · 有序战术指令编排</strong>
        <span style="margin-left: 8px; font-size: 12px; color: #5b7688">
          当前地图：S{{ scenarioId }}（{{ baseCityOptions.length }} 座内置城池 · 第一条满足条件的指令优先执行）
        </span>
      </div>
      <div style="display: flex; gap: 6px; flex-wrap: wrap">
        <a-button size="small" type="primary" ghost @click="handleAddOrder">
          + 新增指令
        </a-button>
        <a-button
          v-if="lifecycleState !== 'explicit_no_dispatch'"
          size="small"
          @click="handleSetExplicitEmpty"
        >
          设为不自动派兵 (空指令)
        </a-button>
      </div>
    </div>

    <!-- 状态 1：历史存档缺失新版指令列表，提供一键升级按钮 -->
    <div v-if="lifecycleState === 'legacy_missing_orders'" class="cw-legacy-alert">
      <div>
        <strong>⚠️ 检测到历史存档尚未启用新版有序指令列表</strong>
        <div style="font-size: 12px; margin-top: 2px">
          当前仍沿用旧版舰队配置（职责：{{ legacyRolesText }}，定点城池编号：{{
            fleetObj.gotoCityId || '未指定'
          }}）。点击右侧按钮可一键无损升级为新版有序指令卡。
        </div>
      </div>
      <a-button type="primary" size="small" @click="handleUpgradeLegacy">
        一键升级为新版指令列表
      </a-button>
    </div>

    <!-- 状态 2：显式空指令列表，不自动派兵且不回退旧版配置 -->
    <div v-else-if="lifecycleState === 'explicit_no_dispatch'" class="cw-no-dispatch-box">
      <strong>🛑 本舰队不自动派兵</strong>
      <span style="font-size: 12px; color: #497b96">
        （本舰队当前未配置城市指令，执行引擎不会自动派遣本舰队，也不会回退到旧版配置。）
      </span>
    </div>

    <!-- 状态 3：有序指令卡编排 -->
    <div v-else class="cw-order-list">
      <div v-for="(ord, idx) in ordersList" :key="idx" class="cw-order-item">
        <div class="cw-order-bar">
          <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
            <span class="cw-order-seq">优先级 #{{ idx + 1 }}</span>
            <a-select
              :value="ord.role"
              size="small"
              style="width: 170px"
              :options="roleSelectOptions"
              @change="(v: any) => handlePatchOrder(idx, { role: v })"
            />
            <a-select
              :value="ord.targetMode"
              size="small"
              style="width: 176px"
              :options="targetModeSelectOptions"
              @change="(v: any) => handlePatchOrder(idx, { targetMode: v })"
            />
          </div>

          <div style="display: flex; gap: 4px">
            <a-button size="small" :disabled="idx === 0" @click="handleMoveOrder(idx, -1)">
              ↑
            </a-button>
            <a-button
              size="small"
              :disabled="idx === ordersList.length - 1"
              @click="handleMoveOrder(idx, 1)"
            >
              ↓
            </a-button>
            <a-button size="small" danger @click="handleRemoveOrder(idx)">删除</a-button>
          </div>
        </div>

        <!-- 目标模式 A：指定城池 (cities) -->
        <div v-if="ord.targetMode === 'cities'" class="cw-mode-body">
          <div style="display: flex; gap: 6px; flex-wrap: wrap; align-items: center">
            <a-select
              :value="ord.cityIds"
              mode="multiple"
              size="small"
              show-search
              option-filter-prop="label"
              :placeholder="`选择 S${scenarioId} 目标城池（共 ${baseCityOptions.length} 城）`"
              :options="buildCityOptionsWithUnknowns(ord.cityIds)"
              style="flex: 1; min-width: 240px"
              @change="(v: any) => handlePatchOrder(idx, { cityIds: v })"
            />
            <a-input-number
              v-model:value="customCityInput[`${idx}:cityIds`]"
              size="small"
              :min="1"
              placeholder="新城池ID"
              style="width: 102px"
            />
            <a-button
              size="small"
              @click="handleAppendCustomCityId(idx, 'cityIds')"
            >
              + 填入ID
            </a-button>
          </div>
        </div>

        <!-- 目标模式 B：按条件选城 (conditions) -->
        <div v-else-if="ord.targetMode === 'conditions'" class="cw-mode-body">
          <div style="display: flex; gap: 6px; flex-wrap: wrap; align-items: center">
            <span style="font-size: 12px; color: #497b96">排除城池：</span>
            <a-select
              :value="ord.excludeCityIds"
              mode="multiple"
              size="small"
              show-search
              option-filter-prop="label"
              placeholder="可选：排除不希望前往的城池"
              :options="buildCityOptionsWithUnknowns(ord.excludeCityIds)"
              style="flex: 1; min-width: 220px"
              @change="(v: any) => handlePatchOrder(idx, { excludeCityIds: v })"
            />
          </div>
        </div>

        <!-- 目标模式 C：跟随玩家 (follow) -->
        <div v-else-if="ord.targetMode === 'follow'" class="cw-mode-body">
          <div style="display: flex; gap: 10px; flex-wrap: wrap; align-items: center">
            <a-input
              :value="ord.followPlayer"
              size="small"
              addon-before="跟随玩家昵称"
              placeholder="输入盟友昵称"
              style="width: 240px"
              @change="(e: any) => handlePatchOrder(idx, { followPlayer: e.target.value })"
            />
            <div style="display: flex; align-items: center; gap: 4px">
              <span style="font-size: 12px; color: #497b96">目标舰队编号 (1–3)：</span>
              <a-input-number
                :value="ord.followFleet"
                size="small"
                :min="1"
                :max="3"
                style="width: 76px"
                @change="(v: any) => handlePatchOrder(idx, { followFleet: Number(v || 1) })"
              />
            </div>
          </div>
        </div>

        <!-- 战术细节条件开关行 -->
        <div v-if="ord.targetMode !== 'follow'" class="cw-toggles-row">
          <a-checkbox
            :checked="ord.leastQueue"
            @change="(e: any) => handlePatchOrder(idx, { leastQueue: e.target.checked })"
          >
            <span style="font-size: 12px">优先最少排队</span>
          </a-checkbox>

          <a-checkbox
            v-if="ord.role === 'attack'"
            :checked="ord.reattack"
            @change="(e: any) => handlePatchOrder(idx, { reattack: e.target.checked })"
          >
            <span style="font-size: 12px">阵亡后自动复攻</span>
          </a-checkbox>

          <div style="display: inline-flex; align-items: center; gap: 4px">
            <a-checkbox
              :checked="ord.avoidStrongDefenders"
              @change="
                (e: any) => handlePatchOrder(idx, { avoidStrongDefenders: e.target.checked })
              "
            >
              <span style="font-size: 12px">避开高战守军</span>
            </a-checkbox>
            <a-input-number
              v-if="ord.avoidStrongDefenders"
              :value="ord.defenderPowerPct"
              size="small"
              :min="5"
              :max="500"
              addon-after="%"
              style="width: 96px"
              @change="(v: any) => handlePatchOrder(idx, { defenderPowerPct: Number(v || 100) })"
            />
          </div>

          <div style="display: inline-flex; align-items: center; gap: 4px">
            <a-checkbox
              :checked="ord.minDefendersEnabled"
              @change="
                (e: any) => handlePatchOrder(idx, { minDefendersEnabled: e.target.checked })
              "
            >
              <span style="font-size: 12px">最低守军队数</span>
            </a-checkbox>
            <a-input-number
              v-if="ord.minDefendersEnabled"
              :value="ord.minDefenders"
              size="small"
              :min="1"
              :max="1000"
              style="width: 82px"
              @change="(v: any) => handlePatchOrder(idx, { minDefenders: Number(v || 3) })"
            />
          </div>

          <div
            v-if="ord.role === 'defend'"
            style="display: inline-flex; align-items: center; gap: 4px"
          >
            <span style="font-size: 12px; color: #497b96">本方守军低于：</span>
            <a-input-number
              :value="ord.minOwnDefenders"
              size="small"
              :min="0"
              style="width: 86px"
              @change="(v: any) => handlePatchOrder(idx, { minOwnDefenders: Number(v || 0) })"
            />
          </div>
        </div>
      </div>
    </div>

    <UnknownCatalogRefPills :refs="fleetUnknownRefs" />
  </div>
</template>

<style scoped>
.cw-editor-panel {
  margin: 8px 6px 10px;
  padding: 12px;
  background: #f3f8fc;
  border: 1px solid #cfe0ec;
  border-radius: 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.cw-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.cw-legacy-alert {
  background: #fffbeb;
  border: 1px solid #fcd34d;
  border-radius: 8px;
  padding: 9px 12px;
  color: #92400e;
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.cw-no-dispatch-box {
  background: #fff;
  border: 1px dashed #93c5fd;
  border-radius: 8px;
  padding: 10px 12px;
  color: #1e3a8a;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}

.cw-order-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.cw-order-item {
  background: #fff;
  border: 1px solid #d5e3ed;
  border-radius: 8px;
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.cw-order-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.cw-order-seq {
  background: #e0f2fe;
  color: #0369a1;
  border-radius: 6px;
  padding: 1px 8px;
  font-size: 12px;
  font-weight: 700;
}

.cw-mode-body {
  padding-top: 2px;
}

.cw-toggles-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  padding-top: 6px;
  border-top: 1px dashed #e2ecf3;
}
</style>
