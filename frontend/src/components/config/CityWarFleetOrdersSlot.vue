<script setup lang="ts">
import { computed } from 'vue'
import { getByPath, setByPath } from '../../engine/schemaEngine'
import type {
  AccountCapabilitiesPayload,
  CatalogPayload,
  UnknownCatalogRef,
} from '../../types/desiredConfig'
import { getDedicatedSubEditor } from './subEditorRegistry'

const props = defineProps<{
  fleetIndex: 0 | 1 | 2
  config: Record<string, any>
  catalog: CatalogPayload
  capabilities?: AccountCapabilitiesPayload | null
  unknownCatalogRefs?: UnknownCatalogRef[]
}>()

const emit = defineEmits<{
  (e: 'change'): void
}>()

const customEditor = computed(() => getDedicatedSubEditor('cityWarOrders'))

const fleetPath = computed(() => `world.cityWar.fleets.${props.fleetIndex}`)
const fleetObj = computed<Record<string, any>>(() => getByPath(props.config, fleetPath.value) || {})
const hasOrdersKey = computed(() => Object.prototype.hasOwnProperty.call(fleetObj.value, 'orders'))
const ordersList = computed<Array<Record<string, any>>>(() =>
  Array.isArray(fleetObj.value.orders) ? fleetObj.value.orders : []
)

const scenarioId = computed<number>(() =>
  Number(getByPath(props.config, 'world.cityWar.mapScenarioId') || 1) === 2 ? 2 : 1
)

const cityOptions = computed(() => {
  const maps = props.catalog.dynamicSubCatalogs?.cityWar?.maps || []
  const targetMap = maps.find((m: any) => Number(m.id) === scenarioId.value)
  const cities: any[] = targetMap?.cities || []
  return cities.map((c: any) => ({
    value: Number(c.id),
    label: `${c.name} (#${c.id})`,
  }))
})

const ROLE_OPTIONS = [
  { value: 'attack', label: '进攻 (attack)' },
  { value: 'defend', label: '驻防 (defend)' },
  { value: 'assemble', label: '跟随集结 (assemble)' },
]

const TARGET_MODE_OPTIONS = [
  { value: 'conditions', label: '按条件选城' },
  { value: 'cities', label: '指定城池' },
  { value: 'follow', label: '跟随玩家' },
]

function createDefaultOrder() {
  return {
    role: 'attack',
    targetMode: 'conditions',
    cityIds: [] as number[],
    excludeCityIds: [] as number[],
    leastQueue: false,
    avoidStrongDefenders: false,
    defenderPowerPct: 100,
    minDefendersEnabled: false,
    minDefenders: 3,
    followPlayer: '',
    followFleet: 1,
    reattack: false,
    minOwnDefenders: 0,
  }
}

function writeOrders(nextOrders: Array<Record<string, any>>) {
  setByPath(props.config, `${fleetPath.value}.orders`, JSON.parse(JSON.stringify(nextOrders)))
  emit('change')
}

function upgradeLegacyToOrders() {
  const legacyRoles: string[] = Array.isArray(fleetObj.value.roles) ? fleetObj.value.roles : []
  const gotoCityId = Number(fleetObj.value.gotoCityId || 0)
  const baseOrder = createDefaultOrder()
  if (legacyRoles.includes('defend')) {
    baseOrder.role = 'defend'
  } else if (legacyRoles.includes('assemble')) {
    baseOrder.role = 'assemble'
  }
  if (legacyRoles.includes('goto') && gotoCityId > 0) {
    baseOrder.targetMode = 'cities'
    baseOrder.cityIds = [gotoCityId]
  }
  writeOrders([baseOrder])
}

function setEmptyNoDispatch() {
  writeOrders([])
}

function addOrder() {
  writeOrders([...ordersList.value, createDefaultOrder()])
}

function updateOrderField(idx: number, key: string, value: any) {
  const next = JSON.parse(JSON.stringify(ordersList.value))
  next[idx][key] = value
  writeOrders(next)
}

function moveOrder(idx: number, delta: -1 | 1) {
  const next = JSON.parse(JSON.stringify(ordersList.value))
  const target = idx + delta
  if (target < 0 || target >= next.length) return
  const [moved] = next.splice(idx, 1)
  next.splice(target, 0, moved)
  writeOrders(next)
}

function removeOrder(idx: number) {
  const next = JSON.parse(JSON.stringify(ordersList.value))
  next.splice(idx, 1)
  writeOrders(next)
}
</script>

<template>
  <component
    :is="customEditor"
    v-if="customEditor"
    :fleet-index="props.fleetIndex"
    :config="props.config"
    :catalog="props.catalog"
    :unknown-catalog-refs="props.unknownCatalogRefs"
    @change="emit('change')"
  />

  <div v-else class="cw-orders-box">
    <div class="cw-orders-head">
      <strong>舰队 {{ props.fleetIndex + 1 }} · 有序战术指令编排</strong>
      <div style="display: flex; gap: 6px; flex-wrap: wrap">
        <a-button size="small" @click="addOrder">+ 新增指令</a-button>
        <a-button
          v-if="!hasOrdersKey || ordersList.length > 0"
          size="small"
          @click="setEmptyNoDispatch"
        >
          设为不自动派兵 (空指令)
        </a-button>
      </div>
    </div>

    <div v-if="!hasOrdersKey" class="cw-legacy-banner">
      <span>
        当前存档尚未启用新版 `orders` 指令列表（沿用旧版定点/角色兼容字段）。
      </span>
      <a-button size="small" type="primary" @click="upgradeLegacyToOrders">
        一键升级为新版指令列表
      </a-button>
    </div>

    <div v-else-if="ordersList.length === 0" class="cw-empty-orders">
      本舰队当前无城市指令（<code>orders: []</code>，显式代表本舰队不自动派兵，不回退旧版字段）。
    </div>

    <div v-else class="cw-order-cards">
      <div v-for="(ord, idx) in ordersList" :key="idx" class="cw-order-card">
        <div class="cw-order-top">
          <span class="cw-rank">指令 #{{ idx + 1 }}</span>
          <div style="display: flex; gap: 6px; flex-wrap: wrap; align-items: center">
            <a-select
              :value="ord.role"
              size="small"
              style="width: 148px"
              :options="ROLE_OPTIONS"
              @change="(v: any) => updateOrderField(idx, 'role', v)"
            />
            <a-select
              :value="ord.targetMode"
              size="small"
              style="width: 128px"
              :options="TARGET_MODE_OPTIONS"
              @change="(v: any) => updateOrderField(idx, 'targetMode', v)"
            />
          </div>
          <div style="display: flex; gap: 4px">
            <a-button size="small" :disabled="idx === 0" @click="moveOrder(idx, -1)">↑</a-button>
            <a-button
              size="small"
              :disabled="idx === ordersList.length - 1"
              @click="moveOrder(idx, 1)"
            >
              ↓
            </a-button>
            <a-button size="small" danger @click="removeOrder(idx)">删除</a-button>
          </div>
        </div>

        <div v-if="ord.targetMode === 'cities'" style="margin-top: 8px">
          <a-select
            :value="ord.cityIds"
            mode="multiple"
            size="small"
            show-search
            option-filter-prop="label"
            :placeholder="`选择 S${scenarioId} 目标城池（共 ${cityOptions.length} 城）`"
            :options="cityOptions"
            style="width: 100%"
            @change="(v: any) => updateOrderField(idx, 'cityIds', v)"
          />
        </div>

        <div
          v-else-if="ord.targetMode === 'follow'"
          style="margin-top: 8px; display: flex; gap: 8px; flex-wrap: wrap; align-items: center"
        >
          <a-input
            :value="ord.followPlayer"
            size="small"
            placeholder="跟随玩家昵称"
            style="width: 200px"
            @change="(e: any) => updateOrderField(idx, 'followPlayer', e.target.value)"
          />
          <span style="font-size: 12px; color: #64748b">目标舰队：</span>
          <a-input-number
            :value="ord.followFleet"
            size="small"
            :min="1"
            :max="3"
            style="width: 80px"
            @change="(v: any) => updateOrderField(idx, 'followFleet', Number(v || 1))"
          />
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.cw-orders-box {
  margin: 8px 6px 10px;
  padding: 12px;
  background: #f3f8fc;
  border: 1px solid #cfe0ec;
  border-radius: 10px;
}

.cw-orders-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 8px;
  font-size: 13.5px;
  color: #263d4b;
}

.cw-legacy-banner {
  background: #fffbeb;
  border: 1px solid #fde68a;
  border-radius: 8px;
  padding: 8px 10px;
  font-size: 12.5px;
  color: #92400e;
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.cw-empty-orders {
  background: #fff;
  border: 1px dashed #b9cfe0;
  border-radius: 8px;
  padding: 8px 10px;
  font-size: 12.5px;
  color: #497b96;
}

.cw-order-cards {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.cw-order-card {
  background: #fff;
  border: 1px solid #d5e3ed;
  border-radius: 8px;
  padding: 8px 10px;
}

.cw-order-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.cw-rank {
  font-size: 12.5px;
  font-weight: 600;
  color: #287eae;
}
</style>
