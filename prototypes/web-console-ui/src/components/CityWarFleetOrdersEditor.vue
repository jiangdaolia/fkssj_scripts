<script setup lang="ts">
import { computed } from 'vue'
import { DYNAMIC_SUB_CATALOGS, SEED_OPTIONS, getByPath, setByPath } from '../state/schemaEngine'

const props = defineProps<{
  fleetIndex: number
  config: Record<string, any>
}>()

const emit = defineEmits<{
  (e: 'change'): void
}>()

const cityWarCat = DYNAMIC_SUB_CATALOGS.cityWar || {}
const scenarioId = computed(() => Number(getByPath(props.config, 'world.cityWar.mapScenarioId') || 1))

const cityOptions = computed(() => {
  const maps: any[] = cityWarCat.maps || []
  const matched = maps.find((m) => Number(m.id) === scenarioId.value)
  if (matched && Array.isArray(matched.cities)) {
    return matched.cities.map((c: any) => ({
      value: c.id,
      label: `#${c.id} ${c.name}${c.level ? ` (Lv.${c.level})` : ''}`,
    }))
  }
  return SEED_OPTIONS.cities || []
})

const ordersPath = computed(() => `world.cityWar.fleets.${props.fleetIndex}.orders`)
const orders = computed<any[]>(() => {
  const raw = getByPath(props.config, ordersPath.value)
  return Array.isArray(raw) ? raw : []
})

function addOrder() {
  const next = JSON.parse(JSON.stringify(orders.value))
  next.push({
    role: 'attack',
    targetMode: 'cities',
    cityIds: [cityOptions.value[0]?.value || 1],
    followPlayer: '',
    minGuards: 0,
    reattack: true,
  })
  setByPath(props.config, ordersPath.value, next)
  emit('change')
}

function updateOrder(idx: number, patch: Record<string, any>) {
  const next = JSON.parse(JSON.stringify(orders.value))
  next[idx] = { ...next[idx], ...patch }
  setByPath(props.config, ordersPath.value, next)
  emit('change')
}

function removeOrder(idx: number) {
  const next = JSON.parse(JSON.stringify(orders.value))
  next.splice(idx, 1)
  setByPath(props.config, ordersPath.value, next)
  emit('change')
}
</script>

<template>
  <div class="cw-orders-box">
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; flex-wrap: wrap; gap: 8px">
      <div>
        <strong>舰队 {{ props.fleetIndex + 1 }} · 有序指令编排器</strong>
        <span style="font-size: 12px; color: #64748b; margin-left: 8px">
          （当前地图：{{ scenarioId === 2 ? 'S2 黑潮侵袭 · 281城' : 'S1 疯狂水世界 · 97城' }}，按顺序匹配第一条满足条件指令）
        </span>
      </div>
      <a-button size="small" type="primary" ghost @click="addOrder">
        + 添加舰队指令
      </a-button>
    </div>

    <div v-if="orders.length === 0" style="font-size: 12.5px; color: #64748b">
      尚未启用新版多条有序指令（当前回退按上方「定点目标城」单城规则执行）。点击「+ 添加舰队指令」可编排多阶段攻防/集结跟随。
    </div>

    <div v-for="(ord, idx) in orders" :key="idx" class="cw-order-card">
      <div style="display: flex; gap: 8px; align-items: center; flex-wrap: wrap">
        <a-tag color="blue">优先级 #{{ idx + 1 }}</a-tag>
        <a-select
          :value="ord.role"
          size="small"
          style="width: 110px"
          :options="[
            { value: 'attack', label: '进攻城市' },
            { value: 'defend', label: '驻防城市' },
            { value: 'rally', label: '集结跟随' },
          ]"
          @change="(v: any) => updateOrder(idx, { role: v })"
        />
        <a-select
          :value="ord.targetMode"
          size="small"
          style="width: 125px"
          :options="[
            { value: 'cities', label: '指定城市列表' },
            { value: 'filter', label: '按守军条件筛选' },
            { value: 'follow', label: '跟随指挥玩家' },
          ]"
          @change="(v: any) => updateOrder(idx, { targetMode: v })"
        />
        <a-select
          v-if="ord.targetMode !== 'follow'"
          :value="ord.cityIds"
          mode="multiple"
          size="small"
          show-search
          option-filter-prop="label"
          placeholder="选择目标城池"
          :options="cityOptions"
          style="flex: 1; min-width: 210px"
          @change="(v: any) => updateOrder(idx, { cityIds: v })"
        />
        <a-input
          v-else
          :value="ord.followPlayer"
          size="small"
          placeholder="输入跟随指挥官昵称"
          style="width: 180px"
          @change="(e: any) => updateOrder(idx, { followPlayer: e.target.value })"
        />
        <a-checkbox
          :checked="Boolean(ord.reattack)"
          @change="(e: any) => updateOrder(idx, { reattack: e.target.checked })"
        >
          复攻
        </a-checkbox>
        <a style="color: #cf1322; font-size: 12px" @click="removeOrder(idx)">删除</a>
      </div>
    </div>
  </div>
</template>

<style scoped>
.cw-orders-box {
  margin: 6px 12px 12px;
  padding: 12px 14px;
  background: #f5fafe;
  border: 1px dashed #9dc2dc;
  border-radius: 10px;
}

.cw-order-card {
  background: #fff;
  border: 1px solid #d5e4ef;
  border-radius: 8px;
  padding: 8px 10px;
  margin-top: 6px;
}
</style>
