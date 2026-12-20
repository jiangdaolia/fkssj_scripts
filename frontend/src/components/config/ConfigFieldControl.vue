<script setup lang="ts">
import { computed, ref } from 'vue'
import { message } from 'ant-design-vue'
import {
  formatCapabilityBadgeText,
  getDemandSourceCapability,
  getFieldCapability,
  getFieldCapabilityTooltip,
} from '../../engine/capabilities'
import { getUnknownRefsForFieldPath } from '../../engine/catalogOverridesDomain'
import {
  getByPath,
  getHourCellTriState,
  parseHostingTimeMask,
  serializeHostingTimeMask,
  setByPath,
  toggleHourInMask,
} from '../../engine/schemaEngine'
import {
  applyCityWarMapScenarioSwitch,
  detectCityWarMapSwitchConflict,
} from '../../engine/subEditors/cityWarFleetsDomain'
import type {
  AccountCapabilitiesPayload,
  CatalogOptionItem,
  CatalogPayload,
  SchemaField,
  UnknownCatalogRef,
} from '../../types/desiredConfig'
import CapabilityBadge from './CapabilityBadge.vue'
import UnknownCatalogRefPills from './UnknownCatalogRefPills.vue'
import { getDedicatedSubEditor } from './subEditorRegistry'

const props = defineProps<{
  field: SchemaField
  config: Record<string, any>
  catalog: CatalogPayload
  capabilities?: AccountCapabilitiesPayload | null
  highlighted?: boolean
  unknownCatalogRefs?: UnknownCatalogRef[]
}>()

const emit = defineEmits<{
  (e: 'change'): void
}>()

const isLockedSwitch = computed(
  () => props.field.kind === 'switch' && Boolean(props.field.locked)
)

const fieldCapability = computed(() =>
  getFieldCapability(props.capabilities, props.field.path)
)
const fieldCapabilityTooltip = computed(() =>
  getFieldCapabilityTooltip(props.field.path, fieldCapability.value)
)
const isUnimplementedField = computed(() => fieldCapability.value === 'unimplemented')

const val = computed({
  get: () => getByPath(props.config, props.field.path),
  set: (nextVal: any) => {
    if (props.field.locked) return
    setByPath(props.config, props.field.path, nextVal)
    emit('change')
  },
})

const lockedSwitchValue = computed(() => Boolean(props.field.lockedValue ?? true))

const switchChecked = computed(() =>
  isLockedSwitch.value ? lockedSwitchValue.value : Boolean(val.value)
)

const lockedBadgeText = computed(() =>
  lockedSwitchValue.value ? '已锁定开启' : '已锁定关闭'
)

function handleSwitchChange(nextVal: any) {
  if (isLockedSwitch.value) return
  val.value = Boolean(nextVal)
}

const companionVal = computed({
  get: () =>
    props.field.companionPath ? getByPath(props.config, props.field.companionPath) : undefined,
  set: (nextVal: any) => {
    if (props.field.companionPath) {
      setByPath(props.config, props.field.companionPath, nextVal)
      emit('change')
    }
  },
})

const displayLabel = computed(() => {
  if (
    props.field.path === 'guild.meritNickname' &&
    getByPath(props.config, 'guild.aidMode') === 'three'
  ) {
    return '帮助谁'
  }
  return props.field.label
})

const baseOptionsList = computed<CatalogOptionItem[]>(() => {
  if (Array.isArray(props.field.staticOptions) && props.field.staticOptions.length > 0) {
    return props.field.staticOptions
  }
  if (!props.field.options) return []
  return props.catalog.options[props.field.options] || []
})

// 将当前值中尚未收录于词典的开放实体 ID 追加为「未收录 (<ID>)」选项，确保零丢失显示
const selectOptionsWithUnknowns = computed(() => {
  const base = baseOptionsList.value.map((o) => ({
    value: o.value,
    label: o.label,
  }))
  const known = new Set(base.map((o) => String(o.value)))
  const current = val.value
  const candidates = Array.isArray(current)
    ? current
    : current !== undefined && current !== null && current !== '' && current !== 0
      ? [current]
      : []
  for (const item of candidates) {
    if (!known.has(String(item))) {
      known.add(String(item))
      base.push({
        value: item,
        label: `未收录 (${item})`,
      })
    }
  }
  return base
})

const isWideField = computed(() =>
  [
    'hostingTime',
    'taskPriorities',
    'ordered',
    'crops',
    'supplyHeroes',
    'formations',
    'trialPlans',
    'sweeps',
  ].includes(props.field.kind)
)

const customSubEditor = computed(() => {
  if (props.field.kind === 'hostingTime') return getDedicatedSubEditor('hostingTime')
  if (props.field.kind === 'taskPriorities') return getDedicatedSubEditor('taskPriorities')
  if (props.field.kind === 'formations') return getDedicatedSubEditor('formations')
  if (props.field.kind === 'supplyHeroes') return getDedicatedSubEditor('supplyHeroes')
  if (props.field.kind === 'trialPlans') return getDedicatedSubEditor('trialPlans')
  return undefined
})

const currentFieldUnknownRefs = computed(() => {
  if (customSubEditor.value) return []
  return getUnknownRefsForFieldPath(props.unknownCatalogRefs || [], props.field.path)
})

const pendingMapScenarioTarget = ref<number | null>(null)
const mapSwitchConflictModalOpen = ref(false)
const mapSwitchConflictInfo = ref<{ affectedFleetNumbers: number[]; totalCityCount: number }>({
  affectedFleetNumbers: [],
  totalCityCount: 0,
})

function handleRadioChange(nextValue: any) {
  if (props.field.path === 'world.cityWar.mapScenarioId') {
    const conflict = detectCityWarMapSwitchConflict(
      getByPath(props.config, 'world.cityWar'),
      Number(nextValue)
    )
    if (conflict.hasConflict) {
      pendingMapScenarioTarget.value = Number(nextValue)
      mapSwitchConflictInfo.value = {
        affectedFleetNumbers: conflict.affectedFleetNumbers,
        totalCityCount: conflict.totalCityCount,
      }
      mapSwitchConflictModalOpen.value = true
      return
    }
  }
  val.value = nextValue
}

function confirmCityWarMapSwitch(resolution: 'clear_cities' | 'keep_cities') {
  if (pendingMapScenarioTarget.value !== null) {
    applyCityWarMapScenarioSwitch(props.config, pendingMapScenarioTarget.value, resolution)
    emit('change')
  }
  mapSwitchConflictModalOpen.value = false
  pendingMapScenarioTarget.value = null
}

/* --- 1. interval (ms <-> minutes) --- */
const intervalMinutes = computed({
  get: () => {
    const ms = Number(val.value ?? 300000)
    return Number((ms / 60000).toFixed(2))
  },
  set: (mins: number | null) => {
    const safe = Math.min(999, Math.max(1, Number(mins ?? 5)))
    val.value = Math.round(safe * 60000)
  },
})

/* --- 2. hostingTime (1440 位分钟级三态网格) --- */
const HOURS_24 = Array.from({ length: 24 }, (_, i) => i)
const hostingParsed = computed(() => parseHostingTimeMask(String(val.value ?? '')))
const activeHostingMinutes = computed(() =>
  hostingParsed.value.mask.reduce((acc, b) => acc + (b ? 1 : 0), 0)
)

function handleToggleHour(hour: number) {
  const baseMask = hostingParsed.value.valid ? hostingParsed.value.mask : Array(1440).fill(true)
  const nextMask = toggleHourInMask(baseMask, hour)
  const serialized = serializeHostingTimeMask(nextMask)
  if (serialized === null) {
    message.warning('至少需保留 1 分钟托管活跃时段，禁止保存 0 分钟全空掩码')
    return
  }
  val.value = serialized
}

/* --- 3. number 动态上限 (maxItemsPath) --- */
const dynamicMax = computed<number | undefined>(() => {
  if (props.field.maxItemsPath) {
    const refArr = getByPath(props.config, props.field.maxItemsPath)
    if (Array.isArray(refArr) && refArr.length >= 2) {
      return Math.min(props.field.max ?? 20, refArr.length + 1)
    }
  }
  return props.field.max
})

/* --- 4. timeRange --- */
const timeRangeStart = computed({
  get: () => (val.value && typeof val.value === 'object' ? val.value.start || '00:00' : '00:00'),
  set: (st: string) => {
    const cur = val.value && typeof val.value === 'object' ? val.value : { start: '00:00', end: '00:00' }
    val.value = { ...cur, start: st }
  },
})

const timeRangeEnd = computed({
  get: () =>
    val.value && typeof val.value === 'object'
      ? val.value.end || (props.field.endOfDay ? '24:00' : '00:00')
      : '00:00',
  set: (ed: string) => {
    const cur = val.value && typeof val.value === 'object' ? val.value : { start: '00:00', end: '00:00' }
    val.value = { ...cur, end: ed }
  },
})

/* --- 5. keywordTags --- */
const keywordTagsArray = computed<string[]>({
  get: () => {
    if (Array.isArray(val.value)) return val.value.map(String)
    const s = String(val.value || '').trim()
    return s
      ? s
          .split(/[,\n]+/)
          .map((x) => x.trim())
          .filter(Boolean)
      : []
  },
  set: (tags: string[]) => {
    const dedup = Array.from(new Set(tags.map((t) => t.trim()).filter(Boolean)))
    val.value = Array.isArray(props.field.default) ? dedup : dedup.join(',')
  },
})

/* --- 6. ordered (含工厂/农田 12 类需求优先级与能力标识) --- */
const isDemandPriorityField = computed(
  () =>
    props.field.path === 'island.factory.demandPriority' ||
    props.field.path === 'island.farm.demandPriority'
)

const orderedItems = computed<Array<string | number>>(() =>
  Array.isArray(val.value) ? val.value : []
)

const orderedLabelMap = computed(() => {
  const m = new Map<string, string>()
  for (const opt of baseOptionsList.value) {
    m.set(String(opt.value), opt.label)
  }
  return m
})

const availableOrderedToAdd = computed(() => {
  const chosen = new Set(orderedItems.value.map(String))
  return baseOptionsList.value
    .filter((o) => !chosen.has(String(o.value)))
    .map((o) => {
      if (isDemandPriorityField.value) {
        const cap = getDemandSourceCapability(props.capabilities, String(o.value))
        return {
          value: o.value,
          label: `${o.label} [${formatCapabilityBadgeText(cap)}]`,
        }
      }
      return { value: o.value, label: o.label }
    })
})

function moveOrdered(idx: number, delta: -1 | 1) {
  const arr = [...orderedItems.value]
  const target = idx + delta
  if (target < 0 || target >= arr.length) return
  const [moved] = arr.splice(idx, 1)
  arr.splice(target, 0, moved)
  val.value = arr
}

function addOrderedItem(itemVal: string | number) {
  const arr = [...orderedItems.value]
  if (!arr.some((x) => String(x) === String(itemVal))) {
    arr.push(itemVal)
    val.value = arr
  }
}

function removeOrderedItem(idx: number) {
  const arr = [...orderedItems.value]
  arr.splice(idx, 1)
  val.value = arr
}

function clearOrderedItems() {
  val.value = []
}

function restoreDefaultOrderedItems() {
  if (Array.isArray(props.field.default)) {
    val.value = JSON.parse(JSON.stringify(props.field.default))
  }
}

function toggleCompanionSource(src: string | number) {
  const cur = Array.isArray(companionVal.value) ? [...companionVal.value] : []
  const idx = cur.findIndex((x) => String(x) === String(src))
  if (idx >= 0) cur.splice(idx, 1)
  else cur.push(src)
  companionVal.value = cur
}

/* --- 7. crops (13 种农作物顺序与备货水位) --- */
function moveCropRow(idx: number, delta: -1 | 1) {
  const rows = Array.isArray(val.value) ? JSON.parse(JSON.stringify(val.value)) : []
  const target = idx + delta
  if (target < 0 || target >= rows.length) return
  const [moved] = rows.splice(idx, 1)
  rows.splice(target, 0, moved)
  rows.forEach((r: any, i: number) => {
    r.priority = i + 1
  })
  val.value = rows
}

/* --- 8. formations (队伍阵型托底编辑器 + 跨页签引用级联清理) --- */
const formationModalOpen = ref(false)
const formationCatalog = computed(
  () => props.catalog.dynamicSubCatalogs?.formationAndEntities || {}
)
const seedPresets = computed<any[]>(() => formationCatalog.value.presets || [])
const seedHeroes = computed<any[]>(() =>
  (props.catalog.options.heroes || []).map((h) => ({
    heroId: String(h.value),
    name: h.label,
  }))
)
const seedPets = computed<any[]>(() => [
  { uid: '0', name: '不上阵海兽' },
  ...(props.catalog.options.petSpecies || []).map((p) => ({
    uid: `species:${p.value}`,
    name: `品种 · ${p.label}`,
  })),
])

const formationPlans = computed<any[]>(() => (Array.isArray(val.value) ? val.value : []))

function addFormationPlan() {
  const cur = JSON.parse(JSON.stringify(formationPlans.value))
  if (cur.length >= 10) return
  const preset = seedPresets.value[0] || {
    id: 1,
    name: '预设阵型1',
    slots: [
      { index: 1, pos: { x: 0, y: 1 } },
      { index: 2, pos: { x: 1, y: 0 } },
      { index: 3, pos: { x: 1, y: 2 } },
      { index: 4, pos: { x: 2, y: 1 } },
      { index: 5, pos: { x: 2, y: 2 } },
    ],
  }
  const nextNo = cur.length + 1
  const slots = (preset.slots || []).slice(0, 5)
  cur.push({
    id: `plan_${Date.now().toString(36)}_${nextNo}`,
    name: `阵容方案 #${nextNo}`,
    formation: {
      presetId: Number(preset.id || 1),
      petUid: '0',
      heroPositions: slots.map((slot: any, idx: number) => ({
        heroId: seedHeroes.value[idx]?.heroId || String(idx + 1),
        pos: {
          x: Number(slot.pos?.x ?? slot.x ?? idx),
          y: Number(slot.pos?.y ?? slot.y ?? 0),
        },
      })),
    },
  })
  val.value = cur
}

function removeFormationPlan(idx: number) {
  const cur = JSON.parse(JSON.stringify(formationPlans.value))
  const removed = cur[idx]
  cur.splice(idx, 1)
  val.value = cur

  // 级联清理主线闯关与世界 BOSS 的跨页签悬空引用
  if (removed?.id) {
    const stageIds = getByPath(props.config, 'battle.stage.formationPlanIds')
    if (Array.isArray(stageIds)) {
      const nextStageIds = stageIds.filter((id: string) => id !== removed.id)
      setByPath(
        props.config,
        'battle.stage.formationPlanIds',
        nextStageIds.length > 0 ? nextStageIds : 'all'
      )
    }
    const bossPlanId = getByPath(props.config, 'world.worldBoss.formationPlanId')
    if (bossPlanId === removed.id) {
      setByPath(props.config, 'world.worldBoss.formationPlanId', '')
      setByPath(props.config, 'world.worldBoss.useFormationPlan', false)
    }
  }
}

/* --- 9. planSelection (区分主线多选 'all'|string[] 与世界BOSS单选 string) --- */
const isSinglePlanSelection = computed(
  () => props.field.path === 'world.worldBoss.formationPlanId'
)
const configuredPlanOptions = computed(() => {
  const plans = getByPath(props.config, 'battle.formationPlans')
  if (!Array.isArray(plans)) return []
  return plans.map((p: any) => ({
    value: String(p.id),
    label: String(p.name || p.id),
  }))
})

/* --- 10. supplyHeroes (英雄补给属性拼图托底编辑器) --- */
const supplyAttrs = computed<Array<{ id: number; name: string }>>(() =>
  (props.catalog.options.supplyAttributes || []).map((o) => ({
    id: Number(o.value),
    name: o.label,
  }))
)
const supplyHeroRows = computed<any[]>(() => (Array.isArray(val.value) ? val.value : []))

function addSupplyHero(heroId: string) {
  const cur = JSON.parse(JSON.stringify(supplyHeroRows.value))
  if (cur.some((h: any) => String(h.heroId) === String(heroId))) return
  cur.push({
    heroId: String(heroId),
    attributes: supplyAttrs.value.slice(0, 2).map((a) => a.id),
    thresholds: {},
  })
  val.value = cur
}

function loadCatalogHeroesIncremental() {
  const cur = JSON.parse(JSON.stringify(supplyHeroRows.value))
  const existing = new Set(cur.map((h: any) => String(h.heroId)))
  for (const hero of seedHeroes.value) {
    if (!existing.has(hero.heroId)) {
      existing.add(hero.heroId)
      cur.push({
        heroId: hero.heroId,
        attributes: [],
        thresholds: {},
      })
    }
  }
  val.value = cur
}

function toggleSupplyHeroAttr(rowIdx: number, attrId: number) {
  const cur = JSON.parse(JSON.stringify(supplyHeroRows.value))
  const row = cur[rowIdx]
  const attrs: number[] = Array.isArray(row.attributes) ? row.attributes : []
  const pos = attrs.indexOf(attrId)
  if (pos >= 0) {
    attrs.splice(pos, 1)
    if (row.thresholds && typeof row.thresholds === 'object') {
      delete row.thresholds[String(attrId)]
    }
  } else {
    attrs.push(attrId)
  }
  row.attributes = attrs
  val.value = cur
}

function updateSupplyThreshold(rowIdx: number, attrId: number, numVal: number | null) {
  const cur = JSON.parse(JSON.stringify(supplyHeroRows.value))
  const row = cur[rowIdx]
  row.thresholds = row.thresholds && typeof row.thresholds === 'object' ? row.thresholds : {}
  const safe = Math.min(100000, Math.max(0, Number(numVal || 0)))
  if (safe === 0) {
    delete row.thresholds[String(attrId)]
  } else {
    row.thresholds[String(attrId)] = safe
  }
  val.value = cur
}

function removeSupplyHero(rowIdx: number) {
  const cur = JSON.parse(JSON.stringify(supplyHeroRows.value))
  cur.splice(rowIdx, 1)
  val.value = cur
}

/* --- 11. trialPlans (极限试炼全量 31 组词条分难度托底编辑器) --- */
const ultraCatalog = computed(() => props.catalog.dynamicSubCatalogs?.ultraTrial || {})
const ultraGroups = computed<any[]>(() => ultraCatalog.value.groups || [])
const ultraStages = computed<any[]>(() => ultraCatalog.value.stages || [])
const ultraBaseScore = computed(() => Number(ultraCatalog.value.baseScore || 1000))
const activeDiffTab = ref<'0' | '1' | '2'>('0')
const previewRaidId = ref<number>(0)

function ensureTrialDiffPlan(): Record<string, any> {
  const cur =
    val.value && typeof val.value === 'object' ? JSON.parse(JSON.stringify(val.value)) : {}
  for (const k of ['0', '1', '2']) {
    if (!cur[k]) {
      cur[k] = { affixIds: [], incremental: false, affixPriority: [] }
    }
  }
  return cur
}

const activeStageAllowedGroupIds = computed<Set<number> | null>(() => {
  if (!previewRaidId.value) return null
  const stage = ultraStages.value.find((s: any) => Number(s.raidId) === previewRaidId.value)
  const diffObj = stage?.difficulties?.find(
    (d: any) => String(d.id) === String(activeDiffTab.value)
  )
  return Array.isArray(diffObj?.groupIds)
    ? new Set(diffObj.groupIds.map(Number))
    : null
})

function getSelectedLevelForGroup(group: any): number {
  const plans = ensureTrialDiffPlan()
  const ids: number[] = plans[activeDiffTab.value]?.affixIds || []
  for (const lv of group.levels || []) {
    if (ids.includes(lv.id)) return lv.id
  }
  return 0
}

function selectAffixLevel(group: any, levelId: number) {
  const plans = ensureTrialDiffPlan()
  const groupLevelIds = new Set((group.levels || []).map((l: any) => l.id))
  const filtered = (plans[activeDiffTab.value].affixIds || []).filter(
    (id: number) => !groupLevelIds.has(id)
  )
  if (levelId > 0) filtered.push(levelId)
  plans[activeDiffTab.value].affixIds = filtered
  val.value = plans
}

function resetActiveDifficultyStars() {
  const plans = ensureTrialDiffPlan()
  plans[activeDiffTab.value].affixIds = []
  val.value = plans
}

const currentTrialScore = computed(() => {
  const plans = ensureTrialDiffPlan()
  const ids = new Set<number>(plans[activeDiffTab.value]?.affixIds || [])
  const allowedSet = activeStageAllowedGroupIds.value
  let bonus = 0
  for (const g of ultraGroups.value) {
    if (allowedSet && !allowedSet.has(Number(g.id))) continue
    for (const lv of g.levels || []) {
      if (ids.has(lv.id)) bonus += Number(lv.score || 0)
    }
  }
  return ultraBaseScore.value + bonus
})
</script>

<template>
  <!-- data-field-path 仅供开发排障与自动化测试定位使用，前端界面严禁展示内部代码路径 -->
  <div
    :id="`field-${props.field.path.replace(/[^a-zA-Z0-9_-]/g, '_')}`"
    :data-field-path="props.field.path"
    class="config-field-row"
    :class="{
      'wide-row': isWideField,
      'is-highlighted': props.highlighted,
      'is-unimplemented': isUnimplementedField,
    }"
  >
    <!-- 左侧标签列：字段名称右侧同行紧贴小号实现状态徽标，零代码路径暴露 -->
    <div class="cf-label">
      <span class="cf-label-text">{{ displayLabel }}</span>
      <a-tooltip v-if="props.field.tooltip" :title="props.field.tooltip">
        <span class="cf-help-icon">?</span>
      </a-tooltip>
      <CapabilityBadge
        class="cf-cap-badge"
        :status="fieldCapability"
        :tooltip="fieldCapabilityTooltip"
        compact
      />
      <span class="cf-colon">：</span>
    </div>

    <!-- 右侧控件列（优先检查 #24 可插拔专用子编辑器注册表） -->
    <div class="cf-control">
      <div v-if="props.field.notice" class="cf-notice">{{ props.field.notice }}</div>

      <component
        :is="customSubEditor"
        v-if="customSubEditor"
        :field="props.field"
        :config="props.config"
        :catalog="props.catalog"
        :unknown-catalog-refs="props.unknownCatalogRefs"
        @change="emit('change')"
      />

      <!-- 1. switch -->
      <div
        v-else-if="props.field.kind === 'switch'"
        style="display: flex; align-items: center; gap: 10px"
      >
        <a-switch
          :checked="switchChecked"
          :disabled="isLockedSwitch"
          :checked-children="props.field.checkedLabel"
          :un-checked-children="props.field.uncheckedLabel"
          @change="handleSwitchChange"
        />
        <span v-if="isLockedSwitch" class="cf-locked-badge">{{ lockedBadgeText }}</span>
      </div>

      <!-- 2. interval (ms <-> 分钟) -->
      <div v-else-if="props.field.kind === 'interval'">
        <a-input-number
          v-model:value="intervalMinutes"
          :min="1"
          :max="999"
          :step="1"
          :precision="2"
          addon-after="分钟"
          style="width: 220px"
        />
      </div>

      <!-- 3. hostingTime (1440 位分钟级三态网格) -->
      <div v-else-if="props.field.kind === 'hostingTime'" class="hosting-editor">
        <div class="hours-grid">
          <button
            v-for="h in HOURS_24"
            :key="h"
            type="button"
            class="hour-cell"
            :class="`state-${getHourCellTriState(hostingParsed.mask, h)}`"
            :title="`${String(h).padStart(2, '0')}:00 - ${String(h + 1).padStart(2, '0')}:00`"
            @click="handleToggleHour(h)"
          >
            {{ h }}
          </button>
        </div>
        <div style="display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap">
          <a-input
            :value="val"
            placeholder="留空表示全天 24 小时；支持如 08:30-12:00,20:00-02:00"
            style="flex: 1; min-width: 240px"
            @change="(e: any) => (val = e.target.value)"
          />
          <a-button @click="val = ''">恢复全天</a-button>
        </div>
        <div v-if="!hostingParsed.valid" style="color: var(--ss-missing); font-size: 12px; margin-top: 4px">
          {{ hostingParsed.error }}
        </div>
        <div class="cf-hint" style="margin-top: 6px">
          {{
            val
              ? `${val}（共 ${(activeHostingMinutes / 60).toFixed(1)} 小时 / ${activeHostingMinutes} 分钟，Asia/Shanghai）`
              : '全天托管（1440 分钟，Asia/Shanghai）'
          }}
          · 深蓝=整点全选、斜纹浅蓝=部分分钟、白底=未选；时段外自动进入「托管休息」在线待命。
        </div>
      </div>

      <!-- 4. number -->
      <div
        v-else-if="props.field.kind === 'number'"
        style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap"
      >
        <a-input-number
          :value="val"
          :min="props.field.min"
          :max="dynamicMax"
          :step="props.field.step ?? 1"
          :precision="props.field.precision"
          :addon-after="props.field.addonAfter"
          :placeholder="props.field.placeholder"
          style="width: 220px"
          @change="(v: any) => (val = v === null && !props.field.nullable ? (props.field.min ?? 0) : v)"
        />
      </div>

      <!-- 5. select (兼容 single / multiple / tags 及未收录开放实体保留展示) -->
      <div v-else-if="props.field.kind === 'select'">
        <a-select
          :value="val"
          :mode="props.field.mode"
          :placeholder="props.field.placeholder || '请选择'"
          show-search
          :allow-clear="Boolean(props.field.nullable || props.field.mode || props.field.default === '')"
          option-filter-prop="label"
          :options="selectOptionsWithUnknowns"
          style="width: 100%; max-width: 560px"
          @change="(v: any) => (val = v === undefined ? (props.field.nullable ? null : '') : v)"
        />
      </div>

      <!-- 6. radio -->
      <div v-else-if="props.field.kind === 'radio'">
        <a-radio-group :value="val" @change="(e: any) => handleRadioChange(e.target.value)">
          <a-radio
            v-for="opt in baseOptionsList"
            :key="String(opt.value)"
            :value="opt.value"
            style="margin-bottom: 4px"
          >
            <span>{{ opt.label }}</span>
          </a-radio>
        </a-radio-group>

        <a-modal
          v-if="props.field.path === 'world.cityWar.mapScenarioId'"
          v-model:open="mapSwitchConflictModalOpen"
          title="切换城战赛季地图（S1 97 城 ↔ S2 281 城）确认"
          :footer="null"
        >
          <p style="font-size: 13.5px; color: #263d4b; margin-bottom: 12px">
            检测到舰队
            <b>{{ mapSwitchConflictInfo.affectedFleetNumbers.map((n) => `#${n}`).join('、') }}</b>
            当前已配置了 <b>{{ mapSwitchConflictInfo.totalCityCount }}</b> 项旧地图城池 ID。切换至
            <b>S{{ pendingMapScenarioTarget }}</b> 地图时，请选择如何处理已有城池列表：
          </p>
          <div style="display: flex; justify-content: flex-end; gap: 8px; flex-wrap: wrap">
            <a-button @click="mapSwitchConflictModalOpen = false">取消切换</a-button>
            <a-button @click="confirmCityWarMapSwitch('keep_cities')">
              原样保留已有城池 ID
            </a-button>
            <a-button type="primary" danger @click="confirmCityWarMapSwitch('clear_cities')">
              一键清空旧图已选城池
            </a-button>
          </div>
        </a-modal>
      </div>

      <!-- 7. checkbox -->
      <div v-else-if="props.field.kind === 'checkbox'">
        <a-checkbox-group
          :value="Array.isArray(val) ? val : []"
          :options="baseOptionsList.map((o) => ({ label: o.label, value: o.value }))"
          @change="(v: any) => (val = v)"
        />
      </div>

      <!-- 8. timeRange -->
      <div
        v-else-if="props.field.kind === 'timeRange'"
        style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap"
      >
        <a-input v-model:value="timeRangeStart" style="width: 108px" placeholder="00:00" />
        <span>至</span>
        <a-input
          v-model:value="timeRangeEnd"
          style="width: 108px"
          :placeholder="props.field.endOfDay ? '24:00' : '00:00'"
        />
        <span style="font-size: 12px; color: #64748b">北京时间 (HH:mm)</span>
      </div>

      <!-- 9. time -->
      <div v-else-if="props.field.kind === 'time'">
        <a-input
          :value="val"
          :placeholder="props.field.placeholder || 'HH:mm (24小时制)'"
          style="width: 180px"
          @change="(e: any) => (val = e.target.value)"
        />
      </div>

      <!-- 10. keywordTags -->
      <div v-else-if="props.field.kind === 'keywordTags'">
        <a-select
          v-model:value="keywordTagsArray"
          mode="tags"
          :token-separators="[',']"
          :placeholder="props.field.placeholder || '输入玩家昵称或关键词后按回车'"
          style="width: 100%; max-width: 540px"
        />
      </div>

      <!-- 11. ordered (含工厂/农田 12 类需求优先级双向同步与「尚未实现」标识) -->
      <div v-else-if="props.field.kind === 'ordered'" class="sub-box">
        <div class="ordered-toolbar">
          <span style="font-size: 12px; color: #497b96">
            <template v-if="isDemandPriorityField">
              工厂与农田共享同一份需求优先级顺序（从上到下优先；各自独立保存加速/催熟勾选项；清空后保存不会被动弹回默认项）：
            </template>
            <template v-else>按从上到下的优先级顺序执行：</template>
          </span>

          <div v-if="!props.field.fixedItems" style="display: flex; gap: 6px; flex-wrap: wrap">
            <a-select
              v-if="availableOrderedToAdd.length > 0"
              size="small"
              placeholder="+ 添加条目"
              :options="availableOrderedToAdd"
              style="width: 210px"
              @select="(v: any) => addOrderedItem(v)"
            />
            <a-button
              v-if="Array.isArray(props.field.default) && props.field.default.length > 0"
              size="small"
              @click="restoreDefaultOrderedItems"
            >
              恢复默认
            </a-button>
            <a-button
              v-if="orderedItems.length > 0"
              size="small"
              danger
              @click="clearOrderedItems"
            >
              清空列表
            </a-button>
          </div>
        </div>

        <div v-if="orderedItems.length === 0" class="empty-ordered-note">
          当前列表已清空（保存后保持为空列表，不回填默认项）。
        </div>

        <div v-else class="ordered-list">
          <div v-for="(itemKey, idx) in orderedItems" :key="String(itemKey)" class="ordered-chip">
            <div class="ord-main">
              <span class="ord-rank">#{{ idx + 1 }}</span>
              <span class="ord-name">
                {{ orderedLabelMap.get(String(itemKey)) || `未收录 (${itemKey})` }}
              </span>

              <CapabilityBadge
                v-if="isDemandPriorityField"
                :status="getDemandSourceCapability(props.capabilities, String(itemKey))"
                compact
              />
            </div>

            <div class="ord-actions">
              <a-checkbox
                v-if="props.field.companionPath"
                :checked="
                  Array.isArray(companionVal) &&
                  companionVal.some((x: any) => String(x) === String(itemKey))
                "
                @change="toggleCompanionSource(itemKey)"
              >
                <span style="font-size: 11.5px">
                  {{ props.field.companionLabel || '允许加速' }}
                </span>
              </a-checkbox>

              <button
                type="button"
                class="mini-icon-btn"
                :disabled="idx === 0"
                title="上移优先级"
                @click="moveOrdered(idx, -1)"
              >
                ↑
              </button>
              <button
                type="button"
                class="mini-icon-btn"
                :disabled="idx === orderedItems.length - 1"
                title="下移优先级"
                @click="moveOrdered(idx, 1)"
              >
                ↓
              </button>
              <button
                v-if="!props.field.fixedItems"
                type="button"
                class="mini-icon-btn danger"
                title="移除此条目"
                @click="removeOrderedItem(idx)"
              >
                ×
              </button>
            </div>
          </div>
        </div>
      </div>

      <!-- 12. crops (13 种农作物顺序与备货水位) -->
      <div v-else-if="props.field.kind === 'crops'" class="sub-box">
        <div class="crops-grid">
          <div
            v-for="(crop, idx) in Array.isArray(val) ? val : []"
            :key="crop.itemId || idx"
            class="crop-item"
          >
            <div style="display: flex; align-items: center; gap: 4px">
              <strong>#{{ idx + 1 }} {{ crop.itemId }}</strong>
              <button
                type="button"
                class="mini-icon-btn"
                :disabled="idx === 0"
                @click="moveCropRow(idx, -1)"
              >
                ↑
              </button>
              <button
                type="button"
                class="mini-icon-btn"
                :disabled="idx === (Array.isArray(val) ? val.length - 1 : 0)"
                @click="moveCropRow(idx, 1)"
              >
                ↓
              </button>
            </div>
            <a-input-number
              :value="crop.stock"
              :min="0"
              :max="400"
              :step="10"
              size="small"
              addon-before="备货"
              style="width: 124px"
              @change="(n: any) => {
                const next = JSON.parse(JSON.stringify(val))
                next[idx].stock = n === null ? null : Math.min(400, Math.max(0, Number(n || 0)))
                val = next
              }"
            />
          </div>
        </div>
      </div>

      <!-- 13. roomTargets / fleetThresholds -->
      <div
        v-else-if="props.field.kind === 'roomTargets' || props.field.kind === 'fleetThresholds'"
        style="display: flex; gap: 10px; flex-wrap: wrap"
      >
        <div v-for="i in [0, 1, 2]" :key="i" style="display: flex; align-items: center; gap: 4px">
          <span style="font-size: 12.5px; color: #497b96">
            {{ props.field.kind === 'fleetThresholds' ? `舰队${i + 1}` : `战备室${i + 1}` }}
          </span>
          <a-input-number
            :value="Array.isArray(val) ? val[i] : 0"
            :min="props.field.kind === 'fleetThresholds' ? 1 : 0"
            :max="props.field.kind === 'fleetThresholds' ? 9999 : 10000"
            :step="props.field.kind === 'fleetThresholds' ? 100 : 1"
            style="width: 106px"
            @change="(n: any) => {
              const fallback = props.field.kind === 'fleetThresholds' ? [1600, 1600, 1600] : [0, 0, 0]
              const next = Array.isArray(val) ? [...val] : fallback
              next[i] = Number(n ?? (props.field.kind === 'fleetThresholds' ? 1 : 0))
              val = next
            }"
          />
        </div>
      </div>

      <!-- 14. sweeps (海盗每日扫荡类型与次数) -->
      <div v-else-if="props.field.kind === 'sweeps'" class="sub-box">
        <div style="display: flex; gap: 8px; flex-wrap: wrap; align-items: center">
          <a-select
            placeholder="+ 添加海盗扫荡类型"
            :options="baseOptionsList.map((o) => ({ value: o.value, label: o.label }))"
            style="width: 220px"
            @select="(pirateVal: any) => {
              const cur = Array.isArray(val) ? JSON.parse(JSON.stringify(val)) : []
              if (!cur.some((x: any) => x.type === pirateVal)) {
                cur.push({ type: pirateVal, count: 5 })
                val = cur
              }
            }"
          />
          <div
            v-for="(sw, idx) in Array.isArray(val) ? val : []"
            :key="idx"
            class="ordered-chip"
          >
            <span>{{ orderedLabelMap.get(String(sw.type)) || sw.type }}</span>
            <a-input-number
              :value="sw.count"
              size="small"
              :min="1"
              :max="999"
              placeholder="不限"
              style="width: 92px"
              @change="(n: any) => {
                const cur = JSON.parse(JSON.stringify(val))
                cur[idx].count = n === null ? null : Number(n)
                val = cur
              }"
            />
            <button
              type="button"
              class="mini-icon-btn danger"
              @click="() => {
                const cur = JSON.parse(JSON.stringify(val))
                cur.splice(idx, 1)
                val = cur
              }"
            >
              ×
            </button>
          </div>
        </div>
      </div>

      <!-- 15. formations (队伍阵型托底编辑器) -->
      <div v-else-if="props.field.kind === 'formations'" class="sub-box">
        <div
          style="
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 8px;
          "
        >
          <span style="font-size: 13px; color: #263d4b">
            已配置 <b>{{ formationPlans.length }} / 10</b> 套队伍阵型方案
          </span>
          <div style="display: flex; gap: 8px">
            <a-button size="small" :disabled="formationPlans.length >= 10" @click="addFormationPlan">
              + 新增方案
            </a-button>
            <a-button size="small" type="primary" @click="formationModalOpen = true">
              打开队伍阵型编辑器
            </a-button>
          </div>
        </div>

        <div v-if="formationPlans.length > 0" style="display: flex; flex-wrap: wrap; gap: 8px">
          <div v-for="(pl, idx) in formationPlans" :key="pl.id || idx" class="plan-pill">
            <strong>{{ pl.name }}</strong>
            <span>英雄 {{ pl.formation?.heroPositions?.length || 0 }}/5</span>
            <a style="color: #cf1322; font-size: 12px" @click="removeFormationPlan(idx)">删除</a>
          </div>
        </div>

        <a-modal
          v-model:open="formationModalOpen"
          title="队伍阵型设置（最多 10 套 · 删除自动清理跨页签引用）"
          :width="740"
          ok-text="完成"
          @ok="formationModalOpen = false"
        >
          <div style="margin-bottom: 10px; display: flex; justify-content: space-between">
            <span>离线候选词典：{{ seedPresets.length }} 套阵型预设 · {{ seedHeroes.length }} 名英雄</span>
            <a-button
              type="primary"
              size="small"
              :disabled="formationPlans.length >= 10"
              @click="addFormationPlan"
            >
              + 新增阵容方案 ({{ formationPlans.length }}/10)
            </a-button>
          </div>
          <a-empty v-if="formationPlans.length === 0" description="暂无阵容方案" />
          <div v-for="(plan, pIdx) in formationPlans" :key="plan.id || pIdx" class="formation-card">
            <div style="display: flex; gap: 8px; align-items: center; margin-bottom: 8px; flex-wrap: wrap">
              <a-input
                :value="plan.name"
                style="width: 180px"
                addon-before="名称"
                @change="(e: any) => {
                  const next = JSON.parse(JSON.stringify(formationPlans))
                  next[pIdx].name = e.target.value
                  val = next
                }"
              />
              <a-select
                :value="plan.formation?.presetId"
                style="width: 150px"
                :options="seedPresets.map((p: any) => ({ value: p.id, label: p.name }))"
                @change="(v: any) => {
                  const next = JSON.parse(JSON.stringify(formationPlans))
                  next[pIdx].formation.presetId = v
                  val = next
                }"
              />
              <a-select
                :value="plan.formation?.petUid"
                style="width: 170px"
                :options="seedPets.map((pt: any) => ({ value: pt.uid, label: pt.name }))"
                @change="(v: any) => {
                  const next = JSON.parse(JSON.stringify(formationPlans))
                  next[pIdx].formation.petUid = v
                  val = next
                }"
              />
              <a-button size="small" danger @click="removeFormationPlan(pIdx)">删除方案</a-button>
            </div>
            <div style="display: flex; gap: 8px; flex-wrap: wrap">
              <div
                v-for="(hp, hIdx) in plan.formation?.heroPositions || []"
                :key="hIdx"
                style="background: #f1f7fb; border: 1px solid #cde0ec; border-radius: 8px; padding: 6px 8px"
              >
                <div style="font-size: 11px; color: #497b96">
                  槽位 #{{ Number(hIdx) + 1 }} ({{ hp.pos?.x }}, {{ hp.pos?.y }})
                </div>
                <a-select
                  :value="String(hp.heroId)"
                  size="small"
                  show-search
                  option-filter-prop="label"
                  style="width: 132px; margin-top: 3px"
                  :options="seedHeroes.map((h: any) => ({ value: h.heroId, label: h.name }))"
                  @change="(hid: any) => {
                    const next = JSON.parse(JSON.stringify(formationPlans))
                    next[pIdx].formation.heroPositions[hIdx].heroId = String(hid)
                    val = next
                  }"
                />
              </div>
            </div>
          </div>
        </a-modal>
      </div>

      <!-- 16. planSelection -->
      <div v-else-if="props.field.kind === 'planSelection'">
        <a-select
          v-if="isSinglePlanSelection"
          :value="val || undefined"
          allow-clear
          placeholder="选择一套已配置的队伍阵型方案"
          :options="configuredPlanOptions"
          style="width: 280px"
          @change="(v: any) => (val = v || '')"
        />
        <div v-else style="display: flex; flex-direction: column; gap: 8px">
          <a-radio-group
            :value="val === 'all' || !Array.isArray(val) ? 'all' : 'custom'"
            @change="(e: any) => (val = e.target.value === 'all' ? 'all' : [])"
          >
            <a-radio value="all">使用全部已配置阵型</a-radio>
            <a-radio value="custom">按顺序指定阵型方案</a-radio>
          </a-radio-group>
          <a-select
            v-if="Array.isArray(val)"
            :value="val"
            mode="multiple"
            placeholder="选择主线使用的阵容方案顺序"
            :options="configuredPlanOptions"
            style="width: 100%; max-width: 480px"
            @change="(v: any) => (val = v)"
          />
        </div>
      </div>

      <!-- 17. supplyHeroes (英雄补给属性拼图托底编辑器) -->
      <div v-else-if="props.field.kind === 'supplyHeroes'" class="sub-box">
        <div style="display: flex; gap: 8px; align-items: center; margin-bottom: 10px; flex-wrap: wrap">
          <a-select
            placeholder="+ 添加英雄至优先级名单"
            style="width: 240px"
            show-search
            option-filter-prop="label"
            :options="seedHeroes.map((h: any) => ({ value: h.heroId, label: h.name }))"
            @select="(hid: any) => addSupplyHero(String(hid))"
          />
          <a-button size="small" @click="loadCatalogHeroesIncremental">
            读取英雄名单（增量追加）
          </a-button>
        </div>
        <div v-if="supplyHeroRows.length === 0" style="font-size: 12.5px; color: #64748b">
          当前英雄列表为空（自动合成时将保留全部属性）。
        </div>
        <div v-for="(row, rIdx) in supplyHeroRows" :key="row.heroId" class="formation-card">
          <div style="display: flex; justify-content: space-between; margin-bottom: 6px">
            <strong>
              优先级 #{{ rIdx + 1 }} ·
              {{ seedHeroes.find((h: any) => h.heroId === String(row.heroId))?.name || `未收录 (${row.heroId})` }}
            </strong>
            <a style="color: #cf1322; font-size: 12px" @click="removeSupplyHero(rIdx)">移除</a>
          </div>
          <div style="display: flex; flex-wrap: wrap; gap: 6px">
            <div
              v-for="attr in supplyAttrs"
              :key="attr.id"
              style="display: inline-flex; align-items: center; gap: 4px"
            >
              <a-checkable-tag
                :checked="(row.attributes || []).includes(attr.id)"
                @change="toggleSupplyHeroAttr(rIdx, attr.id)"
              >
                {{ attr.name }}
              </a-checkable-tag>
              <a-input-number
                v-if="(row.attributes || []).includes(attr.id)"
                :value="row.thresholds?.[String(attr.id)] ?? 0"
                size="small"
                :min="0"
                :max="100000"
                style="width: 82px"
                title="属性阈值（0 表示不限）"
                @change="(n: any) => updateSupplyThreshold(rIdx, attr.id, n)"
              />
            </div>
          </div>
        </div>
      </div>

      <!-- 18. supplyRetained (@supplyRetained 只读派生展示 + 扩权警示) -->
      <div v-else-if="props.field.kind === 'supplyRetained'">
        <div v-if="val === null" class="supply-expand-warning">
          ⚠️ 自动合成将保留全部属性（当前英雄名单为空，或存在未勾选任何属性的英雄）
        </div>
        <div v-else style="display: flex; flex-wrap: wrap; gap: 4px">
          <a-tag v-for="aid in val" :key="aid" color="cyan">
            {{ supplyAttrs.find((a) => a.id === Number(aid))?.name || `属性#${aid}` }}
          </a-tag>
        </div>
      </div>

      <!-- 19. supplyLevelRange -->
      <div
        v-else-if="props.field.kind === 'supplyLevelRange'"
        style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap"
      >
        <a-select
          :value="val"
          :options="baseOptionsList"
          style="width: 136px"
          @change="(v: any) => (val = v)"
        />
        <span>至</span>
        <a-select
          :value="companionVal"
          :options="baseOptionsList"
          style="width: 136px"
          @change="(v: any) => (companionVal = v)"
        />
      </div>

      <!-- 20. trialPlans (极限试炼全量 31 组词条评分托底编辑器) -->
      <div v-else-if="props.field.kind === 'trialPlans'" class="sub-box">
        <div class="trial-head">
          <div style="display: flex; gap: 8px; align-items: center; flex-wrap: wrap">
            <a-radio-group v-model:value="activeDiffTab" button-style="solid" size="small">
              <a-radio-button value="0">简单难度</a-radio-button>
              <a-radio-button value="1">普通难度</a-radio-button>
              <a-radio-button value="2">困难难度</a-radio-button>
            </a-radio-group>
            <a-select
              v-model:value="previewRaidId"
              size="small"
              style="width: 190px"
              :options="[
                { value: 0, label: `离线全词条总览 (${ultraGroups.length} 组)` },
                ...ultraStages.map((s: any) => ({
                  value: Number(s.raidId),
                  label: `${s.name || `关卡 #${s.raidId}`}`,
                })),
              ]"
            />
            <a-button size="small" @click="resetActiveDifficultyStars">重置当前难度星级</a-button>
          </div>
          <span class="trial-score-pill">
            实时总分：<b>{{ currentTrialScore }}</b> 分（基础 {{ ultraBaseScore }}）
          </span>
        </div>

        <div class="trial-affix-list">
          <div v-for="grp in ultraGroups" :key="grp.id" class="trial-affix-row">
            <div class="ta-name">
              <strong>{{ grp.name || `词条组 #${grp.id}` }}</strong>
              <span
                v-if="activeStageAllowedGroupIds && !activeStageAllowedGroupIds.has(Number(grp.id))"
                style="margin-left: 6px; font-size: 11px; color: #b55400"
              >
                (非当前预览关卡词条，不计入预览分但原样保留)
              </span>
            </div>
            <div class="ta-stars">
              <button
                type="button"
                class="star-btn"
                :class="{ active: getSelectedLevelForGroup(grp) === 0 }"
                @click="selectAffixLevel(grp, 0)"
              >
                0星
              </button>
              <button
                v-for="(lv, lIdx) in grp.levels || []"
                :key="lv.id"
                type="button"
                class="star-btn"
                :class="{ active: getSelectedLevelForGroup(grp) === lv.id }"
                @click="selectAffixLevel(grp, lv.id)"
              >
                {{ lv.stars ?? lv.star ?? Number(lIdx) + 1 }}星 (+{{ lv.score }})
              </button>
            </div>
          </div>
        </div>
      </div>

      <!-- 21. text 及常规输入托底 -->
      <div v-else>
        <a-input
          :value="val"
          :addon-after="props.field.addonAfter"
          :placeholder="props.field.placeholder"
          :maxlength="props.field.maxLength"
          style="max-width: 380px"
          @change="(e: any) => (val = e.target.value)"
        />
      </div>

      <UnknownCatalogRefPills
        v-if="currentFieldUnknownRefs.length > 0"
        :refs="currentFieldUnknownRefs"
        compact
      />

      <div v-if="props.field.hint && props.field.kind !== 'hostingTime'" class="cf-hint">
        {{ props.field.hint }}
      </div>
    </div>
  </div>
</template>

<style scoped>
.config-field-row {
  display: grid;
  grid-template-columns: minmax(180px, 33.33%) minmax(0, 66.67%);
  gap: 12px;
  padding: 10px 8px;
  border-bottom: 1px dashed #e7eff5;
  border-radius: 8px;
  transition: background-color 0.25s ease, box-shadow 0.25s ease;
}

.config-field-row:last-child {
  border-bottom: none;
}

.config-field-row.wide-row {
  grid-template-columns: 1fr;
  gap: 6px;
}

.config-field-row.is-unimplemented {
  background-color: rgba(244, 248, 251, 0.55);
}

.config-field-row.is-unimplemented .cf-label {
  color: #6b7f8e;
}

.config-field-row.is-unimplemented .cf-control {
  opacity: 0.78;
}

.config-field-row.is-unimplemented:hover .cf-control,
.config-field-row.is-unimplemented:focus-within .cf-control {
  opacity: 1;
}

.config-field-row.is-highlighted {
  background-color: #fff6d9;
  box-shadow: 0 0 0 2px #f59e0b;
}

.cf-label {
  display: flex;
  align-items: center;
  align-content: flex-start;
  flex-wrap: wrap;
  gap: 4px;
  font-size: 14px;
  color: #263d4b;
  line-height: 1.5;
  padding-top: 4px;
}

.cf-help-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 15px;
  height: 15px;
  border-radius: 50%;
  border: 1px solid #94a3b8;
  color: #64748b;
  font-size: 10.5px;
  cursor: help;
}

.cf-cap-badge {
  margin-left: 2px;
}

.cf-hint {
  font-size: 12px;
  color: #6b7f8c;
  margin-top: 5px;
  line-height: 1.5;
}

.cf-notice {
  font-size: 12px;
  color: #0369a1;
  background: #e0f2fe;
  border-radius: 6px;
  padding: 4px 8px;
  margin-bottom: 6px;
}

.hosting-editor {
  background: #f8fbfd;
  border: 1px solid #d5e3ed;
  border-radius: 10px;
  padding: 12px;
}

.hours-grid {
  display: grid;
  grid-template-columns: repeat(12, minmax(0, 1fr));
  gap: 6px;
}

.hour-cell {
  height: 34px;
  border-radius: 6px;
  border: 1px solid #cbd5e1;
  background: #fff;
  color: #64748b;
  font-size: 13px;
  cursor: pointer;
  transition: all 0.14s ease;
}

.hour-cell.state-full {
  background: #cfe5f5;
  border-color: #699ec8;
  color: #164e78;
  font-weight: 600;
}

.hour-cell.state-partial {
  background: repeating-linear-gradient(
    -45deg,
    #e0effa,
    #e0effa 5px,
    #ffffff 5px,
    #ffffff 10px
  );
  border-color: #699ec8;
  color: #164e78;
  font-weight: 600;
}

.sub-box {
  background: #f8fbfd;
  border: 1px solid #d7e4ee;
  border-radius: 10px;
  padding: 12px;
}

.ordered-toolbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 8px;
}

.empty-ordered-note {
  background: #fff;
  border: 1px dashed #bdd2e2;
  border-radius: 8px;
  padding: 8px 10px;
  font-size: 12.5px;
  color: #64748b;
}

.ordered-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-width: 620px;
}

.ordered-chip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  background: #fff;
  border: 1px solid #cde0ec;
  border-radius: 8px;
  padding: 6px 10px;
  font-size: 12.5px;
}

.ord-main {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
  flex-wrap: wrap;
}

.ord-actions {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
}

.ord-rank {
  display: inline-block;
  min-width: 24px;
  font-weight: 700;
  color: #287eae;
  font-variant-numeric: tabular-nums;
}

.mini-icon-btn {
  border: 1px solid #dbe5ec;
  background: #f8fafc;
  border-radius: 4px;
  cursor: pointer;
  font-size: 11px;
  padding: 0 5px;
}

.mini-icon-btn.danger {
  color: #cf1322;
}

.mini-icon-btn:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}

.crops-grid {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-width: 420px;
}

.crop-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  background: #fff;
  border: 1px solid #dbe7f0;
  border-radius: 8px;
  padding: 6px 10px;
  font-size: 12.5px;
}

.plan-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  background: #fff;
  border: 1px solid #c9dceb;
  border-radius: 8px;
  padding: 4px 10px;
  font-size: 12.5px;
}

.formation-card {
  border: 1px solid #d5e3ed;
  border-radius: 10px;
  padding: 10px 12px;
  background: #fff;
  margin-bottom: 8px;
}

.supply-expand-warning {
  background: #fff7ed;
  border: 1px solid #fdba74;
  color: #9a3412;
  border-radius: 8px;
  padding: 6px 10px;
  font-size: 12.5px;
  font-weight: 500;
}

.trial-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 10px;
}

.trial-score-pill {
  background: #e0f2fe;
  color: #0369a1;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 12.5px;
}

.trial-affix-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 320px;
  overflow-y: auto;
}

.trial-affix-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  background: #fff;
  border: 1px solid #e1ebf2;
  border-radius: 8px;
  padding: 6px 10px;
}

.ta-name {
  font-size: 12.5px;
}

.ta-stars {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}

.star-btn {
  border: 1px solid #cbd5e1;
  background: #f8fafc;
  border-radius: 6px;
  font-size: 11.5px;
  padding: 2px 7px;
  cursor: pointer;
}

.star-btn.active {
  background: #287eae;
  border-color: #287eae;
  color: #fff;
}

.cf-locked-badge {
  display: inline-flex;
  align-items: center;
  padding: 1px 8px;
  border-radius: 999px;
  font-size: 11.5px;
  line-height: 18px;
  color: #1d5b7a;
  background: #e6f4fa;
  border: 1px solid #b5dce9;
  user-select: none;
}

@media (max-width: 640px) {
  .config-field-row {
    grid-template-columns: 1fr;
    gap: 4px;
  }
  .hours-grid {
    grid-template-columns: repeat(6, minmax(0, 1fr));
  }
}
</style>
