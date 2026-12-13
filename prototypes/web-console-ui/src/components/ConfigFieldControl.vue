<script setup lang="ts">
import { computed, ref } from 'vue'
import type { SchemaField } from '../types/console'
import {
  DYNAMIC_SUB_CATALOGS,
  SEED_OPTIONS,
  getByPath,
  setByPath,
} from '../state/schemaEngine'
import rawRoleEntities from '../data/role-entity-catalog.json'

const props = defineProps<{
  field: SchemaField
  config: Record<string, any>
  highlighted?: boolean
}>()

const emit = defineEmits<{
  (e: 'change'): void
}>()

const val = computed({
  get: () => getByPath(props.config, props.field.path),
  set: (v: any) => {
    setByPath(props.config, props.field.path, v)
    emit('change')
  },
})

const companionVal = computed({
  get: () => (props.field.companionPath ? getByPath(props.config, props.field.companionPath) : undefined),
  set: (v: any) => {
    if (props.field.companionPath) {
      setByPath(props.config, props.field.companionPath, v)
      emit('change')
    }
  },
})

const optionsList = computed(() => {
  if (!props.field.options) return []
  return SEED_OPTIONS[props.field.options] || []
})

const isWideField = computed(() =>
  [
    'hostingTime',
    'ordered',
    'crops',
    'supplyHeroes',
    'formations',
    'trialPlans',
    'sweeps',
  ].includes(props.field.kind)
)

/* --- 1. Interval (ms <-> minutes) --- */
const intervalMinutes = computed({
  get: () => {
    const ms = Number(val.value ?? 300000)
    return Number((ms / 60000).toFixed(2))
  },
  set: (mins: number | null) => {
    const safe = Math.min(999, Math.max(1, Number(mins || 5)))
    val.value = Math.round(safe * 60000)
  },
})

/* --- 2. HostingTime 24h Grid + Cross-Midnight Parser --- */
const HOURS_24 = Array.from({ length: 24 }, (_, i) => i)

function parseHostingHours(str: string): boolean[] {
  const mask = Array(24).fill(false)
  const trimmed = String(str || '').trim()
  if (!trimmed) return Array(24).fill(true)
  const segs = trimmed.split(',').map((s) => s.trim()).filter(Boolean)
  let anyValid = false
  for (const seg of segs) {
    const m = seg.match(/^(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})$/)
    if (!m) continue
    const sh = Math.min(23, Math.max(0, Number(m[1])))
    const eh = Math.min(24, Math.max(0, Number(m[3])))
    anyValid = true
    if (sh < eh) {
      for (let h = sh; h < eh; h++) mask[h] = true
    } else if (sh > eh) {
      for (let h = sh; h < 24; h++) mask[h] = true
      for (let h = 0; h < eh; h++) mask[h] = true
    }
  }
  return anyValid ? mask : Array(24).fill(true)
}

function serializeHoursMask(mask: boolean[]): string {
  if (mask.every(Boolean)) return ''
  if (mask.every((b) => !b)) return '00:00-01:00'
  const ranges: Array<[number, number]> = []
  let i = 0
  while (i < 24) {
    if (!mask[i]) {
      i++
      continue
    }
    const start = i
    while (i < 24 && mask[i]) i++
    ranges.push([start, i])
  }
  // Merge cross-midnight wrap (e.g. 04:00-24:00 + 00:00-03:00 -> 04:00-03:00)
  if (ranges.length > 1 && ranges[0][0] === 0 && ranges[ranges.length - 1][1] === 24) {
    const head = ranges.shift()!
    ranges[ranges.length - 1][1] = head[1]
  }
  const pad = (n: number) => String(n).padStart(2, '0')
  return ranges.map(([s, e]) => `${pad(s)}:00-${pad(e)}:00`).join(',')
}

const activeHoursMask = computed(() => parseHostingHours(val.value))
const activeHoursCount = computed(() => activeHoursMask.value.filter(Boolean).length)

function toggleHour(h: number) {
  const next = [...activeHoursMask.value]
  if (next[h] && next.filter(Boolean).length <= 1) return
  next[h] = !next[h]
  val.value = serializeHoursMask(next)
}

/* --- 3. Ordered Demand Priority --- */
const orderedItems = computed<string[]>(() => (Array.isArray(val.value) ? val.value : []))
const orderedLabelMap = computed(() => {
  const map = new Map<string, string>()
  for (const opt of optionsList.value) map.set(String(opt.value), opt.label)
  return map
})

function moveOrdered(idx: number, delta: -1 | 1) {
  const arr = [...orderedItems.value]
  const t = idx + delta
  if (t < 0 || t >= arr.length) return
  const [it] = arr.splice(idx, 1)
  arr.splice(t, 0, it)
  val.value = arr
}

function toggleCompanionSource(src: string) {
  const cur = Array.isArray(companionVal.value) ? [...companionVal.value] : []
  const i = cur.indexOf(src)
  if (i >= 0) cur.splice(i, 1)
  else cur.push(src)
  companionVal.value = cur
}

/* --- 4. Formation Visual Sub-editor (#2) --- */
const formationModalOpen = ref(false)
const entitiesCatalog = rawRoleEntities as any
const seedPresets: any[] = entitiesCatalog.presets || []
const seedHeroes: any[] = entitiesCatalog.heroes || []
const seedPets: any[] = entitiesCatalog.pets || []

const formationPlans = computed<any[]>(() => (Array.isArray(val.value) ? val.value : []))

function addFormationPlan() {
  const cur = JSON.parse(JSON.stringify(formationPlans.value))
  if (cur.length >= 10) return
  const preset = seedPresets[0] || { id: 1, name: '默认阵型', slots: [{ x: 0, y: 1 }, { x: 1, y: 0 }, { x: 1, y: 2 }, { x: 2, y: 1 }, { x: 2, y: 2 }] }
  const nextIdx = cur.length + 1
  cur.push({
    id: `plan_${Date.now().toString(36)}`,
    name: `主力编队方案 #${nextIdx}`,
    formation: {
      presetId: preset.id || 1,
      petUid: seedPets[0]?.uid || '0',
      heroPositions: (preset.slots || []).slice(0, 5).map((slot: any, idx: number) => ({
        heroId: seedHeroes[idx]?.heroId || idx + 1,
        pos: { x: slot.x ?? idx, y: slot.y ?? 0 },
      })),
    },
  })
  val.value = cur
}

function removeFormationPlan(idx: number) {
  const cur = JSON.parse(JSON.stringify(formationPlans.value))
  cur.splice(idx, 1)
  val.value = cur
}

/* --- 5. Hero Supply Puzzle Sub-editor (#3) --- */
const supplyCatalog = DYNAMIC_SUB_CATALOGS.heroSupply || {}
const supplyAttrs: Array<{ id: number; name: string }> =
  supplyCatalog.attributes ||
  (SEED_OPTIONS.supplyAttributes || []).map((o) => ({ id: Number(o.value), name: o.label }))

const supplyHeroRows = computed<any[]>(() => (Array.isArray(val.value) ? val.value : []))

function addSupplyHero(heroId: number) {
  const cur = JSON.parse(JSON.stringify(supplyHeroRows.value))
  if (cur.some((h: any) => h.heroId === heroId)) return
  cur.push({
    heroId,
    attributes: supplyAttrs.slice(0, 2).map((a) => a.id),
    thresholds: {},
  })
  val.value = cur
}

function toggleSupplyHeroAttr(rowIdx: number, attrId: number) {
  const cur = JSON.parse(JSON.stringify(supplyHeroRows.value))
  const attrs: number[] = cur[rowIdx].attributes || []
  const i = attrs.indexOf(attrId)
  if (i >= 0) attrs.splice(i, 1)
  else attrs.push(attrId)
  cur[rowIdx].attributes = attrs
  val.value = cur
}

function removeSupplyHero(rowIdx: number) {
  const cur = JSON.parse(JSON.stringify(supplyHeroRows.value))
  cur.splice(rowIdx, 1)
  val.value = cur
}

/* --- 6. Ultra Trial Affixes Sub-editor (#5) --- */
const ultraCatalog = DYNAMIC_SUB_CATALOGS.ultraTrial || {}
const ultraGroups: any[] = ultraCatalog.groups || []
const ultraBaseScore = Number(ultraCatalog.baseScore || 1000)
const activeDiffTab = ref<'0' | '1' | '2'>('1')

function ensureTrialDiffPlan() {
  const cur = val.value && typeof val.value === 'object' ? JSON.parse(JSON.stringify(val.value)) : {}
  for (const k of ['0', '1', '2']) {
    if (!cur[k]) {
      cur[k] = { affixIds: [], incremental: false, affixPriority: [] }
    }
  }
  return cur
}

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

const currentTrialScore = computed(() => {
  const plans = ensureTrialDiffPlan()
  const ids = new Set<number>(plans[activeDiffTab.value]?.affixIds || [])
  let bonus = 0
  for (const g of ultraGroups) {
    for (const lv of g.levels || []) {
      if (ids.has(lv.id)) bonus += Number(lv.score || 0)
    }
  }
  return ultraBaseScore + bonus
})

/* --- Keyword Tags helper --- */
const keywordTagsArray = computed({
  get: () => {
    if (Array.isArray(val.value)) return val.value
    const s = String(val.value || '').trim()
    return s ? s.split(/[,\n]+/).map((x) => x.trim()).filter(Boolean) : []
  },
  set: (tags: string[]) => {
    if (Array.isArray(props.field.default)) {
      val.value = tags
    } else {
      val.value = tags.join(',')
    }
  },
})

/* --- TimeRange helper --- */
const timeRangeStart = computed({
  get: () => {
    if (typeof val.value === 'object' && val.value !== null) return val.value.start || '00:00'
    const parts = String(val.value || '00:00-24:00').split('-')
    return parts[0] || '00:00'
  },
  set: (st: string) => {
    if (typeof props.field.default === 'object' && props.field.default !== null) {
      val.value = { ...(val.value || {}), start: st }
    } else {
      val.value = `${st}-${timeRangeEnd.value}`
    }
  },
})

const timeRangeEnd = computed({
  get: () => {
    if (typeof val.value === 'object' && val.value !== null) return val.value.end || '24:00'
    const parts = String(val.value || '00:00-24:00').split('-')
    return parts[1] || '24:00'
  },
  set: (ed: string) => {
    if (typeof props.field.default === 'object' && props.field.default !== null) {
      val.value = { ...(val.value || {}), end: ed }
    } else {
      val.value = `${timeRangeStart.value}-${ed}`
    }
  },
})
</script>

<template>
  <div
    :id="`field-${props.field.path.replace(/[^a-zA-Z0-9_-]/g, '_')}`"
    class="config-field-row"
    :class="{ 'wide-row': isWideField, 'is-highlighted': props.highlighted }"
  >
    <!-- Field Label -->
    <div class="cf-label">
      <span>{{ props.field.label }}</span>
      <a-tooltip v-if="props.field.tooltip" :title="props.field.tooltip">
        <span class="cf-help-icon">?</span>
      </a-tooltip>
      <span class="cf-colon">：</span>
      <div class="cf-path-tag">{{ props.field.path }}</div>
    </div>

    <!-- Field Control by kind -->
    <div class="cf-control">
      <div v-if="props.field.notice" class="cf-notice">{{ props.field.notice }}</div>

      <!-- 1. switch -->
      <div v-if="props.field.kind === 'switch'" style="display: flex; align-items: center; gap: 10px">
        <a-switch
          :checked="Boolean(val)"
          :checked-children="props.field.checkedLabel"
          :un-checked-children="props.field.uncheckedLabel"
          @change="(v: boolean) => (val = v)"
        />
      </div>

      <!-- 2. interval (ms -> minutes) -->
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

      <!-- 3. hostingTime (Visual Sub-Editor #1) -->
      <div v-else-if="props.field.kind === 'hostingTime'" class="hosting-editor">
        <div class="hours-grid">
          <button
            v-for="h in HOURS_24"
            :key="h"
            type="button"
            class="hour-cell"
            :class="{ active: activeHoursMask[h] }"
            @click="toggleHour(h)"
          >
            {{ h }}
          </button>
        </div>
        <div style="display: flex; gap: 8px; margin-top: 10px">
          <a-input
            :value="val"
            placeholder="全天；也可写 08:00-12:00,20:00-02:00"
            @change="(e: any) => (val = e.target.value)"
          />
          <a-button @click="val = ''">恢复全天</a-button>
        </div>
        <div class="cf-hint" style="margin-top: 6px">
          {{ val ? `${val}（共 ${activeHoursCount} 小时，北京时间）` : '全天（默认，不限制）（共24小时，北京时间）' }}
          · 开始时刻包含、结束时刻不包含；时段外进入「托管休息」在线待命。
        </div>
      </div>

      <!-- 4. number -->
      <div v-else-if="props.field.kind === 'number'" style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
        <a-input-number
          :value="val"
          :min="props.field.min"
          :max="props.field.max"
          :step="props.field.step ?? 1"
          :precision="props.field.precision"
          :addon-after="props.field.addonAfter"
          :placeholder="props.field.placeholder"
          style="width: 220px"
          @change="(v: any) => (val = v)"
        />
        <template v-if="props.field.companionPath">
          <span style="color: #64748b; font-size: 13px">{{ props.field.companionLabel || '伴随项' }}</span>
          <a-input-number
            :value="companionVal"
            style="width: 140px"
            @change="(v: any) => (companionVal = v)"
          />
        </template>
      </div>

      <!-- 5. select -->
      <div v-else-if="props.field.kind === 'select'">
        <a-select
          :value="val"
          :mode="props.field.mode === 'multiple' ? 'multiple' : undefined"
          :placeholder="props.field.placeholder || '请选择（离线种子词典已就绪）'"
          show-search
          allow-clear
          option-filter-prop="label"
          :options="optionsList"
          style="width: 100%; max-width: 540px"
          @change="(v: any) => (val = v)"
        />
      </div>

      <!-- 6. radio -->
      <div v-else-if="props.field.kind === 'radio'">
        <a-radio-group
          :value="val"
          @change="(e: any) => (val = e.target.value)"
        >
          <a-radio
            v-for="opt in optionsList"
            :key="String(opt.value)"
            :value="opt.value"
            style="margin-bottom: 4px"
          >
            <span>{{ opt.label }}</span>
          </a-radio>
        </a-radio-group>
      </div>

      <!-- 7. checkbox -->
      <div v-else-if="props.field.kind === 'checkbox'">
        <a-checkbox-group
          :value="Array.isArray(val) ? val : []"
          :options="optionsList.map((o) => ({ label: o.label, value: o.value }))"
          @change="(v: any) => (val = v)"
        />
      </div>

      <!-- 8. timeRange -->
      <div v-else-if="props.field.kind === 'timeRange'" style="display: flex; align-items: center; gap: 8px">
        <a-input v-model:value="timeRangeStart" style="width: 105px" placeholder="00:00" />
        <span>至</span>
        <a-input v-model:value="timeRangeEnd" style="width: 105px" placeholder="24:00" />
        <span style="font-size: 12px; color: #64748b">北京时间</span>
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
          :placeholder="props.field.placeholder || '输入玩家昵称/ID或联盟关键词后回车'"
          style="width: 100%; max-width: 520px"
        />
      </div>

      <!-- 11. ordered (12-level Demand Priority) -->
      <div v-else-if="props.field.kind === 'ordered'" class="sub-box">
        <div style="font-size: 12px; color: #497b96; margin-bottom: 8px">
          排在前面的需求优先锁定库存预留与净缺口排产（工厂与农田共享优先级顺序）：
        </div>
        <div class="ordered-list">
          <div v-for="(itemKey, idx) in orderedItems" :key="itemKey" class="ordered-chip">
            <span class="ord-rank">#{{ idx + 1 }}</span>
            <span class="ord-name">{{ orderedLabelMap.get(String(itemKey)) || itemKey }}</span>
            <a-checkbox
              v-if="props.field.companionPath"
              :checked="Array.isArray(companionVal) && companionVal.includes(itemKey)"
              @change="toggleCompanionSource(itemKey)"
            >
              <span style="font-size: 11.5px">允许加速</span>
            </a-checkbox>
            <button type="button" class="mini-icon-btn" :disabled="idx === 0" @click="moveOrdered(idx, -1)">↑</button>
            <button
              type="button"
              class="mini-icon-btn"
              :disabled="idx === orderedItems.length - 1"
              @click="moveOrdered(idx, 1)"
            >
              ↓
            </button>
          </div>
        </div>
      </div>

      <!-- 12. crops (13 crops priority & stock) -->
      <div v-else-if="props.field.kind === 'crops'" class="sub-box">
        <div class="crops-grid">
          <div
            v-for="(crop, idx) in (Array.isArray(val) ? val : [])"
            :key="crop.itemId || idx"
            class="crop-item"
          >
            <strong>#{{ idx + 1 }} {{ crop.itemId }}</strong>
            <a-input-number
              :value="crop.stock"
              :min="0"
              :max="99999"
              :step="50"
              size="small"
              addon-before="备货"
              style="width: 132px"
              @change="(n: any) => {
                const next = JSON.parse(JSON.stringify(val));
                next[idx].stock = Number(n || 0);
                val = next;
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
            :max="9999"
            :step="props.field.kind === 'fleetThresholds' ? 100 : 1"
            style="width: 100px"
            @change="(n: any) => {
              const next = Array.isArray(val) ? [...val] : [0, 0, 0];
              next[i] = Number(n || 0);
              val = next;
            }"
          />
        </div>
      </div>

      <!-- 14. sweeps (Pirate daily sweep counts) -->
      <div v-else-if="props.field.kind === 'sweeps'" class="sub-box">
        <div style="display: flex; gap: 8px; flex-wrap: wrap; align-items: center">
          <a-select
            placeholder="+ 添加海盗扫荡类型"
            :options="optionsList"
            style="width: 240px"
            @select="(pirateVal: any) => {
              const cur = Array.isArray(val) ? [...val] : [];
              if (!cur.some((x: any) => x.type === pirateVal)) {
                cur.push({ type: pirateVal, count: 5 });
                val = cur;
              }
            }"
          />
          <a-tag
            v-for="(sw, idx) in (Array.isArray(val) ? val : [])"
            :key="idx"
            closable
            color="blue"
            @close="() => {
              const cur = [...val];
              cur.splice(idx, 1);
              val = cur;
            }"
          >
            {{ sw.type }} × {{ sw.count ?? '不限' }} 次/日
          </a-tag>
        </div>
      </div>

      <!-- 15. formations (Visual Sub-Editor #2: 10 Formation Plans) -->
      <div v-else-if="props.field.kind === 'formations'" class="sub-box">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px">
          <span style="font-size: 13px; color: #263d4b">
            已配置 <b>{{ formationPlans.length }} / 10</b> 套队伍阵型（内置 6 套阵型预设、20 名英雄与海兽种子）
          </span>
          <div style="display: flex; gap: 8px">
            <a-button size="small" @click="addFormationPlan">+ 快速新增一套方案</a-button>
            <a-button size="small" type="primary" @click="formationModalOpen = true">
              打开队伍阵型编辑器
            </a-button>
          </div>
        </div>
        <div v-if="formationPlans.length > 0" style="display: flex; flex-wrap: wrap; gap: 8px">
          <div v-for="(pl, idx) in formationPlans" :key="pl.id || idx" class="plan-pill">
            <strong>{{ pl.name }}</strong>
            <span>英雄 {{ pl.formation?.heroPositions?.length || 0 }}/5</span>
            <a style="color: #cf1322; font-size: 12px" @click="removeFormationPlan(idx)">移除</a>
          </div>
        </div>

        <a-modal
          v-model:open="formationModalOpen"
          title="队伍阵型可视化编辑器（最多 10 套方案 · 5 槽位棋盘）"
          :width="740"
          ok-text="完成编辑"
          @ok="formationModalOpen = false"
        >
          <div style="margin-bottom: 12px; display: flex; justify-content: space-between">
            <span>离线种子已载入：{{ seedPresets.length }} 套预设阵型 · {{ seedHeroes.length }} 名英雄 · {{ seedPets.length }} 只海兽</span>
            <a-button type="primary" size="small" :disabled="formationPlans.length >= 10" @click="addFormationPlan">
              + 新增阵型方案 ({{ formationPlans.length }}/10)
            </a-button>
          </div>
          <a-empty v-if="formationPlans.length === 0" description="暂无阵型方案，点击右上角新增一套" />
          <div v-for="(plan, pIdx) in formationPlans" :key="plan.id || pIdx" class="formation-card">
            <div style="display: flex; gap: 10px; align-items: center; margin-bottom: 8px; flex-wrap: wrap">
              <a-input
                :value="plan.name"
                style="width: 180px"
                addon-before="名称"
                @change="(e: any) => {
                  const next = JSON.parse(JSON.stringify(formationPlans));
                  next[pIdx].name = e.target.value;
                  val = next;
                }"
              />
              <a-select
                :value="plan.formation?.presetId"
                style="width: 160px"
                :options="seedPresets.map((p: any) => ({ value: p.id, label: p.name }))"
                @change="(v: any) => {
                  const next = JSON.parse(JSON.stringify(formationPlans));
                  next[pIdx].formation.presetId = v;
                  val = next;
                }"
              />
              <a-select
                :value="plan.formation?.petUid"
                style="width: 170px"
                :options="[{ value: '0', label: '不携带海兽' }, ...seedPets.map((pt: any) => ({ value: pt.uid, label: pt.name }))]"
                @change="(v: any) => {
                  const next = JSON.parse(JSON.stringify(formationPlans));
                  next[pIdx].formation.petUid = v;
                  val = next;
                }"
              />
              <a-button size="small" danger @click="removeFormationPlan(pIdx)">删除方案</a-button>
            </div>
            <div style="display: flex; gap: 8px; flex-wrap: wrap">
              <div
                v-for="(hp, hIdx) in (plan.formation?.heroPositions || [])"
                :key="hIdx"
                style="background: #f1f7fb; border: 1px solid #cde0ec; border-radius: 8px; padding: 6px 8px"
              >
                <div style="font-size: 11px; color: #497b96">
                  棋盘槽位 ({{ hp.pos?.x }}, {{ hp.pos?.y }})
                </div>
                <a-select
                  :value="hp.heroId"
                  size="small"
                  style="width: 120px; margin-top: 3px"
                  :options="seedHeroes.map((h: any) => ({ value: h.heroId, label: h.name }))"
                  @change="(hid: any) => {
                    const next = JSON.parse(JSON.stringify(formationPlans));
                    next[pIdx].formation.heroPositions[hIdx].heroId = hid;
                    val = next;
                  }"
                />
              </div>
            </div>
          </div>
        </a-modal>
      </div>

      <!-- 16. planSelection -->
      <div v-else-if="props.field.kind === 'planSelection'">
        <a-radio-group
          :value="val === 'all' || !val ? 'all' : 'custom'"
          @change="(e: any) => (val = e.target.value === 'all' ? 'all' : [])"
        >
          <a-radio value="all">使用全部已配置阵型</a-radio>
          <a-radio value="custom">指定阵型方案</a-radio>
        </a-radio-group>
      </div>

      <!-- 17. supplyHeroes (Visual Sub-Editor #3: Hero Supply Puzzle) -->
      <div v-else-if="props.field.kind === 'supplyHeroes'" class="sub-box">
        <div style="display: flex; gap: 8px; align-items: center; margin-bottom: 10px; flex-wrap: wrap">
          <a-select
            placeholder="+ 从离线英雄名录选择优先级英雄"
            style="width: 260px"
            show-search
            option-filter-prop="label"
            :options="seedHeroes.map((h: any) => ({ value: h.heroId, label: h.name }))"
            @select="(hid: any) => addSupplyHero(Number(hid))"
          />
          <span style="font-size: 12px; color: #497b96">
            共 {{ supplyAttrs.length }} 项补给属性可选，按英雄顺序决定拼图优先级
          </span>
        </div>
        <div v-if="supplyHeroRows.length === 0" style="font-size: 12.5px; color: #64748b">
          尚未添加英雄偏好（默认保留任意属性补给）。可从上方下拉框添加英雄体验属性勾选与派生联动。
        </div>
        <div v-for="(row, rIdx) in supplyHeroRows" :key="row.heroId" class="formation-card">
          <div style="display: flex; justify-content: space-between; margin-bottom: 6px">
            <strong>
              优先级 #{{ rIdx + 1 }} ·
              {{ seedHeroes.find((h: any) => h.heroId === row.heroId)?.name || `英雄 #${row.heroId}` }}
            </strong>
            <a style="color: #cf1322; font-size: 12px" @click="removeSupplyHero(rIdx)">移除</a>
          </div>
          <div style="display: flex; flex-wrap: wrap; gap: 5px">
            <a-checkable-tag
              v-for="attr in supplyAttrs.slice(0, 12)"
              :key="attr.id"
              :checked="(row.attributes || []).includes(attr.id)"
              @change="toggleSupplyHeroAttr(rIdx, attr.id)"
            >
              {{ attr.name }}
            </a-checkable-tag>
          </div>
        </div>
      </div>

      <!-- 18. supplyRetained (auto-derived @supplyRetained) -->
      <div v-else-if="props.field.kind === 'supplyRetained'">
        <a-tag v-if="!val" color="blue">任意属性（存在空选或未限定英雄，全部保留）</a-tag>
        <div v-else style="display: flex; flex-wrap: wrap; gap: 4px">
          <a-tag v-for="aid in val" :key="aid" color="cyan">
            {{ supplyAttrs.find((a) => a.id === aid)?.name || `属性#${aid}` }}
          </a-tag>
        </div>
      </div>

      <!-- 19. supplyLevelRange -->
      <div v-else-if="props.field.kind === 'supplyLevelRange'" style="display: flex; align-items: center; gap: 8px">
        <a-select :value="val" :options="optionsList" style="width: 120px" @change="(v: any) => (val = v)" />
        <span>至</span>
        <a-select
          :value="companionVal"
          :options="optionsList"
          style="width: 120px"
          @change="(v: any) => (companionVal = v)"
        />
      </div>

      <!-- 20. trialPlans (Visual Sub-Editor #5: Ultra Trial Difficulty Affix Scoring) -->
      <div v-else-if="props.field.kind === 'trialPlans'" class="sub-box">
        <div class="trial-head">
          <a-radio-group v-model:value="activeDiffTab" button-style="solid" size="small">
            <a-radio-button value="0">简单难度</a-radio-button>
            <a-radio-button value="1">普通难度</a-radio-button>
            <a-radio-button value="2">困难难度</a-radio-button>
          </a-radio-group>
          <span class="trial-score-pill">
            实时总评分预览：<b>{{ currentTrialScore }}</b> 分（基础 {{ ultraBaseScore }} + 词条加分）
          </span>
        </div>
        <div class="trial-affix-list">
          <div v-for="grp in ultraGroups.slice(0, 10)" :key="grp.id" class="trial-affix-row">
            <div class="ta-name">
              <strong>{{ grp.name || grp.title || `词条组 #${grp.id}` }}</strong>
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
                v-for="(lv, lIdx) in (grp.levels || [])"
                :key="lv.id"
                type="button"
                class="star-btn"
                :class="{ active: getSelectedLevelForGroup(grp) === lv.id }"
                @click="selectAffixLevel(grp, lv.id)"
              >
                {{ lv.star || lIdx + 1 }}星 (+{{ lv.score }})
              </button>
            </div>
          </div>
          <div v-if="ultraGroups.length > 10" style="font-size: 12px; color: #64748b; padding-top: 6px">
            离线词典共载入 {{ ultraGroups.length }} 组星级词条（此处展示前 10 组高频词条交互）。
          </div>
        </div>
      </div>

      <!-- 21. text & fallback -->
      <div v-else>
        <a-input
          :value="val"
          :placeholder="props.field.placeholder"
          style="max-width: 380px"
          @change="(e: any) => (val = e.target.value)"
        />
      </div>

      <div v-if="props.field.hint && props.field.kind !== 'hostingTime'" class="cf-hint">
        {{ props.field.hint }}
      </div>
    </div>
  </div>
</template>

<style scoped>
.cf-label {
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
  margin-left: 4px;
  cursor: help;
}

.cf-path-tag {
  font-size: 11px;
  color: #94a3b8;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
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

.hour-cell.active {
  background: #d8e9f6;
  border-color: #77a7ce;
  color: #1d5f8a;
  font-weight: 600;
}

.sub-box {
  background: #f8fbfd;
  border: 1px solid #d7e4ee;
  border-radius: 10px;
  padding: 12px;
}

.ordered-list {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.ordered-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: #fff;
  border: 1px solid #cde0ec;
  border-radius: 8px;
  padding: 4px 8px;
  font-size: 12.5px;
}

.ord-rank {
  font-weight: 700;
  color: #287eae;
}

.mini-icon-btn {
  border: 1px solid #dbe5ec;
  background: #f8fafc;
  border-radius: 4px;
  cursor: pointer;
  font-size: 11px;
  padding: 0 5px;
}

.mini-icon-btn:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}

.crops-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
  gap: 8px;
}

.crop-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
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
  max-height: 270px;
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

@media (max-width: 640px) {
  .hours-grid {
    grid-template-columns: repeat(6, minmax(0, 1fr));
  }
}
</style>
