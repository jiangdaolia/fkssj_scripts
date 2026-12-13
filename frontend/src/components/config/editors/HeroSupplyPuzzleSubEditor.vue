<script setup lang="ts">
import { computed, ref } from 'vue'
import { message } from 'ant-design-vue'
import { getUnknownRefsForFieldPath } from '../../../engine/catalogOverridesDomain'
import { getByPath, setByPath } from '../../../engine/schemaEngine'
import {
  type HeroSupplyPuzzleItem,
  SUPPLY_THRESHOLD_MAX,
  SUPPLY_THRESHOLD_MIN,
  computeSupplyRetainedState,
  loadSupplyHeroesIncremental,
  moveHeroAttributeOrder,
  moveSupplyHeroOrder,
  resolveHeroDisplayName,
  resolveSupplyAttributeDefs,
  setHeroSupplyThreshold,
  toggleHeroSupplyAttr,
  validateSupplyRetainLevelRange,
} from '../../../engine/subEditors/heroSupplyPuzzleDomain'
import { desiredConfigStore } from '../../../stores/desiredConfigStore'
import type { CatalogPayload, SchemaField, UnknownCatalogRef } from '../../../types/desiredConfig'
import UnknownCatalogRefPills from '../UnknownCatalogRefPills.vue'

const props = defineProps<{
  field?: SchemaField
  config: Record<string, any>
  catalog: CatalogPayload
  unknownCatalogRefs?: UnknownCatalogRef[]
}>()

const emit = defineEmits<{
  (e: 'change'): void
}>()

const customHeroInput = ref('')

const heroesList = computed<HeroSupplyPuzzleItem[]>(() => {
  const raw = getByPath(props.config, 'hero.supply.puzzle.heroes')
  return Array.isArray(raw) ? raw : []
})

const attrDefs = computed(() => resolveSupplyAttributeDefs(props.catalog))
const attrNameById = computed(() => new Map(attrDefs.value.map((a) => [a.id, a.name])))

const candidateHeroesToAdd = computed(() => {
  const existing = new Set(heroesList.value.map((h) => String(h.heroId)))
  const list: Array<{ value: string; label: string }> = []
  const seen = new Set<string>()

  const snapHeroes = desiredConfigStore.runtimeSnapshotContext.roleEntities?.heroes
  if (Array.isArray(snapHeroes)) {
    for (const sh of snapHeroes) {
      const hid = String(sh?.heroId ?? sh?.value ?? '').trim()
      if (hid && !existing.has(hid) && !seen.has(hid)) {
        seen.add(hid)
        list.push({ value: hid, label: `[快照] ${sh?.name || sh?.label || hid}` })
      }
    }
  }
  for (const ch of props.catalog.options.heroes || []) {
    const hid = String(ch.value).trim()
    if (hid && !existing.has(hid) && !seen.has(hid)) {
      seen.add(hid)
      list.push({ value: hid, label: ch.label })
    }
  }
  return list
})

const retainedState = computed(() =>
  computeSupplyRetainedState(heroesList.value, props.catalog)
)

const retainRangeValidation = computed(() => {
  const rMin = Number(getByPath(props.config, 'hero.supply.puzzle.retainMinLevel') ?? 1)
  const rMax = Number(getByPath(props.config, 'hero.supply.puzzle.retainMaxLevel') ?? 8)
  return validateSupplyRetainLevelRange(rMin, rMax)
})

const fieldUnknownRefs = computed(() =>
  getUnknownRefsForFieldPath(props.unknownCatalogRefs || [], 'hero.supply.puzzle.heroes')
)

function writeHeroes(nextHeroes: HeroSupplyPuzzleItem[]) {
  setByPath(
    props.config,
    'hero.supply.puzzle.heroes',
    JSON.parse(JSON.stringify(nextHeroes))
  )
  emit('change')
}

function handleAddSingleHero(heroId: string) {
  const hid = String(heroId ?? '').trim()
  if (!hid) return
  if (heroesList.value.some((h) => String(h.heroId) === hid)) {
    message.info(`英雄「${hid}」已在补给优先级名单中`)
    return
  }
  writeHeroes([
    ...heroesList.value,
    {
      heroId: hid,
      attributes: [],
      thresholds: {},
    },
  ])
}

function handleAddCustomHeroId() {
  const hid = customHeroInput.value.trim()
  if (!hid) return
  handleAddSingleHero(hid)
  customHeroInput.value = ''
}

function handleLoadHeroListIncremental() {
  const res = loadSupplyHeroesIncremental(
    heroesList.value,
    props.catalog,
    desiredConfigStore.runtimeSnapshotContext.roleEntities
  )
  writeHeroes(res.heroes)
  const srcText = res.source === 'snapshot' ? '当前运行快照' : '离线候选词典'
  if (res.addedCount > 0) {
    message.success(`已从${srcText}纯增量追加 ${res.addedCount} 名新英雄（已有优先级与阈值原样保留）`)
  } else {
    message.info(`${srcText}中的全部英雄均已在名单内，未覆盖任何既有配置`)
  }
}

function handleMoveHero(idx: number, delta: -1 | 1) {
  writeHeroes(moveSupplyHeroOrder(heroesList.value, idx, delta))
}

function handleRemoveHero(idx: number) {
  const next = JSON.parse(JSON.stringify(heroesList.value)) as HeroSupplyPuzzleItem[]
  next.splice(idx, 1)
  writeHeroes(next)
}

function handleToggleAttr(heroIdx: number, attrId: number) {
  const next = JSON.parse(JSON.stringify(heroesList.value)) as HeroSupplyPuzzleItem[]
  next[heroIdx] = toggleHeroSupplyAttr(next[heroIdx], attrId)
  writeHeroes(next)
}

function handleMoveAttr(heroIdx: number, attrIdx: number, delta: -1 | 1) {
  const next = JSON.parse(JSON.stringify(heroesList.value)) as HeroSupplyPuzzleItem[]
  next[heroIdx] = moveHeroAttributeOrder(next[heroIdx], attrIdx, delta)
  writeHeroes(next)
}

function handleThresholdChange(heroIdx: number, attrId: number, val: number | null) {
  const next = JSON.parse(JSON.stringify(heroesList.value)) as HeroSupplyPuzzleItem[]
  next[heroIdx] = setHeroSupplyThreshold(next[heroIdx], attrId, val)
  writeHeroes(next)
}
</script>

<template>
  <div class="sp-editor-card">
    <!-- 顶部操作栏 -->
    <div class="sp-toolbar">
      <div style="display: flex; gap: 8px; flex-wrap: wrap; align-items: center">
        <a-select
          placeholder="+ 选择英雄加入补给优先级名单"
          show-search
          option-filter-prop="label"
          :options="candidateHeroesToAdd"
          style="width: 245px"
          @select="(hid: any) => handleAddSingleHero(String(hid))"
        />
        <a-input-search
          v-model:value="customHeroInput"
          size="small"
          placeholder="输入新版本英雄 ID"
          enter-button="+ 追加"
          style="width: 195px"
          @search="handleAddCustomHeroId"
        />
        <a-button type="primary" size="small" @click="handleLoadHeroListIncremental">
          读取英雄名单（增量追加）
        </a-button>
      </div>
      <span style="font-size: 12px; color: #5b7688">
        当前共 <b>{{ heroesList.length }}</b> 名英雄 · 18 项补给属性双层优先级
      </span>
    </div>

    <!-- 实时 @supplyRetained 派生展示与 null 扩权高危警示 -->
    <div
      class="sp-retained-banner"
      :class="{ 'is-warning': retainedState.isExpandAllWarning }"
    >
      <template v-if="retainedState.isExpandAllWarning">
        <strong>⚠️ 自动合成将保留全部属性</strong>
        <span style="font-size: 12px">
          （派生值 <code>@supplyRetained = null</code>：当前英雄名单为空，或存在未限定任何属性的英雄）
        </span>
      </template>
      <template v-else>
        <span style="font-size: 12px; font-weight: 600; color: #155e75">
          实时派生保留属性并集 (@supplyRetained，共 {{ retainedState.retainedItems.length }} 项)：
        </span>
        <a-tag
          v-for="item in retainedState.retainedItems"
          :key="item.id"
          color="cyan"
          style="margin: 0"
        >
          {{ item.name }}
        </a-tag>
      </template>
    </div>

    <!-- 保留等级下限 > 上限跨字段校验就地提示 -->
    <div v-if="!retainRangeValidation.valid" class="sp-level-error">
      ⛔ {{ retainRangeValidation.error }}（请调整下方保留等级区间后再保存）
    </div>

    <UnknownCatalogRefPills :refs="fieldUnknownRefs" />

    <div v-if="heroesList.length === 0" class="sp-empty">
      英雄补给名单为空；点击上方「读取英雄名单（增量追加）」可一键载入快照或离线词典英雄。
    </div>

    <!-- 英雄与属性双层优先级卡片列表 -->
    <div v-else class="sp-hero-list">
      <div v-for="(hero, hIdx) in heroesList" :key="hero.heroId" class="sp-hero-card">
        <div class="sp-hero-head">
          <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
            <span class="sp-rank-badge">英雄 #{{ hIdx + 1 }}</span>
            <strong style="font-size: 14px; color: #263d4b">
              {{
                resolveHeroDisplayName(
                  hero.heroId,
                  props.catalog,
                  desiredConfigStore.runtimeSnapshotContext.roleEntities
                ) || `未收录 (${hero.heroId})`
              }}
            </strong>
            <span v-if="!hero.attributes || hero.attributes.length === 0" class="sp-unbounded-pill">
              未限定属性（触发全属性保留扩权）
            </span>
          </div>

          <div style="display: flex; gap: 4px; align-items: center">
            <a-button size="small" :disabled="hIdx === 0" @click="handleMoveHero(hIdx, -1)">
              ↑ 上移
            </a-button>
            <a-button
              size="small"
              :disabled="hIdx === heroesList.length - 1"
              @click="handleMoveHero(hIdx, 1)"
            >
              ↓ 下移
            </a-button>
            <a-button size="small" danger @click="handleRemoveHero(hIdx)">移除</a-button>
          </div>
        </div>

        <!-- 第一层：已勾选属性优先级排序 + 0..100000 内联阈值编辑 -->
        <div v-if="hero.attributes && hero.attributes.length > 0" class="sp-selected-attrs">
          <div
            v-for="(aid, aIdx) in hero.attributes"
            :key="aid"
            class="sp-attr-chip"
          >
            <span class="sp-attr-order">#{{ aIdx + 1 }}</span>
            <strong>{{ attrNameById.get(aid) || `未收录 (${aid})` }}</strong>
            <a-input-number
              :value="hero.thresholds?.[String(aid)] ?? 0"
              size="small"
              :min="SUPPLY_THRESHOLD_MIN"
              :max="SUPPLY_THRESHOLD_MAX"
              :step="10"
              addon-before="阈值"
              style="width: 132px"
              title="0–100000，0 表示不限数值"
              @change="(n: any) => handleThresholdChange(hIdx, aid, n)"
            />
            <button
              type="button"
              class="sp-mini-btn"
              :disabled="aIdx === 0"
              title="属性优先级前移"
              @click="handleMoveAttr(hIdx, aIdx, -1)"
            >
              ←
            </button>
            <button
              type="button"
              class="sp-mini-btn"
              :disabled="aIdx === hero.attributes.length - 1"
              title="属性优先级后移"
              @click="handleMoveAttr(hIdx, aIdx, 1)"
            >
              →
            </button>
            <button
              type="button"
              class="sp-mini-btn danger"
              title="取消属性并自动清除阈值"
              @click="handleToggleAttr(hIdx, aid)"
            >
              ×
            </button>
          </div>
        </div>

        <!-- 第二层：18 项属性快捷勾选面板 -->
        <div class="sp-attr-picker">
          <span style="font-size: 11.5px; color: #64748b">勾选/取消属性：</span>
          <a-checkable-tag
            v-for="attr in attrDefs"
            :key="attr.id"
            :checked="(hero.attributes || []).includes(attr.id)"
            @change="handleToggleAttr(hIdx, attr.id)"
          >
            {{ attr.name }}
          </a-checkable-tag>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.sp-editor-card {
  background: #f8fbfd;
  border: 1px solid #d5e3ed;
  border-radius: 10px;
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.sp-toolbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.sp-retained-banner {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  padding: 8px 10px;
  border-radius: 8px;
  background: #ecfeff;
  border: 1px solid #a5f3fc;
}

.sp-retained-banner.is-warning {
  background: #fff7ed;
  border-color: #fdba74;
  color: #9a3412;
}

.sp-level-error {
  background: #fef2f2;
  border: 1px solid #fca5a5;
  color: #b91c1c;
  border-radius: 8px;
  padding: 6px 10px;
  font-size: 12px;
  font-weight: 600;
}

.sp-empty {
  background: #fff;
  border: 1px dashed #c4d7e6;
  border-radius: 8px;
  padding: 10px 12px;
  font-size: 12.5px;
  color: #64748b;
}

.sp-hero-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
  max-height: 520px;
  overflow-y: auto;
  padding-right: 2px;
}

.sp-hero-card {
  background: #fff;
  border: 1px solid #d5e3ed;
  border-radius: 9px;
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.sp-hero-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.sp-rank-badge {
  background: #e0f2fe;
  color: #0369a1;
  border-radius: 6px;
  padding: 1px 8px;
  font-size: 12px;
  font-weight: 700;
}

.sp-unbounded-pill {
  background: #ffedd5;
  color: #c2410c;
  border-radius: 999px;
  padding: 1px 8px;
  font-size: 11px;
}

.sp-selected-attrs {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  padding: 8px;
  background: #f3f8fc;
  border-radius: 8px;
}

.sp-attr-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  background: #fff;
  border: 1px solid #c8dcea;
  border-radius: 7px;
  padding: 4px 8px;
  font-size: 12px;
}

.sp-attr-order {
  color: #287eae;
  font-weight: 700;
}

.sp-mini-btn {
  border: 1px solid #dbe5ee;
  background: #f8fafc;
  border-radius: 4px;
  cursor: pointer;
  font-size: 11px;
  padding: 0 5px;
}

.sp-mini-btn.danger {
  color: #cf1322;
}

.sp-mini-btn:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}

.sp-attr-picker {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px;
}
</style>
