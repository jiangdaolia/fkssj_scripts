<script setup lang="ts">
import { computed, ref } from 'vue'
import { message } from 'ant-design-vue'
import { getUnknownRefsForFieldPath } from '../../../engine/catalogOverridesDomain'
import { getByPath, setByPath } from '../../../engine/schemaEngine'
import {
  type BoardCoord,
  FORMATION_BOARD_HEIGHT,
  FORMATION_BOARD_WIDTH,
  type FormationPlanItem,
  MAX_FORMATION_PLANS,
  type RuntimeCurrentTeamItem,
  assignOrSwapHeroAtSlot,
  createDefaultFormationPlan,
  deleteFormationPlanWithCascade,
  importCurrentTeamToDraft,
  removeHeroAtSlot,
  resolveFormationCatalogContext,
  setFormationPetUid,
  switchPresetPreservingSlotOrder,
} from '../../../engine/subEditors/formationPlansDomain'
import {
  desiredConfigStore,
  refreshActiveAccountRuntimeSnapshot,
} from '../../../stores/desiredConfigStore'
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

const modalOpen = ref(false)
const modalTab = ref<'custom' | 'current'>('custom')
const activePlanIdx = ref(0)
const selectedBoardCoord = ref<BoardCoord | null>(null)
const customSpeciesInput = ref('')
const refreshingSnap = ref(false)

const plans = computed<FormationPlanItem[]>(() => {
  const raw = getByPath(props.config, 'battle.formationPlans')
  return Array.isArray(raw) ? raw : []
})

const ctx = computed(() =>
  resolveFormationCatalogContext(
    props.catalog,
    desiredConfigStore.runtimeSnapshotContext.roleEntities
  )
)

const activePlan = computed<FormationPlanItem | null>(() => {
  if (plans.value.length === 0) return null
  const safeIdx = Math.min(plans.value.length - 1, Math.max(0, activePlanIdx.value))
  return plans.value[safeIdx] || null
})

const activePreset = computed(() => {
  if (!activePlan.value) return ctx.value.presets[0]
  return (
    ctx.value.presets.find((p) => p.id === activePlan.value!.formation.presetId) ||
    ctx.value.presets[0]
  )
})

const heroNameMap = computed(() => {
  const m = new Map<string, string>()
  for (const h of ctx.value.heroOptions) {
    m.set(String(h.heroId), h.name)
  }
  return m
})

const petSelectOptions = computed(() => {
  const base = ctx.value.petOptions.map((p) => ({
    value: p.uid,
    label: p.name,
  }))
  const curUid = activePlan.value?.formation.petUid
  if (curUid && !base.some((o) => o.value === curUid)) {
    base.push({
      value: curUid,
      label: curUid.startsWith('species:')
        ? `未收录海兽品种 (${curUid.slice('species:'.length)})`
        : `快照海兽实例 (${curUid})`,
    })
  }
  return base
})

const petNameMap = computed(() => {
  const m = new Map<string, string>()
  for (const p of ctx.value.petOptions) {
    m.set(String(p.uid), p.name)
  }
  return m
})

function formatPetLabel(petUid: string | undefined): string {
  if (!petUid || petUid === '0') return '不上阵'
  if (petNameMap.value.has(petUid)) return petNameMap.value.get(petUid)!
  if (petUid.startsWith('species:')) return petUid.slice('species:'.length)
  return petUid
}

const fieldUnknownRefs = computed(() =>
  getUnknownRefsForFieldPath(props.unknownCatalogRefs || [], 'battle.formationPlans')
)

const BOARD_X = Array.from({ length: FORMATION_BOARD_WIDTH }, (_, i) => i)
const BOARD_Y = Array.from({ length: FORMATION_BOARD_HEIGHT }, (_, i) => i)

function writePlans(nextPlans: FormationPlanItem[]) {
  setByPath(props.config, 'battle.formationPlans', JSON.parse(JSON.stringify(nextPlans)))
  emit('change')
}

function updateActivePlan(nextPlan: FormationPlanItem) {
  const safeIdx = Math.min(plans.value.length - 1, Math.max(0, activePlanIdx.value))
  const list = JSON.parse(JSON.stringify(plans.value)) as FormationPlanItem[]
  if (list[safeIdx]) {
    list[safeIdx] = nextPlan
    writePlans(list)
  }
}

function handleOpenModal(tab: 'custom' | 'current' = 'custom', planIndex = 0) {
  modalTab.value = tab
  activePlanIdx.value = planIndex
  selectedBoardCoord.value = null
  modalOpen.value = true
}

function handleAddCustomPlan() {
  if (plans.value.length >= MAX_FORMATION_PLANS) {
    message.warning('最多只能保存 10 套队伍阵型方案')
    return
  }
  const created = createDefaultFormationPlan(
    plans.value,
    ctx.value.presets,
    ctx.value.heroOptions
  )
  const next = [...plans.value, created]
  writePlans(next)
  activePlanIdx.value = next.length - 1
  selectedBoardCoord.value = created.formation.heroPositions[0]?.pos || null
}

function handleDeletePlan(planId: string) {
  deleteFormationPlanWithCascade(props.config, planId)
  if (activePlanIdx.value >= plans.value.length) {
    activePlanIdx.value = Math.max(0, plans.value.length - 1)
  }
  selectedBoardCoord.value = null
  emit('change')
}

function handleSwitchPreset(nextPresetId: number) {
  if (!activePlan.value) return
  const targetPreset = ctx.value.presets.find((p) => p.id === Number(nextPresetId))
  if (!targetPreset) return
  const nextPlan = switchPresetPreservingSlotOrder(
    activePlan.value,
    activePreset.value,
    targetPreset
  )
  updateActivePlan(nextPlan)
  selectedBoardCoord.value = nextPlan.formation.heroPositions[0]?.pos || null
}

function handleChangePet(nextPetUid: string) {
  if (!activePlan.value) return
  updateActivePlan(setFormationPetUid(activePlan.value, nextPetUid))
}

function handleApplyCustomSpecies() {
  const sp = customSpeciesInput.value.trim()
  if (!sp || !activePlan.value) return
  updateActivePlan(setFormationPetUid(activePlan.value, `species:${sp}`))
  customSpeciesInput.value = ''
}

function getSlotIndexAt(x: number, y: number): number | null {
  const hit = activePreset.value?.slots.find((s) => s.pos.x === x && s.pos.y === y)
  return hit ? hit.index : null
}

function getHeroAt(x: number, y: number): string | null {
  const hit = activePlan.value?.formation.heroPositions.find(
    (hp) => Number(hp.pos.x) === x && Number(hp.pos.y) === y
  )
  return hit ? String(hit.heroId) : null
}

function handleBoardCellClick(x: number, y: number) {
  if (!activePlan.value) return
  const prev = selectedBoardCoord.value
  const clickedHero = getHeroAt(x, y)

  // 若已选中某已上阵英雄格，再点棋盘另一格 -> 直接交换或移动英雄坐标
  if (prev && !(prev.x === x && prev.y === y)) {
    const prevHero = getHeroAt(prev.x, prev.y)
    if (prevHero) {
      let nextPlan = JSON.parse(JSON.stringify(activePlan.value)) as FormationPlanItem
      if (clickedHero) {
        nextPlan = assignOrSwapHeroAtSlot(nextPlan, { x, y }, prevHero, ctx.value.maxHeroes)
      } else {
        // 移至空棋盘格
        const idx = nextPlan.formation.heroPositions.findIndex(
          (hp) => hp.pos.x === prev.x && hp.pos.y === prev.y
        )
        if (idx >= 0) {
          nextPlan.formation.heroPositions[idx].pos = { x, y }
        }
      }
      updateActivePlan(nextPlan)
      selectedBoardCoord.value = { x, y }
      return
    }
  }

  selectedBoardCoord.value = { x, y }
}

function handleSelectHeroForSlot(slotCoord: BoardCoord, heroId: string) {
  if (!activePlan.value) return
  if (!heroId) {
    const res = removeHeroAtSlot(activePlan.value, slotCoord)
    if (!res.ok) {
      message.warning(res.error || '每套阵型至少保留 1 名英雄')
      return
    }
    updateActivePlan(res.plan)
    return
  }
  const nextPlan = assignOrSwapHeroAtSlot(
    activePlan.value,
    slotCoord,
    heroId,
    ctx.value.maxHeroes
  )
  updateActivePlan(nextPlan)
}

function handleImportCurrentTeam(team: RuntimeCurrentTeamItem) {
  const res = importCurrentTeamToDraft(props.config, team, ctx.value.presets)
  if (!res.ok) {
    message.warning(res.error || '导入当前队伍失败')
    return
  }
  emit('change')
  modalTab.value = 'custom'
  activePlanIdx.value = Math.max(0, plans.value.length - 1)
  message.success(`已导入「${res.plan?.name}」至页面草稿（点击顶栏保存后落盘）`)
}

async function handleRefreshSnapshot() {
  refreshingSnap.value = true
  try {
    await refreshActiveAccountRuntimeSnapshot()
    message.success('已同步最新运行快照角色队伍上下文')
  } finally {
    refreshingSnap.value = false
  }
}
</script>

<template>
  <div class="fm-summary-box">
    <div class="fm-summary-head">
      <span style="font-size: 13px; color: #263d4b">
        已编排 <b>{{ plans.length }} / {{ MAX_FORMATION_PLANS }}</b> 套队伍阵型方案
        <span style="font-size: 12px; color: #64748b">
          （仅修改页面草稿，删除方案自动级联清理主线闯关与世界 BOSS 跨页签引用）
        </span>
      </span>
      <div style="display: flex; gap: 8px; flex-wrap: wrap">
        <a-button
          size="small"
          :disabled="plans.length >= MAX_FORMATION_PLANS"
          @click="
            () => {
              handleAddCustomPlan()
              modalOpen = true
            }
          "
        >
          + 新增阵容方案
        </a-button>
        <a-button
          v-if="ctx.currentTeams.length > 0"
          size="small"
          @click="handleOpenModal('current')"
        >
          从当前队伍导入 ({{ ctx.currentTeams.length }})
        </a-button>
        <a-button size="small" type="primary" @click="handleOpenModal('custom', 0)">
          打开队伍阵型棋盘编辑器
        </a-button>
      </div>
    </div>

    <div v-if="plans.length === 0" class="fm-empty-tip">
      当前暂未配置自定义阵型方案；可点击右上角新增或从快照「当前队伍」一键导入。
    </div>

    <div v-else class="fm-plan-pills">
      <div v-for="(pl, idx) in plans" :key="pl.id" class="fm-plan-pill">
        <strong class="fm-pill-title" @click="handleOpenModal('custom', idx)">
          #{{ idx + 1 }} {{ pl.name }}
        </strong>
        <span class="fm-pill-meta">
          英雄 {{ pl.formation?.heroPositions?.length || 0 }}/{{ ctx.maxHeroes }} ·
          {{
            pl.formation?.petUid === '0'
              ? '无海兽'
              : pl.formation?.petUid?.startsWith('species:')
                ? pl.formation.petUid.slice(8)
                : pl.formation?.petUid
          }}
        </span>
        <a style="font-size: 12px; color: #287eae" @click="handleOpenModal('custom', idx)">编辑</a>
        <a style="font-size: 12px; color: #cf1322" @click="handleDeletePlan(pl.id)">删除</a>
      </div>
    </div>

    <UnknownCatalogRefPills :refs="fieldUnknownRefs" />

    <!-- 双页签队伍阵型可视化棋盘模态框 -->
    <a-modal
      v-model:open="modalOpen"
      title="队伍阵型可视化编排（最多 10 套 · 6×7 棋盘 · 保位切换预设）"
      :width="900"
      ok-text="完成（写入草稿）"
      cancel-text="关闭"
      @ok="modalOpen = false"
    >
      <a-tabs v-model:activeKey="modalTab">
        <!-- 页签 1：当前队伍（运行快照一键导入） -->
        <a-tab-pane key="current" :tab="`当前队伍 (${ctx.currentTeams.length})`">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px">
            <span style="font-size: 12.5px; color: #497b96">
              读取当前角色运行快照中的现有阵容，支持一键复制导入为自定义阵容方案：
            </span>
            <a-button size="small" :loading="refreshingSnap" @click="handleRefreshSnapshot">
              刷新运行快照
            </a-button>
          </div>

          <a-empty
            v-if="ctx.currentTeams.length === 0"
            description="当前角色暂无在线队伍快照（离线状态请直接使用「自定义阵容」页签基于内置离线词典自由编排）"
          />

          <div v-else class="fm-current-teams-list">
            <div v-for="team in ctx.currentTeams" :key="team.id || team.name" class="fm-team-card">
              <div>
                <strong>{{ team.name }}</strong>
                <div style="font-size: 12px; color: #64748b; margin-top: 4px">
                  预设 #{{ team.presetId }} · 海兽：{{ formatPetLabel(team.petUid) }} ·
                  上阵英雄：{{
                    team.heroPositions
                      .map((hp) => `${heroNameMap.get(hp.heroId) || hp.heroId}(${hp.pos.x},${hp.pos.y})`)
                      .join('、')
                  }}
                </div>
              </div>
              <a-button
                type="primary"
                size="small"
                :disabled="plans.length >= MAX_FORMATION_PLANS"
                @click="handleImportCurrentTeam(team)"
              >
                一键导入为新方案
              </a-button>
            </div>
          </div>
        </a-tab-pane>

        <!-- 页签 2：自定义阵容（6×7 5 槽位棋盘 + 6 套预设保位切换） -->
        <a-tab-pane key="custom" :tab="`自定义阵容 (${plans.length}/${MAX_FORMATION_PLANS})`">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; flex-wrap: wrap; gap: 8px">
            <div style="display: flex; gap: 6px; flex-wrap: wrap">
              <a-button
                v-for="(pl, idx) in plans"
                :key="pl.id"
                size="small"
                :type="idx === activePlanIdx ? 'primary' : 'default'"
                @click="activePlanIdx = idx"
              >
                #{{ idx + 1 }} {{ pl.name }}
              </a-button>
            </div>
            <a-button
              size="small"
              type="dashed"
              :disabled="plans.length >= MAX_FORMATION_PLANS"
              @click="handleAddCustomPlan"
            >
              + 新增方案 ({{ plans.length }}/{{ MAX_FORMATION_PLANS }})
            </a-button>
          </div>

          <a-empty
            v-if="!activePlan"
            description="暂无自定义阵容方案，点击上方「+ 新增方案」开始编排"
          />

          <div v-else class="fm-editor-layout">
            <!-- 顶部方案元信息栏 -->
            <div class="fm-meta-bar">
              <a-input
                :value="activePlan.name"
                addon-before="方案名称"
                :maxlength="80"
                style="width: 220px"
                @change="
                  (e: any) => {
                    const next = JSON.parse(JSON.stringify(activePlan))
                    next.name = e.target.value
                    updateActivePlan(next)
                  }
                "
              />

              <div style="display: flex; align-items: center; gap: 6px">
                <span style="font-size: 12.5px; color: #497b96">阵型预设：</span>
                <a-select
                  :value="activePlan.formation.presetId"
                  style="width: 155px"
                  :options="
                    ctx.presets.map((p) => ({
                      value: p.id,
                      label: `${p.name} (#${p.id})`,
                    }))
                  "
                  @change="(v: any) => handleSwitchPreset(Number(v))"
                />
              </div>

              <div style="display: flex; align-items: center; gap: 6px; flex-wrap: wrap">
                <span style="font-size: 12.5px; color: #497b96">战备海兽：</span>
                <a-select
                  :value="activePlan.formation.petUid"
                  show-search
                  option-filter-prop="label"
                  style="width: 195px"
                  :options="petSelectOptions"
                  @change="(v: any) => handleChangePet(String(v))"
                />
                <a-input-search
                  v-model:value="customSpeciesInput"
                  size="small"
                  placeholder="离线新品种名"
                  enter-button="设为品种"
                  style="width: 168px"
                  @search="handleApplyCustomSpecies"
                />
              </div>

              <a-button
                size="small"
                danger
                @click="handleDeletePlan(activePlan.id)"
              >
                删除本方案
              </a-button>
            </div>

            <!-- 主体：左侧 6×7 棋盘网格 + 右侧 5 槽位英雄分配（点选已上阵英雄自动互换） -->
            <div class="fm-board-and-slots">
              <div class="fm-board-panel">
                <div style="font-size: 12px; color: #497b96; margin-bottom: 6px">
                  <b>6 × 7 阵型站位棋盘</b>（6 列 × 7 行；点击已上阵英雄格后再点另一格可直接互换或移位）：
                </div>
                <div class="fm-grid-6x7">
                  <template v-for="y in BOARD_Y" :key="`row-${y}`">
                    <button
                      v-for="x in BOARD_X"
                      :key="`cell-${x}-${y}`"
                      type="button"
                      class="fm-grid-cell"
                      :class="{
                        'is-preset-slot': getSlotIndexAt(x, y) !== null,
                        'has-hero': getHeroAt(x, y) !== null,
                        'is-selected':
                          selectedBoardCoord?.x === x && selectedBoardCoord?.y === y,
                      }"
                      @click="handleBoardCellClick(x, y)"
                    >
                      <span class="cell-coord">({{ x }},{{ y }})</span>
                      <span v-if="getSlotIndexAt(x, y) !== null" class="cell-slot-badge">
                        槽#{{ getSlotIndexAt(x, y) }}
                      </span>
                      <strong v-if="getHeroAt(x, y)" class="cell-hero-name">
                        {{ heroNameMap.get(getHeroAt(x, y)!) || `未收录(${getHeroAt(x, y)})` }}
                      </strong>
                    </button>
                  </template>
                </div>
              </div>

              <div class="fm-slots-panel">
                <div style="font-size: 12px; color: #497b96; margin-bottom: 6px">
                  <b>预设「{{ activePreset?.name }}」5 标准槽位</b>（点选同方案已上阵英雄自动互换槽位）：
                </div>

                <div
                  v-for="slot in activePreset?.slots || []"
                  :key="slot.index"
                  class="fm-slot-row"
                >
                  <div class="fm-slot-title">
                    <strong>槽位 #{{ slot.index }}</strong>
                    <span>坐标 ({{ slot.pos.x }}, {{ slot.pos.y }})</span>
                  </div>
                  <div style="display: flex; gap: 6px; align-items: center">
                    <a-select
                      :value="getHeroAt(slot.pos.x, slot.pos.y) || undefined"
                      allow-clear
                      show-search
                      option-filter-prop="label"
                      placeholder="空置槽位（点选上阵英雄）"
                      style="flex: 1"
                      :options="[
                        ...ctx.heroOptions.map((h) => ({
                          value: h.heroId,
                          label:
                            getHeroAt(slot.pos.x, slot.pos.y) === h.heroId
                              ? `${h.name} (当前槽位)`
                              : activePlan?.formation.heroPositions.some(
                                    (p) => p.heroId === h.heroId
                                  )
                                ? `${h.name} (已上阵 · 点选自动互换)`
                                : h.name,
                        })),
                        ...(getHeroAt(slot.pos.x, slot.pos.y) &&
                        !heroNameMap.has(getHeroAt(slot.pos.x, slot.pos.y)!)
                          ? [
                              {
                                value: getHeroAt(slot.pos.x, slot.pos.y)!,
                                label: `未收录 (${getHeroAt(slot.pos.x, slot.pos.y)})`,
                              },
                            ]
                          : []),
                      ]"
                      @change="(v: any) => handleSelectHeroForSlot(slot.pos, String(v || ''))"
                    />
                  </div>
                </div>

                <!-- 非标准预设坐标上的自定义站位英雄提示 -->
                <div
                  v-for="(hp, idx) in activePlan.formation.heroPositions.filter(
                    (p) => getSlotIndexAt(p.pos.x, p.pos.y) === null
                  )"
                  :key="`extra-${idx}`"
                  class="fm-slot-row"
                  style="border-style: dashed"
                >
                  <div class="fm-slot-title">
                    <strong>自由棋盘格 ({{ hp.pos.x }}, {{ hp.pos.y }})</strong>
                    <span>{{ heroNameMap.get(hp.heroId) || `未收录 (${hp.heroId})` }}</span>
                  </div>
                  <a-button
                    size="small"
                    danger
                    @click="handleSelectHeroForSlot(hp.pos, '')"
                  >
                    下阵
                  </a-button>
                </div>

                <UnknownCatalogRefPills :refs="fieldUnknownRefs" />
              </div>
            </div>
          </div>
        </a-tab-pane>
      </a-tabs>
    </a-modal>
  </div>
</template>

<style scoped>
.fm-summary-box {
  background: #f8fbfd;
  border: 1px solid #d5e3ed;
  border-radius: 10px;
  padding: 12px;
}

.fm-summary-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 8px;
}

.fm-empty-tip {
  font-size: 12.5px;
  color: #64748b;
  background: #fff;
  border: 1px dashed #c5d9e8;
  border-radius: 8px;
  padding: 8px 10px;
}

.fm-plan-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.fm-plan-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  background: #fff;
  border: 1px solid #c9dceb;
  border-radius: 8px;
  padding: 5px 10px;
  font-size: 12.5px;
}

.fm-pill-title {
  cursor: pointer;
  color: #1f4f73;
}

.fm-pill-meta {
  color: #64748b;
  font-size: 12px;
}

.fm-current-teams-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.fm-team-card {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  padding: 10px 12px;
  background: #f8fbfd;
  border: 1px solid #d5e3ed;
  border-radius: 8px;
}

.fm-editor-layout {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.fm-meta-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  padding: 10px;
  background: #f3f8fc;
  border: 1px solid #d5e3ed;
  border-radius: 8px;
}

.fm-board-and-slots {
  display: grid;
  grid-template-columns: minmax(300px, 1.15fr) minmax(260px, 1fr);
  gap: 14px;
}

.fm-grid-6x7 {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 5px;
}

.fm-grid-cell {
  height: 52px;
  border-radius: 7px;
  border: 1px solid #dbe5ee;
  background: #fff;
  cursor: pointer;
  padding: 2px 4px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  position: relative;
  transition: all 0.14s ease;
}

.fm-grid-cell:hover {
  border-color: #287eae;
}

.fm-grid-cell.is-preset-slot {
  background: #eff7fd;
  border-color: #8cc0e4;
}

.fm-grid-cell.has-hero {
  background: #d9ecfa;
  border-color: #287eae;
}

.fm-grid-cell.is-selected {
  box-shadow: 0 0 0 2px #f59e0b;
}

.cell-coord {
  position: absolute;
  top: 2px;
  left: 4px;
  font-size: 9.5px;
  color: #94a3b8;
}

.cell-slot-badge {
  position: absolute;
  top: 2px;
  right: 4px;
  font-size: 9.5px;
  font-weight: 700;
  color: #0369a1;
}

.cell-hero-name {
  font-size: 11.5px;
  color: #164e78;
  margin-top: 10px;
  text-align: center;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  max-width: 100%;
}

.fm-slots-panel {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.fm-slot-row {
  background: #f8fbfd;
  border: 1px solid #d5e3ed;
  border-radius: 8px;
  padding: 8px 10px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.fm-slot-title {
  display: flex;
  justify-content: space-between;
  font-size: 12px;
  color: #335c77;
}

@media (max-width: 768px) {
  .fm-board-and-slots {
    grid-template-columns: 1fr;
  }
}
</style>
