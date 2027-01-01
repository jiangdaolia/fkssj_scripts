<script setup lang="ts">
import { computed, reactive, ref, watch } from 'vue'
import { message } from 'ant-design-vue'
import type { CatalogOptionOverrideEntry } from '../api/catalogOverridesApi'
import { OPEN_ENTITY_OPTION_GROUPS } from '../engine/catalogOverridesDomain'
import {
  formatHumanCatalogKeyLabel,
  formatSubCatalogLabel,
} from '../engine/configDisplayDomain'
import { DEFAULT_SEED_CATALOG } from '../engine/schemaEngine'
import {
  desiredConfigStore,
  loadCatalogOverrides,
  patchCatalogOverridesDocument,
  saveCatalogOverridesDocument,
} from '../stores/desiredConfigStore'
import { deepClone } from '../utils/shared'

const props = defineProps<{
  open: boolean
}>()

const emit = defineEmits<{
  (e: 'update:open', val: boolean): void
}>()

const activePane = ref<'options' | 'subcatalogs'>('options')
const showRawJsonEditor = ref(false)
const selectedGroupKey = ref<string>('heroes')
const searchKeyword = ref('')
const newValueInput = ref('')
const newLabelInput = ref('')
const renameDrafts = reactive<Record<string, string>>({})

// 结构化子目录快捷新增状态
const cityScenarioId = ref<1 | 2>(1)
const newCityId = ref<number | null>(null)
const newCityName = ref('')

const newTrialGroupId = ref<number | null>(32)
const newTrialGroupName = ref('')
const newTrialLevelId = ref<number | null>(9001)
const newTrialStars = ref<number>(1)
const newTrialScore = ref<number>(5)
const newTrialEffect = ref('')

const rawJsonText = ref('')

const optionGroupSelectList = computed(() => {
  const allKeys = Object.keys(DEFAULT_SEED_CATALOG.options).sort((a, b) => {
    const aOpen = OPEN_ENTITY_OPTION_GROUPS.has(a) ? 0 : 1
    const bOpen = OPEN_ENTITY_OPTION_GROUPS.has(b) ? 0 : 1
    if (aOpen !== bOpen) return aOpen - bOpen
    return a.localeCompare(b)
  })
  return allKeys.map((k) => {
    const seedLen = DEFAULT_SEED_CATALOG.options[k]?.length || 0
    const ovLen = desiredConfigStore.catalogOverrides.options[k]?.length || 0
    const tag = OPEN_ENTITY_OPTION_GROUPS.has(k) ? '开放游戏实体' : '协议枚举组'
    const ovNote = ovLen > 0 ? ` · 本地覆写 ${ovLen} 项` : ''
    return {
      value: k,
      label: `${formatHumanCatalogKeyLabel(k)} [${tag} · 内置 ${seedLen}${ovNote}]`,
    }
  })
})

const overriddenSubCatalogNames = computed(() => {
  const list = desiredConfigStore.catalogOverridesStats.overriddenSubCatalogs || []
  return list.length > 0 ? list.map(formatSubCatalogLabel).join('、') : '无'
})

const currentGroupIsNumeric = computed(() => {
  const sample = DEFAULT_SEED_CATALOG.options[selectedGroupKey.value]?.[0]
  return typeof sample?.value === 'number'
})

interface MergedGroupRow {
  value: string | number
  seedLabel: string | null
  effectiveLabel: string
  status: 'seed' | 'renamed' | 'added' | 'disabled'
}

const currentGroupRows = computed<MergedGroupRow[]>(() => {
  const gk = selectedGroupKey.value
  const seeds = DEFAULT_SEED_CATALOG.options[gk] || []
  const overrides = desiredConfigStore.catalogOverrides.options[gk] || []

  const ovByVal = new Map<string, CatalogOptionOverrideEntry>()
  for (const ov of overrides) {
    ovByVal.set(String(ov.value), ov)
  }

  const rows: MergedGroupRow[] = []
  const seen = new Set<string>()

  for (const s of seeds) {
    const vStr = String(s.value)
    seen.add(vStr)
    const ov = ovByVal.get(vStr)
    if (ov?.disabled === true) {
      rows.push({
        value: s.value,
        seedLabel: s.label,
        effectiveLabel: s.label,
        status: 'disabled',
      })
    } else if (ov) {
      rows.push({
        value: s.value,
        seedLabel: s.label,
        effectiveLabel: String(ov.label || s.label),
        status: 'renamed',
      })
    } else {
      rows.push({
        value: s.value,
        seedLabel: s.label,
        effectiveLabel: s.label,
        status: 'seed',
      })
    }
  }

  for (const ov of overrides) {
    const vStr = String(ov.value)
    if (seen.has(vStr)) continue
    seen.add(vStr)
    rows.push({
      value: ov.value,
      seedLabel: null,
      effectiveLabel: String(ov.label || ov.value),
      status: ov.disabled === true ? 'disabled' : 'added',
    })
  }

  const kw = searchKeyword.value.trim().toLowerCase()
  if (!kw) return rows
  return rows.filter(
    (r) =>
      String(r.value).toLowerCase().includes(kw) ||
      r.effectiveLabel.toLowerCase().includes(kw) ||
      (r.seedLabel || '').toLowerCase().includes(kw)
  )
})

function syncRawJsonFromStore() {
  rawJsonText.value = JSON.stringify(desiredConfigStore.catalogOverrides, null, 2)
}

watch(
  () => props.open,
  async (isOpen) => {
    if (isOpen) {
      showRawJsonEditor.value = false
      await loadCatalogOverrides()
      syncRawJsonFromStore()
    }
  }
)

watch(
  () => desiredConfigStore.catalogOverrides,
  () => {
    syncRawJsonFromStore()
  },
  { deep: true }
)

function parseTypedValue(raw: string): string | number | null {
  const trimmed = raw.trim()
  if (!trimmed) return null
  if (currentGroupIsNumeric.value && /^-?\d+$/.test(trimmed)) {
    return Number(trimmed)
  }
  return trimmed
}

async function handleAddOptionOverride() {
  const val = parseTypedValue(newValueInput.value)
  if (val === null) {
    message.warning('请输入有效的实体编号')
    return
  }
  const label = newLabelInput.value.trim() || String(val)
  const ok = await patchCatalogOverridesDocument(
    {
      options: {
        [selectedGroupKey.value]: [{ value: val, label }],
      },
    },
    `已在「${formatHumanCatalogKeyLabel(selectedGroupKey.value)}」新增/更新条目「${label}」`
  )
  if (ok) {
    newValueInput.value = ''
    newLabelInput.value = ''
  }
}

async function handleSaveRowRename(row: MergedGroupRow) {
  const key = `${selectedGroupKey.value}::${row.value}`
  const nextLabel = (renameDrafts[key] ?? row.effectiveLabel).trim()
  if (!nextLabel) {
    message.warning('展示名称不能为空')
    return
  }
  await patchCatalogOverridesDocument(
    {
      options: {
        [selectedGroupKey.value]: [{ value: row.value, label: nextLabel }],
      },
    },
    `已将「${row.value}」重命名为「${nextLabel}」`
  )
  delete renameDrafts[key]
}

async function handleToggleDisableRow(row: MergedGroupRow) {
  const gk = selectedGroupKey.value
  if (row.status === 'disabled') {
    await patchCatalogOverridesDocument(
      {
        options: {
          [gk]: [{ value: row.value, label: row.effectiveLabel }],
        },
      },
      `已恢复词典条目「${row.effectiveLabel}」`
    )
  } else {
    await patchCatalogOverridesDocument(
      {
        options: {
          [gk]: [{ value: row.value, disabled: true }],
        },
      },
      `已停用词典条目「${row.effectiveLabel}」`
    )
  }
}

async function handleRevertRowOverride(row: MergedGroupRow) {
  const gk = selectedGroupKey.value
  const doc = deepClone(desiredConfigStore.catalogOverrides)
  if (Array.isArray(doc.options?.[gk])) {
    doc.options[gk] = doc.options[gk].filter(
      (it: any) => String(it.value) !== String(row.value)
    )
    if (doc.options[gk].length === 0) {
      delete doc.options[gk]
    }
  }
  await saveCatalogOverridesDocument(doc)
}

async function handleAddCityWarCityOverride() {
  const cid = Number(newCityId.value)
  const cname = newCityName.value.trim()
  if (!Number.isInteger(cid) || cid <= 0 || !cname) {
    message.warning('城池 ID 必须为正整数且城池名称不能为空')
    return
  }
  const ok = await patchCatalogOverridesDocument(
    {
      dynamicSubCatalogs: {
        cityWar: {
          maps: [
            {
              id: cityScenarioId.value,
              cities: [{ id: cid, name: cname }],
            },
          ],
        },
      },
    },
    `已向 S${cityScenarioId.value} 赛季城池名录热合并 #${cid}「${cname}」`
  )
  if (ok) {
    newCityId.value = null
    newCityName.value = ''
  }
}

async function handleAddUltraTrialAffixOverride() {
  const gid = Number(newTrialGroupId.value)
  const lid = Number(newTrialLevelId.value)
  const gname = newTrialGroupName.value.trim()
  if (!Number.isInteger(gid) || gid <= 0 || !Number.isInteger(lid) || lid <= 0 || !gname) {
    message.warning('请填写正整数词条组 ID、星级词条 ID 与词条组名称')
    return
  }
  const ok = await patchCatalogOverridesDocument(
    {
      dynamicSubCatalogs: {
        ultraTrial: {
          groups: [
            {
              id: gid,
              name: gname,
              type: '本地扩展词条',
              levels: [
                {
                  id: lid,
                  stars: Math.min(5, Math.max(1, Number(newTrialStars.value || 1))),
                  score: Math.max(0, Number(newTrialScore.value || 0)),
                  effect: newTrialEffect.value.trim() || gname,
                },
              ],
            },
          ],
        },
      },
    },
    `已热合并极限试炼词条组 #${gid}「${gname}」(星级 ID #${lid})`
  )
  if (ok) {
    newTrialEffect.value = ''
  }
}

async function handleSaveRawJson() {
  let parsed: any
  try {
    parsed = JSON.parse(rawJsonText.value)
  } catch (err) {
    message.error(`JSON 语法错误：${err instanceof Error ? err.message : '无法解析'}`)
    return
  }
  await saveCatalogOverridesDocument(parsed)
}

async function handleClearAllOverrides() {
  await saveCatalogOverridesDocument({ options: {}, dynamicSubCatalogs: {} })
}
</script>

<template>
  <a-drawer
    :open="props.open"
    title="本地候选词典扩展管理（保存后即时生效）"
    :width="820"
    @close="emit('update:open', false)"
  >
    <a-spin :spinning="desiredConfigStore.catalogOverridesLoading">
      <a-alert
        type="info"
        show-icon
        style="margin-bottom: 12px"
        message="系统内置的各玩法下拉词典与专用子目录保持只读；本地新增、改名或停用的条目会独立保存并全局即时生效，不影响单角色的 20 版配置修订记录。"
      />

      <div class="cat-stats-bar">
        <span>内置下拉词典组：<b>{{ desiredConfigStore.catalogOverridesStats.optionGroupCount }}</b> 组</span>
        <span>内置专用子目录：<b>{{ desiredConfigStore.catalogOverridesStats.subCatalogCount }}</b> 组</span>
        <span>
          本地覆写条目：<b>{{ desiredConfigStore.catalogOverridesStats.overriddenOptionEntries }}</b> 项
        </span>
        <span>
          已覆写子目录：<b>{{ overriddenSubCatalogNames }}</b>
        </span>
      </div>

      <a-tabs v-model:activeKey="activePane">
        <!-- 页签 1：下拉候选词典可视化管理 -->
        <a-tab-pane key="options" tab="下拉候选词典扩展">
          <div style="display: flex; flex-direction: column; gap: 10px">
            <div style="display: flex; gap: 8px; flex-wrap: wrap">
              <a-select
                v-model:value="selectedGroupKey"
                show-search
                option-filter-prop="label"
                :options="optionGroupSelectList"
                style="flex: 1; min-width: 280px"
              />
              <a-input
                v-model:value="searchKeyword"
                allow-clear
                placeholder="检索当前词典编号或中文名称"
                style="width: 210px"
              />
            </div>

            <div class="add-override-box">
              <strong style="font-size: 13px; color: #263d4b">
                + 新增或覆写「{{ formatHumanCatalogKeyLabel(selectedGroupKey) }}」条目：
              </strong>
              <div style="display: flex; gap: 8px; margin-top: 8px; flex-wrap: wrap">
                <a-input
                  v-model:value="newValueInput"
                  :placeholder="
                    currentGroupIsNumeric
                      ? '条目编号（整数，如 99088）'
                      : '条目编号或原始名称'
                  "
                  style="width: 230px"
                />
                <a-input
                  v-model:value="newLabelInput"
                  placeholder="展示名称（留空默认同编号）"
                  style="flex: 1; min-width: 180px"
                  @press-enter="handleAddOptionOverride"
                />
                <a-button
                  type="primary"
                  :loading="desiredConfigStore.catalogOverridesSaving"
                  @click="handleAddOptionOverride"
                >
                  保存即时生效
                </a-button>
              </div>
            </div>

            <div class="override-rows-list">
              <div
                v-for="row in currentGroupRows"
                :key="String(row.value)"
                class="override-row"
                :class="`st-${row.status}`"
              >
                <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
                  <code class="ov-val">{{ row.value }}</code>
                  <a-tag v-if="row.status === 'seed'" color="default">内置只读</a-tag>
                  <a-tag v-else-if="row.status === 'added'" color="green">本地新增</a-tag>
                  <a-tag v-else-if="row.status === 'renamed'" color="blue">本地改名</a-tag>
                  <a-tag v-else color="red">本地已停用</a-tag>

                  <a-input
                    :value="renameDrafts[`${selectedGroupKey}::${row.value}`] ?? row.effectiveLabel"
                    size="small"
                    style="width: 210px"
                    :disabled="row.status === 'disabled'"
                    @change="
                      (e: any) =>
                        (renameDrafts[`${selectedGroupKey}::${row.value}`] = e.target.value)
                    "
                    @press-enter="handleSaveRowRename(row)"
                  />
                  <span v-if="row.seedLabel && row.status === 'renamed'" class="seed-origin">
                    (原名：{{ row.seedLabel }})
                  </span>
                </div>

                <div style="display: flex; gap: 6px; align-items: center">
                  <a-button
                    v-if="
                      row.status !== 'disabled' &&
                      renameDrafts[`${selectedGroupKey}::${row.value}`] !== undefined &&
                      renameDrafts[`${selectedGroupKey}::${row.value}`] !== row.effectiveLabel
                    "
                    size="small"
                    type="primary"
                    @click="handleSaveRowRename(row)"
                  >
                    保存改名
                  </a-button>
                  <a-button size="small" @click="handleToggleDisableRow(row)">
                    {{ row.status === 'disabled' ? '恢复启用' : '停用' }}
                  </a-button>
                  <a-button
                    v-if="row.status !== 'seed'"
                    size="small"
                    danger
                    @click="handleRevertRowOverride(row)"
                  >
                    撤销覆写
                  </a-button>
                </div>
              </div>
            </div>
          </div>
        </a-tab-pane>

        <!-- 页签 2：专用子目录快捷扩展 -->
        <a-tab-pane key="subcatalogs" tab="城战城池与试炼词条扩展">
          <div style="display: flex; flex-direction: column; gap: 14px">
            <div class="add-override-box">
              <strong>1. 城战赛季地图城池扩展</strong>
              <p style="font-size: 12px; color: #64748b; margin: 4px 0 8px">
                支持向 S1（97 城）或 S2（281 城）按城池编号新增或重命名城池，自动保留地图位置与相邻城池关系。
              </p>
              <div style="display: flex; gap: 8px; flex-wrap: wrap; align-items: center">
                <a-radio-group v-model:value="cityScenarioId" button-style="solid" size="small">
                  <a-radio-button :value="1">S1 疯狂水世界</a-radio-button>
                  <a-radio-button :value="2">S2 黑潮侵袭</a-radio-button>
                </a-radio-group>
                <a-input-number
                  v-model:value="newCityId"
                  :min="1"
                  placeholder="城池编号"
                  style="width: 120px"
                />
                <a-input
                  v-model:value="newCityName"
                  placeholder="城池名称（如：珊瑚前哨）"
                  style="width: 200px"
                />
                <a-button
                  type="primary"
                  :loading="desiredConfigStore.catalogOverridesSaving"
                  @click="handleAddCityWarCityOverride"
                >
                  登记/改名城池
                </a-button>
              </div>
            </div>

            <div class="add-override-box">
              <strong>2. 极限试炼词条组与词条星级扩展</strong>
              <p style="font-size: 12px; color: #64748b; margin: 4px 0 8px">
                内置 31 组词条保持只读；可按词条组编号与词条星级编号追加新词条或新星级分值。
              </p>
              <div style="display: flex; gap: 8px; flex-wrap: wrap; align-items: center">
                <a-input-number
                  v-model:value="newTrialGroupId"
                  :min="1"
                  addon-before="词条组编号"
                  style="width: 148px"
                />
                <a-input
                  v-model:value="newTrialGroupName"
                  placeholder="词条组名称"
                  style="width: 150px"
                />
                <a-input-number
                  v-model:value="newTrialLevelId"
                  :min="1"
                  addon-before="星级编号"
                  style="width: 142px"
                />
                <a-input-number
                  v-model:value="newTrialStars"
                  :min="1"
                  :max="5"
                  addon-after="星"
                  style="width: 96px"
                />
                <a-input-number
                  v-model:value="newTrialScore"
                  :min="0"
                  addon-before="+"
                  addon-after="分"
                  style="width: 112px"
                />
                <a-input
                  v-model:value="newTrialEffect"
                  placeholder="词条效果描述（可选）"
                  style="flex: 1; min-width: 160px"
                />
                <a-button
                  type="primary"
                  :loading="desiredConfigStore.catalogOverridesSaving"
                  @click="handleAddUltraTrialAffixOverride"
                >
                  登记试炼词条
                </a-button>
              </div>
            </div>
          </div>
        </a-tab-pane>
      </a-tabs>

      <!-- 高级原始数据（JSON）默认折叠区，避免普通用户误入代码编辑 -->
      <div class="raw-json-collapse-box">
        <div class="raw-json-collapse-head">
          <div>
            <strong style="font-size: 13px; color: #263d4b">高级原始数据（JSON）</strong>
            <span style="margin-left: 8px; font-size: 12px; color: #64748b">
              常规新增与改名请优先使用上方可视化界面
            </span>
          </div>
          <a-button size="small" @click="showRawJsonEditor = !showRawJsonEditor">
            {{ showRawJsonEditor ? '收起原始数据' : '查看原始数据' }}
          </a-button>
        </div>

        <div v-if="showRawJsonEditor" class="raw-json-editor-body">
          <div style="font-size: 12.5px; color: #497b96">
            直接编辑本地扩展词典原始数据（支持各玩法下拉词典与专用子目录，保存后全局即时生效）：
          </div>
          <a-textarea
            v-model:value="rawJsonText"
            :rows="14"
            class="raw-json-textarea"
            style="font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px"
          />
          <div style="display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap">
            <a-popconfirm
              title="确认清空全部本地词典扩展覆写，恢复为纯净内置词典吗？"
              ok-text="确认清空"
              cancel-text="取消"
              @confirm="handleClearAllOverrides"
            >
              <a-button danger>清空全部本地覆写</a-button>
            </a-popconfirm>
            <div style="display: flex; gap: 8px">
              <a-button @click="syncRawJsonFromStore">重置编辑框</a-button>
              <a-button
                type="primary"
                :loading="desiredConfigStore.catalogOverridesSaving"
                @click="handleSaveRawJson"
              >
                保存原始数据并生效
              </a-button>
            </div>
          </div>
        </div>
      </div>
    </a-spin>
  </a-drawer>
</template>

<style scoped>
.cat-stats-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  padding: 8px 12px;
  background: #edf6fb;
  border: 1px solid #cbe0ef;
  border-radius: 8px;
  font-size: 12.5px;
  color: #263d4b;
  margin-bottom: 10px;
}

.add-override-box {
  background: #f8fbfd;
  border: 1px solid #d5e3ed;
  border-radius: 10px;
  padding: 12px;
}

.override-rows-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 440px;
  overflow-y: auto;
  padding-right: 4px;
}

.override-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  padding: 7px 10px;
  background: #fff;
  border: 1px solid #e1ebf2;
  border-radius: 8px;
}

.override-row.st-added {
  border-color: #86efac;
  background: #f0fdf4;
}

.override-row.st-renamed {
  border-color: #93c5fd;
  background: #eff6ff;
}

.override-row.st-disabled {
  border-color: #fca5a5;
  background: #fef2f2;
  opacity: 0.85;
}

.ov-val {
  background: #f1f5f9;
  padding: 1px 6px;
  border-radius: 4px;
  font-size: 12px;
  color: #1e293b;
}

.seed-origin {
  font-size: 11.5px;
  color: #64748b;
}

.raw-json-collapse-box {
  margin-top: 16px;
  border: 1px dashed #c8dce9;
  border-radius: 10px;
  background: #f8fbfd;
  padding: 10px 12px;
}

.raw-json-collapse-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.raw-json-editor-body {
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px dashed #d5e3ed;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
</style>
