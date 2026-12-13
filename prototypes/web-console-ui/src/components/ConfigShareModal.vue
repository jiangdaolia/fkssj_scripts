<script setup lang="ts">
import { ref, computed } from 'vue'
import { message } from 'ant-design-vue'
import {
  SCHEMA_TABS,
  buildOfflineShareCode,
  buildReadableShareJson,
  previewShareImport,
  type ShareDiffItem,
} from '../state/schemaEngine'
import { consoleStore, currentRole, saveCurrentConfigDraft } from '../state/consoleStore'

const props = defineProps<{
  open: boolean
  configDraft: Record<string, any>
}>()

const emit = defineEmits<{
  (e: 'update:open', val: boolean): void
  (e: 'apply-import', merged: Record<string, any>): void
}>()

const topMode = ref<'share' | 'copy'>('share')
const subTab = ref<'export' | 'import'>('export')
const selectedTabs = ref<string[]>(SCHEMA_TABS.map((t) => t.key))

const generatedToken = ref('')
const generatedJson = ref('')

const importInput = ref('')
const previewDiffs = ref<ShareDiffItem[]>([])
const previewMerged = ref<Record<string, any> | null>(null)
const previewError = ref('')

const copyTargetRoleIds = ref<number[]>([])

const otherRoles = computed(() =>
  consoleStore.roles.filter((r) => r.id !== currentRole.value?.id)
)

function generateShareArtifacts() {
  if (selectedTabs.value.length === 0) {
    message.warning('请至少勾选一个要导出的玩法页签')
    return
  }
  generatedToken.value = buildOfflineShareCode(props.configDraft, selectedTabs.value)
  generatedJson.value = buildReadableShareJson(props.configDraft, selectedTabs.value)
  message.success(`已生成离线紧凑分享码（长度 ${generatedToken.value.length} 字符，永久有效无云端依赖）`)
}

async function copyText(txt: string) {
  try {
    await navigator.clipboard.writeText(txt)
    message.success('已复制到剪贴板')
  } catch {
    message.info('请直接选中文本框内容复制')
  }
}

function runPreview() {
  previewError.value = ''
  previewDiffs.value = []
  previewMerged.value = null
  if (!importInput.value.trim()) {
    previewError.value = '请先粘贴 fkssj1. 离线分享码或 JSON 配置文本'
    return
  }
  try {
    const res = previewShareImport(importInput.value, props.configDraft)
    previewDiffs.value = res.diffs
    previewMerged.value = res.mergedConfig
  } catch (err: any) {
    previewError.value = `解析校验未通过：${err?.message || String(err)}`
  }
}

function confirmImportToDraft() {
  if (!previewMerged.value) return
  emit('apply-import', previewMerged.value)
  message.success(`已将 ${previewDiffs.value.length} 项变更写入当前草稿，确认无误后点击顶栏「保存」落盘`)
  emit('update:open', false)
}

function executeCrossRoleCopy() {
  if (copyTargetRoleIds.value.length === 0) {
    message.warning('请选择至少一个目标角色档案')
    return
  }
  const token = buildOfflineShareCode(props.configDraft, selectedTabs.value)
  let updatedRoles = 0
  for (const tid of copyTargetRoleIds.value) {
    const target = consoleStore.roles.find((r) => r.id === tid)
    if (!target) continue
    const res = previewShareImport(token, target.desiredConfig)
    target.desiredConfig = res.mergedConfig
    target.configRevision += 1
    updatedRoles++
  }
  saveCurrentConfigDraft('copy_from', `跨角色批量同步至 ${updatedRoles} 个本地档案`)
  message.success(`已将所选 ${selectedTabs.value.length} 个页签配置批量 patch 至 ${updatedRoles} 个角色（本机 engine_binding 已物理隔离）`)
  emit('update:open', false)
}
</script>

<template>
  <a-modal
    :open="props.open"
    title="分享 / 导入与跨角色复制（离线自包含契约）"
    :width="660"
    :footer="null"
    @cancel="emit('update:open', false)"
  >
    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 14px">
      <a-button
        :type="topMode === 'share' ? 'primary' : 'default'"
        @click="topMode = 'share'"
      >
        离线配置分享码 / JSON 导入导出
      </a-button>
      <a-button
        :type="topMode === 'copy' ? 'primary' : 'default'"
        @click="topMode = 'copy'"
      >
        同控制台跨角色批量复制
      </a-button>
    </div>

    <template v-if="topMode === 'share'">
      <a-tabs v-model:activeKey="subTab" size="small">
        <a-tab-pane key="export" tab="生成离线分享码 / 导出 JSON">
          <p style="font-size: 13px; color: #497b96; margin-bottom: 8px">
            采用 ADR-0004 <code>fkssj1.</code>（<code>tabs + sparse delta</code>）离线自包含编码，无 24 小时过期限制、零外部服务器依赖：
          </p>
          <div style="margin-bottom: 10px">
            <strong style="display: block; margin-bottom: 6px">分享页签范围：</strong>
            <a-checkbox-group
              v-model:value="selectedTabs"
              :options="SCHEMA_TABS.map((t) => ({ label: t.label, value: t.key }))"
            />
          </div>
          <a-alert
            type="info"
            show-icon
            message="本机执行引擎绑定 (engine_binding) 与线路参数物理隔离在分享范围之外；未勾选页签在导入时保留对方原有配置。"
            style="margin-bottom: 12px"
          />
          <div style="display: flex; gap: 8px; margin-bottom: 10px">
            <a-button type="primary" @click="generateShareArtifacts">生成离线分享码 & JSON</a-button>
            <a-button
              v-if="generatedToken"
              @click="() => { importInput = generatedToken; subTab = 'import'; runPreview(); }"
            >
              送入「导入预览」自测 →
            </a-button>
          </div>

          <div v-if="generatedToken" style="display: flex; flex-direction: column; gap: 8px">
            <div>
              <div style="display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 3px">
                <span>紧凑离线分享码（{{ generatedToken.length }} 字符）：</span>
                <a @click="copyText(generatedToken)">复制分享码</a>
              </div>
              <a-textarea :value="generatedToken" :rows="3" readonly />
            </div>
            <div>
              <div style="display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 3px">
                <span>人类可读 JSON 备份载荷：</span>
                <a @click="copyText(generatedJson)">复制 JSON</a>
              </div>
              <a-textarea :value="generatedJson" :rows="4" readonly />
            </div>
          </div>
        </a-tab-pane>

        <a-tab-pane key="import" tab="粘贴导入与变更差异预览">
          <a-textarea
            v-model:value="importInput"
            :rows="4"
            placeholder="粘贴 fkssj1.xxx 离线分享码，或 { format: 1, project: 'fkssj', ... } JSON 内容"
            style="margin-bottom: 10px"
          />
          <div style="display: flex; gap: 8px; margin-bottom: 10px">
            <a-button type="primary" @click="runPreview">解析并预览字段级 Diff</a-button>
            <a-button
              v-if="previewMerged"
              type="primary"
              ghost
              @click="confirmImportToDraft"
            >
              确认合并至当前表单草稿 ({{ previewDiffs.length }} 项差异)
            </a-button>
          </div>

          <a-alert v-if="previewError" type="error" :message="previewError" show-icon />
          <div v-else-if="previewMerged">
            <a-alert
              v-if="previewDiffs.length === 0"
              type="success"
              show-icon
              message="解析成功：导入内容与当前草稿完全一致（0 项字段差异）。"
            />
            <div v-else style="max-height: 220px; overflow-y: auto; border: 1px solid #d5e3ed; border-radius: 8px; padding: 8px">
              <div
                v-for="d in previewDiffs"
                :key="d.path"
                style="font-size: 12.5px; padding: 4px 0; border-bottom: 1px dashed #e2e8f0"
              >
                <a-tag size="small" color="blue">{{ d.tab }}</a-tag>
                <strong>{{ d.label }}</strong>：
                <code style="color: #b91c1c">{{ JSON.stringify(d.oldValue) }}</code>
                →
                <code style="color: #15803d">{{ JSON.stringify(d.newValue) }}</code>
              </div>
            </div>
          </div>
        </a-tab-pane>
      </a-tabs>
    </template>

    <template v-else>
      <p style="font-size: 13px; color: #497b96">
        将当前角色 <strong>{{ currentRole?.nickname }}</strong> 所选页签的期望配置批量应用（<code>mode: "patch"</code>）至其他本地角色档案：
      </p>
      <div style="margin-bottom: 12px">
        <strong style="display: block; margin-bottom: 6px">1. 选择复制页签：</strong>
        <a-checkbox-group
          v-model:value="selectedTabs"
          :options="SCHEMA_TABS.map((t) => ({ label: t.label, value: t.key }))"
        />
      </div>
      <div style="margin-bottom: 14px">
        <strong style="display: block; margin-bottom: 6px">2. 选择目标本地角色档案：</strong>
        <a-checkbox-group
          v-model:value="copyTargetRoleIds"
          :options="otherRoles.map((r) => ({ label: `${r.nickname} (${r.serverName})`, value: r.id }))"
        />
      </div>
      <a-button type="primary" @click="executeCrossRoleCopy">
        执行跨角色隔离 Patch 同步
      </a-button>
    </template>
  </a-modal>
</template>
