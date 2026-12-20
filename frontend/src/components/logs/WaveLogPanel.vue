<script setup lang="ts">
import { computed, ref } from 'vue'
import { message } from 'ant-design-vue'
import { normalizeModuleCategory } from '../../engine/logDrawerDomain'
import {
  formatBufferedWavesBannerText,
  formatDurationMs,
  formatInterruptEntryText,
  formatWakeKindLabel,
  formatWaveDiagnosticText,
  formatWaveNextStateHint,
  formatWaveStatusBadge,
  groupWaveByRounds,
  resolveWaveDisplayDurations,
} from '../../engine/waveLogDomain'
import type { WaveLogItem, WaveStreamState } from '../../types/logDrawer'
import WaveIssueCard from './WaveIssueCard.vue'
import WaveTaskCard from './WaveTaskCard.vue'

const props = defineProps<{
  waveStream: WaveStreamState
  selectedCategory: string
  accountId: number | null
  nowMs: number
  loadingInitial: boolean
  loadingOlder: boolean
}>()

const emit = defineEmits<{
  (e: 'clear-category'): void
  (e: 'toggle-issues-only', issuesOnly: boolean): void
  (e: 'flush-buffered'): void
  (e: 'load-older'): void
  (e: 'scroll-top-change', isAtTop: boolean): void
}>()

const containerRef = ref<HTMLElement | null>(null)
const expandedNoopKeys = ref<Record<string, boolean>>({})

const bufferedBannerText = computed(() =>
  formatBufferedWavesBannerText(props.waveStream.bufferedWaves.length)
)

const activeFilterModule = computed<string | null>(() =>
  props.selectedCategory === '全部' ? null : normalizeModuleCategory(props.selectedCategory)
)

const renderedWaves = computed(() => {
  const list = props.waveStream.waves
  return list.map((wave, idx) => {
    const grouped = groupWaveByRounds(wave)
    const durations = resolveWaveDisplayDurations(wave, props.nowMs)
    const statusBadge = formatWaveStatusBadge(wave.status)
    const wakeLabel = formatWakeKindLabel(wave.wakeKind)
    const nextHint = formatWaveNextStateHint(wave)
    const nextWave = idx + 1 < list.length ? list[idx + 1] : null
    const showSessionDividerAfter = Boolean(
      nextWave && wave.epoch && nextWave.epoch && wave.epoch !== nextWave.epoch
    )
    return {
      wave,
      grouped,
      durations,
      statusBadge,
      wakeLabel,
      nextHint,
      showSessionDividerAfter,
    }
  })
})

function formatWaveTime(ts?: number | null): string {
  if (!ts || !Number.isFinite(ts) || ts <= 0) return '--'
  const d = new Date(ts)
  const now = new Date(props.nowMs || Date.now())
  const sameDay =
    d.getFullYear() === now.getFullYear() &&
    d.getMonth() === now.getMonth() &&
    d.getDate() === now.getDate()
  if (sameDay) {
    return d.toLocaleTimeString('zh-CN', { hour12: false })
  }
  const mm = String(d.getMonth() + 1).padStart(2, '0')
  const dd = String(d.getDate()).padStart(2, '0')
  return `${mm}-${dd} ${d.toLocaleTimeString('zh-CN', { hour12: false })}`
}

function isNoopExpanded(key: string): boolean {
  return Boolean(expandedNoopKeys.value[key])
}

function toggleNoopExpanded(key: string): void {
  expandedNoopKeys.value = {
    ...expandedNoopKeys.value,
    [key]: !expandedNoopKeys.value[key],
  }
}

function isModuleHighlighted(modName: string): boolean {
  if (!activeFilterModule.value) return false
  return normalizeModuleCategory(modName) === activeFilterModule.value
}

async function handleCopyDiagnostic(wave: WaveLogItem): Promise<void> {
  const text = formatWaveDiagnosticText(wave)
  const label = wave.wakeKind === 'incident' ? '突发异常' : `第 ${wave.waveNo} 波`
  try {
    if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text)
    } else if (typeof document !== 'undefined') {
      const ta = document.createElement('textarea')
      ta.value = text
      ta.style.position = 'fixed'
      ta.style.opacity = '0'
      document.body.appendChild(ta)
      ta.select()
      document.execCommand('copy')
      document.body.removeChild(ta)
    }
    message.success(`已复制${label}完整诊断摘要`)
  } catch {
    message.error('复制诊断摘要失败，请检查浏览器剪贴板权限')
  }
}

function handleScroll(e: Event): void {
  const el = e.target as HTMLElement | null
  if (!el) return
  const atTop = el.scrollTop <= 24
  emit('scroll-top-change', atTop)
  if (atTop && props.waveStream.bufferedWaves.length > 0) {
    emit('flush-buffered')
  }
  const distanceToBottom = el.scrollHeight - el.scrollTop - el.clientHeight
  if (distanceToBottom < 72 && props.waveStream.hasMore && !props.loadingOlder) {
    emit('load-older')
  }
}

function scrollToTop(): void {
  if (containerRef.value) {
    containerRef.value.scrollTop = 0
  }
}

defineExpose({
  scrollToTop,
})
</script>

<template>
  <aside class="wave-column" aria-label="波次执行日志">
    <div class="wave-head">
      <div class="wave-head-top">
        <div>
          <strong>
            波次执行日志（{{ props.selectedCategory === '全部' ? '全模块' : props.selectedCategory }}）
          </strong>
          <div class="wave-sub">
            近 24h 共 <b>{{ props.waveStream.summary.totalWaves }}</b> 波
            <span v-if="props.waveStream.summary.issueWaves > 0" class="wave-sub-warn">
              · 异常 {{ props.waveStream.summary.issueWaves }} 波
            </span>
            <span v-if="props.waveStream.summary.avgActiveDurationMs > 0">
              · 均耗时 {{ formatDurationMs(props.waveStream.summary.avgActiveDurationMs) }}
            </span>
          </div>
        </div>
        <a-button
          v-if="props.selectedCategory !== '全部'"
          size="small"
          type="link"
          @click="emit('clear-category')"
        >
          清除筛选
        </a-button>
      </div>

      <div class="wave-filter-bar">
        <button
          type="button"
          class="wave-filter-pill"
          :class="{ active: !props.waveStream.issuesOnly }"
          @click="emit('toggle-issues-only', false)"
        >
          全部 ({{ props.waveStream.summary.totalWaves }})
        </button>
        <button
          type="button"
          class="wave-filter-pill"
          :class="{
            active: props.waveStream.issuesOnly,
            'has-issues': props.waveStream.summary.issueWaves > 0,
          }"
          @click="emit('toggle-issues-only', true)"
        >
          仅看有异常 ({{ props.waveStream.summary.issueWaves }})
        </button>
      </div>
    </div>

    <div
      v-if="bufferedBannerText"
      class="new-waves-banner"
      role="button"
      tabindex="0"
      @click="emit('flush-buffered')"
    >
      ↑ {{ bufferedBannerText }}
    </div>

    <div ref="containerRef" class="wave-scroll-list" @scroll="handleScroll">
      <template v-for="item in renderedWaves" :key="item.wave.waveId">
        <article class="wave-card" :class="`tone-${item.statusBadge.tone}`">
          <!-- 波次顶栏：波次编号 + 状态 + 唤醒来源 | 开始时间 + 耗时 + 复制诊断 -->
          <header class="wc-header">
            <div class="wc-head-left">
              <span class="wc-no">
                {{ item.wave.wakeKind === 'incident' ? '突发异常' : `第 ${item.wave.waveNo} 波` }}
              </span>
              <span class="wc-status-pill" :class="`tone-${item.statusBadge.tone}`">
                {{ item.statusBadge.label }}
              </span>
              <span v-if="item.wakeLabel && item.wave.wakeKind !== 'incident'" class="wc-wake-pill">
                {{ item.wakeLabel }}
              </span>
            </div>

            <div class="wc-head-right">
              <span class="wc-time">{{ formatWaveTime(item.wave.startedAt) }}</span>
              <span
                class="wc-dur-pill"
                :title="`实际执行耗时 ${formatDurationMs(item.durations.activeMs)}`"
              >
                {{ item.durations.showWaitSpan ? '执行 ' : '耗时 '
                }}{{ formatDurationMs(item.durations.activeMs) }}
              </span>
              <span
                v-if="item.durations.showWaitSpan"
                class="wc-wait-dur-pill"
                :title="`包含人工退让/暂停等待的总跨度 ${formatDurationMs(item.durations.totalMs)}`"
              >
                含等待 {{ formatDurationMs(item.durations.totalMs) }}
              </span>
              <button
                type="button"
                class="wc-copy-btn"
                title="复制本波完整诊断摘要（含全量物资明细、各任务耗时与异常截图名）"
                @click="handleCopyDiagnostic(item.wave)"
              >
                复制诊断
              </button>
            </div>
          </header>

          <!-- 唤醒/门禁阶段前置退让等待条（发生在第 1 轮开跑前） -->
          <section v-if="item.grouped.preRoundInterrupts.length > 0" class="wc-interrupts-box">
            <div
              v-for="(intr, pIdx) in item.grouped.preRoundInterrupts"
              :key="`${item.wave.waveId}-pre-intr-${pIdx}`"
              class="wc-interrupt-row"
            >
              ↻ 唤醒前 · {{ formatInterruptEntryText(intr) }}
            </div>
          </section>

          <!-- 波次级/单轮置顶异常问题 -->
          <section v-if="item.grouped.unassignedIssues.length > 0" class="wc-issues-box">
            <WaveIssueCard
              v-for="(iss, iIdx) in item.grouped.unassignedIssues"
              :key="`${item.wave.waveId}-iss-${iIdx}`"
              :issue="iss"
              :account-id="props.accountId"
              :highlighted="isModuleHighlighted(iss.module)"
              :task-duration-ms="iss.taskId ? item.grouped.taskDurationById[iss.taskId] : null"
            />
          </section>

          <!-- 统一轮次渲染：单轮保持简洁无外框，多轮自动包一层轮次分段头并在轮间嵌入退让等待条 -->
          <template
            v-for="seg in item.grouped.rounds"
            :key="`${item.wave.waveId}-r-${seg.roundIndex}`"
          >
            <div :class="item.grouped.isMultiRound ? 'wc-round-block' : 'wc-single-round-body'">
              <div v-if="item.grouped.isMultiRound" class="wc-round-head">
                <span class="wc-round-title">第 {{ seg.roundIndex }} 轮</span>
                <span class="wc-round-status">{{ seg.statusLabel }}</span>
                <span v-if="seg.roundDurationMs > 0" class="wc-task-dur">
                  {{ formatDurationMs(seg.roundDurationMs) }}
                </span>
              </div>

              <div v-if="seg.issues.length > 0" class="wc-issues-box">
                <WaveIssueCard
                  v-for="(iss, riIdx) in seg.issues"
                  :key="`${item.wave.waveId}-r${seg.roundIndex}-iss-${riIdx}`"
                  :issue="iss"
                  :account-id="props.accountId"
                  :highlighted="isModuleHighlighted(iss.module)"
                  :task-duration-ms="iss.taskId ? item.grouped.taskDurationById[iss.taskId] : null"
                />
              </div>

              <div v-if="seg.actionTasks.length > 0" class="wc-actions-box">
                <WaveTaskCard
                  v-for="(task, tIdx) in seg.actionTasks"
                  :key="`${item.wave.waveId}-r${seg.roundIndex}-act-${tIdx}`"
                  :task="task"
                  :highlighted="isModuleHighlighted(task.module)"
                />
              </div>

              <div
                v-else-if="
                  item.grouped.isMultiRound && seg.issues.length === 0 && seg.noopTasks.length === 0
                "
                class="wc-no-action-hint"
              >
                {{
                  seg.statusLabel === '执行中'
                    ? '本轮正在执行巡检中…'
                    : '本轮未完成任何任务即中断'
                }}
              </div>

              <div
                v-else-if="
                  !item.grouped.isMultiRound &&
                  item.wave.issues.length === 0 &&
                  item.wave.wakeKind !== 'incident'
                "
                class="wc-no-action-hint"
              >
                {{
                  item.wave.status === 'running'
                    ? '本波正在执行巡检中…'
                    : '本波未触发实质操作（全部检查无事）'
                }}
              </div>

              <!-- 本轮 / 单轮无事检视任务（独立折叠；末轮附带门禁总耗时明细） -->
              <div
                v-if="
                  seg.noopTasks.length > 0 ||
                  (seg.roundIndex === item.grouped.rounds.length &&
                    item.wave.hudGateDurationMs >= 500)
                "
                class="wc-noop-section"
              >
                <button
                  type="button"
                  class="wc-noop-toggle"
                  @click="toggleNoopExpanded(`${item.wave.waveId}-r${seg.roundIndex}`)"
                >
                  <span>
                    {{ isNoopExpanded(`${item.wave.waveId}-r${seg.roundIndex}`) ? '▾' : '▸' }}
                    <template v-if="seg.noopTasks.length > 0">
                      {{ item.grouped.isMultiRound ? '本轮其余' : '其余' }}
                      {{ seg.noopTasks.length }} 项检视无事（共
                      {{ formatDurationMs(seg.noopTotalDurationMs) }}）
                    </template>
                    <template v-else>查看门禁耗时明细</template>
                    <template
                      v-if="
                        seg.roundIndex === item.grouped.rounds.length &&
                        item.wave.hudGateDurationMs >= 500
                      "
                    >
                      · 门禁 {{ formatDurationMs(item.wave.hudGateDurationMs) }}
                    </template>
                  </span>
                </button>

                <div
                  v-if="isNoopExpanded(`${item.wave.waveId}-r${seg.roundIndex}`)"
                  class="wc-noop-list"
                >
                  <div
                    v-if="
                      seg.roundIndex === item.grouped.rounds.length &&
                      item.wave.hudGateDurationMs > 0
                    "
                    class="wc-noop-row hud"
                  >
                    <span class="wc-noop-main">
                      <span class="wc-mod-label">[门禁]</span>
                      <span>干净主界面校验（{{ item.wave.hudGateRuns || 1 }} 次）</span>
                    </span>
                    <span class="wc-task-dur">{{ formatDurationMs(item.wave.hudGateDurationMs) }}</span>
                  </div>

                  <div
                    v-for="(nt, nIdx) in seg.noopTasks"
                    :key="`${item.wave.waveId}-r${seg.roundIndex}-noop-${nIdx}`"
                    class="wc-noop-row"
                    :class="{ highlighted: isModuleHighlighted(nt.module) }"
                  >
                    <div class="wc-noop-main">
                      <span class="wc-mod-label">[{{ nt.module }}]</span>
                      <span class="wc-noop-name">{{ nt.displayName }}</span>
                      <span v-if="nt.summary" class="wc-noop-desc">— {{ nt.summary }}</span>
                    </div>
                    <span class="wc-task-dur">{{ formatDurationMs(nt.durationMs) }}</span>
                  </div>
                </div>
              </div>
            </div>

            <!-- 轮间 / 轮尾退让或暂停中断条 -->
            <section v-if="seg.trailingInterrupts.length > 0" class="wc-interrupts-box">
              <div
                v-for="(intr, rIdx) in seg.trailingInterrupts"
                :key="`${item.wave.waveId}-r${seg.roundIndex}-intr-${rIdx}`"
                class="wc-interrupt-row"
              >
                ↻ {{ formatInterruptEntryText(intr) }}
              </div>
            </section>
          </template>

          <footer v-if="item.nextHint" class="wc-footer">→ {{ item.nextHint }}</footer>
        </article>

        <!-- 跨会话换代轻量分隔线（仅在相邻波次 epoch 变化时展示） -->
        <div v-if="item.showSessionDividerAfter" class="wave-session-divider">
          <span>{{ formatWaveTime(item.wave.startedAt) }} 新会话启动</span>
        </div>
      </template>

      <div v-if="renderedWaves.length === 0 && !props.loadingInitial" class="wave-empty">
        <template v-if="props.waveStream.issuesOnly">
          近 24 小时暂无包含异常的波次记录
        </template>
        <template v-else-if="props.selectedCategory !== '全部'">
          近 24 小时暂无涉及「{{ props.selectedCategory }}」的波次记录
        </template>
        <template v-else>
          暂无波次执行记录（启动托管后将自动按波次记录干了什么、耗时与异常）
        </template>
      </div>

      <div v-if="props.waveStream.hasMore" style="padding-top: 6px">
        <a-button
          size="small"
          type="dashed"
          block
          :loading="props.loadingOlder"
          @click="emit('load-older')"
        >
          向下加载更早波次
        </a-button>
      </div>
    </div>
  </aside>
</template>

<style scoped>
.wave-column {
  position: sticky;
  top: 104px;
  background: var(--ss-card, #fcfeff);
  border: 1px solid var(--ss-border, #d3e3ed);
  border-radius: 14px;
  padding: 12px 13px;
  box-shadow: 0 2px 10px rgba(35, 78, 104, 0.05);
}

.wave-head {
  margin-bottom: 8px;
}

.wave-head-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 8px;
}

.wave-sub {
  font-size: 11.5px;
  color: #6b8192;
  margin-top: 2px;
}

.wave-sub-warn {
  color: #c2410c;
  font-weight: 500;
}

.wave-filter-bar {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-top: 8px;
}

.wave-filter-pill {
  border: 1px solid #d2e2ed;
  background: #f4f9fc;
  color: #36576d;
  border-radius: 999px;
  padding: 2px 10px;
  font-size: 11.5px;
  cursor: pointer;
  transition: all 0.15s ease;
}

.wave-filter-pill:hover {
  background: #e6f2fa;
}

.wave-filter-pill.active {
  background: var(--ss-accent, #287eae);
  border-color: var(--ss-accent, #287eae);
  color: #fff;
  font-weight: 500;
}

.wave-filter-pill.has-issues:not(.active) {
  border-color: #f4c2c2;
  background: #fff5f5;
  color: #b91c1c;
}

.new-waves-banner {
  background: #287eae;
  color: #fff;
  padding: 7px 12px;
  border-radius: 8px;
  font-size: 12.5px;
  font-weight: 500;
  margin-bottom: 8px;
  cursor: pointer;
  text-align: center;
  box-shadow: 0 4px 12px rgba(40, 126, 174, 0.24);
}

.wave-scroll-list {
  max-height: calc(100dvh - 220px);
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding-right: 2px;
}

.wave-session-divider {
  display: flex;
  align-items: center;
  gap: 8px;
  color: #7b93a5;
  font-size: 11px;
  padding: 2px 4px;
}

.wave-session-divider::before,
.wave-session-divider::after {
  content: '';
  flex: 1;
  border-top: 1px dashed #c8dce8;
}

.wave-card {
  background: #f9fcfe;
  border: 1px solid #dce9f2;
  border-left: 3.5px solid #5998be;
  border-radius: 10px;
  padding: 9px 10px;
  font-size: 12px;
  display: flex;
  flex-direction: column;
  gap: 7px;
}

.wave-card.tone-running {
  border-left-color: #2563eb;
  background: #f3f8ff;
}

.wave-card.tone-success {
  border-left-color: #36b37e;
}

.wave-card.tone-info {
  border-left-color: #3b82f6;
}

.wave-card.tone-warning {
  border-left-color: #f59e0b;
}

.wave-card.tone-error {
  border-left-color: #ef4444;
  background: #fffafa;
}

.wave-card.tone-muted {
  border-left-color: #94a3b8;
}

.wc-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}

.wc-head-left,
.wc-head-right {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 5px;
}

.wc-no {
  font-weight: 700;
  color: #1c4b6e;
  font-size: 12.5px;
}

.wc-status-pill {
  font-size: 11px;
  font-weight: 600;
  padding: 1px 6px;
  border-radius: 999px;
}

.wc-status-pill.tone-running {
  background: #dbeafe;
  color: #1d4ed8;
}

.wc-status-pill.tone-success {
  background: #dcfce7;
  color: #166534;
}

.wc-status-pill.tone-info {
  background: #e0f2fe;
  color: #0369a1;
}

.wc-status-pill.tone-warning {
  background: #fef3c7;
  color: #92400e;
}

.wc-status-pill.tone-error {
  background: #fee2e2;
  color: #b91c1c;
}

.wc-status-pill.tone-muted {
  background: #e2e8f0;
  color: #475569;
}

.wc-wake-pill {
  font-size: 10.5px;
  color: #547185;
  background: #edf4f9;
  padding: 1px 6px;
  border-radius: 5px;
}

.wc-time {
  font-size: 11px;
  color: #778d9e;
}

.wc-dur-pill {
  font-size: 11.5px;
  font-weight: 600;
  color: #0e587a;
  background: #e6f4fc;
  border: 1px solid #c3e2f5;
  padding: 1px 7px;
  border-radius: 6px;
}

.wc-wait-dur-pill {
  font-size: 11px;
  color: #92400e;
  background: #fff8eb;
  border: 1px solid #f7dba7;
  padding: 1px 6px;
  border-radius: 6px;
}

.wc-copy-btn {
  border: 1px solid #cfe0ec;
  background: #ffffff;
  color: #3d637d;
  border-radius: 6px;
  padding: 1px 6px;
  font-size: 10.5px;
  cursor: pointer;
}

.wc-copy-btn:hover {
  background: #edf6fc;
  color: #1c4e73;
}

.wc-single-round-body {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.wc-round-block {
  border: 1px solid #dfebf3;
  background: #f5fafe;
  border-radius: 8px;
  padding: 6px 7px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.wc-round-head {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
}

.wc-round-title {
  font-weight: 700;
  color: #214e70;
}

.wc-round-status {
  font-size: 10.5px;
  color: #4a6b82;
  background: #e6f1f8;
  padding: 0 6px;
  border-radius: 999px;
}

.wc-issues-box,
.wc-actions-box {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.wc-interrupts-box {
  background: #fffbeb;
  border: 1px dashed #f3cc7a;
  border-radius: 6px;
  padding: 4px 8px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.wc-interrupt-row {
  font-size: 11.5px;
  color: #8a5607;
}

.wc-mod-label {
  color: #1f567c;
  font-weight: 600;
  font-size: 11.5px;
  flex-shrink: 0;
}

.wc-task-dur {
  font-size: 11px;
  color: #5c7689;
  font-variant-numeric: tabular-nums;
  flex-shrink: 0;
  margin-left: auto;
}

.wc-no-action-hint {
  font-size: 11.5px;
  color: #778d9e;
  padding: 2px 2px;
}

.wc-noop-section {
  border-top: 1px dashed #dce8f0;
  padding-top: 5px;
}

.wc-noop-toggle {
  border: none;
  background: transparent;
  padding: 1px 2px;
  color: #52738a;
  font-size: 11.5px;
  cursor: pointer;
  text-align: left;
  width: 100%;
}

.wc-noop-toggle:hover {
  color: #1f567c;
}

.wc-noop-list {
  margin-top: 4px;
  display: flex;
  flex-direction: column;
  gap: 3px;
  padding-left: 4px;
}

.wc-noop-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 6px;
  font-size: 11.5px;
  color: #5a7284;
  padding: 2px 5px;
  border-radius: 5px;
  background: #f3f8fb;
}

.wc-noop-row.highlighted {
  background: #e6f4fc;
  color: #1c4e73;
}

.wc-noop-main {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px;
  min-width: 0;
}

.wc-noop-name {
  font-weight: 500;
  color: #344f61;
}

.wc-noop-desc {
  color: #6b8192;
}

.wc-footer {
  font-size: 11px;
  color: #6b8192;
  border-top: 1px solid #ebf2f7;
  padding-top: 4px;
}

.wave-empty {
  text-align: center;
  padding: 24px 10px;
  color: #8296a6;
  font-size: 12px;
}

@media (max-width: 1080px) {
  .wave-column {
    position: static;
  }
  .wave-scroll-list {
    max-height: 520px;
  }
}
</style>
