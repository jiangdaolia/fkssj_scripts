import type { HourCellTriState } from '../../types/desiredConfig'
import {
  getHourCellTriState,
  parseHostingTimeMask,
  serializeHostingTimeMask,
  toggleHourInMask,
} from '../schemaEngine'

export interface HostingHourCellModel {
  hour: number
  state: HourCellTriState
  activeMinutes: number
}

export interface HostingSegmentModel {
  text: string
  start: string
  end: string
  crossMidnight: boolean
  minutes: number
}

export interface HostingTimeViewModel {
  valid: boolean
  error?: string
  mask: boolean[]
  activeMinutes: number
  hours: HostingHourCellModel[]
  segments: HostingSegmentModel[]
  isFullDay: boolean
}

export interface HostingTimeMutationResult {
  ok: boolean
  serialized?: string
  activeMinutes?: number
  error?: string
}

const HHMM_RE = /^(\d{2}):(\d{2})$/

function parseHHmmToMinutes(raw: string, allow24: boolean): number | null {
  const m = String(raw ?? '')
    .trim()
    .match(HHMM_RE)
  if (!m) return null
  const hh = Number(m[1])
  const mm = Number(m[2])
  if (allow24 && hh === 24 && mm === 0) return 1440
  if (hh >= 0 && hh <= 23 && mm >= 0 && mm <= 59) return hh * 60 + mm
  return null
}

function formatMinutesHHmm(total: number): string {
  return `${String(Math.floor(total / 60)).padStart(2, '0')}:${String(total % 60).padStart(2, '0')}`
}

export function extractNormalizedSegmentsFromMask(mask: boolean[]): HostingSegmentModel[] {
  const activeCount = mask.reduce((acc, b) => acc + (b ? 1 : 0), 0)
  if (activeCount <= 0) return []
  if (activeCount >= 1440) {
    return [
      {
        text: '00:00-24:00',
        start: '00:00',
        end: '24:00',
        crossMidnight: false,
        minutes: 1440,
      },
    ]
  }

  const ranges: Array<[number, number]> = []
  let i = 0
  while (i < 1440) {
    if (!mask[i]) {
      i++
      continue
    }
    const start = i
    while (i < 1440 && mask[i]) i++
    ranges.push([start, i])
  }

  if (ranges.length >= 2 && ranges[0][0] === 0 && ranges[ranges.length - 1][1] === 1440) {
    const head = ranges.shift()!
    ranges[ranges.length - 1][1] = head[1]
  }

  return ranges.map(([s, e]) => {
    const start = formatMinutesHHmm(s)
    const end = formatMinutesHHmm(e)
    const crossMidnight = e < s
    const minutes = crossMidnight ? 1440 - s + e : e - s
    return {
      text: `${start}-${end}`,
      start,
      end,
      crossMidnight,
      minutes,
    }
  })
}

export function decodeHostingTimeToViewModel(raw: string): HostingTimeViewModel {
  const parsed = parseHostingTimeMask(raw)
  const activeMinutes = parsed.mask.reduce((acc, b) => acc + (b ? 1 : 0), 0)
  const hours: HostingHourCellModel[] = Array.from({ length: 24 }, (_, hour) => {
    let count = 0
    for (let i = hour * 60; i < (hour + 1) * 60; i++) {
      if (parsed.mask[i]) count++
    }
    return {
      hour,
      state: getHourCellTriState(parsed.mask, hour),
      activeMinutes: count,
    }
  })

  return {
    valid: parsed.valid,
    error: parsed.error,
    mask: parsed.mask,
    activeMinutes,
    hours,
    segments: parsed.valid ? extractNormalizedSegmentsFromMask(parsed.mask) : [],
    isFullDay: parsed.valid && activeMinutes === 1440,
  }
}

export function validateAndNormalizeHostingTimeText(raw: string): HostingTimeMutationResult {
  const parsed = parseHostingTimeMask(raw)
  if (!parsed.valid) {
    return {
      ok: false,
      error: parsed.error || '托管时间窗格式无效',
    }
  }
  const serialized = serializeHostingTimeMask(parsed.mask)
  if (serialized === null) {
    return {
      ok: false,
      error: '托管时间窗至少需保留 1 分钟活跃时段，禁止保存 0 分钟全空掩码',
    }
  }
  const activeMinutes = parsed.mask.reduce((acc, b) => acc + (b ? 1 : 0), 0)
  return {
    ok: true,
    serialized,
    activeMinutes,
  }
}

export function toggleHostingHourPreservingMinuteBoundaries(
  currentRaw: string,
  hour: number
): HostingTimeMutationResult {
  if (!Number.isInteger(hour) || hour < 0 || hour > 23) {
    return { ok: false, error: `小时索引越界: ${hour}` }
  }
  const parsed = parseHostingTimeMask(currentRaw)
  const baseMask = parsed.valid ? parsed.mask : Array<boolean>(1440).fill(true)
  const nextMask = toggleHourInMask(baseMask, hour)
  const serialized = serializeHostingTimeMask(nextMask)
  if (serialized === null) {
    return {
      ok: false,
      error: '托管时间窗至少需保留 1 分钟活跃时段，禁止保存 0 分钟全空掩码',
    }
  }
  const activeMinutes = nextMask.reduce((acc, b) => acc + (b ? 1 : 0), 0)
  return {
    ok: true,
    serialized,
    activeMinutes,
  }
}

export function applyMinuteRangeMutation(
  currentRaw: string,
  startHHmm: string,
  endHHmm: string,
  mode: 'add' | 'remove'
): HostingTimeMutationResult {
  const sMin = parseHHmmToMinutes(startHHmm, false)
  const eMin = parseHHmmToMinutes(endHHmm, true)
  if (sMin === null || eMin === null) {
    return { ok: false, error: '起止时刻格式须为 HH:mm（起点 00:00–23:59，终点支持 24:00）' }
  }
  if (sMin === eMin) {
    return { ok: false, error: '时间段起点与终点不可相等' }
  }

  const parsed = parseHostingTimeMask(currentRaw)
  const nextMask = parsed.valid ? [...parsed.mask] : Array<boolean>(1440).fill(true)
  const bitVal = mode === 'add'

  if (sMin < eMin) {
    for (let i = sMin; i < eMin; i++) nextMask[i] = bitVal
  } else {
    for (let i = sMin; i < 1440; i++) nextMask[i] = bitVal
    for (let i = 0; i < eMin; i++) nextMask[i] = bitVal
  }

  const serialized = serializeHostingTimeMask(nextMask)
  if (serialized === null) {
    return {
      ok: false,
      error: '托管时间窗至少需保留 1 分钟活跃时段，禁止保存 0 分钟全空掩码',
    }
  }
  const activeMinutes = nextMask.reduce((acc, b) => acc + (b ? 1 : 0), 0)
  return {
    ok: true,
    serialized,
    activeMinutes,
  }
}
