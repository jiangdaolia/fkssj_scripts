import { describe, expect, it } from 'vitest'
import {
  applyMinuteRangeMutation,
  decodeHostingTimeToViewModel,
  toggleHostingHourPreservingMinuteBoundaries,
  validateAndNormalizeHostingTimeText,
} from '../engine/subEditors/hostingTimeDomain'

describe('子编辑器 1：多段跨午夜托管时间窗 1440 位分钟掩码纯逻辑 (hostingTimeDomain)', () => {
  it('双向编解码跨午夜时段、自动归并首尾 00:00 相接段并将 1440 分钟全天序列化为空字符串', () => {
    const mergedCrossMidnight = validateAndNormalizeHostingTimeText('21:30-24:00,00:00-06:15,06:00-07:00')
    expect(mergedCrossMidnight).toEqual({
      ok: true,
      serialized: '21:30-07:00',
      activeMinutes: 570,
    })

    const fullDay = validateAndNormalizeHostingTimeText('00:00-12:00,12:00-24:00')
    expect(fullDay).toEqual({
      ok: true,
      serialized: '',
      activeMinutes: 1440,
    })

    const vm = decodeHostingTimeToViewModel('08:30-12:15,23:00-01:30')
    expect(vm.valid).toBe(true)
    expect(vm.activeMinutes).toBe(225 + 150)
    expect(vm.segments.map((s) => ({ text: s.text, crossMidnight: s.crossMidnight }))).toEqual([
      { text: '08:30-12:15', crossMidnight: false },
      { text: '23:00-01:30', crossMidnight: true },
    ])
  })

  it('24 小时双行三态判定准确（60m full / 1~59m partial / 0m empty），且点击单格绝不抹平相邻小时分钟边界', () => {
    const vm0 = decodeHostingTimeToViewModel('08:30-12:15')
    const byHour = new Map(vm0.hours.map((h) => [h.hour, h]))

    expect(byHour.get(7)).toEqual({ hour: 7, state: 'empty', activeMinutes: 0 })
    expect(byHour.get(8)).toEqual({ hour: 8, state: 'partial', activeMinutes: 30 })
    expect(byHour.get(9)).toEqual({ hour: 9, state: 'full', activeMinutes: 60 })
    expect(byHour.get(10)).toEqual({ hour: 10, state: 'full', activeMinutes: 60 })
    expect(byHour.get(12)).toEqual({ hour: 12, state: 'partial', activeMinutes: 15 })

    // 点击 10 点（full -> empty），相邻 08:30 与 12:15 的分钟边界 100% 保留
    const step1 = toggleHostingHourPreservingMinuteBoundaries('08:30-12:15', 10)
    expect(step1.ok).toBe(true)
    expect(step1.serialized).toBe('08:30-10:00,11:00-12:15')

    // 点击 8 点（partial -> full），仅补满 08:00-09:00，保留 12:15 边界
    const step2 = toggleHostingHourPreservingMinuteBoundaries(step1.serialized!, 8)
    expect(step2.ok).toBe(true)
    expect(step2.serialized).toBe('08:00-10:00,11:00-12:15')
  })

  it('支持分钟级跨午夜区间增删，且在 0 分钟全空或非法格式时硬拦截报错（绝不静默回退全天）', () => {
    // 仅剩 09:00-10:00 一小时，点击取消 9 点应被硬拦截报错
    const blockedHourClick = toggleHostingHourPreservingMinuteBoundaries('09:00-10:00', 9)
    expect(blockedHourClick.ok).toBe(false)
    expect(blockedHourClick.error).toContain('1 分钟')

    // 通过分钟级区间移除最后剩余的 09:15-09:45 也硬拦截报错
    const blockedRemove = applyMinuteRangeMutation('09:15-09:45', '09:00', '10:00', 'remove')
    expect(blockedRemove.ok).toBe(false)
    expect(blockedRemove.error).toContain('1 分钟')

    // 添加跨午夜分钟段 23:45-00:20 并合并
    const added = applyMinuteRangeMutation('09:15-09:45', '23:45', '00:20', 'add')
    expect(added).toEqual({
      ok: true,
      serialized: '09:15-09:45,23:45-00:20',
      activeMinutes: 30 + 35,
    })

    // 非法输入硬拦截
    expect(validateAndNormalizeHostingTimeText('08:00-08:00').ok).toBe(false)
    expect(validateAndNormalizeHostingTimeText('   ').ok).toBe(false)
    expect(validateAndNormalizeHostingTimeText('25:00-02:00').ok).toBe(false)
  })
})
