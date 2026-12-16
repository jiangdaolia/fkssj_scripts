import type { WorldFleetEntry, WorldRadarData } from '../types/logDrawer'

/** 世界总览缺省/未知字段的统一占位符。 */
export const WORLD_UNKNOWN_TEXT = '--'

function toFiniteNumber(value: unknown): number | null {
  if (value === null || value === undefined || value === '') return null
  const num = typeof value === 'number' ? value : Number(value)
  return Number.isFinite(num) ? num : null
}

/** 舰队耐久：当前与上限均为有效数值时展示 `当前/上限`，否则展示 `--`。 */
export function formatFleetDurability(fleet: Partial<WorldFleetEntry> | null | undefined): string {
  const current = toFiniteNumber(fleet?.durability)
  const max = toFiniteNumber(fleet?.maxDurability)
  if (current === null || max === null) return WORLD_UNKNOWN_TEXT
  return `${current}/${max}`
}

/** 舰队战力：优先展示实测文本，其次原始数值，缺失时展示 `--`。 */
export function formatFleetPower(fleet: Partial<WorldFleetEntry> | null | undefined): string {
  const text = typeof fleet?.powerText === 'string' ? fleet.powerText.trim() : ''
  if (text) return text
  const power = toFiniteNumber(fleet?.power)
  return power === null ? WORLD_UNKNOWN_TEXT : String(power)
}

/** 联盟情报角标：`联盟情报 Lv.X`，情报等级未知时为 `联盟情报 Lv.--`。 */
export function formatRadarLevelBadge(data: WorldRadarData | null | undefined): string {
  const level = toFiniteNumber(data?.level)
  return `联盟情报 Lv.${level === null ? WORLD_UNKNOWN_TEXT : level}`
}

/** 情报等级升级进度：`当前/升级所需`，任一缺失时为 `--`。 */
export function formatRadarLevelProgress(data: WorldRadarData | null | undefined): string {
  const current = toFiniteNumber(data?.levelProgress?.current)
  const max = toFiniteNumber(data?.levelProgress?.max)
  if (current === null || max === null) return WORLD_UNKNOWN_TEXT
  return `${current}/${max}`
}

/** 待领奖图钉数：仅在实测为有效数值时返回，否则返回 null（界面隐藏该项）。 */
export function getRadarClaimableCount(data: WorldRadarData | null | undefined): number | null {
  return toFiniteNumber(data?.claimableCount)
}
