import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import {
  CAPSULE_SHORT_LABELS,
  DEFAULT_LOG_CARD_MODULES,
  DEMAND_SOURCE_LABELS,
  EXCLUDED_LEGACY_CARD_NAMES,
  LOG_CARD_DISPLAY_ALIASES,
  TASK_TO_LOG_CARD,
  deriveAccountCapabilitiesFromModules,
  formatCapabilityBadgeText,
  isZeroDiamondRedlineField,
  resolveTaskLogCard,
} from '../engine/capabilities'
import {
  DEFAULT_SEED_CATALOG,
  migrateAndNormalizeDraftConfig,
} from '../engine/schemaEngine'
import {
  BOOTSTRAP_TASK_IDS,
  DEFAULT_SHARED_DEMAND_SOURCES,
  DEFAULT_TASK_PRIORITY_GROUPS,
  SHARED_DEMAND_SOURCE_TO_GROUP,
  normalizeTaskPrioritiesObject,
  resolveEffectiveTaskPriorityTiers,
  syncDemandPriorityFromTaskPriorities,
  syncTaskPrioritiesFromDemandPriority,
} from '../engine/subEditors/taskPrioritiesDomain'
import type { CapabilityStatus, EngineType } from '../types/console'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const REPO_ROOT = path.resolve(__dirname, '../../..')

interface CapabilityScenarioInput {
  name: string
  engineType: EngineType
  useDefaultRealCaps?: boolean
  useDefaultImplementedPaths?: boolean
  declaredModules?: Record<string, CapabilityStatus>
  implementedConfigPaths?: string[]
}

interface PythonContractInput {
  normalizationCases: Array<{ name: string; raw: Record<string, any> }>
  taskPriorityCanonCases: Array<{ name: string; raw: unknown }>
  syncDpFromTpCases: Array<{
    name: string
    demandPriority: string[]
    taskPriorities: Record<string, string[]>
  }>
  syncTpFromDpCases: Array<{
    name: string
    currentTp: Record<string, string[]>
    nextDp: string[]
    prevDp: string[] | null
  }>
  capabilityScenarios: CapabilityScenarioInput[]
  redlineProbePaths: string[]
  taskCardProbeIds: string[]
}

interface PythonContractOutput {
  staticAssets: {
    defaultLogCardOrder: string[]
    cardShortLabels: Record<string, string>
    logCardDisplayAliases: Record<string, string>
    excludedLegacyCardNames: string[]
    demandSourceLabels: Record<string, string>
    taskToLogCard: Record<string, string>
    deprecatedPathsToDelete: string[]
    registeredTaskIds: string[]
    badgeLabels: Record<CapabilityStatus, string>
    taskCardProbes: Record<string, string | null>
    redlineProbes: Record<string, boolean>
    taskPrioritiesSpec: {
      defaultGroups: Array<{
        id: string
        label: string
        defaultTier: string
        defaultOrder: number
        demandSource: string | null
      }>
      bootstrapTaskIds: string[]
      sourceToGroup: Record<string, string>
      defaultSharedSources: string[]
    }
  }
  normalizationResults: Record<string, Record<string, any>>
  taskPriorityCanonResults: Record<string, { canonical: Record<string, string[]>; effective: Record<string, string[]> }>
  syncDpFromTpResults: Record<string, string[]>
  syncTpFromDpResults: Record<string, Record<string, string[]>>
  capabilityResults: Record<
    string,
    {
      declaredModules: Record<string, CapabilityStatus>
      implementedConfigPaths: string[]
      resolved: Record<string, any>
    }
  >
}

const PYTHON_DRIVER = String.raw`
import json
import sys

from backend.engine.assembly import (
    build_default_module_registry,
    get_default_implemented_config_paths,
    get_default_real_capabilities,
)
from backend.engine.capabilities import (
    DEFAULT_25_CARD_MODULES,
    DEMAND_SOURCE_LABELS,
    EXCLUDED_LEGACY_CARD_NAMES,
    LOG_CARD_DISPLAY_ALIASES,
    LOG_CARD_SHORT_LABELS,
    TASK_TO_LOG_CARD,
    format_capability_badge_label,
    is_zero_diamond_redline_field,
    resolve_account_capabilities,
    resolve_task_log_card,
)
from backend.schema.assets import load_static_asset_bundle
from backend.schema.normalizer import (
    DEPRECATED_PATHS_TO_DELETE,
    normalize_desired_config,
)
from backend.schema.task_priorities import (
    canonicalize_task_priorities,
    load_task_priorities_spec,
    resolve_effective_task_priority_tiers,
    sync_demand_priority_from_task_priorities,
    sync_task_priorities_from_demand_priority,
)

payload = json.loads(sys.stdin.read())
assets = load_static_asset_bundle()
catalog = assets.seed_catalog
tp_spec = load_task_priorities_spec(assets.editors)
registry = build_default_module_registry()
registered_task_ids = sorted(t.task_id for t in registry.all_tasks())
default_real_caps = get_default_real_capabilities()
default_impl_paths = sorted(get_default_implemented_config_paths())

task_card_probes = {}
for tid in list(dict.fromkeys([*registered_task_ids, *payload["taskCardProbeIds"]])):
    task_card_probes[tid] = resolve_task_log_card(tid)

redline_probes = {
    p: is_zero_diamond_redline_field(p) for p in payload["redlineProbePaths"]
}

norm_results = {
    case["name"]: normalize_desired_config(case["raw"], assets, catalog)
    for case in payload["normalizationCases"]
}

tp_canon_results = {}
for case in payload["taskPriorityCanonCases"]:
    tp_canon_results[case["name"]] = {
        "canonical": canonicalize_task_priorities(case["raw"], tp_spec),
        "effective": resolve_effective_task_priority_tiers(case["raw"], tp_spec),
    }

sync_dp_results = {
    case["name"]: sync_demand_priority_from_task_priorities(
        case["demandPriority"], case["taskPriorities"], tp_spec
    )
    for case in payload["syncDpFromTpCases"]
}

sync_tp_results = {
    case["name"]: sync_task_priorities_from_demand_priority(
        case["currentTp"], case["nextDp"], case["prevDp"], tp_spec
    )
    for case in payload["syncTpFromDpCases"]
}

cap_results = {}
for sc in payload["capabilityScenarios"]:
    declared = (
        dict(default_real_caps)
        if sc.get("useDefaultRealCaps")
        else dict(sc.get("declaredModules") or {})
    )
    impl_paths = (
        list(default_impl_paths)
        if sc.get("useDefaultImplementedPaths")
        else list(sc.get("implementedConfigPaths") or [])
    )
    resolved = resolve_account_capabilities(
        assets,
        declared,
        sc["engineType"],
        implemented_config_paths=impl_paths,
    )
    cap_results[sc["name"]] = {
        "declaredModules": declared,
        "implementedConfigPaths": impl_paths,
        "resolved": resolved,
    }

output = {
    "staticAssets": {
        "defaultLogCardOrder": list(DEFAULT_25_CARD_MODULES),
        "cardShortLabels": dict(LOG_CARD_SHORT_LABELS),
        "logCardDisplayAliases": dict(LOG_CARD_DISPLAY_ALIASES),
        "excludedLegacyCardNames": sorted(EXCLUDED_LEGACY_CARD_NAMES),
        "demandSourceLabels": dict(DEMAND_SOURCE_LABELS),
        "taskToLogCard": dict(TASK_TO_LOG_CARD),
        "deprecatedPathsToDelete": list(DEPRECATED_PATHS_TO_DELETE),
        "registeredTaskIds": registered_task_ids,
        "badgeLabels": {
            st: format_capability_badge_label(st)
            for st in ("connected", "partial", "unimplemented", "mock")
        },
        "taskCardProbes": task_card_probes,
        "redlineProbes": redline_probes,
        "taskPrioritiesSpec": {
            "defaultGroups": [
                {
                    "id": g.group_id,
                    "label": g.label,
                    "defaultTier": g.default_tier,
                    "defaultOrder": g.default_order,
                    "demandSource": g.demand_source,
                }
                for g in tp_spec.default_groups
            ],
            "bootstrapTaskIds": sorted(tp_spec.bootstrap_task_ids),
            "sourceToGroup": dict(tp_spec.source_to_group),
            "defaultSharedSources": list(tp_spec.default_shared_sources),
        },
    },
    "normalizationResults": norm_results,
    "taskPriorityCanonResults": tp_canon_results,
    "syncDpFromTpResults": sync_dp_results,
    "syncTpFromDpResults": sync_tp_results,
    "capabilityResults": cap_results,
}
sys.stdout.write(json.dumps(output, ensure_ascii=False))
`

function runPythonContractBatch(input: PythonContractInput): PythonContractOutput {
  const venvPython = path.join(REPO_ROOT, '.venv', 'bin', 'python')
  const useVenv = fs.existsSync(venvPython)
  const cmd = useVenv ? venvPython : 'uv'
  const args = useVenv ? ['-c', PYTHON_DRIVER] : ['run', '--no-sync', 'python', '-c', PYTHON_DRIVER]

  const stdout = execFileSync(cmd, args, {
    cwd: REPO_ROOT,
    input: JSON.stringify(input),
    encoding: 'utf-8',
    maxBuffer: 20 * 1024 * 1024,
  })
  return JSON.parse(stdout) as PythonContractOutput
}

const CONTRACT_INPUT: PythonContractInput = {
  normalizationCases: [
    { name: 'empty_defaults', raw: {} },
    {
      name: 'all_deprecated_and_unknown_root',
      raw: {
        engine_binding: { engineType: 'mock' },
        engineBinding: { engineType: 'wechat_vision' },
        unknownRootJunk: { a: 1 },
        island: {
          factory: {
            rawReserve: 10,
            demandRush: true,
            demandSpeedUpMinStock: 5,
            stockReserve: 20,
          },
          farm: {
            stockReserve: 15,
            demandPlant: true,
          },
        },
        world: {
          treasureLoot: {
            fleets: [
              { helpAlly: true, emptyOnly: true, enabled: true },
              { helpAlly: false, emptyOnly: false },
              { helpAlly: true },
            ],
          },
        },
      },
    },
    {
      name: 'legacy_boolean_modules_and_guild_flatten',
      raw: {
        battle: { stage: true, arena: true },
        world: { chipMine: true, radar: false, resField: true, worldBoss: true, cityWar: false },
        guild: {
          aidMode: 'triple',
          continueHelp: {
            enabled: true,
            method: 'levelDesc',
            items: ['木板'],
            skipCrops: true,
            minStock: 12,
          },
          merchant: { fallbackJoin: true },
        },
      },
    },
    {
      name: 'welfare_lucky_flip_and_pet_and_farm_legacy',
      raw: {
        welfare: {
          luckyFlip: {
            enabled: true,
            buyTickets: 2,
            keepTickets: 1,
            draw: 3,
            prize: 5,
          },
        },
        island: {
          pet: { levelUpTargetLevel: 40 },
          farm: {
            autoPlant: true,
            speedUp: true,
            speedUpThreshold: 30,
          },
          factory: {
            gain: false,
            produce: false,
          },
        },
      },
    },
    {
      name: 'farm_dual_side_mismatch_and_single_side',
      raw: {
        island: {
          farm: {
            harvest: true,
            plantingEnabled: false,
          },
        },
      },
    },
    {
      name: 'aliases_disabled_factories_buildings_resident_appoint',
      raw: {
        island: {
          factory: { disabledFactories: ['选种厂', '选种厂（旧）', '种子厂'] },
          building: { disabledBuildings: ['主城', '伐木场'] },
          resident: { blockedMaterials: ['养颜胶囊', '藻泥胶原面膜', '面包'] },
        },
        hero: {
          appointPriority: ['production', 'training', 'trade', 'farming', 'pet', 'equipment'],
        },
      },
    },
    {
      name: 'world_hours_fleet_guild_names_and_city_war_orders',
      raw: {
        world: {
          treasureLoot: {
            hours: [10, 14, 18],
            fleets: [{ avoidGuild: '太阳岛' }, { avoidGuild: '风栖港' }, { avoidGuild: '天水城' }],
          },
          fleet: {
            chaseKeywords: '目标A,目标B',
            chaseGuilds: ['太阳岛', '铁锈湾', 3],
          },
          pirate: { targetGuilds: ['雄水城', '望水城'] },
          cityWar: {
            fleets: [
              {
                orders: [{ type: 'attack', cityIds: null, excludeCityIds: null, followPlayer: null }],
              },
              {},
              {},
            ],
          },
        },
      },
    },
    {
      name: 'activity_extreme_trial_and_hero_supply_legacy',
      raw: {
        activity: {
          extremeTrial: {
            enabled: true,
            autoChallenge: true,
            retryCount: 2,
            autoClaim: true,
          },
          ultraTrial: {
            manual: {
              difficulty: 1,
              affixIds: [101, 102],
            },
          },
        },
        hero: {
          supply: {
            production: {
              bags: ['WHITE', 'ORANGE'],
              reserves: { BLUE: 5, PURPLE: 3 },
            },
            puzzle: {
              minLevel: 'BLUE_5',
              targetLevel: 'RED_2',
              excludedAttributes: ['attack', 'hp'],
              heroes: [
                {
                  heroId: 'hero_a',
                  attributes: ['intimidation', 'attack', '5'],
                  thresholds: { intimidation: 10, attack: 8, unused: 99 },
                },
              ],
            },
          },
        },
      },
    },
    {
      name: 'empty_demand_priority_and_speedup_pruning',
      raw: {
        island: {
          factory: {
            demandPriority: [],
            demandSpeedUpSources: ['trade', 'guild'],
          },
          farm: {
            demandSpeedUpSources: ['trade'],
          },
        },
      },
    },
    {
      name: 'task_priorities_and_demand_priority_conflict_upper_wins',
      raw: {
        basic: {
          taskPriorities: {
            P0: ['guild.order:recruit', 'island.cargo:berth_1'],
            P1: ['activity.weekOrder:deliver'],
          },
        },
        island: {
          factory: {
            demandPriority: ['trade', 'weekOrder', 'guild', 'resident', 'factory'],
            demandSpeedUpSources: ['trade', 'museum'],
          },
        },
      },
    },
  ],
  taskPriorityCanonCases: [
    { name: 'empty', raw: {} },
    { name: 'only_bootstrap', raw: { P0: ['island.basic:bootstrap', 'island.farm:bootstrap'] } },
    {
      name: 'collapsed_and_cross_tier_dedup',
      raw: {
        P0: [' island.cargo:berth_2 ', 'island.cargo:berth_1', 'island.basic:bootstrap'],
        P1: ['island.cargo', 'guild.order:recruit', 'guild.order:recruit'],
        P2: ['island.factory:produce'],
      },
    },
  ],
  syncDpFromTpCases: [
    {
      name: 'custom_tier_reorders_shared_slots_preserving_unshared',
      demandPriority: ['trade', 'museum', 'guildShip', 'guild', 'resident', 'weekOrder', 'factory'],
      taskPriorities: {
        P0: ['activity.weekOrder:deliver'],
        P1: ['guild.order:recruit', 'island.cargo', 'island.resident:deliver'],
      },
    },
    {
      name: 'empty_demand_priority_stays_empty',
      demandPriority: [],
      taskPriorities: { P0: ['guild.order:recruit'] },
    },
  ],
  syncTpFromDpCases: [
    {
      name: 'default_order_stays_sparse_empty',
      currentTp: {},
      nextDp: ['trade', 'museum', 'guildShip', 'heroRaid', 'guild', 'resident', 'weekOrder', 'building', 'refugee', 'petAdvance', 'petFeed', 'factory'],
      prevDp: null,
    },
    {
      name: 'swap_shared_sources_reorders_slots',
      currentTp: {},
      nextDp: ['weekOrder', 'guild', 'trade', 'resident', 'factory'],
      prevDp: ['trade', 'guild', 'resident', 'weekOrder', 'factory'],
    },
    {
      name: 'remove_source_drops_to_p2_tail',
      currentTp: { P1: ['island.cargo', 'guild.order:recruit', 'island.resident:deliver', 'activity.weekOrder:deliver'] },
      nextDp: ['trade', 'guild', 'factory'],
      prevDp: ['trade', 'guild', 'resident', 'weekOrder', 'factory'],
    },
    {
      name: 'readd_source_restores_neighbor_without_crowding_p2',
      currentTp: {
        P1: ['island.cargo', 'guild.order:recruit'],
        P2: ['island.factory:produce', 'island.resident:deliver', 'activity.weekOrder:deliver'],
      },
      nextDp: ['trade', 'resident', 'guild', 'factory'],
      prevDp: ['trade', 'guild', 'factory'],
    },
    {
      name: 'empty_dp_drops_all_shared_to_p2',
      currentTp: {},
      nextDp: [],
      prevDp: ['trade', 'guild', 'resident', 'weekOrder', 'factory'],
    },
  ],
  capabilityScenarios: [
    {
      name: 'real_default_registry',
      engineType: 'wechat_vision',
      useDefaultRealCaps: true,
      useDefaultImplementedPaths: true,
    },
    {
      name: 'real_partial_modules_and_virtual_switches',
      engineType: 'wechat_vision',
      declaredModules: {
        'island.basic': 'connected',
        'island.factory': 'connected',
        'world.radar': 'connected',
        'guild.order': 'connected',
        'hero.recruit': 'connected',
        'welfare.adShop': 'connected',
      },
      implementedConfigPaths: [
        'basic.hostingTime',
        'island.factory.gain',
        'island.factory.produce',
        'world.radar.enabled',
        'guild.order',
        'hero.recruit.enabled',
        'welfare.adShop.enabled',
      ],
    },
    {
      name: 'real_explicit_empty_paths',
      engineType: 'wechat_vision',
      declaredModules: { 'island.basic': 'connected', 'island.factory': 'connected' },
      implementedConfigPaths: [],
    },
    {
      name: 'real_explicit_card_override',
      engineType: 'wechat_vision',
      declaredModules: {
        世界: 'connected',
        资源: 'partial',
        'island.factory': 'connected',
      },
      implementedConfigPaths: ['island.factory.gain'],
    },
    {
      name: 'mock_engine_default_real_backdrop',
      engineType: 'mock',
      useDefaultRealCaps: true,
      useDefaultImplementedPaths: true,
    },
  ],
  redlineProbePaths: [
    '',
    'island.diamond.enabled',
    'battle.arena.buyTickets',
    'island.factory.demandSpeedUpSources',
    'welfare.shop.diamondBuy',
    'island.factory.gain',
    'island.farm.harvest',
    'hero.recruit.enabled',
  ],
  taskCardProbeIds: [
    '',
    'island.cargo:berth_1',
    'island.cargo:berth_2',
    'island.cargo:berth_3',
    'battle.trial.adSweep:hero',
    'battle.stage.adAfk:claim',
    'world.cityWar:attack',
    'unknown.module:task',
  ],
}

const pyBatch = runPythonContractBatch(CONTRACT_INPUT)

describe('跨栈契约守卫：Python 与 TypeScript 100% 行为一致性 (#373)', () => {
  it('静态能力与编辑器资产常量、全量已注册任务反查、零钻石红线与 GLOSSARY 规范术语 100% 一致', () => {
    const pyAssets = pyBatch.staticAssets

    expect([...DEFAULT_LOG_CARD_MODULES]).toEqual(pyAssets.defaultLogCardOrder)
    expect(DEFAULT_LOG_CARD_MODULES).toHaveLength(25)
    expect(CAPSULE_SHORT_LABELS).toEqual(pyAssets.cardShortLabels)
    expect(LOG_CARD_DISPLAY_ALIASES).toEqual(pyAssets.logCardDisplayAliases)
    expect(Array.from(EXCLUDED_LEGACY_CARD_NAMES).sort()).toEqual(pyAssets.excludedLegacyCardNames)
    expect(DEMAND_SOURCE_LABELS).toEqual(pyAssets.demandSourceLabels)
    expect(TASK_TO_LOG_CARD).toEqual(pyAssets.taskToLogCard)

    // 规范领域术语守卫（GLOSSARY.md）
    expect(DEMAND_SOURCE_LABELS.factory).toBe('生产建筑')
    expect(DEMAND_SOURCE_LABELS.trade).toBe('贸易订单')

    // 全部已注册真实调度任务（含精确与前缀探测）在 Python 与 TS 反查结果 100% 一致且零漏映
    expect(pyAssets.registeredTaskIds.length).toBeGreaterThanOrEqual(40)
    const validCardSet = new Set(DEFAULT_LOG_CARD_MODULES)
    for (const taskId of pyAssets.registeredTaskIds) {
      const tsCard = resolveTaskLogCard(taskId)
      const pyCard = pyAssets.taskCardProbes[taskId]
      expect(tsCard, `已注册任务 ${taskId} 的 TS 反查结果应与 Python 一致`).toBe(pyCard)
      expect(
        tsCard && validCardSet.has(tsCard),
        `已注册任务 ${taskId} 必须映射到 25 类合法日志卡片，实际: ${String(tsCard)}`
      ).toBe(true)
    }

    for (const probeId of CONTRACT_INPUT.taskCardProbeIds) {
      expect(resolveTaskLogCard(probeId), `任务卡片反查探针 ${probeId}`).toBe(
        pyAssets.taskCardProbes[probeId]
      )
    }

    // 零钻石/零付费红线判定 100% 一致
    for (const probePath of CONTRACT_INPUT.redlineProbePaths) {
      expect(isZeroDiamondRedlineField(probePath), `红线路径探针 ${probePath}`).toBe(
        pyAssets.redlineProbes[probePath]
      )
    }

    // 状态徽标文案 100% 一致
    for (const st of ['connected', 'partial', 'unimplemented', 'mock'] as const) {
      expect(formatCapabilityBadgeText(st)).toBe(pyAssets.badgeLabels[st])
    }

    // editors.json basic.taskPriorities 静态元数据 100% 一致
    expect(
      DEFAULT_TASK_PRIORITY_GROUPS.map((g) => ({
        id: g.id,
        label: g.label,
        defaultTier: g.defaultTier,
        defaultOrder: g.defaultOrder,
        demandSource: g.demandSource ?? null,
      }))
    ).toEqual(pyAssets.taskPrioritiesSpec.defaultGroups)
    expect(Array.from(BOOTSTRAP_TASK_IDS).sort()).toEqual(
      pyAssets.taskPrioritiesSpec.bootstrapTaskIds
    )
    expect(SHARED_DEMAND_SOURCE_TO_GROUP).toEqual(pyAssets.taskPrioritiesSpec.sourceToGroup)
    expect(DEFAULT_SHARED_DEMAND_SOURCES).toEqual(pyAssets.taskPrioritiesSpec.defaultSharedSources)
  })

  it('配置归一化、全部 8 条废弃字段清理与跨字段联动在 Python 与 TypeScript 结果 100% 一致', () => {
    for (const testCase of CONTRACT_INPUT.normalizationCases) {
      const tsOut = migrateAndNormalizeDraftConfig(testCase.raw, DEFAULT_SEED_CATALOG)
      const pyOut = pyBatch.normalizationResults[testCase.name]
      expect(tsOut, `归一化契约用例 [${testCase.name}] 存在跨栈漂移`).toEqual(pyOut)
    }
  })

  it('任务优先级规范化、有效档位展开与 demandPriority 双向同步 100% 一致', () => {
    for (const testCase of CONTRACT_INPUT.taskPriorityCanonCases) {
      const pyRes = pyBatch.taskPriorityCanonResults[testCase.name]
      expect(
        normalizeTaskPrioritiesObject(testCase.raw),
        `canonicalize [${testCase.name}]`
      ).toEqual(pyRes.canonical)
      expect(
        resolveEffectiveTaskPriorityTiers(testCase.raw),
        `effectiveTiers [${testCase.name}]`
      ).toEqual(pyRes.effective)
    }

    for (const testCase of CONTRACT_INPUT.syncDpFromTpCases) {
      expect(
        syncDemandPriorityFromTaskPriorities(testCase.demandPriority, testCase.taskPriorities),
        `syncDpFromTp [${testCase.name}]`
      ).toEqual(pyBatch.syncDpFromTpResults[testCase.name])
    }

    for (const testCase of CONTRACT_INPUT.syncTpFromDpCases) {
      expect(
        syncTaskPrioritiesFromDemandPriority(
          testCase.currentTp,
          testCase.nextDp,
          testCase.prevDp
        ),
        `syncTpFromDp [${testCase.name}]`
      ).toEqual(pyBatch.syncTpFromDpResults[testCase.name])
    }
  })

  it('字段/分组/页签/需求源/25类日志卡片能力聚合在 Python 与 TypeScript 结果 100% 一致', () => {
    for (const sc of CONTRACT_INPUT.capabilityScenarios) {
      const pyEntry = pyBatch.capabilityResults[sc.name]
      const tsResolved = deriveAccountCapabilitiesFromModules(
        sc.engineType,
        pyEntry.declaredModules,
        pyEntry.implementedConfigPaths
      )
      expect(tsResolved, `能力聚合契约用例 [${sc.name}] 存在跨栈漂移`).toEqual(pyEntry.resolved)
    }
  })
})
