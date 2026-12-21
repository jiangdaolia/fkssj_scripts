"""确定性虚拟时钟模拟执行引擎 MockEngine（Ticket #26）。

以受 (seed, target_timestamp) 驱动的纯确定性步进器 advance_to(now) 实现：
- 运行态由后台 5 秒协程自动推进，测试态支持关闭后台协程手工拨钟零等待毫秒级断言；
- 100% 驱动 25 类默认模块卡片、9 个世界子面板、map 态势点位、4 频道聊天增量、
  roleEntities、ultraTrial.raidId、海商王/联盟商船独立卡片激活及全局游戏兑换码核销；
- 实时响应 basic.hostingTime（Asia/Shanghai）跨午夜进出托管休息（online: true，业务冻结）。
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import re
import time
from datetime import datetime
from typing import Any, Callable, Mapping
from zoneinfo import ZoneInfo

from backend.engine.card_prefs import DEFAULT_25_CARD_MODULES, WORLD_9_SECTION_KEYS
from backend.engine.protocol import CapabilityStatus, EngineSink
from backend.engine.wave_log_tracker import build_mock_wave_kwargs
from backend.schema.assets import StaticAssetBundle, load_static_asset_bundle

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
TICK_STEP_MS = 5_000
MAX_CHAT_MESSAGES = 60

_MOCK_EPOCH_GEN_RE = re.compile(r"^mock-\d+-g(\d+)-")


def _default_clock_ms() -> int:
    return int(time.time() * 1000)


def format_shanghai_datetime(ts_ms: int) -> str:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%Y/%m/%d %H:%M:%S")


def format_shanghai_day(ts_ms: int) -> str:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%Y-%m-%d")


def _parse_hhmm_to_minutes(token: str, *, allow_24: bool = False) -> int | None:
    parts = token.strip().split(":")
    if len(parts) != 2:
        return None
    if not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    hour = int(parts[0])
    minute = int(parts[1])
    if allow_24 and hour == 24 and minute == 0:
        return 1440
    if 0 <= hour <= 23 and 0 <= minute <= 59:
        return hour * 60 + minute
    return None


def is_within_hosting_window(hosting_time: str, now_ms: int) -> bool:
    """按 Asia/Shanghai 判定当前时刻是否落在 basic.hostingTime 托管活跃时间窗内。

    空字符串代表 1440 分钟全天启用；支持多段逗号分隔区间与跨午夜区间（如 20:00-02:00，左闭右开）。
    """
    cleaned = (hosting_time or "").strip()
    if not cleaned:
        return True

    dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
    cur_min = dt.hour * 60 + dt.minute

    valid_segments: list[tuple[int, int]] = []
    for raw_seg in cleaned.split(","):
        seg = raw_seg.strip()
        if not seg or "-" not in seg:
            continue
        left, right = seg.split("-", 1)
        start_min = _parse_hhmm_to_minutes(left, allow_24=False)
        end_min = _parse_hhmm_to_minutes(right, allow_24=True)
        if start_min is None or end_min is None:
            continue
        valid_segments.append((start_min, end_min))

    if not valid_segments:
        return True

    for start_min, end_min in valid_segments:
        if start_min == end_min:
            return True
        if start_min < end_min:
            if start_min <= cur_min < end_min:
                return True
        else:
            if cur_min >= start_min or cur_min < end_min:
                return True
    return False


def _det_u64(seed: int, *parts: Any) -> int:
    raw = ":".join([str(seed), *(str(p) for p in parts)]).encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:8], "big")


def _det_int(seed: int, *parts: Any, low: int = 0, high: int = 100) -> int:
    if high <= low:
        return low
    span = high - low + 1
    return low + (_det_u64(seed, *parts) % span)


def _det_hex(seed: int, *parts: Any, length: int = 8) -> str:
    raw = ":".join([str(seed), *(str(p) for p in parts)]).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:length]


def _is_sea_king_enabled(desired_config: Mapping[str, Any]) -> bool:
    world_trade = desired_config.get("world", {}).get("trade", {})
    if isinstance(world_trade, Mapping) and bool(world_trade.get("enabled")):
        return True
    act_sea = desired_config.get("activity", {}).get("seaKing", {})
    if isinstance(act_sea, Mapping) and bool(act_sea.get("enabled")):
        return True
    return False


def _is_guild_ship_enabled(desired_config: Mapping[str, Any]) -> bool:
    merchant = desired_config.get("guild", {}).get("merchant", {})
    if isinstance(merchant, Mapping) and bool(merchant.get("enabled")):
        return True
    legacy_ship = desired_config.get("guild", {}).get("guildShip", {})
    if isinstance(legacy_ship, Mapping) and bool(legacy_ship.get("enabled")):
        return True
    return False


class MockEngine:
    """受 (seed, target_timestamp) 驱动的纯确定性虚拟时钟模拟执行引擎。"""

    def __init__(
        self,
        sink: EngineSink,
        *,
        assets: StaticAssetBundle | None = None,
        seed: int = 20260420,
        clock: Callable[[], int] | None = None,
        enable_background_loop: bool = False,
        tick_interval_seconds: float = 5.0,
    ) -> None:
        self._sink = sink
        self._assets = assets or load_static_asset_bundle()
        self._seed = int(seed)
        self._clock = clock or _default_clock_ms
        self._enable_background_loop = bool(enable_background_loop)
        self._tick_interval_seconds = max(0.05, float(tick_interval_seconds))
        self._sessions: dict[int, dict[str, Any]] = {}
        self._bg_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

        sub = self._assets.seed_catalog.get("dynamicSubCatalogs", {})
        fe = sub.get("formationAndEntities", {})
        self._seed_presets: list[dict[str, Any]] = copy.deepcopy(fe.get("presets", []))
        self._seed_heroes: list[dict[str, Any]] = copy.deepcopy(fe.get("heroes", []))
        self._seed_pets: list[dict[str, Any]] = copy.deepcopy(fe.get("pets", []))
        stages = sub.get("ultraTrial", {}).get("stages", [])
        self._ultra_raid_ids: list[int] = [
            int(s["raidId"]) for s in stages if isinstance(s, Mapping) and "raidId" in s
        ] or [1001]

        s1_cities_raw = self._assets.world_map_scenario_1.get("data", {}).get("cities", [])
        self._s1_cities: list[dict[str, Any]] = copy.deepcopy(s1_cities_raw[:16])
        city_war_maps = sub.get("cityWar", {}).get("maps", [])
        s2_cities_raw = next(
            (m.get("cities", []) for m in city_war_maps if m.get("id") == 2), []
        )
        self._s2_cities: list[dict[str, Any]] = copy.deepcopy(s2_cities_raw[:16])

    @property
    def seed(self) -> int:
        return self._seed

    def get_capabilities(self) -> Mapping[str, CapabilityStatus]:
        return {name: "mock" for name in DEFAULT_25_CARD_MODULES}

    def get_implemented_config_paths(self) -> frozenset[str]:
        return frozenset()

    async def start_background_loop(self) -> None:
        if not self._enable_background_loop or self._bg_task is not None:
            return
        self._bg_task = asyncio.create_task(self._background_tick_runner(), name="mock-engine-5s")

    async def stop_background_loop(self) -> None:
        task = self._bg_task
        self._bg_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _background_tick_runner(self) -> None:
        while True:
            await asyncio.sleep(self._tick_interval_seconds)
            try:
                await self.advance_to(self._clock())
            except asyncio.CancelledError:
                raise
            except Exception:
                # 守护循环容错，避免单次异常终止整个后台时钟
                continue

    def _next_deterministic_epoch(self, account_id: int, now_ms: int) -> str:
        max_gen = 0
        prev_snap = self._sink.store.get_runtime_snapshot(account_id)
        if prev_snap and prev_snap.get("epoch"):
            m = _MOCK_EPOCH_GEN_RE.match(str(prev_snap["epoch"]))
            if m:
                max_gen = max(max_gen, int(m.group(1)))
        hist = self._sink.store.query_evt_history(account_id, limit=50)
        if hist:
            for ev in hist.get("events", []):
                m = _MOCK_EPOCH_GEN_RE.match(str(ev.get("epoch", "")))
                if m:
                    max_gen = max(max_gen, int(m.group(1)))
        gen = max_gen + 1
        digest = _det_hex(self._seed, "epoch", account_id, gen, now_ms, length=8)
        return f"mock-{account_id}-g{gen}-{now_ms}-{digest}"

    def _build_role_entities(
        self, account_id: int, sim_ts_ms: int
    ) -> dict[str, Any]:
        slot = sim_ts_ms // TICK_STEP_MS
        hero_slice = self._seed_heroes[:12] if self._seed_heroes else [
            {"heroId": "蜜雪", "name": "蜜雪儿"},
            {"heroId": "雷神", "name": "雷霆战警"},
            {"heroId": "珊瑚", "name": "珊瑚祭司"},
            {"heroId": "铁锚", "name": "铁锚船长"},
            {"heroId": "幽灵", "name": "深海幽影"},
        ]
        careers = ("突击", "重装", "火力", "支援", "控制")
        heroes: list[dict[str, Any]] = []
        for idx, h in enumerate(hero_slice):
            hid = str(h.get("heroId") or h.get("id") or f"hero_{idx + 1}")
            hname = str(h.get("name") or hid)
            lv = 60 + _det_int(self._seed, "hero-lv", account_id, idx, low=0, high=40) + (slot % 3 == 0 and idx == 0)
            star = _det_int(self._seed, "hero-star", account_id, idx, low=3, high=5)
            pwr = 120_000 + idx * 9_500 + _det_int(self._seed, "hero-pwr", account_id, idx, low=1000, high=8000)
            heroes.append(
                {
                    "id": hid,
                    "heroId": hid,
                    "name": hname,
                    "level": int(lv),
                    "star": star,
                    "career": (idx % 5) + 1,
                    "careerName": careers[idx % len(careers)],
                    "power": pwr,
                    "powerText": f"{pwr / 10000:.1f}万",
                    "priority": idx + 1,
                    "selected": idx < 5,
                    "skillLevels": [5, 4, 4, 3],
                    "exclusive": {"level": 10 + (idx % 10), "star": min(5, star)},
                }
            )

        pet_slice = self._seed_pets if self._seed_pets else [
            {"uid": "pet_seed_1", "petId": "蓝宠物3", "name": "机械章鱼"},
            {"uid": "pet_seed_2", "petId": "紫宠物1", "name": "深渊巨鲸"},
        ]
        pets: list[dict[str, Any]] = []
        for idx, p in enumerate(pet_slice):
            uid = str(p.get("uid") or f"pet_{account_id}_{idx + 1}")
            pname = str(p.get("name") or f"海兽{idx + 1}")
            pets.append(
                {
                    "uid": uid,
                    "petId": str(p.get("petId") or pname),
                    "species": pname,
                    "name": pname,
                    "level": 35 + idx * 5,
                    "star": 4,
                }
            )

        presets = copy.deepcopy(self._seed_presets) if self._seed_presets else [
            {
                "id": i,
                "name": f"阵型预设{i}",
                "slots": [
                    {"index": s, "pos": {"x": s, "y": (s % 5) + 1}} for s in range(1, 6)
                ],
            }
            for i in range(1, 7)
        ]
        first_preset = presets[0]
        team_positions = []
        for s_idx, slot_def in enumerate(first_preset.get("slots", [])[:5]):
            if s_idx >= len(heroes):
                break
            team_positions.append(
                {
                    "slot": int(slot_def.get("index", s_idx + 1)),
                    "heroId": heroes[s_idx]["heroId"],
                    "heroName": heroes[s_idx]["name"],
                    "pos": copy.deepcopy(slot_def.get("pos", {"x": s_idx, "y": 1})),
                }
            )

        current_teams = [
            {
                "id": "current-team-1",
                "name": "第一主力舰队",
                "formation": {
                    "presetId": int(first_preset.get("id", 1)),
                    "petUid": pets[0]["uid"] if pets else "0",
                    "heroPositions": team_positions,
                },
            },
            {
                "id": "current-team-2",
                "name": "远征护航编队",
                "formation": {
                    "presetId": int(presets[min(1, len(presets) - 1)].get("id", 2)),
                    "petUid": pets[min(1, len(pets) - 1)]["uid"] if pets else "0",
                    "heroPositions": team_positions[:4],
                },
            },
        ]

        return {
            "maxHeroes": 5,
            "presets": presets,
            "heroes": heroes,
            "pets": pets,
            "currentTeams": current_teams,
        }

    def _build_initial_chat_state(
        self, account_id: int, epoch: str, nickname: str, now_ms: int
    ) -> dict[str, Any]:
        peers = [
            {"id": "peer_captain", "nickname": "铁锚副盟主"},
            {"id": "peer_merchant", "nickname": "港湾物资官"},
        ]
        base_msgs = [
            {
                "id": f"{epoch}-chat-1",
                "channel": "system",
                "peerId": "",
                "text": f"欢迎舰长「{nickname}」进入海域自动化托管监控频道。",
                "timestamp": now_ms - 3000,
                "sender": {"playerId": "sys_0", "nickname": "系统播报"},
                "msgSeq": 1,
            },
            {
                "id": f"{epoch}-chat-2",
                "channel": "world",
                "peerId": "",
                "text": "S1 中央海域 5 级硅矿即将刷新，各盟舰队注意航线规避！",
                "timestamp": now_ms - 2000,
                "sender": {"playerId": "p_108", "nickname": "浪迹天涯"},
                "msgSeq": 2,
            },
            {
                "id": f"{epoch}-chat-3",
                "channel": "guild",
                "peerId": "",
                "text": "今日推荐募兵城市【珊瑚港】已标记，大家优先提交铁板和小麦。",
                "timestamp": now_ms - 1000,
                "sender": {"playerId": "p_201", "nickname": "铁锚副盟主"},
                "msgSeq": 3,
            },
            {
                "id": f"{epoch}-chat-4",
                "channel": "private",
                "peerId": "peer_captain",
                "text": "晚间 20:00 城战集结记得留足第三舰队汽油储备。",
                "timestamp": now_ms,
                "sender": {"playerId": "p_201", "nickname": "铁锚副盟主"},
                "msgSeq": 4,
            },
        ]
        return {
            "epoch": epoch,
            "chatSeq": 4,
            "cursor": f"chat:{epoch}:4",
            "messages": base_msgs,
            "order": [m["id"] for m in base_msgs],
            "peers": peers,
            "loaded": {"world": True, "system": True, "private": True, "guild": True},
        }

    @staticmethod
    def _finalize_chat_state_copy(chat_state: Mapping[str, Any], *, epoch: str) -> dict[str, Any]:
        msgs = list(chat_state.get("messages", []))
        if len(msgs) > MAX_CHAT_MESSAGES:
            msgs = msgs[-MAX_CHAT_MESSAGES:]
        seq = int(chat_state.get("chatSeq", 0))
        return {
            "epoch": epoch,
            "chatSeq": seq,
            "cursor": f"chat:{epoch}:{seq}",
            "messages": msgs,
            "order": [str(m["id"]) for m in msgs],
            "peers": list(chat_state.get("peers", [])),
            "loaded": dict(
                chat_state.get(
                    "loaded",
                    {"world": True, "system": True, "private": True, "guild": True},
                )
            ),
        }

    def _append_deterministic_chat_message_inplace(
        self,
        chat_state: dict[str, Any],
        *,
        account_id: int,
        epoch: str,
        step_ts_ms: int,
    ) -> None:
        next_seq = int(chat_state.get("chatSeq", 0)) + 1
        slot = step_ts_ms // TICK_STEP_MS
        channels = ("world", "guild", "private", "system")
        ch = channels[_det_int(self._seed, "chat-ch", account_id, slot, low=0, high=3)]

        templates = {
            "world": (
                ("p_302", "深海猎手", "东北浅滩发现紫色搁浅货轮，还有 1 个协防位置！"),
                ("p_415", "风暴领航员", "有人换橡胶和压电陶瓷吗？港口差两箱满船。"),
            ),
            "guild": (
                ("p_201", "铁锚副盟主", "联盟情报紫色救援任务已共享，战力够的兄弟顺手接一下。"),
                ("p_209", "沧澜后勤官", "商船护航已发船，预计 18 分钟后抵达铁锈湾。"),
            ),
            "private": (
                ("p_201", "铁锚副盟主", "收到，你的主力编队战力已经同步到联盟驻防表了。"),
                ("p_288", "港湾物资官", "多谢支援建筑加速互助！"),
            ),
            "system": (
                ("sys_0", "系统播报", "全服通报：【沧澜同盟】成功击败 8 级深渊海怪！"),
                ("sys_0", "系统播报", "海域气象更新：贸易航线顺风加成 +5% 持续中。"),
            ),
        }
        pool = templates[ch]
        pid, sender_name, text = pool[
            _det_int(self._seed, "chat-tpl", account_id, slot, low=0, high=len(pool) - 1)
        ]
        peer_id = ""
        if ch == "private":
            peer_id = "peer_captain" if pid == "p_201" else "peer_merchant"

        msg_id = f"{epoch}-chat-{next_seq}"
        new_msg = {
            "id": msg_id,
            "channel": ch,
            "peerId": peer_id,
            "text": f"{text} (#{slot % 1000})",
            "timestamp": step_ts_ms,
            "sender": {"playerId": pid, "nickname": sender_name},
            "msgSeq": next_seq,
        }
        messages: list[dict[str, Any]] = chat_state["messages"]
        messages.append(new_msg)
        if len(messages) > MAX_CHAT_MESSAGES * 2:
            del messages[:-MAX_CHAT_MESSAGES]
        chat_state["epoch"] = epoch
        chat_state["chatSeq"] = next_seq
        chat_state["cursor"] = f"chat:{epoch}:{next_seq}"

    def _append_deterministic_chat_message(
        self,
        chat_state: dict[str, Any],
        *,
        account_id: int,
        epoch: str,
        step_ts_ms: int,
    ) -> dict[str, Any]:
        work = self._finalize_chat_state_copy(chat_state, epoch=epoch)
        self._append_deterministic_chat_message_inplace(
            work,
            account_id=account_id,
            epoch=epoch,
            step_ts_ms=step_ts_ms,
        )
        return self._finalize_chat_state_copy(work, epoch=epoch)

    def _build_role_card(
        self,
        account_id: int,
        *,
        server_name: str,
        run_status: str,
        sim_ts_ms: int,
        wall_ts_ms: int,
    ) -> dict[str, Any]:
        slot = sim_ts_ms // TICK_STEP_MS
        tick_gain = max(0, (slot % 1000))
        level = 32 + (account_id % 18)
        base_power_tenth = 1280 + account_id * 95 + (tick_gain % 30)
        diamonds = 3200 + account_id * 240 + (tick_gain % 50) * 10
        gold_tenth = 460 + account_id * 35 + (tick_gain % 40)
        arena_rank = max(1, 38 - (tick_gain % 7) + (account_id % 9))
        league_score = 2320 + (tick_gain % 15) * 12

        return {
            "level": level,
            "powerText": f"{base_power_tenth / 10:.1f}万",
            "diamondText": f"{diamonds}",
            "goldText": f"{gold_tenth / 10:.1f}万",
            "guildName": "沧澜同盟",
            "arenaRank": arena_rank,
            "leagueRankText": str(45 + (account_id % 15)),
            "leagueScoreText": str(league_score),
            "leagueDanText": "大师II",
            "cargoRemainingText": f"剩余 {2 - (tick_gain % 2)}/3",
            "worldBossText": "今日已挑战" if (tick_gain % 3 != 0) else "待挑战",
            "guildAidTimes": 12 + (tick_gain % 8),
            "guildOrderTimes": 3 + (tick_gain % 4),
            "season": server_name or "S1",
            "seasonRemainingText": (
                "手动暂停中"
                if run_status == "paused"
                else ("托管休息待命中" if run_status == "resting" else "模拟托管运行中")
            ),
            "chipMineText": "5级硅矿采集中（当前为模拟数据）",
            "updatedAtText": format_shanghai_datetime(wall_ts_ms),
        }

    def _build_world_projection(
        self,
        account_id: int,
        desired_config: Mapping[str, Any],
        role_entities: Mapping[str, Any],
        sim_ts_ms: int,
    ) -> dict[str, Any]:
        server_sec = sim_ts_ms // 1000
        slot = sim_ts_ms // TICK_STEP_MS
        city_war_cfg = desired_config.get("world", {}).get("cityWar", {})
        scenario_id = 2 if city_war_cfg.get("mapScenarioId") == 2 else 1
        city_pool = self._s2_cities if scenario_id == 2 and self._s2_cities else self._s1_cities

        guild_names = ("中立守军", "沧澜同盟", "深渊海盗团", "风暴联邦")
        map_cities: list[dict[str, Any]] = []
        for idx, c in enumerate(city_pool[:12]):
            cid = int(c.get("id", idx + 1))
            pos = c.get("position") or {"x": 80 + idx * 8, "y": 200 + idx * 12}
            owner_idx = 1 if idx < 5 else (idx % 4)
            battling = idx == 5
            map_cities.append(
                {
                    "id": cid,
                    "cityId": cid,
                    "cityName": str(c.get("name") or f"海港城#{cid}"),
                    "name": str(c.get("name") or f"海港城#{cid}"),
                    "position": {"x": int(pos.get("x", 100)), "y": int(pos.get("y", 200))},
                    "ownerGuildIndex": owner_idx,
                    "ownerGuildName": guild_names[owner_idx],
                    "battling": battling,
                    "attackTotal": 6 if battling else 0,
                    "defenceTotal": 8 if battling else 4,
                    "defendersKnown": True,
                    "defendersUpdatedAt": server_sec,
                    "task": "推荐募兵" if idx == 0 else ("交战集结" if battling else "驻防警戒"),
                }
            )

        home_pos = {"x": 118, "y": 316}
        target_pos = (
            map_cities[0]["position"] if map_cities else {"x": 142, "y": 338}
        )
        march_total_sec = 200
        elapsed_sec = (((slot * 5) + account_id * 35) % 180) + 10
        remain_sec = march_total_sec - elapsed_sec
        start_at_sec = server_sec - elapsed_sec
        end_at_sec = start_at_sec + march_total_sec
        progress = elapsed_sec / march_total_sec
        cur_x = int(home_pos["x"] + (target_pos["x"] - home_pos["x"]) * progress)
        cur_y = int(home_pos["y"] + (target_pos["y"] - home_pos["y"]) * progress)

        map_fleets = [
            {
                "id": f"fleet_{account_id}_1",
                "index": 1,
                "name": "第一主力舰队",
                "nickname": "当前角色",
                "mine": True,
                "guildIndex": 1,
                "guildName": "沧澜同盟",
                "power": 645_000,
                "durability": 96,
                "maxDura": 100,
                "position": {"x": cur_x, "y": cur_y},
                "status": "marching",
                "task": f"前往 {map_cities[0]['name'] if map_cities else '珊瑚港'} 驻防",
                "route": {
                    "startAt": start_at_sec,
                    "endAt": end_at_sec,
                    "from": home_pos,
                    "to": target_pos,
                    "progress": progress,
                    "remainingSeconds": remain_sec,
                    "awaitingConfirmation": False,
                },
            },
            {
                "id": f"fleet_{account_id}_2",
                "index": 2,
                "name": "第二采集舰队",
                "nickname": "当前角色",
                "mine": True,
                "guildIndex": 1,
                "guildName": "沧澜同盟",
                "power": 512_000,
                "durability": 100,
                "maxDura": 100,
                "position": {"x": home_pos["x"] + 12, "y": home_pos["y"] - 10},
                "status": "mining",
                "task": "5级硅矿采集中",
                "route": None,
            },
            {
                "id": f"fleet_{account_id}_3",
                "index": 3,
                "name": "第三机动舰队",
                "nickname": "当前角色",
                "mine": True,
                "guildIndex": 1,
                "guildName": "沧澜同盟",
                "power": 478_000,
                "durability": 88,
                "maxDura": 100,
                "position": home_pos,
                "status": "idle",
                "task": "基地港湾待命",
                "route": None,
            },
        ]

        sections_meta = [
            {"key": key, "eventTitle": label, "eventModule": "世界"}
            for key, label in WORLD_9_SECTION_KEYS
        ]

        world_payload: dict[str, Any] = {
            "schemaVersion": 1,
            "serverTime": server_sec,
            "updatedAt": sim_ts_ms,
            "season": {
                "known": True,
                "displayName": "S2 黑潮侵袭" if scenario_id == 2 else "S1 疯狂水世界",
                "number": scenario_id,
                "endAt": server_sec + 14 * 86400,
                "remainingSeconds": 14 * 86400,
            },
            "resources": {
                "known": True,
                "data": {
                    "techPoint": 4820 + (slot % 40) * 15,
                    "seed": 146_500 + (slot % 60) * 120,
                    "gasoline": 318_000 - (slot % 30) * 200,
                },
            },
            "sections": sections_meta,
            "map": {
                "visible": True,
                "scenarioId": scenario_id,
                "ownGuildIndex": 1,
                "serverTime": server_sec,
                "summary": {"reward": "占领 5 座盟城 · 绿洲原种 +1200/h"},
                "home": {"position": home_pos},
                "cities": map_cities,
                "fleets": map_fleets,
                "layers": {
                    "mine": {"known": True, "items": [{"id": "m1", "position": {"x": 124, "y": 308}, "label": "铁矿点"}]},
                    "chipMine": {"known": True, "items": [{"id": "cm1", "position": {"x": 130, "y": 306}, "label": "5级硅矿"}]},
                    "cargo": {"known": True, "items": [{"id": "cg1", "position": {"x": 136, "y": 324}, "label": "史诗搁浅货轮"}]},
                    "pirate": {"known": True, "items": [{"id": "pr1", "position": {"x": 112, "y": 330}, "label": "18级精英海盗"}]},
                    "boss": {"known": True, "items": [{"id": "bs1", "position": {"x": 120, "y": 280}, "label": "深渊利维坦"}]},
                    "radar": {"known": True, "items": [{"id": "rd1", "position": {"x": 128, "y": 318}, "label": "紫色救援情报"}]},
                    "resField": {"known": True, "items": [{"id": "rf1", "position": {"x": 116, "y": 312}, "label": "6级绿洲原种田"}]},
                    "trade": {
                        "known": True,
                        "items": [],
                        "routes": [{"from": home_pos, "to": target_pos}],
                    },
                },
            },
            "fleet": {
                "known": True,
                "config": {"autoRepair": True},
                "data": {
                    "current": [
                        {
                            "id": f["id"],
                            "name": f["name"],
                            "power": f["power"],
                            "powerText": f"{f['power'] / 10000:.1f}万",
                            "durability": f["durability"],
                            "maxDurability": f["maxDura"],
                            "state": f["status"],
                            "movement": f["task"],
                        }
                        for f in map_fleets
                    ],
                    "previous": [],
                },
            },
            "reports": {
                "known": True,
                "config": {"autoClaim": True},
                "data": {
                    "total": 6,
                    "unclaimedMeritText": f"{360 + (slot % 10) * 40} 功勋待领",
                    "unclaimedMerit": 360 + (slot % 10) * 40,
                    "meritSync": {
                        "complete": True,
                        "refreshing": False,
                        "value": 360 + (slot % 10) * 40,
                        "loaded": 6,
                        "total": 6,
                    },
                    "items": [
                        {
                            "id": f"rep_{slot}_1",
                            "title": "珊瑚港协防胜利 · 击退敌方先锋舰队",
                            "createdAt": sim_ts_ms - 60_000,
                            "claimed": False,
                            "merit": 180,
                        },
                        {
                            "id": f"rep_{slot}_2",
                            "title": "6级绿洲占领成功 · 原种产量提升",
                            "createdAt": sim_ts_ms - 240_000,
                            "claimed": True,
                            "merit": 120,
                        },
                    ],
                },
            },
            "cargo": {
                "known": True,
                "config": {"enabled": True},
                "data": {
                    "todayClaimed": 1 + (slot % 2),
                    "dailyLimit": 3,
                    "nextRefreshAt": sim_ts_ms + 900_000,
                    "availableByQuality": {"purple": 2, "orange": 1},
                    "items": [
                        {
                            "id": "cargo_world_1",
                            "name": "史诗搁浅物资轮",
                            "quality": "purple",
                            "ownerGuildName": "沧澜同盟",
                            "rewards": [{"name": "招募卡", "count": 2}, {"name": "强化石", "count": 120}],
                            "progressPercent": 68,
                            "estimatedProgressPercent": 72,
                            "myProgressPercent": 35,
                            "myEstimatedProgressPercent": 38,
                            "occupyingFleetCount": 2,
                            "occupantsKnown": True,
                            "occupantsStale": False,
                            "occupantsUpdatedAt": sim_ts_ms,
                            "occupants": [
                                {
                                    "id": str(account_id),
                                    "name": "当前角色",
                                    "guildName": "沧澜同盟",
                                    "power": 645_000,
                                    "powerText": "64.5万",
                                    "progressPercent": 35,
                                }
                            ],
                        }
                    ],
                },
            },
            "chipMine": {
                "known": True,
                "config": {"enabled": True},
                "data": {
                    "claimed": 2,
                    "limit": 3,
                    "resetsAt": sim_ts_ms + 36 * 3600 * 1000,
                    "fleets": [
                        {
                            "id": f"fleet_{account_id}_2",
                            "fightTimes": 1,
                            "maxFightTimes": 3,
                            "nextRewardAt": sim_ts_ms + 420_000,
                            "position": "E130:N306",
                            "positionNum": 2,
                            "gridId": 83910,
                            "quality": "5级富集硅矿",
                            "claimedHere": 480,
                            "occupiedNum": 1,
                            "queriedAt": sim_ts_ms,
                            "occupants": [
                                {
                                    "id": str(account_id),
                                    "name": "第二采集舰队",
                                    "guildName": "沧澜同盟",
                                    "power": 512_000,
                                    "powerText": "51.2万",
                                }
                            ],
                        }
                    ],
                },
            },
            "boss": {
                "known": True,
                "config": {"enabled": True},
                "data": {
                    "id": "boss_leviathan",
                    "name": "深渊利维坦",
                    "personalRank": 14,
                    "bestDamage": 28_640_000 + (slot % 20) * 150_000,
                    "todayBattles": 2,
                    "firstBattleDone": True,
                    "claimedTier": 5,
                    "reachedTier": 6,
                    "claimableTier": 6,
                    "executionStatus": "今日首战与伤害档位奖励已锁定",
                },
            },
            "pirate": {
                "known": True,
                "config": {"enabled": True},
                "data": {
                    "todaySweeps": 4,
                    "dailyLimit": 5,
                    "types": [
                        {
                            "type": "normal",
                            "name": "巡海劫掠者",
                            "passedLevel": 24,
                            "nextLevel": 25,
                            "nextUnlocked": True,
                            "recommendedPower": 620_000,
                            "sweepLevel": 24,
                            "sweepRewardPreview": "海兽经验×1200、废金属×45",
                            "latestSweep": "已扫荡 24 级×4 次",
                        },
                        {
                            "type": "elite",
                            "name": "黑潮装甲舰",
                            "passedLevel": 15,
                            "nextLevel": 16,
                            "nextUnlocked": True,
                            "recommendedPower": 700_000,
                            "sweepLevel": 15,
                            "sweepRewardPreview": "藏品碎片箱×2、强化石×80",
                            "latestSweep": "已领取首通奖励",
                        },
                    ],
                },
            },
            "radar": {
                "known": True,
                "config": {"enabled": True},
                "data": {
                    "level": 9,
                    "levelProgress": {"current": 28, "max": 50},
                    "nextRefreshAt": sim_ts_ms + 1_200_000,
                    "claimableCount": 1,
                    "items": [
                        {
                            "id": "radar_1",
                            "title": "营救失联科考船",
                            "quality": "purple",
                            "state": "in_progress",
                            "stateName": "派遣执行中",
                            "endsAt": sim_ts_ms + 360_000,
                            "requiredPower": 420_000,
                            "requiredItems": [
                                {
                                    "id": "mat_iron",
                                    "name": "铁板",
                                    "count": 6,
                                    "inventory": 18,
                                    "sufficient": True,
                                }
                            ],
                            "rewards": [{"name": "科技点", "count": 260}, {"name": "招募卡", "count": 1}],
                        },
                        {
                            "id": "radar_2",
                            "title": "打捞远古信标",
                            "quality": "orange",
                            "state": "ready",
                            "stateName": "待领取奖励",
                            "endsAt": sim_ts_ms,
                            "requiredPower": 500_000,
                            "requiredItems": [],
                            "rewards": [{"name": "钻石", "count": 120}],
                        },
                    ],
                },
            },
            "resField": {
                "known": True,
                "config": {"enabled": True},
                "data": {
                    "capacity": {"used": 8, "limit": 10},
                    "owned": [
                        {
                            "gridId": 51204,
                            "cityId": map_cities[0]["cityId"] if map_cities else 101,
                            "cityName": map_cities[0]["name"] if map_cities else "珊瑚港",
                            "type": "seed",
                            "level": 6,
                        },
                        {
                            "gridId": 51209,
                            "cityId": map_cities[0]["cityId"] if map_cities else 101,
                            "cityName": map_cities[0]["name"] if map_cities else "珊瑚港",
                            "type": "gasoline",
                            "level": 6,
                        },
                    ],
                    "distribution": [
                        {
                            "key": "seed_6",
                            "type": "seed",
                            "name": "绿洲原种田",
                            "label": "6级绿洲原种地",
                            "level": 6,
                            "weight": 60,
                            "expected": 5,
                            "actual": 5,
                        },
                        {
                            "key": "gas_6",
                            "type": "gasoline",
                            "name": "海上钻井台",
                            "label": "6级汽油精炼地",
                            "level": 6,
                            "weight": 40,
                            "expected": 3,
                            "actual": 3,
                        },
                    ],
                    "totalOutputs": {"seedPerHour": 3200, "gasolinePerHour": 2400},
                },
            },
            "cityWar": {
                "known": True,
                "config": {"mapScenarioId": scenario_id},
                "data": {
                    "phase": "active" if bool(city_war_cfg.get("enabled", False)) else "prepare",
                    "nextOpenAt": sim_ts_ms + 1800_000,
                    "closesAt": sim_ts_ms + 5400_000,
                    "declarations": [
                        {
                            "cityId": map_cities[5]["cityId"] if len(map_cities) > 5 else 106,
                            "cityName": map_cities[5]["name"] if len(map_cities) > 5 else "铁锈要塞",
                            "attacker": "沧澜同盟",
                            "defender": "深渊海盗团",
                        }
                    ],
                    "tasks": [{"fleetIndex": 1, "role": "defend", "target": "珊瑚港"}],
                    "fleets": [
                        {"index": 1, "state": "驻防指令执行中", "ordersCount": 2},
                        {"index": 2, "state": "硅矿采集待召回", "ordersCount": 1},
                        {"index": 3, "state": "港湾待命", "ordersCount": 0},
                    ],
                    "onlineReward": {"claimed": True, "nextAt": sim_ts_ms + 900_000},
                },
            },
        }
        # 确保 role_entities 被引用校验无闲置
        del role_entities
        return world_payload

    def _build_all_25_modules(
        self,
        account_id: int,
        *,
        epoch: str,
        nickname: str,
        run_status: str,
        desired_config: Mapping[str, Any],
        role_card: Mapping[str, Any],
        role_entities: dict[str, Any],
        chat_state: Mapping[str, Any],
        existing_welfare: Mapping[str, Any] | None,
        sim_ts_ms: int,
        wall_ts_ms: int,
    ) -> dict[str, Any]:
        slot = sim_ts_ms // TICK_STEP_MS
        sea_king_open = _is_sea_king_enabled(desired_config)
        guild_ship_open = _is_guild_ship_enabled(desired_config)
        ultra_cfg = desired_config.get("activity", {}).get("ultraTrial", {})
        ultra_open = bool(ultra_cfg.get("enabled", False)) if isinstance(ultra_cfg, Mapping) else False
        raid_idx = _det_int(
            self._seed, "ultra-raid", account_id, sim_ts_ms // 86_400_000, low=0, high=len(self._ultra_raid_ids) - 1
        )
        raid_id = self._ultra_raid_ids[raid_idx]

        standalone_modules: list[str] = []
        if sea_king_open:
            standalone_modules.append("海商王")
        if guild_ship_open:
            standalone_modules.append("联盟商船")

        world_proj = self._build_world_projection(account_id, desired_config, role_entities, sim_ts_ms)
        hosting_time = str(desired_config.get("basic", {}).get("hostingTime", "") or "")

        # 保留已落盘的最近 15 条游戏兑换码成功记录表
        welfare_tables: list[dict[str, Any]] = []
        redeemed_count = 0
        if existing_welfare and isinstance(existing_welfare.get("layout"), Mapping):
            prev_tables = existing_welfare["layout"].get("tables")
            if isinstance(prev_tables, list) and prev_tables:
                welfare_tables = copy.deepcopy(prev_tables)
                first_rows = welfare_tables[0].get("rows", [])
                if isinstance(first_rows, list):
                    redeemed_count = len(first_rows)

        if not welfare_tables:
            welfare_tables = [
                {
                    "label": "最近领取成功记录（最多15条）",
                    "columns": [
                        {"key": "time", "label": "领取时间"},
                        {"key": "category", "label": "分类"},
                        {"key": "code", "label": "兑换码"},
                        {"key": "result", "label": "结果"},
                        {"key": "reward", "label": "奖励"},
                    ],
                    "rows": [],
                }
            ]

        activity_list = [
            {
                "key": "seaKing",
                "activityKey": "seaKing",
                "activityName": "海商王跨港贸易",
                "label": "海商王",
                "status": "open" if sea_king_open else "closed",
                "phase": "active" if sea_king_open else "idle",
                "open": sea_king_open,
                "hidden": False,
                "startTime": (sim_ts_ms // 1000) - 7200,
                "endTime": (sim_ts_ms // 1000) + 86400,
            },
            {
                "key": "ultraTrial",
                "activityKey": "ultraTrial",
                "activityName": f"极限试炼（当期关卡 #{raid_id}）",
                "label": "极限试炼",
                "status": "open" if ultra_open else "idle",
                "phase": "active" if ultra_open else "standby",
                "open": ultra_open,
                "hidden": False,
                "startTime": (sim_ts_ms // 1000) - 3600,
                "endTime": (sim_ts_ms // 1000) + 172800,
            },
            {
                "key": "weekOrder",
                "activityKey": "weekOrder",
                "activityName": "不差钱商人",
                "label": "不差钱商人",
                "status": "open",
                "phase": "active",
                "open": True,
                "hidden": False,
                "startTime": (sim_ts_ms // 1000) - 14400,
                "endTime": (sim_ts_ms // 1000) + 43200,
            },
        ]

        modules: dict[str, Any] = {
            "运行状态": {
                "updatedAt": wall_ts_ms,
                "layout": {
                    "schemaVersion": 2,
                    "projection": {
                        "online": True,
                        "isOnline": True,
                        "started": True,
                        "isStarted": True,
                        "status": run_status,
                        "stale": False,
                        "season": world_proj["season"]["displayName"],
                        "guildShipOpen": guild_ship_open,
                        "activities": {
                            "seaKing": {
                                "status": "open" if sea_king_open else "closed",
                                "open": sea_king_open,
                                "phase": "active" if sea_king_open else "idle",
                            },
                            "ultraTrial": {
                                "raidId": raid_id,
                                "status": "open" if ultra_open else "idle",
                                "open": ultra_open,
                            },
                        },
                        "activityList": activity_list,
                        "cardPolicy": {
                            "schemaVersion": 5,
                            "order": list(DEFAULT_25_CARD_MODULES),
                            "hiddenModules": [],
                            "standaloneModules": standalone_modules,
                            "aliases": {
                                "登录": "登录与连接",
                                "连接": "登录与连接",
                                "重连": "登录与连接",
                                "兑换码": "福利",
                                "兑换码领取": "福利",
                                "商船": "联盟商船",
                                "博物馆": "博物馆探宝",
                                "主线闯关": "闯关",
                                "挂机收益": "闯关",
                                "海兽培育室": "海兽",
                                "海兽战备室": "海兽",
                                "英雄经验副本": "试炼副本",
                                "强化石副本": "试炼副本",
                                "海兽经验副本": "试炼副本",
                                "跨服积分赛": "积分赛",
                                "远征": "远征副本",
                            },
                        },
                        "roleEntities": role_entities,
                        "world": world_proj,
                    },
                },
            },
            "登录与连接": {
                "updatedAt": wall_ts_ms,
                "latest": {
                    "ts": wall_ts_ms,
                    "status": "waiting" if run_status in ("resting", "paused") else "success",
                    "title": (
                        "已手动暂停模拟推进"
                        if run_status == "paused"
                        else ("托管休息在线待命中" if run_status == "resting" else "模拟会话心跳稳定")
                    ),
                    "desc": (
                        "玩家已手动暂停模拟托管，虚拟时钟步进已冻结，等待手动恢复。"
                        if run_status == "paused"
                        else (
                            f"当前处于托管时间窗 ({hosting_time}) 之外，业务演进已暂停"
                            if run_status == "resting"
                            else f"活跃会话 {epoch} · 托管时间窗 {hosting_time or '全天 24h'}"
                        )
                    ),
                },
                "layout": {
                    "schemaVersion": 2,
                    "timeline": True,
                    "headerStats": [
                        {
                            "label": "运行态",
                            "value": (
                                "手动暂停"
                                if run_status == "paused"
                                else ("托管休息" if run_status == "resting" else "在线运行")
                            ),
                            "color": (
                                "amber" if run_status in ("resting", "paused") else "green"
                            ),
                        },
                        {"label": "虚拟步进", "value": f"#{slot % 10000}"},
                    ],
                    "kvList": [
                        {"label": "当前会话 Epoch", "value": epoch},
                        {"label": "托管时间窗 (Asia/Shanghai)", "value": hosting_time or "全天 00:00-24:00"},
                        {"label": "最近心跳同步", "value": format_shanghai_datetime(wall_ts_ms)},
                    ],
                },
            },
            "资源": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success",
                    "title": "基地基础原料与资产清点完成",
                    "desc": "拾荒、钓鱼、潜水及资源收集器产出已汇总入库",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "角色", "value": nickname},
                        {"label": "战力", "value": role_card["powerText"], "color": "blue"},
                        {"label": "金币", "value": role_card["goldText"]},
                        {"label": "钻石", "value": role_card["diamondText"], "color": "blue"},
                        {"label": "人口", "value": f"{185 + (slot % 15)}/240"},
                        {"label": "加速器", "value": f"{1120 + (slot % 30) * 5}m"},
                        {"label": "招募卡", "value": 24 + (slot % 6)},
                    ],
                    "kvList": [
                        {
                            "label": "七类基础原料库存",
                            "value": (
                                f"鱼 {840 + (slot % 40)} · 塑料 {760 + (slot % 35)} · 木材 {920 + (slot % 50)} · "
                                f"碎布 {610 + (slot % 25)} · 废金属 {530 + (slot % 30)} · 玻璃 {480 + (slot % 20)} · 海藻 {690 + (slot % 30)}"
                            ),
                        }
                    ],
                },
            },
            "世界": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "info",
                    "title": "世界 9 大子面板与海域态势已同步",
                    "desc": f"当前地图 {world_proj['season']['displayName']} · 主力舰队在线巡航中",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "赛季", "value": world_proj["season"]["displayName"]},
                        {"label": "科技点", "value": world_proj["resources"]["data"]["techPoint"]},
                        {"label": "绿洲原种", "value": world_proj["resources"]["data"]["seed"], "color": "green"},
                        {"label": "汽油", "value": world_proj["resources"]["data"]["gasoline"]},
                    ],
                },
            },
            "聊天": {
                "updatedAt": wall_ts_ms,
                "latest": {
                    "ts": wall_ts_ms,
                    "status": "info",
                    "title": "四频道消息监听中",
                    "desc": f"已缓存 {len(chat_state.get('messages', []))} 条世界/系统/私聊/联盟消息",
                },
                "layout": {
                    "schemaVersion": 2,
                    "chat": {
                        "cursor": chat_state.get("cursor"),
                        "unchanged": False,
                        "reset": True,
                        "messages": copy.deepcopy(chat_state.get("messages", [])),
                        "upsert": copy.deepcopy(chat_state.get("messages", [])),
                        "order": copy.deepcopy(chat_state.get("order", [])),
                        "peers": copy.deepcopy(chat_state.get("peers", [])),
                        "loaded": {"world": True, "system": True, "private": True, "guild": True},
                    },
                },
            },
            "活动": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success",
                    "title": f"周期活动巡检 · 极限试炼当期关卡 #{raid_id}",
                    "desc": "已同步海商王、极限试炼与不差钱商人活动状态",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "在线活动", "value": sum(1 for a in activity_list if a["open"]), "color": "green"},
                        {"label": "极限试炼关卡", "value": f"#{raid_id}"},
                    ],
                    "tables": [
                        {
                            "id": "act_list",
                            "label": "周期活动实时状态表",
                            "columns": [
                                {"key": "name", "label": "活动名称"},
                                {"key": "phase", "label": "状态"},
                                {"key": "note", "label": "说明"},
                            ],
                            "rows": [
                                {
                                    "name": "海商王",
                                    "phase": "独立卡片运行中" if sea_king_open else "开关未开启（归入活动摘要）",
                                    "note": "由 world.trade.enabled 控制独立卡片激活",
                                },
                                {
                                    "name": "极限试炼",
                                    "phase": "自动挑战已启用" if ultra_open else "待命预览态",
                                    "note": f"锁定当期关卡 raidId={raid_id}",
                                },
                                {
                                    "name": "不差钱商人",
                                    "phase": "营业中",
                                    "note": "下轮刷新剩余 28 分钟",
                                },
                            ],
                        }
                    ],
                },
            },
            "海商王": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success" if sea_king_open else "waiting",
                    "title": "商船满载驶往铁锈湾" if sea_king_open else "海商王独立航次未开启",
                    "desc": (
                        "本船预估利润 +3,420 贸易币（顺风航线）"
                        if sea_king_open
                        else "可在期望配置开启海商王自动跑商以激活独立航次追踪"
                    ),
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "独立卡片", "value": "已激活" if sea_king_open else "未开启(归入活动)", "color": "green" if sea_king_open else "amber"},
                        {"label": "预估利润", "value": "+3420" if sea_king_open else "--"},
                    ],
                    "overview": {
                        "schemaVersion": 1,
                        "kind": "trade",
                        "intel": "铁锈湾紧缺【精炼海盐】与【珊瑚琥珀】，收购溢价 +28%",
                        "observedSince": sim_ts_ms - 3600_000,
                        "truncated": False,
                        "purchases": (
                            [
                                {
                                    "id": "pur_1",
                                    "name": "精炼海盐",
                                    "count": 40,
                                    "boughtAt": sim_ts_ms - 600_000,
                                    "buyPrice": 115,
                                    "source": "珊瑚港",
                                }
                            ]
                            if sea_king_open
                            else []
                        ),
                        "voyages": (
                            [
                                {
                                    "id": "voy_1",
                                    "fromName": "珊瑚港",
                                    "toName": "铁锈湾",
                                    "departedAt": sim_ts_ms - 300_000,
                                    "arrivalAt": sim_ts_ms + 480_000,
                                    "departureUnknown": False,
                                    "sales": [{"name": "精炼海盐", "expectedProfit": 3420}],
                                }
                            ]
                            if sea_king_open
                            else []
                        ),
                    },
                },
            },
            "联盟商船": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success" if guild_ship_open else "waiting",
                    "title": "红色品质大型商船护航中" if guild_ship_open else "联盟商船独立值守未开启",
                    "desc": (
                        "已登船护航 · 预计收益 75 商船币"
                        if guild_ship_open
                        else "开启 guild.merchant.enabled 后激活独立护航监控"
                    ),
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "独立卡片", "value": "已激活" if guild_ship_open else "未开启(归入联盟)", "color": "green" if guild_ship_open else "amber"},
                        {"label": "登船策略", "value": "红船优先"},
                    ],
                    "grid": {
                        "columns": 2,
                        "items": [
                            {
                                "id": "gs_1",
                                "label": "沧澜旗舰商船 #1",
                                "value": "护航航行中" if guild_ship_open else "未自动登船",
                                "badge": "大型红船" if guild_ship_open else "待命",
                                "badgeColor": "red" if guild_ship_open else "default",
                                "arrivalAt": sim_ts_ms + 720_000 if guild_ship_open else None,
                                "progress": {"current": 65 if guild_ship_open else 0, "total": 100, "label": "航程进度"},
                            }
                        ],
                    },
                },
            },
            "工厂": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success",
                    "title": "生产建筑拓扑排产与成品收取完成",
                    "desc": "材料厂收取铁板×4，选种厂按需筛选小麦种子×5",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "在产建筑", "value": "5/13", "color": "green"},
                        {"label": "队列总槽位", "value": "18/24"},
                        {"label": "按需排产", "value": "开启"},
                    ],
                    "overview": {
                        "schemaVersion": 1,
                        "kind": "factory",
                        "summary": {
                            "count": 13,
                            "productionSlots": 24,
                            "nativeAutoCount": 2,
                            "disabled": ["种子厂", "军工厂"],
                            "demandProduce": True,
                            "demandSpeedUp": False,
                            "accelerators": 1120,
                        },
                        "factories": [
                            {
                                "id": "fac_metal",
                                "buildingId": "金属厂",
                                "name": "金属厂",
                                "level": 18,
                                "disabled": False,
                                "queueCapacity": 4,
                                "slots": [
                                    {"name": "铁板", "empty": False, "state": "生产中", "endsAt": sim_ts_ms + 185_000},
                                    {"name": "铁板", "empty": False, "state": "排队中", "endsAt": sim_ts_ms + 370_000},
                                    {"name": "钢材", "empty": False, "state": "待收取", "endsAt": sim_ts_ms},
                                    {"name": "", "empty": True, "state": "空闲", "endsAt": None},
                                ],
                                "finished": ["钢材"],
                                "products": [
                                    {
                                        "id": "p_iron_plate",
                                        "name": "铁板",
                                        "stock": 18 + (slot % 12),
                                        "target": 30,
                                        "unlocked": True,
                                        "materials": [{"name": "废金属", "count": 3}],
                                    }
                                ],
                            },
                            {
                                "id": "fac_seed",
                                "buildingId": "选种厂",
                                "name": "选种厂",
                                "level": 16,
                                "disabled": True,
                                "queueCapacity": 4,
                                "slots": [
                                    {"name": "小麦种子", "empty": False, "state": "按需制种", "endsAt": sim_ts_ms + 95_000},
                                    {"name": "", "empty": True, "state": "保护绿洲原种空闲", "endsAt": None},
                                ],
                                "finished": [],
                                "products": [
                                    {
                                        "id": "p_wheat_seed",
                                        "name": "小麦种子",
                                        "stock": 12 + (slot % 5),
                                        "target": 10,
                                        "unlocked": True,
                                        "materials": [{"name": "绿洲原种", "count": 50}],
                                    }
                                ],
                            },
                        ],
                    },
                },
            },
            "农田": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success",
                    "title": "农作物成熟收割与作物种子补种完成",
                    "desc": "收割小麦×30、玉米×20，已拖拽作物种子补满 12 块耕地",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "耕地占用", "value": "12/12", "color": "green"},
                        {"label": "种植模式", "value": "按需+水位"},
                    ],
                    "grid": {
                        "columns": 3,
                        "items": [
                            {
                                "id": "plot_1",
                                "label": "1~4号生态耕地 · 小麦",
                                "value": f"库存 {185 + (slot % 20)}/200",
                                "arrivalAt": sim_ts_ms + 140_000,
                                "progress": {"current": 75, "total": 100, "label": "生长进度"},
                            },
                            {
                                "id": "plot_2",
                                "label": "5~8号生态耕地 · 玉米",
                                "value": f"库存 {160 + (slot % 25)}/200",
                                "arrivalAt": sim_ts_ms + 260_000,
                                "progress": {"current": 52, "total": 100, "label": "生长进度"},
                            },
                            {
                                "id": "plot_3",
                                "label": "9~12号生态耕地 · 番茄",
                                "value": f"库存 {110 + (slot % 15)}/150",
                                "arrivalAt": sim_ts_ms + 410_000,
                                "progress": {"current": 30, "total": 100, "label": "生长进度"},
                            },
                        ],
                    },
                },
            },
            "居民需求": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success",
                    "title": "交付就绪居民订单 2 单",
                    "desc": "扣除高优库存预留后可用库存充足，获得金币 +4800、经验 +1200",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "可交付", "value": 2, "color": "green"},
                        {"label": "补料排产中", "value": 2},
                    ],
                    "overview": {
                        "schemaVersion": 1,
                        "kind": "resident",
                        "serverTime": sim_ts_ms // 1000,
                        "orders": [
                            {
                                "id": "res_ord_1",
                                "state": "ready",
                                "stateName": "就绪可交付",
                                "ready": True,
                                "reason": "可用库存已满足（未侵占贸易/募兵库存预留）",
                                "exp": 680,
                                "gold": 2600,
                                "requirements": [{"name": "海鲜浓汤", "count": 3}, {"name": "小麦", "count": 8}],
                                "refreshAt": None,
                            },
                            {
                                "id": "res_ord_2",
                                "state": "waiting",
                                "stateName": "等待制作材料",
                                "ready": False,
                                "reason": "铁板已被贸易订单建立库存预留，等待金属厂新产出",
                                "exp": 820,
                                "gold": 3100,
                                "requirements": [{"name": "铁板", "count": 4}],
                                "refreshAt": sim_ts_ms + 600_000,
                            },
                        ],
                    },
                },
            },
            "联盟": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success",
                    "title": "推荐城市联盟募兵与盟友互助已完成",
                    "desc": "向【珊瑚港】提交募兵物资 1 次，响应建筑互助 8 次",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "所属联盟", "value": "沧澜同盟"},
                        {"label": "今日募兵", "value": f"{role_card['guildOrderTimes']}/8", "color": "green"},
                        {"label": "今日互助", "value": role_card["guildAidTimes"]},
                    ],
                    "overview": {
                        "schemaVersion": 1,
                        "kind": "guild",
                        "serverTime": sim_ts_ms // 1000,
                        "sections": [
                            {
                                "id": "guild_order",
                                "kind": "order",
                                "title": "联盟募兵（推荐城市优先）",
                                "known": True,
                                "status": "已为下一槽位建立库存预留",
                                "count": role_card["guildOrderTimes"],
                                "limit": 8,
                                "targetCity": "珊瑚港",
                                "recommended": True,
                                "nextRefreshAt": sim_ts_ms + 540_000,
                                "requirements": [{"name": "铁板", "count": 5}, {"name": "玉米", "count": 12}],
                            },
                            {
                                "id": "guild_help",
                                "kind": "help",
                                "title": "联盟互助与科技捐献",
                                "known": True,
                                "helpCount": role_card["guildAidTimes"],
                                "helpLimit": 30,
                                "helpStatus": "自动秒点互助气泡",
                                "claimStatus": "联盟礼包已领 4 个",
                            },
                        ],
                    },
                },
            },
            "建筑": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success",
                    "title": "基地设施巡检与资源收集器气泡收取",
                    "desc": "训练营/冶炼厂挂机经验气泡与海湾资源收集器已一次性收取",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "主城船坞", "value": "Lv.23"},
                        {"label": "建造队列", "value": "1/2 升级中", "color": "blue"},
                    ],
                    "grid": {
                        "columns": 3,
                        "items": [
                            {
                                "id": "b_dock",
                                "label": "深水贸易船坞 Lv.22 → Lv.23",
                                "value": "升级施工中",
                                "arrivalAt": sim_ts_ms + 1_450_000,
                                "progress": {"current": 64, "total": 100, "label": "建造进度"},
                            },
                            {
                                "id": "b_collector",
                                "label": "海湾资源收集器 Lv.20",
                                "value": "基础原料拦截正常",
                                "progress": {"current": 40, "total": 100, "label": "仓容"},
                            },
                            {
                                "id": "b_camp",
                                "label": "英雄训练营 Lv.21",
                                "value": "周期经验气泡已收",
                                "progress": {"current": 100, "total": 100, "label": "运转正常"},
                            },
                        ],
                    },
                },
            },
            "贸易港口": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success",
                    "title": "贸易港口货轮装船与库存预留锁定",
                    "desc": "1号远洋货轮已完成 3/4 货箱装船，剩余 1 箱净需求缺口已下发排产",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "在港货轮", "value": "1 艘装船中", "color": "green"},
                        {"label": "预留保护", "value": "最高优先级"},
                    ],
                    "overview": {
                        "schemaVersion": 1,
                        "kind": "cargo",
                        "serverTime": sim_ts_ms // 1000,
                        "ships": [
                            {
                                "id": "harbor_ship_1",
                                "state": "loading",
                                "stateName": "在港装船 (3/4 箱)",
                                "arrivalAt": sim_ts_ms + 1_800_000,
                                "products": [
                                    {"name": "铁板", "count": 6},
                                    {"name": "纯净淡水", "count": 8},
                                    {"name": "航海罗盘", "count": 2},
                                ],
                            },
                            {
                                "id": "harbor_ship_2",
                                "state": "incoming",
                                "stateName": "返航靠港途中",
                                "arrivalAt": sim_ts_ms + 920_000,
                                "products": [{"name": "高能电池", "count": 4}],
                            },
                        ],
                    },
                },
            },
            "博物馆探宝": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "info",
                    "title": "展馆门票收益收取与探宝小队派遣",
                    "desc": "沉船遗迹海域第一探宝队预计 12 分钟后返航",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "展馆人气", "value": 3480},
                        {"label": "探索小队", "value": "2/2 探索中", "color": "blue"},
                    ],
                    "overview": {
                        "schemaVersion": 1,
                        "kind": "museum",
                        "capacity": 40,
                        "popularity": 3480,
                        "uncollectedRevenue": 12_600,
                        "serverTime": sim_ts_ms // 1000,
                        "maps": [
                            {
                                "id": "m_sunken",
                                "name": "沉船古文明遗迹",
                                "achievedStar": 4,
                                "star": 5,
                                "unlocked": True,
                                "maxed": False,
                                "progress": 78,
                                "progressTotal": 100,
                            }
                        ],
                        "teams": [
                            {
                                "id": "m_team_1",
                                "index": 1,
                                "state": "探索中",
                                "target": "沉船古文明遗迹",
                                "endsAt": sim_ts_ms + 720_000,
                                "heroes": ["蜜雪儿", "珊瑚祭司"],
                            }
                        ],
                    },
                },
            },
            "闯关": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success",
                    "title": "主线挂机宝箱免费经验收取完成",
                    "desc": "当前驻守第 18-24 关，挂机累积时长奖励已入账",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "当前关卡", "value": f"18-{20 + (slot % 10)}"},
                        {"label": "挂机收益", "value": "已免费领取", "color": "green"},
                    ],
                    "overview": {
                        "schemaVersion": 1,
                        "kind": "stage",
                        "currentStage": f"18-{20 + (slot % 10)}",
                        "challengeStage": f"18-{21 + (slot % 10)}",
                    },
                },
            },
            "装备厂": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "info",
                    "title": "深海合金装备图纸与锻造材料清点",
                    "desc": "重装护甲锻造进度 80%，通用合金锭充足",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "锻造炉", "value": "1 件打造中"},
                        {"label": "传说图纸", "value": 4},
                    ],
                    "tables": [
                        {
                            "id": "equip_matrix",
                            "kind": "material-matrix",
                            "label": "分职业装备锻造材料矩阵",
                            "rows": [
                                {
                                    "species": "突击/火力通用系",
                                    "unlocked": True,
                                    "materials": [
                                        {"type": "core", "name": "钛金火控晶核", "quality": "orange", "count": 6, "universal": True},
                                        {"type": "plate", "name": "高强防弹衬板", "quality": "purple", "count": 19, "universal": False},
                                    ],
                                }
                            ],
                        }
                    ],
                },
            },
            "海兽": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "info",
                    "title": "海兽培育室营养投喂与基因矩阵同步",
                    "desc": "机械章鱼与深渊巨鲸战备状态良好",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "战备海兽", "value": len(role_entities["pets"])},
                        {"label": "最高星级", "value": "4星"},
                    ],
                    "tables": [
                        {
                            "id": "pet_matrix",
                            "kind": "material-matrix",
                            "label": "海兽分物种培育基因矩阵",
                            "rows": [
                                {
                                    "species": p["name"],
                                    "unlocked": True,
                                    "materials": [
                                        {"type": "gene", "name": f"{p['name']}活性基因", "quality": "purple", "count": 14 + idx * 3, "universal": False},
                                        {"type": "feed", "name": "深海浓缩鱼饵", "quality": "blue", "count": 86, "universal": True},
                                    ],
                                }
                                for idx, p in enumerate(role_entities["pets"][:3])
                            ],
                        }
                    ],
                },
            },
            "英雄": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success",
                    "title": "主力英雄战力与补给拼图状态已同步",
                    "desc": f"已投射 {len(role_entities['heroes'])} 名拥有英雄至运行快照",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "已拥有英雄", "value": len(role_entities["heroes"])},
                        {"label": "主力均等", "value": f"Lv.{role_entities['heroes'][0]['level']}"},
                    ],
                    "overview": {
                        "schemaVersion": 1,
                        "kind": "hero",
                        "heroes": role_entities["heroes"][:6],
                    },
                },
            },
            "藏品": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "info",
                    "title": "航海古董藏品套装共鸣加成校验完成",
                    "desc": "黄金罗盘套装已达 3 星共鸣，采集速度 +12%",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "激活套装", "value": "8/31"},
                        {"label": "待升星", "value": 2, "color": "green"},
                    ],
                    "grid": {
                        "columns": 2,
                        "items": [
                            {
                                "id": "ant_1",
                                "label": "大航海星盘套装",
                                "value": "3星共鸣激活",
                                "progress": {"current": 45, "total": 60, "label": "升星碎片"},
                            },
                            {
                                "id": "ant_2",
                                "label": "深海龙骨套装",
                                "value": "2星共鸣激活",
                                "progress": {"current": 30, "total": 40, "label": "升星碎片"},
                            },
                        ],
                    },
                },
            },
            "试炼副本": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success",
                    "title": "三大试炼副本每日纯免费扫荡完成",
                    "desc": "英雄经验、强化石与海兽经验免费次数已全部扫荡入账（零钻石消耗）",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "免费扫荡", "value": "6/6 已完成", "color": "green"},
                    ],
                    "grid": {
                        "columns": 3,
                        "items": [
                            {
                                "id": "tr_hero",
                                "label": "英雄经验试炼",
                                "value": "免费 2/2 已扫荡",
                                "progress": {"current": 2, "total": 2, "label": "今日免费进度"},
                            },
                            {
                                "id": "tr_stone",
                                "label": "强化石试炼",
                                "value": "免费 2/2 已扫荡",
                                "progress": {"current": 2, "total": 2, "label": "今日免费进度"},
                            },
                            {
                                "id": "tr_pet",
                                "label": "海兽经验试炼",
                                "value": "免费 2/2 已扫荡",
                                "progress": {"current": 2, "total": 2, "label": "今日免费进度"},
                            },
                        ],
                    },
                },
            },
            "福利": {
                "updatedAt": wall_ts_ms,
                "latest": {
                    "ts": wall_ts_ms,
                    "status": "success",
                    "title": "日常活跃宝箱、成长任务与游戏兑换码巡检完成",
                    "desc": f"累计成功核销礼包兑换码 {redeemed_count} 个，日/周活跃免费奖励已领",
                },
                "layout": {
                    "schemaVersion": 2,
                    "timeline": True,
                    "headerStats": [
                        {"label": "已兑总数", "value": redeemed_count, "color": "blue"},
                        {"label": "日常活跃度", "value": "100/100", "color": "green"},
                    ],
                    "overview": {
                        "schemaVersion": 1,
                        "kind": "welfare",
                        "todayTotals": {
                            "day": format_shanghai_day(wall_ts_ms),
                            "updatedAt": wall_ts_ms,
                            "count": 5 + redeemed_count,
                            "observed": True,
                            "items": [
                                {"name": "日活跃满额宝箱", "count": 1},
                                {"name": "免费每日补给包", "count": 1},
                                {"name": "成长任务达成奖励", "count": 3},
                            ],
                        },
                    },
                    "tables": welfare_tables,
                },
            },
            "钻石统计": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "info",
                    "title": "今日钻石收支流水账单已更新",
                    "desc": "免费任务与礼包净入账稳定，未触发每日消费保护上限",
                },
                "layout": {
                    "schemaVersion": 2,
                    "statGridLabel": "今日钻石收支概览",
                    "statGrid": [
                        {"label": "当前余额", "value": role_card["diamondText"]},
                        {"label": "今日获取", "value": f"+{460 + (slot % 20) * 10}"},
                        {"label": "今日消耗", "value": "-100"},
                        {"label": "净增钻石", "value": f"+{360 + (slot % 20) * 10}"},
                    ],
                },
            },
            "竞技场": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success",
                    "title": f"竞技场免费挑战完成 · 当前第 {role_card['arenaRank']} 名",
                    "desc": "挑选低于自身战力目标稳健拿满每日胜场奖励",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "当前排名", "value": f"#{role_card['arenaRank']}", "color": "green"},
                        {"label": "免费挑战券", "value": "0/5 已用完"},
                    ],
                    "rankListLabel": "竞技场前排态势",
                    "rankList": [
                        {"rank": 1, "name": "沧海霸主", "score": "98.4万", "badge": "榜首"},
                        {"rank": int(role_card["arenaRank"]), "name": f"{nickname} (我)", "score": role_card["powerText"], "highlight": True},
                    ],
                },
            },
            "积分赛": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "info",
                    "title": f"跨服积分赛段位：{role_card['leagueDanText']} ({role_card['leagueScoreText']} 分)",
                    "desc": f"当前赛区排名 #{role_card['leagueRankText']}",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "当前段位", "value": role_card["leagueDanText"], "color": "blue"},
                        {"label": "积分", "value": role_card["leagueScoreText"]},
                    ],
                    "rankList": [
                        {"rank": int(role_card["leagueRankText"]), "name": f"{nickname} (我)", "score": f"{role_card['leagueScoreText']} 分", "highlight": True}
                    ],
                },
            },
            "远征副本": {
                "updatedAt": sim_ts_ms,
                "latest": {
                    "ts": sim_ts_ms,
                    "status": "success",
                    "title": "深海远征第 12 航段推进完成",
                    "desc": "主力阵容满员存活，已自动拾取航段遗物增益与通关宝箱",
                },
                "layout": {
                    "schemaVersion": 2,
                    "headerStats": [
                        {"label": "本轮进度", "value": "12/15 关", "color": "green"},
                        {"label": "远征币", "value": 4650},
                    ],
                    "grid": {
                        "columns": 1,
                        "items": [
                            {
                                "id": "exp_prog",
                                "label": "深海迷航第 12 关 → 第 15 关首领",
                                "value": "存活英雄 5/5",
                                "progress": {"current": 12, "total": 15, "label": "远征推进进度"},
                            }
                        ],
                    },
                },
            },
        }

        if welfare_tables[0]["rows"]:
            modules["兑换码领取"] = copy.deepcopy(modules["福利"])
        return modules

    def _build_deterministic_step_event(
        self,
        account_id: int,
        desired_config: Mapping[str, Any],
        step_ts_ms: int,
    ) -> dict[str, Any]:
        slot = step_ts_ms // TICK_STEP_MS
        sea_king_open = _is_sea_king_enabled(desired_config)
        guild_ship_open = _is_guild_ship_enabled(desired_config)

        event_catalog: list[tuple[str, str, str, str, list[dict[str, Any]], list[dict[str, Any]]]] = [
            (
                "工厂",
                "success",
                "收取生产建筑成品并按净需求缺口排产",
                "金属厂收取铁板×4，已扣除贸易港口库存预留并续排下一批次",
                [{"label": "生产建筑", "value": "金属厂"}, {"label": "剩余槽位", "value": "1/4"}],
                [{"name": "铁板", "count": 4}],
            ),
            (
                "农田",
                "success",
                "农田成熟收割与作物种子自动补种",
                "收割小麦×20、玉米×15，消耗小麦种子×4 完成空地播种",
                [{"label": "播种地块", "value": "12/12"}],
                [{"name": "小麦", "count": 20}, {"name": "玉米", "count": 15}],
            ),
            (
                "居民需求",
                "success",
                "完成居民订单物资交付",
                "校验高优库存预留无冲突，交付海鲜浓汤×3",
                [{"label": "交付单号", "value": f"#R-{slot % 900 + 100}"}],
                [{"name": "金币", "count": 2600}, {"name": "经验", "count": 680}],
            ),
            (
                "贸易港口",
                "info",
                "贸易订单装船进度更新",
                "远洋货轮已完成 3/4 箱装船，建立铁板×4 库存预留",
                [{"label": "装船进度", "value": "3/4"}],
                [],
            ),
            (
                "联盟",
                "success",
                "联盟募兵提交与互助响应",
                "向推荐城市【珊瑚港】提交铁板×5 获取联盟功勋",
                [{"label": "目标城市", "value": "珊瑚港"}],
                [{"name": "联盟功勋", "count": 150}],
            ),
            (
                "世界",
                "info",
                "世界舰队巡航与硅矿产出同步",
                "第二采集舰队驻守 5 级硅矿，主力舰队协防航线正常",
                [{"label": "绿洲原种产出", "value": "+3200/h"}],
                [{"name": "硅晶矿", "count": 40}],
            ),
            (
                "资源",
                "success",
                "拾荒、钓鱼、潜水与漂浮物采集入库",
                "三路内置自动采集与海湾资源收集器气泡已合并入库",
                [{"label": "原料仓状态", "value": "正常未满仓"}],
                [{"name": "木材", "count": 35}, {"name": "鱼", "count": 28}, {"name": "废金属", "count": 22}],
            ),
            (
                "试炼副本",
                "success",
                "每日免费经验收取与试炼扫荡巡检",
                "训练营挂机气泡与试炼副本免费次数已核对完毕",
                [{"label": "钻石消耗", "value": "0"}],
                [{"name": "英雄经验", "count": 12000}, {"name": "强化石", "count": 90}],
            ),
        ]
        if sea_king_open:
            event_catalog.append(
                (
                    "海商王",
                    "success",
                    "海商王跨港航次行情刷新",
                    "商船正驶往铁锈湾，预计售出精炼海盐净赚 +3,420 贸易币",
                    [{"label": "目的港", "value": "铁锈湾"}],
                    [],
                )
            )
        if guild_ship_open:
            event_catalog.append(
                (
                    "联盟商船",
                    "info",
                    "联盟大型红船护航推进中",
                    "护航编队状态稳定，未遭遇敌盟拦截",
                    [{"label": "预计收益", "value": "75 商船币"}],
                    [],
                )
            )

        idx = _det_int(self._seed, "step-evt", account_id, slot, low=0, high=len(event_catalog) - 1)
        mod, st, title, desc, kv, gains = event_catalog[idx]
        return {
            "module": mod,
            "status": st,
            "title": title,
            "desc": desc,
            "kv": kv,
            "gains": gains,
        }

    async def start(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        async with self._lock:
            now_ms = self._clock()
            epoch = self._next_deterministic_epoch(account_id, now_ms)
            await self._sink.activate_epoch(account_id, epoch)
            hosting_time = str(desired_config.get("basic", {}).get("hostingTime", "") or "")
            run_status = "running" if is_within_hosting_window(hosting_time, now_ms) else "resting"

            acc = self._sink.store.get_account(account_id)
            prev_snap = self._sink.store.get_runtime_snapshot(account_id)
            nickname = str(acc["nickname"]) if acc else f"角色#{account_id}"
            server_name = str(acc["serverName"]) if acc else "S1"

            role_entities = self._build_role_entities(account_id, now_ms)
            chat_state = self._build_initial_chat_state(account_id, epoch, nickname, now_ms)
            role_card = self._build_role_card(
                account_id,
                server_name=server_name,
                run_status=run_status,
                sim_ts_ms=now_ms,
                wall_ts_ms=now_ms,
            )
            prev_welfare = (
                prev_snap["modules"].get("福利")
                if prev_snap and isinstance(prev_snap.get("modules"), Mapping)
                else None
            )
            modules = self._build_all_25_modules(
                account_id,
                epoch=epoch,
                nickname=nickname,
                run_status=run_status,
                desired_config=desired_config,
                role_card=role_card,
                role_entities=role_entities,
                chat_state=chat_state,
                existing_welfare=prev_welfare,
                sim_ts_ms=now_ms,
                wall_ts_ms=now_ms,
            )

            self._sessions[account_id] = {
                "epoch": epoch,
                "desiredConfig": copy.deepcopy(desired_config),
                "configRevision": config_revision,
                "runStatus": run_status,
                "lastTickMs": now_ms,
                "effectiveSimTsMs": now_ms,
                "runningEvenTicks": 0,
                "chatState": chat_state,
                "degradedTasks": {},
            }

            scheduler_snap = self._build_mock_scheduler_snapshot(
                account_id,
                desired_config=desired_config,
                run_status=run_status,
                now_ms=now_ms,
                online=True,
                degraded_tasks={},
            )
            await self._sink.push_snapshot(
                account_id,
                epoch=epoch,
                online=True,
                run_status=run_status,
                role_card=role_card,
                role_entities=role_entities,
                modules=modules,
                chat_state=chat_state,
                updated_at=now_ms,
                scheduler=scheduler_snap,
            )
            await self._sink.append_event(
                account_id,
                epoch=epoch,
                ts=now_ms,
                module="登录与连接",
                status="waiting" if run_status == "resting" else "info",
                title="进入托管休息待命" if run_status == "resting" else "模拟托管会话已启动",
                desc=(
                    f"当前时刻位于托管时间窗 ({hosting_time}) 之外，保持在线待命并暂停业务操作。"
                    if run_status == "resting"
                    else f"已分配新会话 {epoch} 并同步期望配置修订 #v{config_revision}。"
                ),
                wait_reason=f"托管时间窗外 ({hosting_time})" if run_status == "resting" else "",
            )

            if run_status == "running":
                await self._consume_pending_redeem_codes_for_account(
                    account_id, desired_config, now_ms=now_ms
                )

    async def stop(self, account_id: int) -> None:
        async with self._lock:
            session = self._sessions.pop(account_id, None)
            now_ms = self._clock()
            snap = self._sink.store.get_runtime_snapshot(account_id)
            epoch = (
                str(session["epoch"])
                if session is not None
                else (str(snap["epoch"]) if snap else "ep-0")
            )
            idle_scheduler = self._build_mock_scheduler_snapshot(
                account_id,
                desired_config=(
                    session["desiredConfig"]
                    if session is not None
                    else (
                        (self._sink.store.get_account_config(account_id) or {}).get(
                            "desiredConfig", {}
                        )
                    )
                ),
                run_status="stopped",
                now_ms=now_ms,
                online=False,
                degraded_tasks={},
            )
            await self._sink.freeze_snapshot(account_id, scheduler=idle_scheduler)
            await self._sink.append_event(
                account_id,
                epoch=epoch,
                ts=now_ms,
                module="登录与连接",
                status="info",
                title="托管已安全停止",
                desc="已停止自动化调度并冻结保留最后一份运行快照。",
            )

    async def pause(self, account_id: int) -> None:
        async with self._lock:
            session = self._sessions.get(account_id)
            if session is None or session.get("runStatus") == "paused":
                return
            now_ms = max(self._clock(), int(session["lastTickMs"]))
            session["runStatus"] = "paused"
            session["lastTickMs"] = now_ms

            sim_ts_ms = int(session["effectiveSimTsMs"])
            epoch = str(session["epoch"])
            desired_config = session["desiredConfig"]
            acc = self._sink.store.get_account(account_id)
            snap = self._sink.store.get_runtime_snapshot(account_id)
            nickname = str(acc["nickname"]) if acc else f"角色#{account_id}"
            server_name = str(acc["serverName"]) if acc else "S1"

            role_entities = self._build_role_entities(account_id, sim_ts_ms)
            role_card = self._build_role_card(
                account_id,
                server_name=server_name,
                run_status="paused",
                sim_ts_ms=sim_ts_ms,
                wall_ts_ms=now_ms,
            )
            prev_welfare = (
                snap["modules"].get("福利")
                if snap and isinstance(snap.get("modules"), Mapping)
                else None
            )
            modules = self._build_all_25_modules(
                account_id,
                epoch=epoch,
                nickname=nickname,
                run_status="paused",
                desired_config=desired_config,
                role_card=role_card,
                role_entities=role_entities,
                chat_state=session["chatState"],
                existing_welfare=prev_welfare,
                sim_ts_ms=sim_ts_ms,
                wall_ts_ms=now_ms,
            )
            scheduler_snap = self._build_mock_scheduler_snapshot(
                account_id,
                desired_config=desired_config,
                run_status="paused",
                now_ms=now_ms,
                online=True,
                degraded_tasks=session.get("degradedTasks", {}),
            )
            await self._sink.push_snapshot(
                account_id,
                epoch=epoch,
                online=True,
                run_status="paused",
                role_card=role_card,
                role_entities=role_entities,
                modules=modules,
                chat_state=session["chatState"],
                updated_at=now_ms,
                scheduler=scheduler_snap,
            )
            await self._sink.append_event(
                account_id,
                epoch=epoch,
                ts=now_ms,
                module="登录与连接",
                status="waiting",
                title="模拟托管已手动暂停",
                desc="已冻结模拟虚拟时钟推进与业务演进，等待玩家手动继续。",
                wait_reason="玩家主动触发手动暂停",
            )

    async def resume(self, account_id: int) -> None:
        async with self._lock:
            session = self._sessions.get(account_id)
            if session is None or session.get("runStatus") != "paused":
                return
            now_ms = max(self._clock(), int(session["lastTickMs"]))
            desired_config = session["desiredConfig"]
            hosting_time = str(desired_config.get("basic", {}).get("hostingTime", "") or "")
            next_status = "running" if is_within_hosting_window(hosting_time, now_ms) else "resting"

            session["runStatus"] = next_status
            session["lastTickMs"] = now_ms
            if next_status == "running":
                session["effectiveSimTsMs"] = now_ms
                session["runningEvenTicks"] = 0

            sim_ts_ms = int(session["effectiveSimTsMs"])
            epoch = str(session["epoch"])
            acc = self._sink.store.get_account(account_id)
            snap = self._sink.store.get_runtime_snapshot(account_id)
            nickname = str(acc["nickname"]) if acc else f"角色#{account_id}"
            server_name = str(acc["serverName"]) if acc else "S1"

            role_entities = self._build_role_entities(account_id, sim_ts_ms)
            role_card = self._build_role_card(
                account_id,
                server_name=server_name,
                run_status=next_status,
                sim_ts_ms=sim_ts_ms,
                wall_ts_ms=now_ms,
            )
            prev_welfare = (
                snap["modules"].get("福利")
                if snap and isinstance(snap.get("modules"), Mapping)
                else None
            )
            modules = self._build_all_25_modules(
                account_id,
                epoch=epoch,
                nickname=nickname,
                run_status=next_status,
                desired_config=desired_config,
                role_card=role_card,
                role_entities=role_entities,
                chat_state=session["chatState"],
                existing_welfare=prev_welfare,
                sim_ts_ms=sim_ts_ms,
                wall_ts_ms=now_ms,
            )
            scheduler_snap = self._build_mock_scheduler_snapshot(
                account_id,
                desired_config=desired_config,
                run_status=next_status,
                now_ms=now_ms,
                online=True,
                degraded_tasks=session.get("degradedTasks", {}),
            )
            await self._sink.push_snapshot(
                account_id,
                epoch=epoch,
                online=True,
                run_status=next_status,
                role_card=role_card,
                role_entities=role_entities,
                modules=modules,
                chat_state=session["chatState"],
                updated_at=now_ms,
                scheduler=scheduler_snap,
            )
            await self._sink.append_event(
                account_id,
                epoch=epoch,
                ts=now_ms,
                module="登录与连接",
                status="info" if next_status == "running" else "waiting",
                title=(
                    "模拟托管已恢复运行"
                    if next_status == "running"
                    else "已解除手动暂停（当前位于托管休息时间窗）"
                ),
                desc=(
                    "已解除手动暂停并恢复模拟时钟推进。"
                    if next_status == "running"
                    else f"已解除手动暂停，因当前处于托管时间窗 ({hosting_time}) 之外进入托管休息待命。"
                ),
                wait_reason=f"托管时间窗外 ({hosting_time})" if next_status == "resting" else "",
            )
            if next_status == "running":
                await self._consume_pending_redeem_codes_for_account(
                    account_id, desired_config, now_ms=now_ms
                )

    async def on_config_updated(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        async with self._lock:
            session = self._sessions.get(account_id)
            if session is None:
                return
            now_ms = max(self._clock(), int(session["lastTickMs"]))
            await self._apply_config_or_clock_transition_unlocked(
                account_id,
                session,
                desired_config=desired_config,
                config_revision=config_revision,
                now_ms=now_ms,
                is_config_update=True,
            )

    async def on_redeem_codes_updated(self) -> None:
        async with self._lock:
            for account_id in sorted(list(self._sessions.keys())):
                session = self._sessions.get(account_id)
                if session is None or session.get("runStatus") != "running":
                    continue
                now_ms = max(self._clock(), int(session["lastTickMs"]))
                await self._consume_pending_redeem_codes_for_account(
                    account_id, session["desiredConfig"], now_ms=now_ms
                )

    def _build_mock_scheduler_snapshot(
        self,
        account_id: int,
        *,
        desired_config: Mapping[str, Any] | None,
        run_status: str,
        now_ms: int,
        online: bool = True,
        degraded_tasks: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        from backend.engine.core.task_control import build_static_scheduler_snapshot

        if not online or run_status in ("stopped", "error"):
            q_state = "idle"
        elif run_status in ("resting", "paused", "cooling", "yielding"):
            q_state = "quiescent"
        else:
            q_state = "draining"
        daily_ledger = self._sink.store.get_real_engine_daily_ledger(
            account_id, now_ms=now_ms
        )
        runtime_state = self._sink.store.get_real_engine_runtime_state(account_id)
        pending_codes = self._sink.store.list_pending_active_redeem_codes_for_account(
            account_id, include_failed=True
        )
        return build_static_scheduler_snapshot(
            desired_config=desired_config,
            daily_ledger=daily_ledger,
            runtime_state=runtime_state,
            now_ms=now_ms,
            queue_state=q_state,
            pending_redeem_codes=pending_codes,
            degraded_reasons=degraded_tasks,
        )

    async def set_task_paused(
        self, account_id: int, target_id: str, paused: bool
    ) -> dict[str, Any]:
        from backend.engine.core.task_control import apply_paused_target_mutation

        async with self._lock:
            now_ms = self._clock()
            current_paused = await self._sink.get_paused_tasks(account_id)
            canonical_key, affected_ids, next_paused = apply_paused_target_mutation(
                current_paused,
                None,
                target_id,
                bool(paused),
            )
            persisted = await self._sink.set_paused_tasks(
                account_id,
                next_paused,
                now_ms=now_ms,
            )
            session = self._sessions.get(account_id)
            if session is not None:
                desired_cfg = session["desiredConfig"]
                run_status = str(session.get("runStatus") or "running")
                online = True
                degraded_map = session.get("degradedTasks", {})
            else:
                cfg_rec = self._sink.store.get_account_config(account_id)
                desired_cfg = cfg_rec["desiredConfig"] if cfg_rec is not None else {}
                run_status = "stopped"
                online = False
                degraded_map = {}

            scheduler_snap = self._build_mock_scheduler_snapshot(
                account_id,
                desired_config=desired_cfg,
                run_status=run_status,
                now_ms=now_ms,
                online=online,
                degraded_tasks=degraded_map,
            )
            new_rev = await self._sink.update_snapshot_scheduler(
                account_id,
                scheduler_snap,
                updated_at=now_ms,
            )
            return {
                "accountId": int(account_id),
                "targetId": canonical_key,
                "paused": bool(paused),
                "affectedTaskIds": list(affected_ids),
                "pausedTasks": list(persisted),
                "scheduler": scheduler_snap,
                "revision": int(new_rev or 0),
            }

    async def clear_task_degradation(
        self, account_id: int, task_id: str
    ) -> dict[str, Any]:
        from backend.engine.core.task_control import resolve_clear_degradation_target

        async with self._lock:
            now_ms = self._clock()
            clean_target, matched_descs = resolve_clear_degradation_target(None, task_id)
            session = self._sessions.get(account_id)
            if session is None:
                snap = self._sink.store.get_runtime_snapshot(account_id)
                return {
                    "accountId": int(account_id),
                    "targetId": clean_target,
                    "cleared": False,
                    "clearedTaskIds": [],
                    "message": "当前角色未处于活跃会话，无会话内降级状态可解除",
                    "scheduler": snap["scheduler"] if snap is not None else None,
                    "revision": int(snap["revision"]) if snap is not None else 0,
                }

            degraded_map: dict[str, str] = session.setdefault("degradedTasks", {})
            cleared_ids: list[str] = []
            for tdesc in matched_descs:
                if degraded_map.pop(tdesc.task_id, None) is not None:
                    cleared_ids.append(tdesc.task_id)

            scheduler_snap = self._build_mock_scheduler_snapshot(
                account_id,
                desired_config=session["desiredConfig"],
                run_status=str(session.get("runStatus") or "running"),
                now_ms=now_ms,
                online=True,
                degraded_tasks=degraded_map,
            )
            if not cleared_ids:
                snap = self._sink.store.get_runtime_snapshot(account_id)
                return {
                    "accountId": int(account_id),
                    "targetId": clean_target,
                    "cleared": False,
                    "clearedTaskIds": [],
                    "message": "指定任务当前未处于降级状态",
                    "scheduler": scheduler_snap,
                    "revision": int(snap["revision"]) if snap is not None else 0,
                }

            new_rev = await self._sink.update_snapshot_scheduler(
                account_id,
                scheduler_snap,
                updated_at=now_ms,
            )
            return {
                "accountId": int(account_id),
                "targetId": clean_target,
                "cleared": True,
                "clearedTaskIds": cleared_ids,
                "message": f"已解除 {len(cleared_ids)} 项任务的当前会话降级状态",
                "scheduler": scheduler_snap,
                "revision": int(new_rev or 0),
            }

    async def trigger_task_now(
        self, account_id: int, task_id: str
    ) -> dict[str, Any]:
        """模拟引擎单任务一键直接启动：校验活跃状态与暂停门禁，解除降级，执行单次模拟并按本次结果更新倒计时。"""
        from backend.engine.core.task_control import (
            TaskControlConflictError,
            resolve_effective_task_registry,
            resolve_trigger_task_target,
        )

        async with self._lock:
            now_ms = self._clock()
            eff_reg = resolve_effective_task_registry(None)
            tdesc = resolve_trigger_task_target(eff_reg, task_id)
            session = self._sessions.get(account_id)
            if session is None:
                raise TaskControlConflictError(
                    "当前角色未处于活跃托管会话，请先启动托管后再直接启动单任务"
                )
            run_status = str(session.get("runStatus") or "running")
            if run_status == "paused":
                raise TaskControlConflictError(
                    "当前角色处于手动暂停状态，请先继续运行后再直接启动单任务"
                )
            if run_status in ("starting", "stopping", "error", "stopped"):
                raise TaskControlConflictError(
                    "当前角色状态暂不支持单任务直接启动，请等待托管就绪后再试"
                )

            paused_set = set(await self._sink.get_paused_tasks(account_id))
            if tdesc.task_id in paused_set or (
                bool(tdesc.priority_group) and tdesc.priority_group in paused_set
            ):
                raise TaskControlConflictError(
                    f"任务「{tdesc.display_name}」当前处于任务暂停状态，请先恢复后再直接启动"
                )

            degraded_map: dict[str, str] = session.setdefault("degradedTasks", {})
            before_snap = self._build_mock_scheduler_snapshot(
                account_id,
                desired_config=session["desiredConfig"],
                run_status=run_status,
                now_ms=now_ms,
                online=True,
                degraded_tasks=degraded_map,
            )
            active_ids = {str(t.get("taskId") or "") for t in (before_snap.get("tasks") or [])}
            if tdesc.task_id not in active_ids:
                raise ValueError(f"任务 {tdesc.task_id!r} 当前未启用或不在活跃调度队列中")

            cleared_degraded = degraded_map.pop(tdesc.task_id, None) is not None
            # 模拟引擎按本次执行结果刷新常见持久化冷却倒计时，确保倒计时随本次启动结果更新
            next_due_map: dict[str, int] = {
                "island.floater:scan": now_ms + 20 * 60 * 1000,
                "island.building:facility_bubbles": now_ms + 5 * 3600 * 1000,
                "welfare.daily:idle_chest": now_ms + 5 * 3600 * 1000,
            }
            if tdesc.task_id == "island.floater:scan":
                await self._sink.update_runtime_state(
                    account_id, now_ms=now_ms, floater_next_due_at=next_due_map[tdesc.task_id]
                )
            elif tdesc.task_id == "island.building:facility_bubbles":
                await self._sink.update_runtime_state(
                    account_id,
                    now_ms=now_ms,
                    training_bubble_next_due_at=next_due_map[tdesc.task_id],
                )
            elif tdesc.task_id == "welfare.daily:idle_chest":
                await self._sink.update_runtime_state(
                    account_id,
                    now_ms=now_ms,
                    idle_chest_next_due_at=next_due_map[tdesc.task_id],
                )

            mod = eff_reg.module_for_task(tdesc.task_id)
            card_name = (mod.descriptor.target_card if mod is not None else "") or "登录与连接"
            await self._sink.append_event(
                account_id,
                epoch=str(session.get("epoch") or "ep-1"),
                ts=now_ms,
                module=card_name,
                status="success",
                title=f"已手动直接启动「{tdesc.display_name}」",
                desc="模拟引擎已完成单次直接启动并按本次结果刷新调度状态。",
                meta={"taskId": tdesc.task_id, "manualTrigger": True},
            )
            scheduler_snap = self._build_mock_scheduler_snapshot(
                account_id,
                desired_config=session["desiredConfig"],
                run_status=run_status,
                now_ms=now_ms,
                online=True,
                degraded_tasks=degraded_map,
            )
            new_rev = await self._sink.update_snapshot_scheduler(
                account_id,
                scheduler_snap,
                updated_at=now_ms,
            )
            msg = (
                f"已解除降级并触发「{tdesc.display_name}」立即执行"
                if cleared_degraded
                else f"已触发「{tdesc.display_name}」立即执行"
            )
            return {
                "accountId": int(account_id),
                "taskId": tdesc.task_id,
                "displayName": tdesc.display_name,
                "triggered": True,
                "clearedDegraded": cleared_degraded,
                "queued": False,
                "message": msg,
                "scheduler": scheduler_snap,
                "revision": int(new_rev or 0),
            }

    async def _advance_single_account_grid_unlocked(
        self, account_id: int, session: dict[str, Any], target_ms: int
    ) -> None:
        """严格按固定 5,000ms 离散逻辑网格从 (lastTickMs // 5000 + 1) 推进至 (target_ms // 5000)。

        无论外部以一次 advance_to(T) 还是任意分段子调用 advance_to(t1), advance_to(t2), ..., advance_to(T)
        推进到同一终点 T，遍历的逻辑槽序列、生成的聊天消息与游标、快照 revision 与事件历史均 100% 幂等一致。
        """
        last_ms = int(session["lastTickMs"])
        if target_ms <= last_ms:
            return
        if session.get("runStatus") == "paused":
            session["lastTickMs"] = target_ms
            return

        start_slot = last_ms // TICK_STEP_MS
        end_slot = target_ms // TICK_STEP_MS
        if end_slot <= start_slot:
            session["lastTickMs"] = target_ms
            return

        desired_config = session["desiredConfig"]
        hosting_time = str(desired_config.get("basic", {}).get("hostingTime", "") or "")
        epoch = str(session["epoch"])
        work_chat = self._finalize_chat_state_copy(session["chatState"], epoch=epoch)

        redeem_enabled = bool(desired_config.get("welfare", {}).get("redeemCode", True))
        get_pending = getattr(
            self._sink.store, "list_pending_active_redeem_codes_for_account", None
        )
        has_unconsumed_redeem = bool(
            redeem_enabled and get_pending is not None and get_pending(account_id)
        )

        revision_delta = 0
        last_snap_record: dict[str, Any] | None = None
        last_odd_chat_ts: int | None = None
        queued_events: list[dict[str, Any]] = []

        async def _flush_batch() -> None:
            nonlocal revision_delta, last_snap_record, last_odd_chat_ts, queued_events
            if revision_delta > 0 and last_snap_record is not None:
                acc = self._sink.store.get_account(account_id)
                snap = self._sink.store.get_runtime_snapshot(account_id)
                nickname = str(acc["nickname"]) if acc else f"角色#{account_id}"
                server_name = str(acc["serverName"]) if acc else "S1"
                rec_status = str(last_snap_record["run_status"])
                rec_sim_ts = int(last_snap_record["sim_ts_ms"])
                rec_wall_ts = int(last_snap_record["wall_ts_ms"])
                rec_chat = last_snap_record["chat_state"]
                rec_evt = last_snap_record["evt_spec"]

                role_entities = self._build_role_entities(account_id, rec_sim_ts)
                role_card = self._build_role_card(
                    account_id,
                    server_name=server_name,
                    run_status=rec_status,
                    sim_ts_ms=rec_sim_ts,
                    wall_ts_ms=rec_wall_ts,
                )
                prev_welfare = (
                    snap["modules"].get("福利")
                    if snap and isinstance(snap.get("modules"), Mapping)
                    else None
                )
                modules = self._build_all_25_modules(
                    account_id,
                    epoch=epoch,
                    nickname=nickname,
                    run_status=rec_status,
                    desired_config=desired_config,
                    role_card=role_card,
                    role_entities=role_entities,
                    chat_state=rec_chat,
                    existing_welfare=prev_welfare,
                    sim_ts_ms=rec_sim_ts,
                    wall_ts_ms=rec_wall_ts,
                )
                if rec_evt is not None:
                    target_mod = rec_evt["module"]
                    if target_mod in modules and isinstance(modules[target_mod], dict):
                        modules[target_mod]["latest"] = {
                            "ts": rec_wall_ts,
                            "status": rec_evt["status"],
                            "title": rec_evt["title"],
                            "desc": rec_evt["desc"],
                            "gains": rec_evt["gains"],
                        }
                        modules[target_mod]["updatedAt"] = rec_wall_ts

                scheduler_snap = self._build_mock_scheduler_snapshot(
                    account_id,
                    desired_config=desired_config,
                    run_status=rec_status,
                    now_ms=rec_wall_ts,
                    online=True,
                    degraded_tasks=session.get("degradedTasks", {}),
                )
                await self._sink.push_snapshot(
                    account_id,
                    epoch=epoch,
                    online=True,
                    run_status=rec_status,
                    role_card=role_card,
                    role_entities=role_entities,
                    modules=modules,
                    chat_state=rec_chat,
                    updated_at=rec_wall_ts,
                    revision_delta=revision_delta,
                    scheduler=scheduler_snap,
                )

            if last_odd_chat_ts is not None:
                await self._sink.push_chat_delta(
                    account_id,
                    epoch=epoch,
                    chat_state=self._finalize_chat_state_copy(work_chat, epoch=epoch),
                    updated_at=last_odd_chat_ts,
                )

            if queued_events:
                await self._sink.append_events_batch(account_id, queued_events)
                gameplay_evts = [
                    ev for ev in queued_events if str(ev.get("module") or "") != "登录与连接"
                ]
                if gameplay_evts:
                    wave_seq = int(session.get("waveSeq", 0)) + 1
                    session["waveSeq"] = wave_seq
                    started_at = int(gameplay_evts[-8:][0].get("ts") or 0)
                    daily_wave_no = await self._sink.next_daily_wave_no(
                        account_id, started_at_ms=started_at
                    )
                    await self._sink.upsert_wave_log(
                        account_id,
                        **build_mock_wave_kwargs(
                            epoch=epoch,
                            wave_seq=wave_seq,
                            daily_wave_no=daily_wave_no,
                            gameplay_events=gameplay_evts,
                            next_state=str(session.get("runStatus") or "running"),
                        ),
                    )

            revision_delta = 0
            last_snap_record = None
            last_odd_chat_ts = None
            queued_events = []

        cached_min_bucket: int | None = None
        cached_in_win = True

        for slot in range(start_slot + 1, end_slot + 1):
            grid_ts = slot * TICK_STEP_MS
            min_bucket = grid_ts // 60_000
            if min_bucket != cached_min_bucket:
                cached_min_bucket = min_bucket
                cached_in_win = is_within_hosting_window(hosting_time, grid_ts)

            next_status = "running" if cached_in_win else "resting"
            prev_status = str(session["runStatus"])

            if next_status != prev_status:
                session["runStatus"] = next_status
                if next_status == "running":
                    session["effectiveSimTsMs"] = grid_ts
                    session["runningEvenTicks"] = 0
                revision_delta += 1
                last_snap_record = {
                    "run_status": next_status,
                    "sim_ts_ms": int(session["effectiveSimTsMs"]),
                    "wall_ts_ms": grid_ts,
                    "chat_state": self._finalize_chat_state_copy(work_chat, epoch=epoch),
                    "evt_spec": None,
                }
                last_odd_chat_ts = None
                queued_events.append(
                    {
                        "epoch": epoch,
                        "ts": grid_ts,
                        "module": "登录与连接",
                        "status": "waiting" if next_status == "resting" else "info",
                        "title": "切入托管休息" if next_status == "resting" else "结束托管休息恢复运行",
                        "desc": f"按托管时间窗 ({hosting_time or '全天'}) 自动切换状态。",
                        "payload": {
                            "waitReason": (
                                f"位于托管时间窗 ({hosting_time}) 之外"
                                if next_status == "resting"
                                else ""
                            ),
                            "errorReason": "",
                            "kv": [],
                            "gains": [],
                            "meta": {},
                        },
                    }
                )
                if next_status == "running" and has_unconsumed_redeem:
                    session["chatState"] = self._finalize_chat_state_copy(work_chat, epoch=epoch)
                    await _flush_batch()
                    await self._consume_pending_redeem_codes_for_account(
                        account_id, desired_config, now_ms=grid_ts
                    )
                    has_unconsumed_redeem = False
                continue

            if next_status == "resting":
                continue

            self._append_deterministic_chat_message_inplace(
                work_chat,
                account_id=account_id,
                epoch=epoch,
                step_ts_ms=grid_ts,
            )

            if slot % 2 == 1:
                last_odd_chat_ts = grid_ts
                continue

            session["effectiveSimTsMs"] = grid_ts
            running_even_ticks = int(session.get("runningEvenTicks", 0)) + 1
            session["runningEvenTicks"] = running_even_ticks
            evt_spec = self._build_deterministic_step_event(account_id, desired_config, grid_ts)
            revision_delta += 1
            last_snap_record = {
                "run_status": "running",
                "sim_ts_ms": grid_ts,
                "wall_ts_ms": grid_ts,
                "chat_state": self._finalize_chat_state_copy(work_chat, epoch=epoch),
                "evt_spec": evt_spec,
            }
            last_odd_chat_ts = None
            if running_even_ticks <= 20 or running_even_ticks % 60 == 0:
                queued_events.append(
                    {
                        "epoch": epoch,
                        "ts": grid_ts,
                        "module": evt_spec["module"],
                        "status": evt_spec["status"],
                        "title": evt_spec["title"],
                        "desc": evt_spec["desc"],
                        "payload": {
                            "waitReason": "",
                            "errorReason": "",
                            "kv": evt_spec["kv"],
                            "gains": evt_spec["gains"],
                            "meta": {},
                        },
                    }
                )
            if has_unconsumed_redeem:
                session["chatState"] = self._finalize_chat_state_copy(work_chat, epoch=epoch)
                await _flush_batch()
                await self._consume_pending_redeem_codes_for_account(
                    account_id, desired_config, now_ms=grid_ts
                )
                has_unconsumed_redeem = False

        session["chatState"] = self._finalize_chat_state_copy(work_chat, epoch=epoch)
        session["lastTickMs"] = target_ms
        await _flush_batch()

    async def advance_to(
        self, target_ts_ms: int, *, account_id: int | None = None
    ) -> dict[int, dict[str, Any]]:
        """将虚拟时钟确定性推进到 target_ts_ms，返回各活跃模拟角色的最新会话运行摘要。"""
        async with self._lock:
            target_ids = (
                [account_id]
                if account_id is not None and account_id in self._sessions
                else sorted(list(self._sessions.keys()))
            )
            summaries: dict[int, dict[str, Any]] = {}
            for aid in target_ids:
                session = self._sessions.get(aid)
                if session is None:
                    continue
                await self._advance_single_account_grid_unlocked(aid, session, int(target_ts_ms))

                snap = self._sink.store.get_runtime_snapshot(aid)
                summaries[aid] = {
                    "accountId": aid,
                    "epoch": session["epoch"],
                    "runStatus": session["runStatus"],
                    "lastTickMs": session["lastTickMs"],
                    "effectiveSimTsMs": session["effectiveSimTsMs"],
                    "revision": snap["revision"] if snap else 0,
                }
            return summaries

    async def _apply_config_or_clock_transition_unlocked(
        self,
        account_id: int,
        session: dict[str, Any],
        *,
        desired_config: dict[str, Any],
        config_revision: int,
        now_ms: int,
        is_config_update: bool,
    ) -> None:
        epoch = str(session["epoch"])
        hosting_time = str(desired_config.get("basic", {}).get("hostingTime", "") or "")
        prev_status = str(session["runStatus"])
        next_status = (
            "paused"
            if prev_status == "paused"
            else ("running" if is_within_hosting_window(hosting_time, now_ms) else "resting")
        )

        session["desiredConfig"] = copy.deepcopy(desired_config)
        session["configRevision"] = config_revision
        session["runStatus"] = next_status
        session["lastTickMs"] = now_ms
        if next_status == "running":
            session["effectiveSimTsMs"] = now_ms
            if prev_status != "running":
                session["runningEvenTicks"] = 0

        sim_ts_ms = int(session["effectiveSimTsMs"])
        acc = self._sink.store.get_account(account_id)
        snap = self._sink.store.get_runtime_snapshot(account_id)
        nickname = str(acc["nickname"]) if acc else f"角色#{account_id}"
        server_name = str(acc["serverName"]) if acc else "S1"

        role_entities = self._build_role_entities(account_id, sim_ts_ms)
        role_card = self._build_role_card(
            account_id,
            server_name=server_name,
            run_status=next_status,
            sim_ts_ms=sim_ts_ms,
            wall_ts_ms=now_ms,
        )
        prev_welfare = (
            snap["modules"].get("福利")
            if snap and isinstance(snap.get("modules"), Mapping)
            else None
        )
        modules = self._build_all_25_modules(
            account_id,
            epoch=epoch,
            nickname=nickname,
            run_status=next_status,
            desired_config=desired_config,
            role_card=role_card,
            role_entities=role_entities,
            chat_state=session["chatState"],
            existing_welfare=prev_welfare,
            sim_ts_ms=sim_ts_ms,
            wall_ts_ms=now_ms,
        )

        scheduler_snap = self._build_mock_scheduler_snapshot(
            account_id,
            desired_config=desired_config,
            run_status=next_status,
            now_ms=now_ms,
            online=True,
            degraded_tasks=session.get("degradedTasks", {}),
        )
        await self._sink.push_snapshot(
            account_id,
            epoch=epoch,
            online=True,
            run_status=next_status,
            role_card=role_card,
            role_entities=role_entities,
            modules=modules,
            chat_state=session["chatState"],
            updated_at=now_ms,
            scheduler=scheduler_snap,
        )

        if next_status != prev_status:
            reason_suffix = (
                f"已应用新期望配置修订 #v{config_revision}。"
                if is_config_update
                else f"按托管时间窗 ({hosting_time or '全天'}) 自动切换状态。"
            )
            await self._sink.append_event(
                account_id,
                epoch=epoch,
                ts=now_ms,
                module="登录与连接",
                status="waiting" if next_status == "resting" else "info",
                title="切入托管休息" if next_status == "resting" else "结束托管休息恢复运行",
                desc=reason_suffix,
                wait_reason=f"位于托管时间窗 ({hosting_time}) 之外" if next_status == "resting" else "",
            )
        elif is_config_update:
            await self._sink.append_event(
                account_id,
                epoch=epoch,
                ts=now_ms,
                module="登录与连接",
                status="info",
                title=f"热更新应用期望配置 #v{config_revision}",
                desc="运行态已平滑同步最新开关与策略，无需重启会话。",
            )

        if next_status == "running":
            await self._consume_pending_redeem_codes_for_account(
                account_id, desired_config, now_ms=now_ms
            )

    async def _consume_pending_redeem_codes_for_account(
        self,
        account_id: int,
        desired_config: Mapping[str, Any],
        *,
        now_ms: int | None = None,
    ) -> None:
        if not bool(desired_config.get("welfare", {}).get("redeemCode", True)):
            return
        get_pending = getattr(
            self._sink.store, "list_pending_active_redeem_codes_for_account", None
        )
        if get_pending is None:
            return
        session = self._sessions.get(account_id)
        epoch = str(session["epoch"]) if session else "ep-0"
        ts_val = now_ms if now_ms is not None else self._clock()

        for item in get_pending(account_id):
            code_id = int(item["codeId"])
            raw_code = str(item["code"])
            if raw_code.upper().startswith("EXPIRED_"):
                msg = f"游戏返回：兑换码 {raw_code} 已过期或不存在"
                await self._sink.report_redeem_result(
                    account_id,
                    code_id,
                    status="skipped_expired",
                    message=msg,
                    is_global_expired=True,
                    domain="mock",
                    epoch=epoch,
                    updated_at=ts_val,
                )
                await self._sink.append_event(
                    account_id,
                    epoch=epoch,
                    ts=ts_val,
                    module="福利",
                    status="warning",
                    title="游戏兑换码模拟域过期熔断",
                    desc=f"{msg}，已在模拟域自动跳过其余模拟角色（不污染真实引擎角色）。",
                )
            else:
                reward = "钻石×288、招募卡×2"
                await self._sink.report_redeem_result(
                    account_id,
                    code_id,
                    status="redeemed",
                    message=reward,
                    is_global_expired=False,
                    domain="mock",
                    epoch=epoch,
                    updated_at=ts_val,
                )
                await self._sink.append_event(
                    account_id,
                    epoch=epoch,
                    ts=ts_val,
                    module="福利",
                    status="success",
                    title=f"成功兑换礼包口令 {raw_code}",
                    desc=f"获得奖励：{reward}",
                    gains=[{"name": "钻石", "count": 288}, {"name": "招募卡", "count": 2}],
                )
