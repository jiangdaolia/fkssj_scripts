"""backend.cli 离线端到端公开接缝测试（Ticket #37 / #338）。

覆盖四个子命令：
1. doctor          — 离线/环境体检、JSON 与人类可读输出、缺失权限/依赖/窗口中文诊断与非零退出码
2. verify-anchors  — 零点击只读体检窗口尺寸/侧栏形态/Retina 缩放、干净 HUD 四锚点+红返回、双层模板与 9 类硬黑名单
3. scan-factory    — 生产建筑面板产品中心核 114×114 裁剪、官方中文配方名识别/归一与写入本机热覆盖目录（可立即重载）
4. capture-fixture — 脱敏测试帧序列与坐标/锚点元数据导出，并可直接回放喂给 FrameSequenceWindowSession
5. 子进程 `python -m backend.cli` 在零 PyObjC 环境下正常执行。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.vision.artifacts import DEFAULT_REDACTION_COLOR_BGR, DEFAULT_REDACTION_RECTS_REF
from backend.vision.calibration import (
    REF_SIDEBAR_W,
    REF_WIN_H,
    REF_WIN_W,
    REQUIRED_FORBIDDEN_ZONE_NAMES,
)
from backend.cli import load_captured_fixture, main as cli_main
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import (
    FrameSequenceWindowSession,
    build_offline_platform_ports,
    default_test_window_geometry,
)


def _synthesize_clean_hud_frame(store: VisionTemplateStore, *, expanded_sidebar: bool = False) -> np.ndarray:
    """用真实种子 UI 锚点贴片合成一张 100% 通过干净 HUD 四锚点门禁的基准帧。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 120, 40), dtype=np.uint8)
    # 在隐私敏感顶栏区域涂上明亮特征色，便于验证 capture-fixture 不可逆打码
    frame[95:220, 20:540] = (250, 240, 230)
    for name in store.clean_hud_anchor_names:
        anchor = store.get_ui_anchor(name)
        ah, aw = anchor.image_bgr.shape[:2]
        x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        frame[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr
    if not expanded_sidebar:
        return frame
    # 构造展开左侧福利边栏的 1722×1674 整窗截图
    full = np.full((REF_WIN_H, REF_WIN_W + REF_SIDEBAR_W, 3), (40, 40, 40), dtype=np.uint8)
    full[:, REF_SIDEBAR_W:] = frame
    return full


def _synthesize_factory_panel_frame() -> np.ndarray:
    """合成带独特中心核图案的生产建筑详情帧（图标区域 78..192, 1290..1404）。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (60, 45, 75), dtype=np.uint8)
    # 在标准工厂详情图标位置绘制高区分度特征图案（114×114）
    icon = np.full((114, 114, 3), (30, 150, 220), dtype=np.uint8)
    cv2.circle(icon, (57, 57), 34, (240, 80, 50), -1)
    cv2.rectangle(icon, (38, 38), (76, 76), (20, 230, 240), 4)
    frame[1290:1404, 78:192] = icon
    return frame


def test_cli_verify_anchors_offline_frame_and_injected_ports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """verify-anchors 在离线帧与注入端口模式下均输出完整窗口/锚点/模板/9 类黑名单报告。"""
    store = VisionTemplateStore()
    expanded_frame = _synthesize_clean_hud_frame(store, expanded_sidebar=True)
    frame_path = tmp_path / "clean_hud_expanded.png"
    cv2.imwrite(str(frame_path), expanded_frame)

    # 1. 通过 --frame 离线图片 + --json 执行零点击体检
    rc = cli_main(["verify-anchors", "--frame", str(frame_path), "--json"])
    out = capsys.readouterr().out
    assert rc == 0, out
    report = json.loads(out)
    assert report["ok"] is True
    assert report["cleanHud"]["isCleanHud"] is True
    assert len(report["cleanHud"]["matchedAnchors"]) == 4
    assert report["cleanHud"]["hasRedBackButton"] is False
    assert report["window"]["sidebarExpanded"] is True
    assert report["forbiddenZones"]["complete"] is True
    assert report["forbiddenZones"]["count"] == len(REQUIRED_FORBIDDEN_ZONE_NAMES) == 10
    assert report["templates"]["uiAnchorCount"] >= 9

    # 2. 通过注入无微信窗口的 PlatformPorts -> 非零退出码 + 清晰中文诊断建议
    empty_bundle = build_offline_platform_ports(frames=[expanded_frame])
    empty_bundle.window.window_present = False
    rc_missing = cli_main(["verify-anchors"], ports=empty_bundle.ports)
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert rc_missing != 0
    assert "疯狂水世界" in combined
    assert "建议" in combined or "请" in combined

    # 3. 注入正常窗口但画面未通过干净 HUD -> 非零退出码且输出缺失锚点
    blank_frame = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    bad_bundle = build_offline_platform_ports(frames=[blank_frame])
    rc_dirty = cli_main(["verify-anchors", "--json"], ports=bad_bundle.ports)
    dirty_report = json.loads(capsys.readouterr().out)
    assert rc_dirty != 0
    assert dirty_report["ok"] is False
    assert dirty_report["cleanHud"]["isCleanHud"] is False
    assert len(dirty_report["cleanHud"]["missingAnchors"]) == 4


def test_cli_scan_factory_crops_core_icon_into_override_dir_and_reloads_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """scan-factory 裁剪 114×114 中心核图标并按官方中文配方名写入覆盖目录，可被 VisionTemplateStore 热重载识别。"""
    factory_frame = _synthesize_factory_panel_frame()
    override_dir = tmp_path / "vision-overrides"

    # 1. 使用注入的 OCR 自动识别选中配方名（含前后空白/标点，自动归一到官方中文配方名「木板」）
    bundle = build_offline_platform_ports(frames=[("factory_panel", factory_frame)])
    bundle.ocr.register("factory_panel", "factory_title", ["材料厂 1级"])
    bundle.ocr.register("factory_panel", "factory_detail", ["木板", "库存：12/50"])

    rc = cli_main(
        [
            "scan-factory",
            "--override-dir",
            str(override_dir),
            "--json",
        ],
        ports=bundle.ports,
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["itemName"] == "木板"
    assert payload["inRecipeCatalog"] is True
    assert payload["width"] == 114
    assert payload["height"] == 114

    written_png = Path(payload["outputPath"])
    assert written_png.is_file()
    assert written_png.name == "木板.png"

    # 重新加载双层 VisionTemplateStore -> 立即以 source="override" 识别新录入的「木板」
    reloaded = VisionTemplateStore(override_dir=override_dir)
    tmpl = reloaded.get_item_template("木板")
    assert tmpl.source == "override"
    assert tmpl.image_bgr.shape == (114, 114, 3)

    # 2. 不传 --overwrite 再次写入同名配方应拒绝并返回非零退出码
    rc_dup = cli_main(
        [
            "scan-factory",
            "--override-dir",
            str(override_dir),
            "--item-name",
            "木板",
        ],
        ports=bundle.ports,
    )
    dup_out = capsys.readouterr().out
    assert rc_dup != 0
    assert "--overwrite" in dup_out


def test_cli_scan_factory_reuses_authoritative_title_roi_and_writes_manifest_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """scan-factory 复用业务侧权威 FACTORY_TITLE_ROI，并以临时文件原子替换写入 manifest.yaml（异常时零破坏且无残留 tmp）。"""
    import os
    import yaml

    from backend.cli import scan_factory as cli_scan_factory
    from backend.engine.modules.island.factory import FACTORY_TITLE_ROI as BUSINESS_TITLE_ROI

    # 1. 与生产建筑业务模块共享同一权威标定区域对象
    assert cli_scan_factory.FACTORY_TITLE_ROI is BUSINESS_TITLE_ROI
    assert cli_scan_factory.FACTORY_TITLE_ROI == (200, 710, 700, 795)

    # 2. 正常写入首批模板「木板」
    factory_path = tmp_path / "factory_panel.png"
    cv2.imwrite(str(factory_path), _synthesize_factory_panel_frame())
    override_dir = tmp_path / "ov_atomic"

    replace_calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def _spy_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        replace_calls.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(cli_scan_factory.os, "replace", _spy_replace)
    rc1 = cli_main(
        [
            "scan-factory",
            "--frame",
            str(factory_path),
            "--item-name",
            "木板",
            "--override-dir",
            str(override_dir),
            "--json",
        ]
    )
    assert rc1 == 0, capsys.readouterr().out
    manifest_path = override_dir / "items" / "manifest.yaml"
    assert manifest_path.is_file()
    assert any(dst == manifest_path and src != manifest_path for src, dst in replace_calls)
    before_text = manifest_path.read_text(encoding="utf-8")
    assert "木板" in yaml.safe_load(before_text)["items"]

    # 3. 模拟原子替换阶段异常：原 manifest.yaml 内容纹丝不动且不遗留 .tmp 临时文件
    def _fail_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(cli_scan_factory.os, "replace", _fail_replace)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        cli_main(
            [
                "scan-factory",
                "--frame",
                str(factory_path),
                "--item-name",
                "布匹",
                "--override-dir",
                str(override_dir),
                "--json",
            ]
        )
    assert manifest_path.read_text(encoding="utf-8") == before_text
    leftover_tmps = list((override_dir / "items").glob("*.tmp"))
    assert leftover_tmps == []

    # 4. 恢复后写入「布匹」：新旧条目完整保留且无残留临时文件
    monkeypatch.setattr(cli_scan_factory.os, "replace", _spy_replace)
    rc2 = cli_main(
        [
            "scan-factory",
            "--frame",
            str(factory_path),
            "--item-name",
            "布匹",
            "--override-dir",
            str(override_dir),
            "--overwrite",
            "--json",
        ]
    )
    assert rc2 == 0, capsys.readouterr().out
    final_data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    assert set(final_data["items"].keys()) == {"木板", "布匹"}
    assert list((override_dir / "items").glob("*.tmp")) == []


def test_cli_capture_fixture_redacts_privacy_and_replays_in_offline_harness(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """capture-fixture 导出脱敏帧序列与元数据 JSON，并可直接加载回放至 FrameSequenceWindowSession。"""
    store = VisionTemplateStore()
    f1 = _synthesize_clean_hud_frame(store, expanded_sidebar=False)
    f2 = _synthesize_clean_hud_frame(store, expanded_sidebar=True)
    bundle = build_offline_platform_ports(frames=[("f1", f1), ("f2", f2)])
    out_dir = tmp_path / "captured_fixture"

    rc = cli_main(
        [
            "capture-fixture",
            "--out-dir",
            str(out_dir),
            "--count",
            "2",
            "--interval-ms",
            "0",
            "--json",
        ],
        ports=bundle.ports,
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    summary = json.loads(out)
    assert summary["ok"] is True
    assert summary["frameCount"] == 2

    manifest_path = out_dir / "fixture.json"
    assert manifest_path.is_file()
    frames, meta = load_captured_fixture(out_dir)
    assert len(frames) == 2
    assert meta["schemaVersion"] == 1
    assert len(meta["frames"]) == 2
    assert meta["frames"][0]["cleanHud"]["isCleanHud"] is True

    # 验证隐私区域（头像/昵称/钻石栏）已被不可逆涂抹为脱敏底色，但底部干净 HUD 锚点完整保留
    replayed_img = frames[0][1]
    assert replayed_img.shape == (REF_WIN_H, REF_WIN_W, 3)
    rect = DEFAULT_REDACTION_RECTS_REF[0]
    patch = replayed_img[rect.y1 : rect.y2, rect.x1 : rect.x2]
    assert np.all(patch == np.array(DEFAULT_REDACTION_COLOR_BGR, dtype=np.uint8))

    # 验证可直接喂给 FrameSequenceWindowSession 并通过 OpenCVVisionPipeline 干净 HUD 校验
    replay_session = FrameSequenceWindowSession(frames, geometry=default_test_window_geometry())
    captured = replay_session.capture_frame()
    hud_res = bundle.vision.check_clean_hud(captured.frame_bgr)
    assert hud_res.is_clean_hud is True


def test_cli_doctor_and_subprocess_module_execution_zero_pyobjc(tmp_path: Path) -> None:
    """python -m backend.cli doctor --offline 在零 PyObjC 子进程中正常执行并返回 JSON 体检结果。"""
    proc = subprocess.run(
        [sys.executable, "-m", "backend.cli", "doctor", "--offline", "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    report = json.loads(proc.stdout)
    assert report["ok"] is True
    assert report["mode"] == "offline"
    assert report["forbiddenZones"]["complete"] is True
    assert report["templates"]["uiAnchorCount"] >= 9

    # 通过 --frame 走真实子进程 verify-anchors 端到端冒烟
    store = VisionTemplateStore()
    frame_path = tmp_path / "subproc_hud.png"
    cv2.imwrite(str(frame_path), _synthesize_clean_hud_frame(store))
    proc_verify = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "verify-anchors",
            "--frame",
            str(frame_path),
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_verify.returncode == 0, proc_verify.stderr or proc_verify.stdout
    verify_report = json.loads(proc_verify.stdout)
    assert verify_report["cleanHud"]["isCleanHud"] is True


def test_cli_offline_file_modes_human_output_and_error_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """校验 capture-fixture --frames 纯离线文件模式、scan-factory 词典校验与 doctor/verify-anchors 文本输出。"""
    store = VisionTemplateStore()
    clean_img = _synthesize_clean_hud_frame(store)
    dirty_img = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    clean_path = tmp_path / "clean.png"
    dirty_path = tmp_path / "dirty.png"
    cv2.imwrite(str(clean_path), clean_img)
    cv2.imwrite(str(dirty_path), dirty_img)

    # 1. verify-anchors 人类可读文本输出
    rc_human = cli_main(["verify-anchors", "--frame", str(clean_path)])
    human_out = capsys.readouterr().out
    assert rc_human == 0
    assert "CLEAN HUD" in human_out
    assert "高危付费硬黑名单" in human_out

    # 2. doctor --frame 传入脏帧 -> 非零退出码 + 中文建议
    rc_doc_bad = cli_main(["doctor", "--frame", str(dirty_path)])
    doc_out = capsys.readouterr().out
    assert rc_doc_bad != 0
    assert "未通过" in doc_out
    assert "干净 HUD" in doc_out

    # 3. scan-factory 未在官方词典内的名称默认拒绝，加 --allow-unknown-name + --dry-run 放行且不落盘
    factory_path = tmp_path / "factory.png"
    cv2.imwrite(str(factory_path), _synthesize_factory_panel_frame())
    override_dir = tmp_path / "ov"
    rc_unknown = cli_main(
        [
            "scan-factory",
            "--frame",
            str(factory_path),
            "--item-name",
            "不存在的测试物品",
            "--override-dir",
            str(override_dir),
        ]
    )
    assert rc_unknown != 0
    assert "不在 179 项官方配方词典中" in capsys.readouterr().out

    rc_dry = cli_main(
        [
            "scan-factory",
            "--frame",
            str(factory_path),
            "--item-name",
            "不存在的测试物品",
            "--allow-unknown-name",
            "--dry-run",
            "--override-dir",
            str(override_dir),
        ]
    )
    assert rc_dry == 0
    assert not (override_dir / "items" / "不存在的测试物品.png").exists()

    # 4. capture-fixture --frames 纯离线文件列表模式（无需注入 ports）
    out_dir = tmp_path / "offline_fixture"
    rc_cap = cli_main(
        [
            "capture-fixture",
            "--frames",
            str(clean_path),
            str(dirty_path),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc_cap == 0
    loaded_frames, meta = load_captured_fixture(out_dir)
    assert len(loaded_frames) == 2
    assert meta["frames"][0]["cleanHud"]["isCleanHud"] is True
    assert meta["frames"][1]["cleanHud"]["isCleanHud"] is False


# ---------------------------------------------------------------------------
# 子命令 5: run-task（#110 单任务独立运行、沙盒/persist、单窗口互斥与安全护栏）
# ---------------------------------------------------------------------------


def _build_demo_cli_registry(
    *,
    attempt_forbidden_click: bool = False,
    require_fact: str | None = None,
    observed_box: dict | None = None,
):
    from backend.engine.core.contracts import (
        ActionEvidence,
        BaseAutonomousTask,
        BaseGameplayModule,
        EntryVerificationResult,
        FactRequirement,
        FinishScope,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionDraft,
        TaskRole,
        WithdrawReason,
    )
    from backend.engine.core.registry import ModuleRegistry

    box = observed_box if observed_box is not None else {}

    class _DemoCliTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.cli:task",
            display_name="CLI 演示任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            requires_facts=(FactRequirement(require_fact, hard=True),) if require_fact else (),
            leaves_clean_hud=True,
        )

        async def enter(self, ctx, *, session=None) -> EntryVerificationResult:
            _ = session
            box["entered"] = True
            assert ctx.ports is not None
            ctx.ports.input_driver.click(300, 500, label="enter_demo")
            return EntryVerificationResult.ok(target_name="demo_cli_panel")

        async def execute(self, ctx, *, entry, session=None) -> TaskExecutionDraft:
            _ = (entry, session)
            box["executed"] = True
            box["stock"] = dict(ctx.ledger.stock) if ctx.ledger is not None else {}
            box["demands"] = (
                [(r.source_id, dict(r.demands)) for r in ctx.demand_table.active_rows()]
                if ctx.demand_table is not None
                else []
            )
            box["fact"] = ctx.fact_store.get_value(require_fact) if (require_fact and ctx.fact_store) else None
            assert ctx.ports is not None
            if attempt_forbidden_click:
                # 顶部钻石余额硬黑名单区（top_diamond_bar: 300..520, 145..235）
                ctx.ports.input_driver.click(400, 180, label="forbidden_diamond")
            else:
                ctx.ports.input_driver.click(420, 820, label="business_action")
            await ctx.update_module_daily_state("demo.cli", {"claimedCount": 1})
            await ctx.update_module_cooldowns("demo.cli", {"nextDueAt": ctx.now_ms() + 60_000})
            if ctx.sink is not None:
                await ctx.sink.mark_evening_tasks_claimed(ctx.account_id, claimed=True, now_ms=ctx.now_ms())
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="demo_claimed", before=0, after=1, delta=1),),
            )

        async def withdraw(self, ctx, *, reason: WithdrawReason, session=None) -> None:
            _ = session
            box["withdraw_reason"] = reason.value
            assert ctx.ports is not None
            ctx.ports.input_driver.click(60, 1520, label="withdraw_back")

    class _DemoCliMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="demo.cli", target_card="福利")

        def task_units(self):
            return (_DemoCliTask(),)

    return ModuleRegistry([_DemoCliMod()])


def test_cli_run_task_dry_run_sandbox_persist_and_injections(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """run-task 覆盖 --dry-run 零业务点击、默认沙盒零污染生产库、--persist 真实写回、--no-deps 与参数注入。"""
    from backend.engine.runtime.window_mutex import FakeWindowLockProbe
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore

    template_store = VisionTemplateStore()
    clean = _synthesize_clean_hud_frame(template_store)
    panel = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 45, 65), dtype=np.uint8)

    db_path = tmp_path / "prod_console.db"
    prod_store = StateStore(db_path)
    assets = load_static_asset_bundle()
    acc = prod_store.create_account(
        nickname="生产测试号",
        channel="微信",
        server_name="1区",
        server_no="1",
        account_code="cli-prod-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=assets.clone_default_desired_config(),
        default_card_prefs=assets.default_card_preferences(),
    )
    acc_id = int(acc["id"])
    probe = FakeWindowLockProbe(occupied=False)

    # 1. --dry-run 仅进场验真与撤退，业务点击数=0，JSON 报告完整
    obs_dry: dict = {}
    reg_dry = _build_demo_cli_registry(observed_box=obs_dry)
    bundle_dry = build_offline_platform_ports(
        frames=[("f0", clean), ("f1", panel), ("f2", clean)],
        template_store=template_store,
    )
    rc_dry = cli_main(
        [
            "run-task",
            "demo.cli:task",
            "--dry-run",
            "--db-path",
            str(db_path),
            "--account-id",
            str(acc_id),
            "--json",
        ],
        ports=bundle_dry.ports,
        window_lock_probe=probe,
        registry=reg_dry,
    )
    dry_report = json.loads(capsys.readouterr().out)
    assert rc_dry == 0
    assert dry_report["command"] == "run-task"
    assert dry_report["ok"] is True
    assert dry_report["dryRun"] is True
    assert dry_report["sandboxed"] is True
    assert dry_report["persisted"] is False
    assert dry_report["actionAudit"]["businessClickCount"] == 0
    assert obs_dry.get("entered") is True
    assert "executed" not in obs_dry
    assert dry_report["guards"]["forbiddenZonesComplete"] is True
    assert dry_report["guards"]["forbiddenZoneCount"] == len(REQUIRED_FORBIDDEN_ZONE_NAMES)
    assert dry_report["guards"]["windowMutexAcquired"] is True
    assert probe.probe().occupied is False

    # 2. 默认沙盒模式执行真实业务 + 注入库存/需求/前置事实 -> 生产 SQLite 零改动
    obs_sandbox: dict = {}
    reg_sandbox = _build_demo_cli_registry(require_fact="demo.cli:ready", observed_box=obs_sandbox)
    bundle_sb = build_offline_platform_ports(
        frames=[("f0", clean), ("f1", panel), ("f2", clean)],
        template_store=template_store,
    )
    rc_sb = cli_main(
        [
            "run-task",
            "demo.cli:task",
            "--db-path",
            str(db_path),
            "--account-id",
            str(acc_id),
            "--inject-stock",
            "木板=9,原木=4",
            "--inject-demands",
            '{"木板": 3}',
            "--inject-facts",
            '{"demo.cli:ready": {"ok": true}}',
            "--json",
        ],
        ports=bundle_sb.ports,
        window_lock_probe=probe,
        registry=reg_sandbox,
    )
    sb_report = json.loads(capsys.readouterr().out)
    assert rc_sb == 0
    assert sb_report["ok"] is True
    assert sb_report["sandboxed"] is True
    assert sb_report["persisted"] is False
    assert obs_sandbox["stock"]["木板"] == 9
    assert obs_sandbox["stock"]["原木"] == 4
    assert obs_sandbox["fact"] == {"ok": True}
    assert ("demo.cli:task", {"木板": 3}) in obs_sandbox["demands"]
    # 生产 SQLite 严禁被污染
    ledger_after_sb = prod_store.get_real_engine_daily_ledger(
        acc_id, now_ms=bundle_sb.clock.now_ms()
    )
    assert ledger_after_sb.get("eveningTasksClaimed") is False
    assert prod_store.get_module_daily_state(
        acc_id, "demo.cli", now_ms=bundle_sb.clock.now_ms()
    ) == {}
    assert prod_store.get_module_cooldowns(acc_id, "demo.cli") == {}

    # 3. 显式 --persist 模式 -> 正确写回生产 SQLite
    bundle_persist = build_offline_platform_ports(
        frames=[("f0", clean), ("f1", panel), ("f2", clean)],
        template_store=template_store,
    )
    rc_persist = cli_main(
        [
            "run-task",
            "demo.cli:task",
            "--persist",
            "--db-path",
            str(db_path),
            "--account-id",
            str(acc_id),
            "--inject-facts",
            '{"demo.cli:ready": true}',
            "--json",
        ],
        ports=bundle_persist.ports,
        window_lock_probe=probe,
        registry=reg_sandbox,
    )
    persist_report = json.loads(capsys.readouterr().out)
    assert rc_persist == 0
    assert persist_report["ok"] is True
    assert persist_report["persisted"] is True
    assert persist_report["sandboxed"] is False
    ledger_after_persist = prod_store.get_real_engine_daily_ledger(
        acc_id, now_ms=bundle_persist.clock.now_ms()
    )
    assert ledger_after_persist.get("eveningTasksClaimed") is True
    assert (
        prod_store.get_module_daily_state(
            acc_id, "demo.cli", now_ms=bundle_persist.clock.now_ms()
        ).get("claimedCount")
        == 1
    )
    assert "nextDueAt" in prod_store.get_module_cooldowns(acc_id, "demo.cli")

    # 4. 缺失硬前置且传 --no-deps -> 非零退出码 + 精准缺失依赖诊断
    bundle_nd = build_offline_platform_ports(frames=[("f0", clean)], template_store=template_store)
    rc_nd = cli_main(
        ["run-task", "demo.cli:task", "--no-deps", "--json"],
        ports=bundle_nd.ports,
        window_lock_probe=probe,
        registry=reg_sandbox,
    )
    nd_report = json.loads(capsys.readouterr().out)
    assert rc_nd != 0
    assert nd_report["ok"] is False
    assert "demo.cli:ready" in nd_report["missingDependencies"]["missingHardFacts"]
    assert len(bundle_nd.raw_input.clicks) == 0


def test_cli_run_task_window_mutex_conflict_forbidden_click_and_emergency_stop(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run-task 在窗口互斥占用时立即拒跑，且全程受 10 类付费硬黑名单与急停/人工退让保护。"""
    from backend.engine.runtime.window_mutex import FakeWindowLockProbe

    template_store = VisionTemplateStore()
    clean = _synthesize_clean_hud_frame(template_store)
    panel = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 45, 65), dtype=np.uint8)
    reg = _build_demo_cli_registry()

    # 1. 主控托管会话活跃占用窗口 -> 立即互斥拒跑，非零退出码，零点击
    busy_probe = FakeWindowLockProbe(
        occupied=True,
        owner="real_engine:account:1",
        pid=9988,
        account_id=1,
        account_nickname="活跃主控号",
        run_status="running",
    )
    bundle_busy = build_offline_platform_ports(frames=[("f0", clean)], template_store=template_store)
    rc_busy = cli_main(
        ["run-task", "demo.cli:task", "--json"],
        ports=bundle_busy.ports,
        window_lock_probe=busy_probe,
        registry=reg,
    )
    busy_report = json.loads(capsys.readouterr().out)
    assert rc_busy != 0
    assert busy_report["ok"] is False
    assert busy_report["errorCode"] == "WINDOW_OCCUPIED"
    assert busy_report["windowConflict"]["holderOwner"] == "real_engine:account:1"
    assert len(bundle_busy.raw_input.clicks) == 0

    # 2. 尝试点击 10 类付费硬黑名单区 -> HumanizedInputDriver 强拦，非零退出码
    free_probe = FakeWindowLockProbe(occupied=False)
    reg_forbid = _build_demo_cli_registry(attempt_forbidden_click=True)
    bundle_forbid = build_offline_platform_ports(
        frames=[("f0", clean), ("f1", panel)],
        template_store=template_store,
    )
    rc_forbid = cli_main(
        ["run-task", "demo.cli:task", "--json"],
        ports=bundle_forbid.ports,
        window_lock_probe=free_probe,
        registry=reg_forbid,
    )
    forbid_report = json.loads(capsys.readouterr().out)
    assert rc_forbid != 0
    assert forbid_report["ok"] is False
    assert forbid_report["errorCode"] == "FORBIDDEN_CLICK"
    assert free_probe.probe().occupied is False

    # 3. 急停热键触发 -> 零额外点击立即中止并返回非零退出码
    bundle_estop = build_offline_platform_ports(frames=[("f0", clean)], template_store=template_store)
    bundle_estop.activity_monitor.trigger_emergency_stop()
    rc_estop = cli_main(
        ["run-task", "demo.cli:task", "--json"],
        ports=bundle_estop.ports,
        window_lock_probe=free_probe,
        registry=reg,
    )
    estop_report = json.loads(capsys.readouterr().out)
    assert rc_estop != 0
    assert estop_report["ok"] is False
    assert estop_report["errorCode"] == "INTERRUPTED"
    assert len(bundle_estop.raw_input.clicks) == 0
    assert free_probe.probe().occupied is False


def test_cli_run_task_circuit_breaker_snapshot_and_subprocess_help(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """退场未净熔断时返回非零退出码与脱敏异常截图路径，且子进程 help 零 PyObjC 正常执行。"""
    from backend.engine.runtime.window_mutex import FakeWindowLockProbe

    template_store = VisionTemplateStore()
    clean = _synthesize_clean_hud_frame(template_store)
    dirty = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 45, 65), dtype=np.uint8)
    reg = _build_demo_cli_registry()
    probe = FakeWindowLockProbe(occupied=False)
    artifacts_dir = tmp_path / "cli_artifacts"

    # 仅给 1 帧 clean + 永久 dirty -> 退场补跑 HudGate 失败触发熔断并保存脱敏截图
    bundle_cb = build_offline_platform_ports(
        frames=[("f0", clean), ("f1", dirty)],
        template_store=template_store,
    )
    rc_cb = cli_main(
        [
            "run-task",
            "demo.cli:task",
            "--artifacts-dir",
            str(artifacts_dir),
            "--json",
        ],
        ports=bundle_cb.ports,
        window_lock_probe=probe,
        registry=reg,
    )
    cb_report = json.loads(capsys.readouterr().out)
    assert rc_cb != 0
    assert cb_report["ok"] is False
    assert cb_report["errorCode"] == "CIRCUIT_BREAKER"
    assert len(cb_report["anomalySnapshotPaths"]) >= 1
    assert Path(cb_report["anomalySnapshotPaths"][0]).is_file()
    assert probe.probe().occupied is False

    # 子进程零 PyObjC 校验 run-task 子命令帮助信息
    proc = subprocess.run(
        [sys.executable, "-m", "backend.cli", "run-task", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "--dry-run" in proc.stdout
    assert "--persist" in proc.stdout
    assert "--no-deps" in proc.stdout


def test_cli_run_task_probes_default_console_db_when_db_path_omitted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """PR #115 Spec-6 回归：缺省 --db-path 时必须自动探测默认 console.db 活跃托管会话并互斥拒跑。"""
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore

    default_db = tmp_path / "console.db"
    st = StateStore(default_db)
    assets = load_static_asset_bundle()
    acc = st.create_account(
        nickname="活跃托管船长",
        channel="微信",
        server_name="一区",
        server_no="1",
        account_code="cli-default-db-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=assets.clone_default_desired_config(),
        default_card_prefs=assets.default_card_preferences(),
    )
    st.begin_account_start(int(acc["id"]))

    monkeypatch.setenv("FKSSJ_CONSOLE_DB_PATH", str(default_db))

    template_store = VisionTemplateStore()
    clean = _synthesize_clean_hud_frame(template_store)
    reg = _build_demo_cli_registry()
    bundle = build_offline_platform_ports(
        frames=[("f0", clean)],
        template_store=template_store,
    )

    rc = cli_main(
        [
            "run-task",
            "demo.cli:task",
            "--lock-path",
            str(tmp_path / "other.lock"),
            "--json",
        ],
        ports=bundle.ports,
        registry=reg,
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 3
    assert payload["ok"] is False
    assert payload["errorCode"] == "WINDOW_OCCUPIED"
    assert payload["windowConflict"]["source"] == "sqlite"
    assert bundle.window.capture_count == 0
    assert len(bundle.raw_input.clicks) == 0
