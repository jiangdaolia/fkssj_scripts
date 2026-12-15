"""backend.vision.cli 离线端到端公开接缝测试（Ticket #37）。

覆盖四个子命令：
1. doctor          — 离线/环境体检、JSON 与人类可读输出、缺失权限/依赖/窗口中文诊断与非零退出码
2. verify-anchors  — 零点击只读体检窗口尺寸/侧栏形态/Retina 缩放、干净 HUD 四锚点+红返回、双层模板与 9 类硬黑名单
3. scan-factory    — 生产建筑面板产品中心核 114×114 裁剪、官方中文配方名识别/归一与写入本机热覆盖目录（可立即重载）
4. capture-fixture — 脱敏测试帧序列与坐标/锚点元数据导出，并可直接回放喂给 FrameSequenceWindowSession
5. 子进程 `python -m backend.vision.cli` 在零 PyObjC 环境下正常执行。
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
from backend.vision.cli import load_captured_fixture, main as cli_main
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
    """python -m backend.vision.cli doctor --offline 在零 PyObjC 子进程中正常执行并返回 JSON 体检结果。"""
    proc = subprocess.run(
        [sys.executable, "-m", "backend.vision.cli", "doctor", "--offline", "--json"],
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
            "backend.vision.cli",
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
