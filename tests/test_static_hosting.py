"""后端公开接缝测试（Slice 5）：单端口一体化静态托管、零外部第三方请求与 /api 404 边界。"""

from __future__ import annotations

import re
from pathlib import Path

import httpx
import pytest

from backend.app import create_app


@pytest.mark.asyncio
async def test_single_port_hosts_sea_salt_frontend_assets_and_preserves_api_404_boundary(
    tmp_path: Path,
) -> None:
    fake_dist = tmp_path / "dist"
    (fake_dist / "assets").mkdir(parents=True)
    (fake_dist / "index.html").write_text(
        '<!doctype html><html lang="zh-CN" data-skin="sea-salt">'
        '<head><link rel="stylesheet" href="/assets/app.css"></head>'
        '<body><div id="app"></div><script type="module" src="/assets/app.js"></script></body>'
        "</html>",
        encoding="utf-8",
    )
    (fake_dist / "assets" / "app.css").write_text(
        "html[data-skin='sea-salt']{background:#eaf3f8;}",
        encoding="utf-8",
    )
    (fake_dist / "assets" / "app.js").write_text(
        "console.log('sea-salt-ready');",
        encoding="utf-8",
    )

    app = create_app(db_path=tmp_path / "console.db", frontend_dist_dir=fake_dist)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. 根路径免登录直达 sea-salt 首页 HTML，且无任何外部第三方站点引用
            root_resp = await client.get("/")
            assert root_resp.status_code == 200
            assert "text/html" in root_resp.headers["content-type"]
            html = root_resp.text
            assert 'data-skin="sea-salt"' in html
            external_refs = re.findall(r'(?:src|href)=["\']https?://[^"\']+', html)
            assert external_refs == []

            # 2. 静态 JS / CSS 资源可由同一服务直接托管加载
            css_resp = await client.get("/assets/app.css")
            assert css_resp.status_code == 200
            assert "#eaf3f8" in css_resp.text

            js_resp = await client.get("/assets/app.js")
            assert js_resp.status_code == 200
            assert "sea-salt-ready" in js_resp.text

            # 3. 同端口 REST API 正常响应，未知 /api/* 路径严格返回 404 JSON 而非 SPA HTML
            api_list = await client.get("/api/game-accounts/list")
            assert api_list.status_code == 200
            assert api_list.json()["success"] is True

            unknown_api = await client.get("/api/non-existent-endpoint")
            assert unknown_api.status_code == 404
            assert "application/json" in unknown_api.headers["content-type"]

            # 4. 非 /api 的前端子路由回退至 SPA index.html
            spa_route = await client.get("/roles/overview")
            assert spa_route.status_code == 200
            assert 'data-skin="sea-salt"' in spa_route.text


@pytest.mark.asyncio
async def test_real_built_frontend_dist_if_present_contains_zero_external_network_urls(
    tmp_path: Path,
) -> None:
    real_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    if not (real_dist / "index.html").is_file():
        pytest.skip("frontend/dist 尚未构建")

    app = create_app(db_path=tmp_path / "console.db", frontend_dist_dir=real_dist)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            html = resp.text
            assert 'data-skin="sea-salt"' in html
            assert re.findall(r'(?:src|href)=["\']https?://[^"\']+', html) == []

            asset_urls = re.findall(r'(?:src|href)=["\'](/assets/[^"\']+)["\']', html)
            assert len(asset_urls) >= 2
            for asset_url in asset_urls:
                asset_resp = await client.get(asset_url)
                assert asset_resp.status_code == 200
                if asset_url.endswith(".css"):
                    # 校验样式产物不含外部 url(http...) 字体或图源请求
                    ext_css_urls = re.findall(r'url\(["\']?https?://[^)"\']+', asset_resp.text)
                    assert ext_css_urls == []
