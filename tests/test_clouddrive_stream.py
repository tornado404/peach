"""CloudDrive2 直连播放旁路、安全回退与云端 mp4repair 闸门测试。"""
from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import unittest
from concurrent import futures
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.parse import quote

import grpc
import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from google.protobuf.empty_pb2 import Empty

from peach import (
    clouddrive_stream as cs,
    downloads_clouddrive as cd,
    downloads_clouddrive_pb2 as pb,
    routes_media,
    settings_file,
)
from peach.config import PeachSettings, normalize_clouddrive_stream_mode
from peach.downloads import CLOUDDRIVE_CREDENTIAL, DownloadSettings
from peach.external_playback import issue
from peach.follow_secrets import CredentialStore
from peach.push_discovery import PushDiscoverySettings
from peach.routes_auth import require_auth
from peach.settings_file import PeachConfig
from peach.streaming import StreamSessionRegistry

TOKEN = "super-secret-cd2-token+slash"
ASSET_PATH = r"B:\Movies\Clip.mp4"


class _FakeUrlCloudDrive:
    def __init__(self):
        self.calls: list[tuple[str, object, str]] = []
        self.root = "/"
        self.mounts = [pb.MountPoint(mountPoint="B:\\", sourceDir="/115root", isMounted=True)]
        self.reply_fn = None
        self.error: grpc.StatusCode | None = None

    def _auth(self, name, request, context):
        header = dict(context.invocation_metadata()).get("authorization", "")
        self.calls.append((name, request, header))
        if header != f"Bearer {TOKEN}":
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "bad token")

    def GetSystemInfo(self, request, context):
        return pb.CloudDriveSystemInfo(IsLogin=True, UserName="u1", SystemReady=True)

    def GetApiTokenInfo(self, request, context):
        self._auth("GetApiTokenInfo", request, context)
        return pb.TokenInfo(
            token=request.value,
            rootDir=self.root,
            permissions=pb.TokenPermissions(allow_list=True, allow_get_mounts=True),
        )

    def GetMountPoints(self, request, context):
        self._auth("GetMountPoints", request, context)
        return pb.GetMountPointsResult(mountPoints=self.mounts)

    def GetDownloadUrlPath(self, request, context):
        self._auth("GetDownloadUrlPath", request, context)
        if self.error is not None:
            context.abort(self.error, "cd2 failed")
        if self.reply_fn is not None:
            return self.reply_fn(request)
        return cd.DownloadUrlPathInfo(
            downloadUrlPath="/static/{SCHEME}/{HOST}/{PREVIEW}/115root/Movies/Clip.mp4?token=signed-xyz",
            expiresIn=120,
        )


def _start_fake_server(fake: _FakeUrlCloudDrive):
    req_t, rep_t = cd.GetDownloadUrlPathRequest, cd.DownloadUrlPathInfo
    handlers = {
        "GetSystemInfo": grpc.unary_unary_rpc_method_handler(
            fake.GetSystemInfo,
            request_deserializer=Empty.FromString,
            response_serializer=pb.CloudDriveSystemInfo.SerializeToString,
        ),
        "GetApiTokenInfo": grpc.unary_unary_rpc_method_handler(
            fake.GetApiTokenInfo,
            request_deserializer=pb.StringValue.FromString,
            response_serializer=pb.TokenInfo.SerializeToString,
        ),
        "GetMountPoints": grpc.unary_unary_rpc_method_handler(
            fake.GetMountPoints,
            request_deserializer=Empty.FromString,
            response_serializer=pb.GetMountPointsResult.SerializeToString,
        ),
        "GetDownloadUrlPath": grpc.unary_unary_rpc_method_handler(
            fake.GetDownloadUrlPath,
            request_deserializer=req_t.FromString,
            response_serializer=rep_t.SerializeToString,
        ),
    }
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler("clouddrive.CloudDriveFileSrv", handlers),))
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, f"http://127.0.0.1:{port}"


class _Clock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


class _ClosableAsyncStream(httpx.AsyncByteStream):
    def __init__(self, data: bytes, on_close=None):
        self._data = data
        self._on_close = on_close
        self.closed = False

    async def __aiter__(self):
        yield self._data

    async def aclose(self):
        self.closed = True
        if self._on_close is not None:
            self._on_close()


class _FakeAsset:
    def __init__(self, asset_id=42, location="115", path=ASSET_PATH, duration=60.0):
        self.id = asset_id
        self.location = location
        self.path = path
        self.duration = duration


class CloudDriveUrlHelperTests(unittest.TestCase):
    def test_assemble_download_url_replaces_placeholders(self):
        url = cs.assemble_download_url(
            "http://127.0.0.1:29798",
            "/static/{SCHEME}/{HOST}/{PREVIEW}/115/a%20b.mp4?token=secret",
            preview=True,
        )
        self.assertEqual(
            url,
            "http://127.0.0.1:29798/static/http/127.0.0.1:29798/true/115/a%20b.mp4?token=secret",
        )

    def test_assemble_download_url_handles_https_and_ipv6(self):
        url = cs.assemble_download_url(
            "https://[::1]:8443",
            "/static/{SCHEME}/{HOST}/{PREVIEW}/clip.mp4",
            preview=False,
        )
        self.assertEqual(url, "https://[::1]:8443/static/https/[::1]:8443/false/clip.mp4")

    def test_assemble_download_url_rejects_origin_escape_and_controls(self):
        for bad in ("", "//evil.example/a.mp4", "/static/ok\r\nX: 1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    cs.assemble_download_url("http://127.0.0.1:29798", bad)

    def test_is_safe_redirect_url_blocks_tokens_http_and_headers(self):
        safe = "https://cdn.example.com/file.mp4?sig=abc"
        self.assertTrue(cs.is_safe_redirect_url(safe, token=TOKEN))
        self.assertFalse(cs.is_safe_redirect_url("http://cdn.example.com/file.mp4", token=TOKEN))
        self.assertFalse(cs.is_safe_redirect_url("https://user:pass@cdn.example.com/file.mp4", token=TOKEN))
        self.assertFalse(cs.is_safe_redirect_url(f"https://cdn.example.com/file.mp4?token={TOKEN}", token=TOKEN))
        self.assertFalse(
            cs.is_safe_redirect_url(f"https://cdn.example.com/file.mp4?token={quote(TOKEN, safe='')}", token=TOKEN)
        )
        self.assertFalse(cs.is_safe_redirect_url(safe, token=TOKEN, user_agent="CustomUA"))
        self.assertFalse(cs.is_safe_redirect_url(safe, token=TOKEN, additional_headers={"Referer": "https://x"}))

    def test_normalize_stream_mode(self):
        self.assertEqual(normalize_clouddrive_stream_mode("off"), "off")
        self.assertEqual(normalize_clouddrive_stream_mode(" PROXY "), "proxy")
        self.assertEqual(normalize_clouddrive_stream_mode("redirect"), "redirect")
        self.assertEqual(normalize_clouddrive_stream_mode("bogus"), "off")
        self.assertEqual(normalize_clouddrive_stream_mode(None), "off")

    def test_settings_file_roundtrip_and_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            data = root / "peach-data"
            data.mkdir()
            config_path = data / "config.toml"
            default_cfg = settings_file.load_config(environ={"PEACH_DATA_ROOT": str(data)})
            self.assertEqual(default_cfg.server.clouddrive_stream_mode, "off")
            self.assertNotIn("clouddrive_stream_mode", settings_file.render(default_cfg))

            config_path.write_text("[server]\nclouddrive_stream_mode = 'proxy'\n", encoding="utf-8")
            loaded = settings_file.load_config(environ={"PEACH_DATA_ROOT": str(data)})
            self.assertEqual(loaded.server.clouddrive_stream_mode, "proxy")
            self.assertIn("clouddrive_stream_mode = 'proxy'", settings_file.render(loaded))

            overridden = settings_file.load_config(
                environ={"PEACH_DATA_ROOT": str(data), "PEACH_CLOUDDRIVE_STREAM_MODE": "redirect"}
            )
            self.assertEqual(overridden.server.clouddrive_stream_mode, "redirect")


class CloudDriveStreamServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.config = PeachConfig(
            self.root,
            self.root / "config.toml",
            present=True,
            locations={"115": (r"B:\Movies",)},
            mounts={"115": ("/Volumes/CloudDrive/115/Movies",)},
        )
        self.fake = _FakeUrlCloudDrive()
        self.server, self.address = _start_fake_server(self.fake)
        self.addCleanup(self.server.stop, 0)
        DownloadSettings(self.config.directory("state")).save({"clouddrive_address": self.address}, {})
        CredentialStore(self.config.directory("secrets")).save(CLOUDDRIVE_CREDENTIAL, {"token": TOKEN})
        PushDiscoverySettings(self.config.directory("state")).save(
            {"prefixes": [{"prefix": "/115root/Movies", "root": r"B:\Movies"}]},
            self.config.locations,
        )
        self.clock = _Clock()

    def _service(self, http_client: httpx.AsyncClient | None = None, *, max_cache_entries: int = 512):
        service = cs.CloudDriveStreamService(
            config_loader=lambda: self.config,
            http_client=http_client,
            clock=self.clock,
            max_cache_entries=max_cache_entries,
        )
        self.addCleanup(service.close)
        return service

    def _make_app(self, service: cs.CloudDriveStreamService, *, mode: str = "proxy", local_file: Path | None = None):
        app = FastAPI()
        app.state.settings = PeachSettings(clouddrive_stream_mode=mode)
        app.state.clouddrive_stream = service
        app.state.stream_sessions = StreamSessionRegistry()
        app.state.playback_loudness = SimpleNamespace(note_activity=lambda: None)
        app.state.external_playback_key = b"k" * 32
        app.state.header_repairs = None
        asset = _FakeAsset()
        self.located_calls = 0
        self.file_for_calls = 0

        def located(_asset):
            self.located_calls += 1
            if local_file is None:
                raise AssertionError("local macFUSE located() should not be called")
            return local_file, local_file.stat()

        def file_for(_asset, thumbnail=False):
            self.file_for_calls += 1
            if local_file is None:
                raise AssertionError("local macFUSE file_for() should not be called")
            return local_file

        app.state.media_engine = SimpleNamespace(
            asset=lambda _id: asset,
            filesystem=SimpleNamespace(located=located, file_for=file_for),
        )
        app.state.transcode_service = SimpleNamespace(
            browser_path=lambda _id, path, **_kw: (path, False),
        )
        app.include_router(routes_media.router)
        app.dependency_overrides[require_auth] = lambda: {}
        return app

    def test_off_mode_is_noop(self):
        service = self._service()
        asset = _FakeAsset()
        self.assertIsNone(service.resolve(asset, mode="off"))
        self.assertEqual(self.fake.calls, [])

    def test_prefix_mapping_skips_get_mount_points(self):
        service = self._service()
        target = service.resolve(_FakeAsset(), mode="proxy")
        self.assertIsNotNone(target)
        methods = [name for name, _, _ in self.fake.calls]
        self.assertNotIn("GetMountPoints", methods)
        req = next(req for name, req, _ in self.fake.calls if name == "GetDownloadUrlPath")
        self.assertEqual(req.path, "/115root/Movies/Clip.mp4")
        self.assertTrue(req.preview)
        self.assertFalse(req.lazy_read)
        self.assertFalse(req.get_direct_url)
        self.assertTrue(target.proxy_url.startswith(self.address + "/static/http/"))

    def test_mount_points_fallback_and_restricted_token_root(self):
        # 清空推送前缀，迫使走 GetMountPoints。
        PushDiscoverySettings(self.config.directory("state")).save({"prefixes": []}, self.config.locations)
        self.config = PeachConfig(
            self.root,
            self.root / "config.toml",
            present=True,
            locations={"115": (r"B:\Movies",)},
            mounts={"115": (r"B:\Movies",)},
        )
        self.fake.root = "/115root"
        service = self._service()
        target = service.resolve(_FakeAsset(), mode="proxy")
        self.assertIsNotNone(target)
        methods = [name for name, _, _ in self.fake.calls]
        self.assertIn("GetMountPoints", methods)
        req = next(req for name, req, _ in self.fake.calls if name == "GetDownloadUrlPath")
        self.assertEqual(req.path, "/Movies/Clip.mp4")

    def test_outside_token_root_and_bad_segments_fall_back_none(self):
        self.fake.root = "/other-root"
        service = self._service()
        self.assertIsNone(service.resolve(_FakeAsset(), mode="proxy"))
        self.assertIsNone(service.resolve(_FakeAsset(asset_id=43, path=r"B:\Movies\..\secret.mp4"), mode="proxy"))

    def test_ttl_cache_short_expiry_and_negative_miss_cache(self):
        count = 0

        def reply(_req):
            nonlocal count
            count += 1
            if count == 1:
                return cd.DownloadUrlPathInfo(downloadUrlPath="/static/{SCHEME}/{HOST}/{PREVIEW}/a.mp4", expiresIn=3600)
            if count == 2:
                return cd.DownloadUrlPathInfo(downloadUrlPath="/static/{SCHEME}/{HOST}/{PREVIEW}/b.mp4", expiresIn=20)
            return cd.DownloadUrlPathInfo(downloadUrlPath="/static/{SCHEME}/{HOST}/{PREVIEW}/c.mp4", expiresIn=60)

        self.fake.reply_fn = reply
        service = self._service()
        asset = _FakeAsset()

        # expiresIn=3600 -> 封顶 300s
        self.assertIn("/a.mp4", service.resolve(asset, mode="proxy").proxy_url)
        self.clock.now += 299
        self.assertIn("/a.mp4", service.resolve(asset, mode="proxy").proxy_url)
        self.assertEqual(count, 1)

        # 过期后取到 expiresIn=20 -> <= 30s，不入缓存
        self.clock.now += 2
        self.assertIn("/b.mp4", service.resolve(asset, mode="proxy").proxy_url)
        self.assertIn("/c.mp4", service.resolve(asset, mode="proxy").proxy_url)
        self.assertEqual(count, 3)

        # expiresIn=60 -> 30s
        self.clock.now += 29
        self.assertIn("/c.mp4", service.resolve(asset, mode="proxy").proxy_url)
        self.assertEqual(count, 3)

        # gRPC 失败进入 60s 负缓存
        self.fake.error = grpc.StatusCode.UNAVAILABLE
        self.clock.now += 2
        self.assertIsNone(service.resolve(asset, mode="proxy"))
        calls_before = len([1 for name, _, _ in self.fake.calls if name == "GetDownloadUrlPath"])
        self.clock.now += 30
        self.assertIsNone(service.resolve(asset, mode="proxy"))
        calls_after = len([1 for name, _, _ in self.fake.calls if name == "GetDownloadUrlPath"])
        self.assertEqual(calls_before, calls_after)

        # 负缓存到期后会重试
        self.fake.error = None
        self.clock.now += 31
        self.assertIsNotNone(service.resolve(asset, mode="proxy"))

    def test_lru_cache_is_bounded(self):
        service = self._service(max_cache_entries=2)
        for asset_id in (1, 2, 3):
            service.resolve(_FakeAsset(asset_id=asset_id, path=rf"B:\Movies\{asset_id}.mp4"), mode="proxy")
        self.assertEqual(len(service._cache), 2)
        self.assertNotIn((1, "115", r"B:\Movies\1.mp4", "proxy"), service._cache)

    def test_no_token_or_query_leak_in_logs(self):
        self.fake.error = grpc.StatusCode.PERMISSION_DENIED
        service = self._service()
        with self.assertLogs("peach.clouddrive_stream", level=logging.WARNING) as cm:
            self.assertIsNone(service.resolve(_FakeAsset(), mode="proxy"))
        joined = "\n".join(cm.output)
        self.assertNotIn(TOKEN, joined)
        self.assertNotIn("signed-xyz", joined)
        self.assertNotIn("downloadUrlPath", joined)

    def test_proxy_range_head_416_headers_and_skip_macfuse(self):
        seen_requests: list[httpx.Request] = []
        closed: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            seen_requests.append(request)
            if request.method == "HEAD":
                return httpx.Response(
                    200,
                    headers={"content-type": "video/mp4", "content-length": "100", "accept-ranges": "bytes"},
                )
            if request.headers.get("range") == "bytes=999-":
                return httpx.Response(
                    416,
                    headers={
                        "content-range": "bytes */100",
                        "content-type": "text/html",
                        "content-length": "12",
                    },
                )
            return httpx.Response(
                206,
                headers={
                    "content-type": "video/mp4",
                    "content-length": "4",
                    "content-range": "bytes 0-3/100",
                    "accept-ranges": "bytes",
                },
                stream=_ClosableAsyncStream(b"abcd", on_close=lambda: closed.append("get")),
            )

        async_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
            follow_redirects=False,
        )
        self.addCleanup(lambda: asyncio.run(async_client.aclose()))
        service = self._service(async_client)
        app = self._make_app(service, mode="proxy")

        with TestClient(app) as client:
            resp = client.get(
                "/stream?id=42&session=s1",
                headers={
                    "Range": "bytes=0-3",
                    "If-Range": '"etag-1"',
                    "Accept": "video/mp4",
                    "Cookie": "peach_session=secret",
                    "Authorization": "Bearer browser-secret",
                    "X-Custom": "should-drop",
                },
            )
            self.assertEqual(resp.status_code, 206)
            self.assertEqual(resp.content, b"abcd")
            self.assertEqual(resp.headers["content-range"], "bytes 0-3/100")
            self.assertEqual(resp.headers["cache-control"], "no-store")
            self.assertEqual(resp.headers["referrer-policy"], "no-referrer")
            self.assertEqual(self.located_calls, 0)
            self.assertIn("get", closed)
            self.assertEqual(app.state.stream_sessions.active_count("s1"), 0)

            upstream_req = seen_requests[0]
            self.assertEqual(upstream_req.headers["range"], "bytes=0-3")
            self.assertEqual(upstream_req.headers["if-range"], '"etag-1"')
            self.assertEqual(upstream_req.headers["accept"], "video/mp4")
            self.assertEqual(upstream_req.headers["accept-encoding"], "identity")
            self.assertNotIn("cookie", upstream_req.headers)
            self.assertNotIn("authorization", upstream_req.headers)
            self.assertNotIn("x-custom", upstream_req.headers)

            head = client.head("/stream?id=42&session=s1")
            self.assertEqual(head.status_code, 200)
            self.assertEqual(head.content, b"")
            self.assertEqual(head.headers["content-length"], "100")

            rng = client.get("/stream?id=42&session=s1", headers={"Range": "bytes=999-"})
            self.assertEqual(rng.status_code, 416)
            self.assertEqual(rng.content, b"")
            self.assertEqual(rng.headers["content-range"], "bytes */100")
            self.assertNotIn("content-type", rng.headers)
            self.assertEqual(rng.headers.get("content-length"), "0")
            self.assertNotIn("content-encoding", rng.headers)

            # 已取消会话返回 410
            app.state.stream_sessions.cancel("dead")
            cancelled = client.get("/stream?id=42&session=dead")
            self.assertEqual(cancelled.status_code, 410)

    def test_cross_origin_redirect_strips_credential_headers(self):
        seen: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if request.url.host == "127.0.0.1":
                return httpx.Response(302, headers={"location": "https://cdn.example.com/v.mp4"})
            return httpx.Response(200, headers={"content-type": "video/mp4"}, content=b"ok")

        async_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
            follow_redirects=False,
        )
        self.addCleanup(lambda: asyncio.run(async_client.aclose()))
        self.fake.reply_fn = lambda _req: cd.DownloadUrlPathInfo(
            downloadUrlPath="",
            directUrl=f"{self.address}/direct/v.mp4",
            additionalHeaders={
                "Authorization": "Bearer secret",
                "Cookie": "sid=1",
                "Proxy-Authorization": "Basic abc",
                "X-Keep": "yes",
            },
        )
        service = self._service(async_client)
        app = self._make_app(service, mode="proxy")

        with TestClient(app) as client:
            resp = client.get("/stream?id=42")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.content, b"ok")

        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0].headers["authorization"], "Bearer secret")
        self.assertEqual(seen[0].headers["cookie"], "sid=1")
        self.assertEqual(seen[0].headers["proxy-authorization"], "Basic abc")
        self.assertNotIn("authorization", seen[1].headers)
        self.assertNotIn("cookie", seen[1].headers)
        self.assertNotIn("proxy-authorization", seen[1].headers)
        self.assertEqual(seen[1].headers["x-keep"], "yes")

    def test_redirect_mode_302_only_for_safe_https_direct_url(self):
        self.fake.reply_fn = lambda _req: cd.DownloadUrlPathInfo(
            downloadUrlPath="/static/{SCHEME}/{HOST}/{PREVIEW}/clip.mp4?token=signed",
            directUrl="https://cdn.example.com/clip.mp4?sig=1",
        )
        service = self._service()
        app = self._make_app(service, mode="redirect")
        with TestClient(app) as client:
            resp = client.get("/stream?id=42", follow_redirects=False)
            self.assertEqual(resp.status_code, 302)
            self.assertEqual(resp.headers["location"], "https://cdn.example.com/clip.mp4?sig=1")
            self.assertEqual(resp.headers["cache-control"], "no-store")
            self.assertEqual(resp.headers["referrer-policy"], "no-referrer")
            self.assertEqual(self.located_calls, 0)

        # 不安全的 directUrl（含令牌或自定义头）回退 proxy，绝不 302
        async def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "video/mp4"}, content=b"proxied")

        async_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
            follow_redirects=False,
        )
        self.addCleanup(lambda: asyncio.run(async_client.aclose()))
        self.fake.reply_fn = lambda _req: cd.DownloadUrlPathInfo(
            downloadUrlPath="/static/{SCHEME}/{HOST}/{PREVIEW}/clip.mp4?token=signed",
            directUrl=f"https://cdn.example.com/clip.mp4?token={TOKEN}",
        )
        service2 = self._service(async_client)
        app2 = self._make_app(service2, mode="redirect")
        with TestClient(app2) as client:
            resp = client.get("/stream?id=42", follow_redirects=False)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.content, b"proxied")

    def test_upstream_failure_falls_back_to_local_file(self):
        local_file = self.root / "local.mp4"
        local_file.write_bytes(b"local-bytes")

        async def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(502, content=b"bad gateway")

        async_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
            follow_redirects=False,
        )
        self.addCleanup(lambda: asyncio.run(async_client.aclose()))
        service = self._service(async_client)
        app = self._make_app(service, mode="proxy", local_file=local_file)

        with TestClient(app) as client:
            resp = client.get("/stream?id=42")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.content, b"local-bytes")
            self.assertEqual(self.located_calls, 1)

            origin = "http://testserver"
            ticket = issue(app.state.external_playback_key, 42, origin=origin)
            ext = client.get(f"/external-stream/42?ticket={ticket}&origin={quote(origin, safe='')}")
            self.assertEqual(ext.status_code, 200)
            self.assertEqual(ext.content, b"local-bytes")
            self.assertEqual(self.file_for_calls, 1)

    def test_external_stream_uses_bypass_before_file_for(self):
        async def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "video/mp4"}, content=b"ext-cd2")

        async_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
            follow_redirects=False,
        )
        self.addCleanup(lambda: asyncio.run(async_client.aclose()))
        service = self._service(async_client)
        app = self._make_app(service, mode="proxy")

        origin = "http://testserver"
        ticket = issue(app.state.external_playback_key, 42, origin=origin)
        with TestClient(app) as client:
            resp = client.get(f"/external-stream/42?ticket={ticket}&origin={quote(origin, safe='')}")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.content, b"ext-cd2")
            self.assertEqual(self.file_for_calls, 0)

    def test_stream_skips_bypass_for_original_and_non_native_suffix(self):
        local_file = self.root / "local.mkv"
        local_file.write_bytes(b"mkv-local")
        service = self._service()
        app = self._make_app(service, mode="proxy", local_file=local_file)

        with TestClient(app) as client:
            resp = client.get("/stream?id=42&original=1")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.content, b"mkv-local")
            self.assertEqual(self.located_calls, 1)
            self.assertEqual(self.fake.calls, [])

        app.state.media_engine.asset = lambda _id: _FakeAsset(path=r"B:\Movies\Clip.mkv")
        with TestClient(app) as client:
            resp = client.get("/stream?id=42")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.content, b"mkv-local")
            self.assertEqual(self.located_calls, 2)
            self.assertEqual(self.fake.calls, [])

    def test_env_override_takes_precedence_over_settings(self):
        service = self._service()
        app = self._make_app(service, mode="proxy")
        with mock.patch.dict(os.environ, {"PEACH_CLOUDDRIVE_STREAM_MODE": "off"}):
            self.assertEqual(cs.stream_mode(app.state), "off")
        with mock.patch.dict(os.environ, {"PEACH_CLOUDDRIVE_STREAM_MODE": "redirect"}):
            self.assertEqual(cs.stream_mode(app.state), "redirect")


class CloudMp4RepairGatingTests(unittest.TestCase):
    def _state(self, existing=None):
        requested: list[int] = []
        store = SimpleNamespace(
            lookup=lambda _id, _src, stat=None: existing,
            request=lambda asset_id, _src: requested.append(asset_id),
        )
        transcode = SimpleNamespace(
            requires_conversion=lambda *_a, **_kw: True,
            decode_order_timestamps=lambda *_a, **_kw: True,
        )
        state = SimpleNamespace(
            header_repairs=store,
            transcode_service=transcode,
            stream_sessions=StreamSessionRegistry(),
        )
        return state, requested

    def test_cloud_location_skips_auto_mp4repair_request(self):
        state, requested = self._state(existing=None)
        self.assertTrue(routes_media._needs_conversion(state, 1, Path("a.mp4"), "s1", location="115"))
        self.assertTrue(routes_media._needs_conversion(state, 2, Path("b.mp4"), "s1", location="pikpak"))
        self.assertEqual(requested, [])

    def test_cloud_location_uses_existing_sidecar_and_allows_explicit_request(self):
        state, requested = self._state(existing="header")
        self.assertFalse(routes_media._needs_conversion(state, 1, Path("a.mp4"), "s1", location="115"))
        self.assertEqual(requested, [])

        state2, requested2 = self._state(existing=None)
        self.assertTrue(
            routes_media._needs_conversion(state2, 1, Path("a.mp4"), "s1", location="115", allow_cloud_repair=True)
        )
        self.assertEqual(requested2, [1])

    def test_local_location_keeps_auto_mp4repair_request(self):
        state, requested = self._state(existing=None)
        self.assertTrue(routes_media._needs_conversion(state, 9, Path("local.mp4"), "s1", location="local"))
        self.assertEqual(requested, [9])


if __name__ == "__main__":
    unittest.main()
