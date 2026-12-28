"""CloudDrive2 直连播放旁路：复用官方 `GetDownloadUrlPath`，失败时回退本机挂载。"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Callable, Mapping
from urllib.parse import quote, urljoin, urlsplit

import grpc
import httpx
from google.protobuf.empty_pb2 import Empty
from starlette.background import BackgroundTask
from starlette.responses import RedirectResponse, Response, StreamingResponse

from . import clouddrive_proxy, platform, settings_file
from .config import normalize_clouddrive_stream_mode
from .download_profiles import active as endpoint_values
from .downloads import DownloadError, DownloadSettings, clean_address
from .downloads_clouddrive import CloudDriveClient, verify_account
from .follow_secrets import CredentialError, CredentialStore
from .media_sources import CLOUD_LOCATIONS
from .push_discovery import CloudPathError, PushDiscoverySettings, _clean_segments
from .remote_media_cache import MEDIA_HEADERS

LOGGER = logging.getLogger(__name__)

MAX_CACHE_ENTRIES = 512
DEFAULT_URL_TTL = 300.0
EXPIRY_SAFETY_MARGIN = 30.0
MISS_TTL = 60.0
MAPPING_TTL = 60.0
RPC_TIMEOUT = 3.0
HTTP_TIMEOUT = httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)
MAX_REDIRECTS = 3
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_CREDENTIAL_HEADERS = frozenset({"cookie", "authorization", "proxy-authorization"})
_FORWARDED_REQUEST_HEADERS = ("range", "if-range", "accept")
_RANGE_ERROR_STRIP = frozenset({"content-type", "content-length", "content-encoding"})


@dataclass(frozen=True)
class _ResolvedTarget:
    proxy_url: str
    headers: tuple[tuple[str, str], ...]
    direct_url: str
    user_agent: str
    additional_headers: tuple[tuple[str, str], ...]
    token: str
    expires_at: float | None

    @property
    def redirect_safe(self) -> bool:
        return is_safe_redirect_url(
            self.direct_url,
            token=self.token,
            user_agent=self.user_agent,
            additional_headers=dict(self.additional_headers),
        )


def stream_mode(state=None) -> str:
    """读取当前直连模式：环境变量覆盖设置项，默认关闭。"""
    env = os.environ.get("PEACH_CLOUDDRIVE_STREAM_MODE")
    if env is not None:
        return normalize_clouddrive_stream_mode(env)
    settings = getattr(state, "settings", None)
    return normalize_clouddrive_stream_mode(getattr(settings, "clouddrive_stream_mode", "off"))


def _origin(url: str) -> tuple[str, str, int | None] | None:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("http", "https") or not host or parsed.username or parsed.password:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return scheme, host, port


def _netloc(parsed) -> str:
    host = parsed.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    return f"{host}:{parsed.port}" if parsed.port is not None else host


def assemble_download_url(base_address: str, template: str, *, preview: bool = True) -> str:
    """将 CD2 的路径模板拼成同源下载 URL，禁止跳出 CD2 自身来源。"""
    normalized = clean_address(base_address)
    base = urlsplit(normalized)
    if base.scheme not in ("http", "https") or not base.hostname or base.username or base.password:
        raise ValueError("invalid CloudDrive2 base address")
    raw = str(template or "").strip()
    if not raw or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError("empty or invalid download URL template")
    filled = (
        raw.replace("{SCHEME}", base.scheme)
        .replace("{HOST}", _netloc(base))
        .replace("{PREVIEW}", "true" if preview else "false")
    )
    if not filled.startswith("/"):
        filled = "/" + filled
    if filled.startswith("//"):
        raise ValueError("download URL template must not change origin")
    assembled = f"{base.scheme}://{_netloc(base)}{filled}"
    if _origin(assembled) != _origin(normalized):
        raise ValueError("assembled download URL does not match CloudDrive2 origin")
    return assembled


def is_safe_redirect_url(
    url: str,
    *,
    token: str = "",
    user_agent: str = "",
    additional_headers: Mapping[str, str] | None = None,
) -> bool:
    """仅允许无需自定义请求头且不含 CD2 令牌的 HTTPS 直链做 302 跳转。"""
    if not url or user_agent or additional_headers:
        return False
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme.lower() != "https" or not parsed.hostname or parsed.username or parsed.password:
        return False
    if token:
        encoded = quote(token, safe="")
        if token in url or (encoded and encoded in url):
            return False
    return True


def _cache_ttl(reply) -> float:
    has_field = getattr(reply, "HasField", None)
    if callable(has_field):
        try:
            has_expiry = has_field("expiresIn")
        except ValueError:
            has_expiry = False
    else:
        has_expiry = getattr(reply, "expiresIn", None) not in (None, 0)
    if not has_expiry:
        return DEFAULT_URL_TTL
    expires_in = float(getattr(reply, "expiresIn", 0) or 0)
    if expires_in <= EXPIRY_SAFETY_MARGIN:
        return 0.0
    return min(expires_in - EXPIRY_SAFETY_MARGIN, DEFAULT_URL_TTL)


def _proxy_request_headers(incoming: Mapping[str, str], target: _ResolvedTarget) -> dict[str, str]:
    headers: dict[str, str] = {"Accept": incoming.get("accept") or "*/*", "Accept-Encoding": "identity"}
    for name in _FORWARDED_REQUEST_HEADERS:
        if name == "accept":
            continue
        value = incoming.get(name)
        if value:
            headers[name.title()] = value
    for key, value in target.headers:
        headers[key] = value
    return headers


def _strip_credential_headers(headers: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in _CREDENTIAL_HEADERS}


def _response_headers(upstream: httpx.Response, *, status_code: int) -> dict[str, str]:
    headers = {name: upstream.headers[name] for name in MEDIA_HEADERS if name in upstream.headers}
    headers["cache-control"] = "no-store"
    headers["referrer-policy"] = "no-referrer"
    if status_code == 416:
        return {k: v for k, v in headers.items() if k not in _RANGE_ERROR_STRIP}
    return headers


def _join_cloud_path(remote_root: str, tail: tuple[str, ...]) -> str:
    if not remote_root or not remote_root.startswith("/"):
        raise ValueError("cloud remote root missing")
    root_parts = _clean_segments(remote_root) if remote_root.strip("/") else ()
    tail_parts = _clean_segments("/".join(tail))
    return str(PurePosixPath("/", *root_parts, *tail_parts))


def _load_cd2_credentials(config) -> tuple[str, str, str] | None:
    address = DownloadSettings(config.directory("state")).load().clouddrive_address
    if not address:
        return None
    try:
        normalized = clean_address(address)
        values = endpoint_values(CredentialStore(config.directory("secrets")), "clouddrive2", normalized)
    except (CredentialError, DownloadError, ValueError):
        return None
    token = values.get("token", "")
    if not token:
        return None
    return normalized, token, values.get("username", "")


class CloudDriveStreamService:
    """将云端媒体资产映射到 CD2 流 URL，并提供有界缓存与安全代理。"""

    def __init__(
        self,
        *,
        config_loader: Callable[[], object] = settings_file.load_config,
        client_factory: Callable[[str, str], CloudDriveClient] | None = None,
        http_client: httpx.AsyncClient | None = None,
        account_verifier: Callable[[str, str], None] = verify_account,
        clock: Callable[[], float] = time.monotonic,
        max_cache_entries: int = MAX_CACHE_ENTRIES,
        miss_ttl: float = MISS_TTL,
        mapping_ttl: float = MAPPING_TTL,
        rpc_timeout: float = RPC_TIMEOUT,
    ) -> None:
        self._config_loader = config_loader
        self._client_factory = client_factory or (
            lambda address, token: CloudDriveClient(address, token, timeout=rpc_timeout)
        )
        self._account_verifier = account_verifier
        self._clock = clock
        self._max_cache_entries = max_cache_entries
        self._miss_ttl = miss_ttl
        self._mapping_ttl = mapping_ttl
        self._rpc_timeout = rpc_timeout
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[int, str, str, str], tuple[float, _ResolvedTarget]] = OrderedDict()
        self._misses: OrderedDict[tuple[int, str, str, str], float] = OrderedDict()
        self._client: CloudDriveClient | None = None
        self._client_key: tuple[str, str] | None = None
        self._mounts_cache: tuple[float, tuple[str, str], list] | None = None
        self._prefixes_cache: tuple[float, str, tuple] | None = None
        self._http_client = http_client
        self._owns_http_client = http_client is None

    def _get_http_client(self) -> httpx.AsyncClient:
        with self._lock:
            if self._http_client is None:
                self._http_client = httpx.AsyncClient(
                    trust_env=False,
                    follow_redirects=False,
                    timeout=HTTP_TIMEOUT,
                )
                self._owns_http_client = True
            return self._http_client

    async def aclose(self) -> None:
        with self._lock:
            http_client = self._http_client if self._owns_http_client else None
            self._http_client = None
            grpc_client = self._client
            self._client = None
            self._client_key = None
        if grpc_client is not None:
            try:
                grpc_client.close()
            except Exception:
                pass
        if http_client is not None:
            await http_client.aclose()

    def close(self) -> None:
        with self._lock:
            grpc_client = self._client
            self._client = None
            self._client_key = None
        if grpc_client is not None:
            try:
                grpc_client.close()
            except Exception:
                pass

    def _get_grpc_client(self, address: str, token: str, username: str) -> CloudDriveClient:
        key = (address, token)
        old = None
        with self._lock:
            if self._client is not None and self._client_key == key:
                return self._client
            old = self._client
            self._client = None
            self._client_key = None
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        if username:
            self._account_verifier(address, username)
        client = self._client_factory(address, token)
        with self._lock:
            if self._client is None:
                self._client = client
                self._client_key = key
                return client
            if self._client_key == key:
                existing = self._client
            else:
                existing = None
        if existing is not None:
            try:
                client.close()
            except Exception:
                pass
            return existing
        return client

    def _prefixes(self, config) -> tuple:
        state_dir = str(config.directory("state"))
        now = self._clock()
        with self._lock:
            if (self._prefixes_cache is not None
                    and self._prefixes_cache[0] > now
                    and self._prefixes_cache[1] == state_dir):
                return self._prefixes_cache[2]
        prefixes = PushDiscoverySettings(config.directory("state")).load(config.locations).prefixes
        with self._lock:
            self._prefixes_cache = (now + self._mapping_ttl, state_dir, prefixes)
        return prefixes

    def _mounts(self, client: CloudDriveClient, client_key: tuple[str, str]) -> list:
        now = self._clock()
        with self._lock:
            if (self._mounts_cache is not None
                    and self._mounts_cache[0] > now
                    and self._mounts_cache[1] == client_key):
                return self._mounts_cache[2]
        try:
            mounts = list(client.call("GetMountPoints", Empty(), "readMountPoints").mountPoints)
        except (DownloadError, grpc.RpcError, OSError):
            mounts = []
        with self._lock:
            self._mounts_cache = (now + self._mapping_ttl, client_key, mounts)
        return mounts

    def _cloud_path(self, config, asset, client: CloudDriveClient, client_key: tuple[str, str]) -> str:
        location, index, tail = platform.resolve_root(asset.path, roots=config.locations)
        if location is None or location not in CLOUD_LOCATIONS or not tail:
            raise ValueError("asset path is not under a declared cloud root")
        declared_roots = config.locations.get(location, ())
        if index < 0 or index >= len(declared_roots):
            raise ValueError("declared root index out of range")
        declared_root = declared_roots[index]
        mount_entries = config.mounts.get(location, ())
        mount = mount_entries[index] if index < len(mount_entries) else declared_root
        prefixes = self._prefixes(config)
        remote_root = clouddrive_proxy.media_remote_path(declared_root, mount, prefixes, ())
        if not remote_root:
            mounts = self._mounts(client, client_key)
            remote_root = clouddrive_proxy.media_remote_path(declared_root, mount, prefixes, mounts)
            if not remote_root:
                # macOS 的 CloudDrive2 macFUSE 挂载会上报 localMount=true，仍需按 mountPoint 映射云端源目录。
                best: tuple[int, str] | None = None
                for point in mounts:
                    if not getattr(point, "isMounted", False):
                        continue
                    source_dir = str(getattr(point, "sourceDir", "") or "")
                    mount_point = str(getattr(point, "mountPoint", "") or "")
                    if not source_dir.startswith("/") or not mount_point:
                        continue
                    tail_rel = clouddrive_proxy._relative(mount, mount_point)
                    if tail_rel is not None:
                        candidate = (len(mount_point), str(PurePosixPath(source_dir, *tail_rel)))
                        if best is None or candidate[0] > best[0]:
                            best = candidate
                remote_root = best[1] if best is not None else ""
        return _join_cloud_path(remote_root, tail)

    def _cached(self, key: tuple[int, str, str, str]) -> _ResolvedTarget | None | object:
        now = self._clock()
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None:
                if entry[0] > now:
                    self._cache.move_to_end(key)
                    return entry[1]
                self._cache.pop(key, None)
            missed = self._misses.get(key)
            if missed is not None:
                if missed > now:
                    self._misses.move_to_end(key)
                    return _MISS
                self._misses.pop(key, None)
        return None

    def _remember(self, key: tuple[int, str, str, str], target: _ResolvedTarget, ttl: float) -> None:
        if ttl <= 0:
            return
        now = self._clock()
        with self._lock:
            self._misses.pop(key, None)
            self._cache.pop(key, None)
            self._cache[key] = (now + ttl, target)
            while len(self._cache) > self._max_cache_entries:
                self._cache.popitem(last=False)

    def _remember_miss(self, key: tuple[int, str, str, str]) -> None:
        now = self._clock()
        with self._lock:
            self._cache.pop(key, None)
            self._misses.pop(key, None)
            self._misses[key] = now + self._miss_ttl
            while len(self._misses) > self._max_cache_entries:
                self._misses.popitem(last=False)

    def resolve(self, asset, *, mode: str) -> _ResolvedTarget | None:
        """同步解析 CD2 下载地址并维护 TTL/负缓存；任何失败都返回 None。"""
        if mode == "off" or getattr(asset, "location", None) not in CLOUD_LOCATIONS:
            return None
        key = (int(asset.id), str(asset.location), str(asset.path), mode)
        cached = self._cached(key)
        if cached is _MISS:
            return None
        if isinstance(cached, _ResolvedTarget):
            return cached
        try:
            config = self._config_loader()
            credentials = _load_cd2_credentials(config)
            if credentials is None:
                self._remember_miss(key)
                return None
            address, token, username = credentials
            client = self._get_grpc_client(address, token, username)
            cloud_path = self._cloud_path(config, asset, client, (address, token))
            reply = client.download_url(
                cloud_path,
                preview=True,
                lazy_read=False,
                get_direct_url=(mode == "redirect"),
            )
            direct_url = str(getattr(reply, "directUrl", "") or "").strip()
            user_agent = str(getattr(reply, "userAgent", "") or "").strip()
            additional_headers = tuple(dict(getattr(reply, "additionalHeaders", {}) or {}).items())
            template = str(getattr(reply, "downloadUrlPath", "") or "").strip()
            if template:
                proxy_url = assemble_download_url(address, template, preview=True)
                proxy_headers: tuple[tuple[str, str], ...] = ()
            elif direct_url and _origin(direct_url) is not None:
                proxy_url = direct_url
                extra = dict(additional_headers)
                if user_agent and not any(k.lower() == "user-agent" for k in extra):
                    extra["User-Agent"] = user_agent
                proxy_headers = tuple(extra.items())
            else:
                raise ValueError("CloudDrive2 returned neither downloadUrlPath nor directUrl")
            ttl = _cache_ttl(reply)
            target = _ResolvedTarget(
                proxy_url=proxy_url,
                headers=proxy_headers,
                direct_url=direct_url,
                user_agent=user_agent,
                additional_headers=additional_headers,
                token=token,
                expires_at=(self._clock() + ttl) if ttl > 0 else None,
            )
            self._remember(key, target, ttl)
            return target
        except (CloudPathError, DownloadError, ValueError, OSError, grpc.RpcError) as exc:
            LOGGER.warning("clouddrive direct stream unavailable for asset %s: %s",
                           getattr(asset, "id", "?"), type(exc).__name__)
            self._remember_miss(key)
            return None

    async def _open_upstream(
        self,
        method: str,
        target: _ResolvedTarget,
        incoming: Mapping[str, str],
    ) -> httpx.Response | None:
        client = self._get_http_client()
        url = target.proxy_url
        headers = _proxy_request_headers(incoming, target)
        current_origin = _origin(url)
        if current_origin is None:
            return None
        for _ in range(MAX_REDIRECTS + 1):
            request = client.build_request(method, url, headers=headers)
            response = await client.send(request, stream=True, follow_redirects=False)
            if response.status_code not in _REDIRECT_STATUSES:
                if 200 <= response.status_code < 300 or response.status_code == 416:
                    return response
                status = response.status_code
                await response.aclose()
                LOGGER.warning("clouddrive upstream returned HTTP %s", status)
                return None
            location = response.headers.get("location") or ""
            await response.aclose()
            if not location:
                return None
            next_url = urljoin(url, location)
            next_origin = _origin(next_url)
            if next_origin is None:
                return None
            if next_origin != current_origin:
                headers = _strip_credential_headers(headers)
            url = next_url
            current_origin = next_origin
        return None

    async def maybe_response(
        self,
        request,
        asset,
        *,
        session: str = "",
        mode: str | None = None,
        allow_redirect: bool = True,
    ):
        """满足条件时直接返回 302/StreamingResponse；否则返回 None 回退本地挂载。"""
        state = request.app.state
        active_mode = normalize_clouddrive_stream_mode(mode) if mode is not None else stream_mode(state)
        if active_mode == "off" or getattr(asset, "location", None) not in CLOUD_LOCATIONS:
            return None
        if session and state.stream_sessions.is_cancelled(session):
            return Response(status_code=410, headers={"Cache-Control": "no-store"})
        key = (int(asset.id), str(asset.location), str(asset.path), active_mode)
        target = await asyncio.to_thread(self.resolve, asset, mode=active_mode)
        if target is None:
            return None
        if allow_redirect and active_mode == "redirect" and target.redirect_safe:
            return RedirectResponse(
                target.direct_url,
                status_code=302,
                headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
            )
        try:
            upstream = await self._open_upstream(request.method, target, request.headers)
        except (OSError, httpx.HTTPError) as exc:
            LOGGER.warning("clouddrive upstream error for asset %s: %s",
                           getattr(asset, "id", "?"), type(exc).__name__)
            upstream = None
        if upstream is None:
            self._remember_miss(key)
            return None
        headers = _response_headers(upstream, status_code=upstream.status_code)
        if upstream.status_code == 416 or request.method == "HEAD":
            await upstream.aclose()
            return Response(status_code=upstream.status_code, headers=headers)

        async def _close_upstream() -> None:
            await upstream.aclose()

        async def body():
            task = asyncio.current_task()
            registered = not session or state.stream_sessions.register(session, task)
            try:
                if not registered:
                    return
                if upstream.is_stream_consumed:
                    if upstream.content:
                        yield upstream.content
                else:
                    async for chunk in upstream.aiter_raw():
                        yield chunk
            finally:
                try:
                    await asyncio.shield(upstream.aclose())
                finally:
                    if session and registered:
                        state.stream_sessions.unregister(session, task)

        return StreamingResponse(
            body(),
            status_code=upstream.status_code,
            headers=headers,
            background=BackgroundTask(_close_upstream),
        )


_MISS = object()


def service_for(state) -> CloudDriveStreamService:
    service = getattr(state, "clouddrive_stream", None)
    if service is None:
        service = CloudDriveStreamService()
        state.clouddrive_stream = service
    return service


async def maybe_response(request, asset, *, session: str = "", allow_redirect: bool = True):
    active_mode = stream_mode(request.app.state)
    if active_mode == "off" or getattr(asset, "location", None) not in CLOUD_LOCATIONS:
        return None
    return await service_for(request.app.state).maybe_response(
        request, asset, session=session, mode=active_mode, allow_redirect=allow_redirect,
    )
