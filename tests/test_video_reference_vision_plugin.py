from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from astrbot.core.agent.message import TextPart
from astrbot.core.message.components import Plain, Reply, Video
from astrbot.core.provider.entities import ProviderRequest


PLUGIN_MAIN_PATH = Path(__file__).resolve().parents[1] / "main.py"

spec = importlib.util.spec_from_file_location(
    "astrbot_plugin_video_reference_vision_main",
    str(PLUGIN_MAIN_PATH),
)
assert spec and spec.loader
plugin_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin_module
spec.loader.exec_module(plugin_module)

VideoMessageCache = plugin_module.VideoMessageCache
VideoCaptionContextCache = plugin_module.VideoCaptionContextCache
Main = plugin_module.Main
MediaProbeInfo = plugin_module.MediaProbeInfo
TokenUsageSnapshot = plugin_module.TokenUsageSnapshot
extract_video_path = plugin_module._extract_path_from_video_attachment_text
detect_video_strategy = plugin_module._detect_video_strategy
normalize_openai_base_url = plugin_module._normalize_openai_base_url
normalize_mimo_media_resolution = plugin_module._normalize_mimo_media_resolution
extract_token_usage_snapshot = plugin_module._extract_token_usage_snapshot


class DummyProvider:
    def __init__(
        self,
        provider_config: dict,
        model: str = "",
        *,
        completion_text: str = "",
        usage=None,
    ) -> None:
        self.provider_config = provider_config
        self._model = model or str(provider_config.get("model", ""))
        self._key = str(provider_config.get("key", "") or "")
        self._completion_text = completion_text
        self._usage = usage
        self.calls: list[dict] = []

    def get_model(self) -> str:
        return self._model

    def get_current_key(self) -> str:
        return self._key

    async def text_chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(completion_text=self._completion_text, usage=self._usage)


class DummyContext:
    def __init__(self, provider: DummyProvider, extra_providers: dict[str, DummyProvider] | None = None) -> None:
        self._provider = provider
        self._extra_providers = extra_providers or {}

    def get_using_provider(self, umo: str | None = None):
        del umo
        return self._provider

    def get_provider_by_id(self, provider_id: str):
        if provider_id == self._provider.provider_config.get("id"):
            return self._provider
        return self._extra_providers.get(provider_id)


class SaveableConfig(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.save_calls = 0

    def save_config(self):
        self.save_calls += 1


class DummyEvent:
    def __init__(
        self,
        *,
        session_id: str,
        message_id: str,
        message_chain: list,
        message_str: str = "",
        sender_id: str = "u1",
        timestamp: int = 123,
    ) -> None:
        self.unified_msg_origin = session_id
        self.message_str = message_str
        self.message_obj = SimpleNamespace(
            message_id=message_id,
            message=message_chain,
            sender=SimpleNamespace(user_id=sender_id),
            timestamp=timestamp,
        )
        self.stopped = False

    def stop_event(self) -> None:
        self.stopped = True


def make_event(**kwargs) -> DummyEvent:
    return DummyEvent(**kwargs)


async def _assembled_content(req: ProviderRequest) -> list[dict]:
    return (await req.assemble_context())["content"]


def test_video_cache_put_get_and_expire():
    cache = VideoMessageCache(ttl_seconds=5, max_entries=2)
    cache.put(
        session_id="s1",
        message_id="m1",
        videos=[{"file": "file:///a.mp4", "cover": "", "path": ""}],
        sender_id="u1",
        timestamp=1,
        now_ts=100,
    )
    assert cache.get(session_id="s1", message_id="m1", now_ts=101) is not None
    assert cache.get(session_id="s1", message_id="m1", now_ts=106) is None


def test_video_caption_context_cache_consumes_configured_rounds():
    cache = VideoCaptionContextCache(max_entries=10)
    cache.put(
        session_id="s1",
        message_id="m1",
        caption_text="视频里有人在介绍配置。",
        rounds=2,
        now_ts=100,
    )

    first = cache.consume(session_id="s1")
    second = cache.consume(session_id="s1")
    third = cache.consume(session_id="s1")

    assert [item.caption_text for item in first] == ["视频里有人在介绍配置。"]
    assert first[0].remaining_rounds == 2
    assert [item.caption_text for item in second] == ["视频里有人在介绍配置。"]
    assert second[0].remaining_rounds == 1
    assert third == []


def test_extract_path_from_video_attachment_text_windows_style():
    text = (
        "[Video Attachment in quoted message: name demo.mp4, "
        "path D:\\qq data\\clips\\demo test.mp4]"
    )
    assert extract_video_path(text) == r"D:\qq data\clips\demo test.mp4"


@pytest.mark.asyncio
async def test_mode_off_does_not_intercept_direct_video(tmp_path: Path):
    video_file = tmp_path / "off.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {"id": "chat_qwen", "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-vl-max"}
    )
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "off",
            "allow_direct_video": False,
            "intercept_direct_video_llm_request": True,
        },
    )

    event = make_event(
        session_id="platform:group:100",
        message_id="msg_off",
        message_chain=[Video.fromFileSystem(str(video_file))],
        message_str="帮我看看这是什么",
    )
    req = ProviderRequest(prompt="帮我看看这是什么")

    await plugin.inject_quoted_video(event, req)

    assert event.stopped is False
    assert req.contexts == []
    assert req.prompt == "帮我看看这是什么"


@pytest.mark.asyncio
async def test_provider_denylist_prevents_direct_intercept(tmp_path: Path):
    video_file = tmp_path / "deny.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {"id": "chat_qwen", "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-vl-max"}
    )
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "auto",
            "provider_denylist": ["qwen-vl-max"],
        },
    )

    event = make_event(
        session_id="platform:group:101",
        message_id="msg_deny",
        message_chain=[Video.fromFileSystem(str(video_file))],
        message_str="帮我看看这是什么",
    )
    req = ProviderRequest(prompt="帮我看看这是什么")

    await plugin.inject_quoted_video(event, req)

    assert event.stopped is False
    assert req.contexts == []


@pytest.mark.asyncio
async def test_direct_video_only_request_is_intercepted(tmp_path: Path):
    video_file = tmp_path / "direct.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {"id": "chat_qwen", "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-vl-max"}
    )
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "auto",
            "allow_direct_video": False,
            "intercept_direct_video_llm_request": True,
        },
    )

    event = make_event(
        session_id="platform:group:102",
        message_id="msg_direct",
        message_chain=[Video.fromFileSystem(str(video_file))],
        message_str="",
    )
    req = ProviderRequest(
        extra_user_content_parts=[
            TextPart(text=f"[Video Attachment: name direct.mp4, path {video_file}]")
        ]
    )

    await plugin.inject_quoted_video(event, req)

    assert event.stopped is True
    assert req.contexts == []


@pytest.mark.asyncio
async def test_direct_video_with_text_is_also_intercepted(tmp_path: Path):
    video_file = tmp_path / "direct_text.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {"id": "chat_qwen", "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-vl-max"}
    )
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "auto",
            "allow_direct_video": False,
            "intercept_direct_video_llm_request": True,
        },
    )

    event = make_event(
        session_id="platform:group:103",
        message_id="msg_direct_text",
        message_chain=[Video.fromFileSystem(str(video_file))],
        message_str="帮我看看这是什么",
    )
    req = ProviderRequest(prompt="帮我看看这是什么")

    await plugin.inject_quoted_video(event, req)

    assert event.stopped is True
    assert req.contexts == []
    assert req.prompt == "帮我看看这是什么"


@pytest.mark.asyncio
async def test_capture_and_inject_from_reply_chain_rewrites_request(tmp_path: Path):
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {"id": "chat_qwen", "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-vl-max"}
    )
    plugin = Main(
        DummyContext(provider),
        config={"enabled": True, "mode": "auto", "max_base64_mb": 10},
    )

    reply = Reply(id="msg_video_1", chain=[Video.fromFileSystem(str(video_file))])
    event = make_event(
        session_id="platform:group:104",
        message_id="msg_query_2",
        message_chain=[reply],
        message_str="请分析这个视频",
    )
    req = ProviderRequest(
        prompt="请分析这个视频",
        extra_user_content_parts=[
            TextPart(
                text="[Video Attachment in quoted message: name clip.mp4, path /tmp/clip.mp4]"
            )
        ],
    )

    await plugin.inject_quoted_video(event, req)

    assert req.prompt == "请分析这个视频"
    assert req.image_urls == []
    assert req.audio_urls == []
    assert req.contexts == []
    content = await _assembled_content(req)
    assert any(part.get("type") == "video_url" for part in content)
    assert not any(
        part.get("type") == "text"
        and str(part.get("text", "")).startswith("[Video Attachment")
        for part in content
    )


@pytest.mark.asyncio
async def test_inject_from_reply_id_cache_fallback(tmp_path: Path):
    video_file = tmp_path / "clip2.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {"id": "chat_openrouter", "api_base": "https://openrouter.ai/api/v1", "model": "openrouter/any-video-model"}
    )
    plugin = Main(DummyContext(provider), config={"enabled": True, "mode": "auto"})

    capture_event = make_event(
        session_id="platform:group:105",
        message_id="original_video_msg",
        message_chain=[Video.fromFileSystem(str(video_file))],
    )
    await plugin.capture_video_message(capture_event)

    event = make_event(
        session_id="platform:group:105",
        message_id="query_msg",
        message_chain=[Reply(id="original_video_msg", chain=[])],
        message_str="引用视频后提问",
    )
    req = ProviderRequest(prompt="引用视频后提问")

    await plugin.inject_quoted_video(event, req)

    assert req.contexts == []
    assert any(part.get("type") == "video_url" for part in await _assembled_content(req))


@pytest.mark.asyncio
async def test_reply_chain_video_with_invalid_file_uses_path_fallback(tmp_path: Path):
    video_file = tmp_path / "qq_cached.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {"id": "chat_qwen", "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-vl-max"}
    )
    plugin = Main(DummyContext(provider), config={"enabled": True, "mode": "auto"})

    reply_video = Video(file="894034488f5679dc30046b8e1af3746a.mp4", path=str(video_file))
    event = make_event(
        session_id="platform:group:105b",
        message_id="query_msg_path_fallback",
        message_chain=[Reply(id="quoted_qq_video", chain=[reply_video])],
        message_str="引用视频后提问",
    )
    req = ProviderRequest(prompt="引用视频后提问")

    await plugin.inject_quoted_video(event, req)

    assert req.contexts == []
    assert any(part.get("type") == "video_url" for part in await _assembled_content(req))


@pytest.mark.asyncio
async def test_provider_allowlist_blocks_non_matching_provider(tmp_path: Path):
    video_file = tmp_path / "clip3.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {"id": "chat_qwen", "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-vl-max"}
    )
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "auto",
            "provider_allowlist": ["kimi"],
        },
    )

    event = make_event(
        session_id="platform:group:106",
        message_id="query_1",
        message_chain=[Reply(id="r1", chain=[Video.fromFileSystem(str(video_file))])],
        message_str="test",
    )
    req = ProviderRequest(prompt="test")

    await plugin.inject_quoted_video(event, req)

    assert req.contexts == []
    assert req.prompt == "test"


@pytest.mark.asyncio
async def test_invalid_video_file_without_fallback_does_not_raise(tmp_path: Path):
    provider = DummyProvider(
        {"id": "chat_qwen", "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-vl-max"}
    )
    plugin = Main(DummyContext(provider), config={"enabled": True, "mode": "auto"})

    reply_video = Video(file="894034488f5679dc30046b8e1af3746a.mp4", path="")
    event = make_event(
        session_id="platform:group:106b",
        message_id="query_invalid_video",
        message_chain=[Reply(id="quoted_invalid_video", chain=[reply_video])],
        message_str="test",
    )
    req = ProviderRequest(prompt="test")

    await plugin.inject_quoted_video(event, req)

    assert req.contexts == []
    assert req.prompt == "test"


@pytest.mark.asyncio
async def test_kimi_auto_uses_base64_for_small_local_video(tmp_path: Path):
    video_file = tmp_path / "kimi_small.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {"id": "chat_kimi", "api_base": "https://api.moonshot.cn/v1", "model": "kimi-k2.5", "key": "k_test_key"}
    )
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "auto",
            "kimi_strategy": "auto",
            "max_base64_mb": 10,
        },
    )

    event = make_event(
        session_id="platform:group:107",
        message_id="query_2",
        message_chain=[Reply(id="k1", chain=[Video.fromFileSystem(str(video_file))])],
        message_str="read this video",
    )
    req = ProviderRequest(prompt="read this video")

    class FailAsyncOpenAI:
        def __init__(self, *args, **kwargs):
            raise AssertionError("small local Kimi video should not upload in auto mode")

    with patch("openai.AsyncOpenAI", FailAsyncOpenAI):
        await plugin.inject_quoted_video(event, req)

    assert req.contexts == []
    content = await _assembled_content(req)
    assert any(
        part.get("type") == "video_url"
        and str(part.get("video_url", {}).get("url", "")).startswith("data:video/")
        for part in content
    )


@pytest.mark.asyncio
async def test_kimi_auto_uploads_oversized_local_video(tmp_path: Path):
    video_file = tmp_path / "kimi_big.mp4"
    video_file.write_bytes(b"\x00" * (2 * 1024 * 1024))

    provider = DummyProvider(
        {"id": "chat_kimi", "api_base": "https://api.moonshot.cn/v1", "model": "kimi-k2.5", "key": "k_test_key"}
    )
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "auto",
            "kimi_strategy": "auto",
            "max_base64_mb": 1,
            "kimi_upload_on_oversize": True,
        },
    )

    event = make_event(
        session_id="platform:group:108",
        message_id="query_3",
        message_chain=[Reply(id="k2", chain=[Video.fromFileSystem(str(video_file))])],
        message_str="read this video",
    )
    req = ProviderRequest(prompt="read this video")

    class FakeAsyncOpenAI:
        def __init__(self, api_key, base_url, default_headers=None):
            assert api_key == "k_test_key"
            assert base_url.startswith("https://api.moonshot.cn")
            assert default_headers is None

        async def post(self, path, cast_to, body, files, options):
            assert path == "/files"
            assert cast_to is plugin_module.KimiFileObject
            assert body == {"purpose": "video"}
            assert options == {"headers": {"Content-Type": "multipart/form-data"}}
            filename, data, mime_type = files["file"]
            assert filename == "upload.mp4"
            assert data == video_file.read_bytes()
            assert mime_type == "video/mp4"
            return SimpleNamespace(id="file_test_oversize")

    with patch("openai.AsyncOpenAI", FakeAsyncOpenAI):
        await plugin.inject_quoted_video(event, req)

    assert req.contexts == []
    content = await _assembled_content(req)
    assert any(
        part.get("type") == "video_url"
        and str(part.get("video_url", {}).get("url", "")).startswith("ms://")
        for part in content
    )


@pytest.mark.asyncio
async def test_kimi_explicit_upload_overrides_public_url(tmp_path: Path):
    local_video = tmp_path / "downloaded.mp4"
    local_video.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {"id": "chat_kimi", "api_base": "https://api.moonshot.cn/v1", "model": "kimi-k2.5", "key": "k_test_key"}
    )
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "auto",
            "kimi_strategy": "upload",
            "prefer_public_url": True,
        },
    )

    remote_video = Video(file="https://example.com/demo.mp4")

    async def fake_convert_to_file_path(self):
        del self
        return str(local_video)

    event = make_event(
        session_id="platform:group:109",
        message_id="query_4",
        message_chain=[Reply(id="k3", chain=[remote_video])],
        message_str="read this remote video",
    )
    req = ProviderRequest(prompt="read this remote video")

    class FakeAsyncOpenAI:
        def __init__(self, api_key, base_url, default_headers=None):
            assert default_headers is None

        async def post(self, path, cast_to, body, files, options):
            assert path == "/files"
            assert cast_to is plugin_module.KimiFileObject
            assert body == {"purpose": "video"}
            assert options == {"headers": {"Content-Type": "multipart/form-data"}}
            filename, data, mime_type = files["file"]
            assert filename == "upload.mp4"
            assert data == local_video.read_bytes()
            assert mime_type == "video/mp4"
            return SimpleNamespace(id="file_test_remote_upload")

    with patch.object(Video, "convert_to_file_path", fake_convert_to_file_path), patch(
        "openai.AsyncOpenAI", FakeAsyncOpenAI
    ):
        await plugin.inject_quoted_video(event, req)

    assert req.contexts == []
    content = await _assembled_content(req)
    assert any(
        part.get("type") == "video_url"
        and str(part.get("video_url", {}).get("url", "")).startswith("ms://")
        for part in content
    )


@pytest.mark.asyncio
async def test_opencode_kimi_remote_video_uses_base64_not_public_url(tmp_path: Path):
    local_video = tmp_path / "opencode_kimi.mp4"
    local_video.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {
            "id": "chat_opencode_kimi",
            "api_base": "https://opencode.ai/zen/go/v1/chat/completions",
            "model": "opencode-go/kimi-k2.6",
        }
    )
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "auto",
            "prefer_public_url": True,
            "kimi_strategy": "auto",
            "max_base64_mb": 10,
        },
    )

    remote_video = Video(file="https://example.com/opencode-kimi.mp4")

    async def fake_convert_to_file_path(self):
        del self
        return str(local_video)

    event = make_event(
        session_id="platform:group:109b",
        message_id="query_4b",
        message_chain=[Reply(id="k3b", chain=[remote_video])],
        message_str="read this remote video",
    )
    req = ProviderRequest(prompt="read this remote video")

    with patch.object(Video, "convert_to_file_path", fake_convert_to_file_path):
        await plugin.inject_quoted_video(event, req)

    assert req.contexts == []
    content = await _assembled_content(req)
    assert any(
        part.get("type") == "video_url"
        and str(part.get("video_url", {}).get("url", "")).startswith("data:video/")
        for part in content
    )
    assert not any(
        part.get("type") == "video_url"
        and str(part.get("video_url", {}).get("url", "")).startswith("https://")
        for part in content
    )


@pytest.mark.asyncio
async def test_kimicode_base_url_skips_native_video_injection_when_frame_caption_unavailable(
    tmp_path: Path,
):
    video_file = tmp_path / "kimi_code_big.mp4"
    video_file.write_bytes(b"\x00" * (2 * 1024 * 1024))

    provider = DummyProvider(
        {
            "id": "chat_kimi_code",
            "api_base": "https://api.kimi.com/coding/v1",
            "model": "kimi-k2.6",
            "key": "kc_test_key",
        }
    )
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "auto",
            "kimi_strategy": "auto",
            "max_base64_mb": 1,
            "kimi_upload_on_oversize": True,
        },
    )

    event = make_event(
        session_id="platform:group:109c",
        message_id="query_4c",
        message_chain=[Reply(id="k3c", chain=[Video.fromFileSystem(str(video_file))])],
        message_str="read this video",
    )
    req = ProviderRequest(prompt="read this video")

    await plugin.inject_quoted_video(event, req)

    content = await _assembled_content(req)
    assert isinstance(content, str)
    assert "read this video" in content


@pytest.mark.asyncio
async def test_kimicode_transport_auto_uses_upload_for_small_local_video(tmp_path: Path):
    video_file = tmp_path / "kimi_code_small.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    chat_provider = DummyProvider(
        {"id": "chat_text", "api_base": "https://api.example.com/v1", "model": "text-only-model"}
    )
    plugin = Main(
        DummyContext(chat_provider),
        config={
            "enabled": True,
            "mode": "auto",
            "kimi_strategy": "auto",
            "video_caption_direct_enabled": True,
            "video_caption_direct_transport": "kimicode",
            "video_caption_direct_base_url": "https://api.kimi.com/coding/v1",
            "video_caption_direct_api_key": "direct_test_key",
            "video_caption_direct_model": "kimi-k2.6",
        },
    )

    provider = plugin._build_direct_caption_provider()
    assert provider is not None
    assert provider.get_model() == plugin_module.KIMI_CODE_MODEL_ID

    class FakeAsyncOpenAI:
        def __init__(self, api_key, base_url, default_headers=None):
            assert api_key == "direct_test_key"
            assert base_url == "https://api.kimi.com/coding/v1"
            assert default_headers is not None
            assert default_headers["X-Msh-Platform"] == "kimi_cli"

        async def post(self, path, cast_to, body, files, options):
            assert path == "/files"
            assert cast_to is plugin_module.KimiFileObject
            assert body == {"purpose": "video"}
            assert options == {"headers": {"Content-Type": "multipart/form-data"}}
            filename, data, mime_type = files["file"]
            assert filename == "upload.mp4"
            assert data == video_file.read_bytes()
            assert mime_type == "video/mp4"
            return SimpleNamespace(id="file_test_direct_kimicode_small")

    with patch("openai.AsyncOpenAI", FakeAsyncOpenAI):
        part = await plugin._build_video_part(
            Video.fromFileSystem(str(video_file)),
            strategy=detect_video_strategy(provider, mode="force"),
            provider=provider,
        )

    assert part is not None
    assert str(part.get("video_url", {}).get("url", "")).startswith("ms://")


@pytest.mark.asyncio
async def test_direct_transport_kimicode_forces_kimi_upload_on_custom_base(tmp_path: Path):
    video_file = tmp_path / "direct_kimicode_big.mp4"
    video_file.write_bytes(b"\x00" * (2 * 1024 * 1024))

    chat_provider = DummyProvider(
        {"id": "chat_text", "api_base": "https://api.example.com/v1", "model": "text-only-model"}
    )
    plugin = Main(
        DummyContext(chat_provider),
        config={
            "enabled": True,
            "mode": "auto",
            "kimi_strategy": "auto",
            "max_base64_mb": 1,
            "kimi_upload_on_oversize": True,
            "video_caption_direct_enabled": True,
            "video_caption_direct_transport": "kimicode",
            "video_caption_direct_base_url": "https://proxy.example.com/v1",
            "video_caption_direct_api_key": "direct_test_key",
            "video_caption_direct_model": "kimi-k2.6",
        },
    )

    provider = plugin._build_direct_caption_provider()
    assert provider is not None
    assert provider.get_model() == plugin_module.KIMI_CODE_MODEL_ID
    assert detect_video_strategy(provider, mode="force") == "kimi"

    class FakeAsyncOpenAI:
        def __init__(self, api_key, base_url, default_headers=None):
            assert api_key == "direct_test_key"
            assert base_url == "https://proxy.example.com/v1"
            assert default_headers is not None
            assert default_headers["X-Msh-Platform"] == "kimi_cli"

        async def post(self, path, cast_to, body, files, options):
            assert path == "/files"
            assert cast_to is plugin_module.KimiFileObject
            assert body == {"purpose": "video"}
            assert options == {"headers": {"Content-Type": "multipart/form-data"}}
            filename, data, mime_type = files["file"]
            assert filename == "upload.mp4"
            assert data == video_file.read_bytes()
            assert mime_type == "video/mp4"
            return SimpleNamespace(id="file_test_direct_kimicode")

    with patch("openai.AsyncOpenAI", FakeAsyncOpenAI):
        part = await plugin._build_video_part(
            Video.fromFileSystem(str(video_file)),
            strategy=detect_video_strategy(provider, mode="force"),
            provider=provider,
        )

    assert part is not None
    assert str(part.get("video_url", {}).get("url", "")).startswith("ms://")


def test_direct_transport_generic_disables_kimi_transport_override():
    provider = plugin_module.DirectCaptionProvider(
        provider_id="__video_caption_direct__",
        transport="generic",
        api_base="https://proxy.example.com/v1",
        api_key="direct_test_key",
        model="kimi-k2.6",
        timeout_seconds=30,
    )

    assert detect_video_strategy(provider, mode="force") == "generic"


def test_direct_transport_qwen_forces_qwen_strategy_on_custom_base():
    provider = plugin_module.DirectCaptionProvider(
        provider_id="__video_caption_direct__",
        transport="qwen",
        api_base="https://proxy.example.com/v1",
        api_key="direct_test_key",
        model="custom-video-model",
        timeout_seconds=30,
    )

    assert detect_video_strategy(provider, mode="force") == "qwen"


def test_direct_kimicode_model_is_optional_and_normalized():
    provider = DummyProvider(
        {"id": "chat_text", "api_base": "https://api.example.com/v1", "model": "text-only-model"}
    )
    plugin = Main(
        DummyContext(provider),
        config={
            "video_caption_direct_enabled": True,
            "video_caption_direct_transport": "auto",
            "video_caption_direct_base_url": "https://api.kimi.com/coding/v1",
            "video_caption_direct_api_key": "direct_test_key",
            "video_caption_direct_model": "",
        },
    )

    direct_provider = plugin._build_direct_caption_provider()

    assert direct_provider is not None
    assert direct_provider.get_model() == plugin_module.KIMI_CODE_MODEL_ID


@pytest.mark.asyncio
async def test_direct_kimicode_text_chat_uses_kimi_compat_headers():
    provider = plugin_module.DirectCaptionProvider(
        provider_id="__video_caption_direct__",
        transport="kimicode",
        api_base="https://api.kimi.com/coding/v1",
        api_key="direct_test_key",
        model="kimi-k2.6",
        timeout_seconds=30,
    )
    assert provider.get_model() == plugin_module.KIMI_CODE_MODEL_ID

    class FakeCompletions:
        async def create(self, **kwargs):
            assert kwargs["model"] == plugin_module.KIMI_CODE_MODEL_ID
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    class FakeChat:
        def __init__(self):
            self.completions = FakeCompletions()

    class FakeAsyncOpenAI:
        def __init__(self, api_key, base_url, timeout=None, default_headers=None):
            assert api_key == "direct_test_key"
            assert base_url == "https://api.kimi.com/coding/v1"
            assert timeout == 30
            assert default_headers is not None
            assert default_headers["X-Msh-Platform"] == "kimi_cli"
            assert default_headers["User-Agent"].startswith("KimiCLI/")
            self.chat = FakeChat()

    with patch("openai.AsyncOpenAI", FakeAsyncOpenAI):
        resp = await provider.text_chat(contexts=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}])

    assert resp.completion_text == "ok"


def test_normalize_openai_base_url_strips_chat_completions_suffix():
    assert (
        normalize_openai_base_url("https://api.kimi.com/coding/v1/chat/completions")
        == "https://api.kimi.com/coding/v1"
    )
    assert (
        normalize_openai_base_url("https://api.example.com/v1/responses")
        == "https://api.example.com/v1"
    )


def test_qwen_strategy_detection_uses_dashscope_base_and_transport():
    official_provider = DummyProvider(
        {
            "id": "video_qwen",
            "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "model": "qwen3.6-plus",
        }
    )
    transport_provider = DummyProvider(
        {
            "id": "video_qwen_custom",
            "api_base": "https://api.example.com/v1",
            "model": "custom-video-model",
            "video_transport": "qwen",
        }
    )

    assert detect_video_strategy(official_provider, mode="auto") == "qwen"
    assert detect_video_strategy(transport_provider, mode="auto") == "qwen"


@pytest.mark.asyncio
async def test_qwen_remote_video_part_adds_fps():
    provider = DummyProvider(
        {
            "id": "video_qwen",
            "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "model": "qwen3.6-plus",
        }
    )
    plugin = Main(
        DummyContext(provider),
        config={"enabled": True, "qwen_fps": 1.5},
    )

    part = await plugin._build_video_part(
        Video(file="https://example.com/demo.mp4"),
        strategy="qwen",
        provider=provider,
    )

    assert part == {
        "type": "video_url",
        "video_url": {"url": "https://example.com/demo.mp4"},
        "fps": 1.5,
    }


@pytest.mark.asyncio
async def test_qwen_local_video_part_obeys_qwen_base64_limit(tmp_path: Path):
    video_file = tmp_path / "qwen_local.mp4"
    video_file.write_bytes(b"\x00" * (8 * 1024 * 1024))
    provider = DummyProvider(
        {
            "id": "video_qwen",
            "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "model": "qwen3.6-plus",
        }
    )
    plugin = Main(
        DummyContext(provider),
        config={"enabled": True, "max_base64_mb": 20},
    )

    part = await plugin._build_video_part(
        Video.fromFileSystem(str(video_file)),
        strategy="qwen",
        provider=provider,
    )

    assert part is None


@pytest.mark.asyncio
async def test_qwen_local_video_part_uses_data_url_under_qwen_limit(tmp_path: Path):
    video_file = tmp_path / "qwen_small.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    provider = DummyProvider(
        {
            "id": "video_qwen",
            "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "model": "qwen3.6-plus",
        }
    )
    plugin = Main(DummyContext(provider), config={"enabled": True})

    part = await plugin._build_video_part(
        Video.fromFileSystem(str(video_file)),
        strategy="qwen",
        provider=provider,
    )

    assert part["type"] == "video_url"
    assert part["video_url"]["url"].startswith("data:video/mp4;base64,")
    assert part["fps"] == 2.0


def test_mimo_strategy_detection_uses_official_base_and_transport():
    official_provider = DummyProvider(
        {
            "id": "video_mimo",
            "api_base": "https://api.xiaomimimo.com/v1",
            "model": "mimo-v2.5",
        }
    )
    transport_provider = DummyProvider(
        {
            "id": "video_mimo_custom",
            "api_base": "https://api.example.com/v1",
            "model": "custom-video-model",
            "video_transport": "mimo",
        }
    )

    assert detect_video_strategy(official_provider, mode="auto") == "mimo"
    assert detect_video_strategy(transport_provider, mode="auto") == "mimo"


def test_mimo_media_resolution_normalization():
    assert normalize_mimo_media_resolution("max") == "max"
    assert normalize_mimo_media_resolution("DEFAULT") == "default"
    assert normalize_mimo_media_resolution("bad-value") == "default"


@pytest.mark.asyncio
async def test_mimo_remote_video_part_adds_fps_and_media_resolution():
    provider = DummyProvider(
        {
            "id": "video_mimo",
            "api_base": "https://api.xiaomimimo.com/v1",
            "model": "mimo-v2.5",
        }
    )
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mimo_fps": 3.5,
            "mimo_media_resolution": "max",
        },
    )

    part = await plugin._build_video_part(
        Video(file="https://example.com/demo.mp4"),
        strategy="mimo",
        provider=provider,
    )

    assert part == {
        "type": "video_url",
        "video_url": {"url": "https://example.com/demo.mp4"},
        "fps": 3.5,
        "media_resolution": "max",
    }


@pytest.mark.asyncio
async def test_mimo_local_video_part_uses_data_url(tmp_path: Path):
    video_file = tmp_path / "mimo_local.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    provider = DummyProvider(
        {
            "id": "video_mimo",
            "api_base": "https://api.xiaomimimo.com/v1",
            "model": "mimo-v2.5",
        }
    )
    plugin = Main(DummyContext(provider), config={"enabled": True})

    part = await plugin._build_video_part(
        Video.fromFileSystem(str(video_file)),
        strategy="mimo",
        provider=provider,
    )

    assert part["type"] == "video_url"
    assert part["video_url"]["url"].startswith("data:video/mp4;base64,")
    assert part["fps"] == 2.0
    assert part["media_resolution"] == "default"


def test_extract_token_usage_snapshot_from_astrbot_usage():
    usage = SimpleNamespace(input_other=120, input_cached=30, output=50)
    snapshot = extract_token_usage_snapshot(
        SimpleNamespace(completion_text="ok", usage=usage)
    )

    assert snapshot == TokenUsageSnapshot(
        input_tokens=150,
        output_tokens=50,
        total_tokens=200,
        cached_tokens=30,
    )


def test_extract_token_usage_snapshot_from_openai_usage():
    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=200,
        total_tokens=1200,
        prompt_tokens_details=SimpleNamespace(cached_tokens=64),
    )
    snapshot = extract_token_usage_snapshot(
        SimpleNamespace(completion_text="ok", usage=usage)
    )

    assert snapshot == TokenUsageSnapshot(
        input_tokens=1000,
        output_tokens=200,
        total_tokens=1200,
        cached_tokens=64,
    )


def test_resolve_frame_extraction_params_count_mode():
    provider = DummyProvider({"id": "chat_text", "api_base": "https://api.example.com/v1", "model": "text"})
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "video_caption_frame_mode": "count",
            "video_caption_frame_count": 4,
        },
    )

    fps_expr, frame_limit = plugin._resolve_frame_extraction_params(duration_seconds=10.0)

    assert fps_expr == "0.400000"
    assert frame_limit == 4


def test_plugin_init_backfills_new_config_defaults_for_settings_page():
    provider = DummyProvider({"id": "chat_text", "api_base": "https://api.example.com/v1", "model": "text"})
    config = SaveableConfig({"enabled": True})

    plugin = Main(DummyContext(provider), config=config)

    assert config["video_caption_frame_mode"] == "auto"
    assert config["video_caption_frame_auto_min_context_k"] == 150
    assert config["video_caption_frame_auto_max_context_k"] == 200
    assert config["video_caption_context_cache_rounds"] == 0
    assert config["qwen_max_base64_mb"] == 7
    assert config["mimo_fps"] == 2.0
    assert config["mimo_media_resolution"] == "default"
    assert plugin.config["video_caption_frame_mode"] == "auto"
    assert config.save_calls == 1


def test_resolve_frame_extraction_params_fps_mode():
    provider = DummyProvider({"id": "chat_text", "api_base": "https://api.example.com/v1", "model": "text"})
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "video_caption_frame_mode": "fps",
            "video_caption_frame_fps": 1.5,
        },
    )

    fps_expr, frame_limit = plugin._resolve_frame_extraction_params(duration_seconds=10.0)

    assert fps_expr == "1.500000"
    assert frame_limit == 15


def test_resolve_frame_extraction_params_fps_mode_without_duration():
    provider = DummyProvider({"id": "chat_text", "api_base": "https://api.example.com/v1", "model": "text"})
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "video_caption_frame_mode": "fps",
            "video_caption_frame_fps": 2.0,
        },
    )

    fps_expr, frame_limit = plugin._resolve_frame_extraction_params(duration_seconds=None)

    assert fps_expr == "2.000000"
    assert frame_limit is None


def test_resolve_frame_extraction_params_auto_mode_uses_context_budget():
    provider = DummyProvider({"id": "chat_text", "api_base": "https://api.example.com/v1", "model": "text"})
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "video_caption_frame_mode": "auto",
            "video_caption_frame_auto_min_context_k": 150,
            "video_caption_frame_auto_max_context_k": 200,
        },
    )

    plan = plugin._resolve_frame_extraction_params(
        duration_seconds=10.0,
        probe_info=MediaProbeInfo(
            duration_seconds=10.0,
            width=640,
            height=360,
            fps=30.0,
            frame_count=300,
        ),
    )

    assert plan.mode == "auto"
    assert plan.frame_limit == 164
    assert plan.fps_expr == "16.400000"
    assert plan.output_width is None
    assert plan.output_height is None
    assert plan.target_min_tokens == 150000
    assert plan.target_max_tokens == 200000
    assert plan.estimated_total_tokens <= 200000


def test_resolve_frame_extraction_params_auto_mode_caps_high_resolution_frames():
    provider = DummyProvider({"id": "chat_text", "api_base": "https://api.example.com/v1", "model": "text"})
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "video_caption_frame_mode": "auto",
            "video_caption_frame_auto_min_context_k": 150,
            "video_caption_frame_auto_max_context_k": 200,
        },
    )

    plan = plugin._resolve_frame_extraction_params(
        duration_seconds=10.0,
        probe_info=MediaProbeInfo(
            duration_seconds=10.0,
            width=1920,
            height=1080,
            fps=30.0,
            frame_count=300,
        ),
    )

    assert plan.mode == "auto"
    assert plan.frame_limit == 92
    assert plan.output_width is None
    assert plan.output_height is None
    assert plan.estimated_total_tokens <= 200000
    assert plugin._build_ffmpeg_frame_filter(plan) == "fps=9.200000"


@pytest.mark.asyncio
async def test_frame_caption_retries_with_fewer_frames_on_token_limit(tmp_path: Path):
    video_file = tmp_path / "token_retry.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {
            "id": "chat_kimi_code",
            "api_base": "https://api.kimi.com/coding/v1",
            "model": "kimi-for-coding",
        }
    )
    image_counts: list[int] = []

    async def fake_text_chat(**kwargs):
        provider.calls.append(kwargs)
        content = kwargs["contexts"][0]["content"]
        image_count = sum(1 for part in content if part.get("type") == "image_url")
        image_counts.append(image_count)
        if image_count > 2:
            raise RuntimeError(
                "Invalid request: Your request exceeded model token limit: 262144 (requested: 521251)"
            )
        return SimpleNamespace(completion_text="reduced frame summary")

    provider.text_chat = fake_text_chat
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "auto",
        },
    )

    with patch.object(
        plugin,
        "_extract_frame_data_urls",
        return_value=[
            "data:image/jpeg;base64,AAAA",
            "data:image/jpeg;base64,BBBB",
            "data:image/jpeg;base64,CCCC",
            "data:image/jpeg;base64,DDDD",
            "data:image/jpeg;base64,EEEE",
        ],
    ):
        result = await plugin._summarize_media_with_provider(
            media=[Video.fromFileSystem(str(video_file))],
            provider=provider,
            strategy="kimi",
            user_question="这个视频在讲什么？",
        )

    assert result.summary_text == "reduced frame summary"
    assert image_counts[-2:] == [5, 2]


@pytest.mark.asyncio
async def test_video_caption_provider_rewrites_request_as_text_summary(tmp_path: Path):
    video_file = tmp_path / "caption.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    chat_provider = DummyProvider(
        {"id": "chat_text", "api_base": "https://api.example.com/v1", "provider": "openai_chat_completion", "model": "text-only-model"}
    )
    caption_provider = DummyProvider(
        {"id": "video_qwen", "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-vl-max"},
        completion_text="视频里有人在演示插件配置页面。",
        usage=SimpleNamespace(prompt_tokens=321, completion_tokens=45, total_tokens=366),
    )
    plugin = Main(
        DummyContext(chat_provider, {"video_qwen": caption_provider}),
        config={
            "enabled": True,
            "mode": "auto",
            "video_caption_provider_id": "video_qwen",
            "video_caption_prompt": "请帮我转述这个视频",
            "video_caption_use_current_question": True,
        },
    )

    event = make_event(
        session_id="platform:group:110",
        message_id="query_5",
        message_chain=[Reply(id="r2", chain=[Video.fromFileSystem(str(video_file))])],
        message_str="这个视频在讲什么？",
    )
    req = ProviderRequest(prompt="这个视频在讲什么？")

    with patch.object(plugin_module.logger, "info") as mock_logger_info:
        await plugin.inject_quoted_video(event, req)

    assert len(caption_provider.calls) == 1
    caption_contexts = caption_provider.calls[0]["contexts"]
    user_content = caption_contexts[0]["content"]
    assert any(part.get("type") == "video_url" for part in user_content)
    assert any(
        part.get("type") == "text" and "用户当前问题：这个视频在讲什么？" in part.get("text", "")
        for part in user_content
    )
    assert req.contexts == []
    assert req.prompt == event.message_str
    rewritten = await _assembled_content(req)
    assert any(
        part.get("type") == "text"
        and "[引用视频内容转述]" in part.get("text", "")
        and "视频里有人在演示插件配置页面。" in part.get("text", "")
        for part in rewritten
    )
    assert not any(part.get("type") == "video_url" for part in rewritten)
    assert "视频里有人在演示插件配置页面。" not in str(mock_logger_info.call_args_list)
    mock_logger_info.assert_any_call(
        "video-reference-vision: %s API 实际 token 用量%s：输入=%s，输出=%s，总计=%s，缓存输入=%s",
        "视频转述",
        "",
        "321",
        "45",
        "366",
        "未知",
    )


@pytest.mark.asyncio
async def test_video_caption_summary_is_cached_for_followup_rounds(tmp_path: Path):
    video_file = tmp_path / "caption_memory.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    chat_provider = DummyProvider(
        {"id": "chat_text", "api_base": "https://api.example.com/v1", "provider": "openai_chat_completion", "model": "text-only-model"}
    )
    caption_provider = DummyProvider(
        {"id": "video_qwen", "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-vl-max"},
        completion_text="视频里展示了自动抽帧设置。",
    )
    plugin = Main(
        DummyContext(chat_provider, {"video_qwen": caption_provider}),
        config={
            "enabled": True,
            "mode": "auto",
            "video_caption_provider_id": "video_qwen",
            "video_caption_context_cache_rounds": 2,
        },
    )

    initial_event = make_event(
        session_id="platform:group:caption_memory",
        message_id="query_caption_memory_1",
        message_chain=[Reply(id="r_caption_memory", chain=[Video.fromFileSystem(str(video_file))])],
        message_str="这个视频在讲什么？",
    )
    initial_req = ProviderRequest(prompt="这个视频在讲什么？")
    await plugin.inject_quoted_video(initial_event, initial_req)

    first_followup = make_event(
        session_id="platform:group:caption_memory",
        message_id="query_caption_memory_2",
        message_chain=[],
        message_str="刚才那个设置有什么作用？",
    )
    first_req = ProviderRequest(prompt="刚才那个设置有什么作用？")
    await plugin.inject_quoted_video(first_followup, first_req)

    second_followup = make_event(
        session_id="platform:group:caption_memory",
        message_id="query_caption_memory_3",
        message_chain=[],
        message_str="还有什么细节？",
    )
    second_req = ProviderRequest(prompt="还有什么细节？")
    await plugin.inject_quoted_video(second_followup, second_req)

    expired_followup = make_event(
        session_id="platform:group:caption_memory",
        message_id="query_caption_memory_4",
        message_chain=[],
        message_str="现在还记得吗？",
    )
    expired_req = ProviderRequest(prompt="现在还记得吗？")
    await plugin.inject_quoted_video(expired_followup, expired_req)

    first_content = await _assembled_content(first_req)
    second_content = await _assembled_content(second_req)
    expired_content = await _assembled_content(expired_req)

    assert any(
        part.get("type") == "text"
        and "[历史引用视频内容转述]" in part.get("text", "")
        and "视频里展示了自动抽帧设置。" in part.get("text", "")
        for part in first_content
    )
    assert any(
        part.get("type") == "text"
        and "[历史引用视频内容转述]" in part.get("text", "")
        and "视频里展示了自动抽帧设置。" in part.get("text", "")
        for part in second_content
    )
    assert "[历史引用视频内容转述]" not in str(expired_content)


@pytest.mark.asyncio
async def test_current_provider_falls_back_to_frame_caption_when_video_is_rejected(tmp_path: Path):
    video_file = tmp_path / "frames.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {"id": "chat_kimi", "api_base": "https://api.moonshot.cn/v1", "model": "kimi-k2.5"}
    )

    async def fake_text_chat(**kwargs):
        provider.calls.append(kwargs)
        content = kwargs["contexts"][0]["content"]
        if any(part.get("type") == "video_url" for part in content):
            raise RuntimeError("No endpoints found that support input video")
        assert any(part.get("type") == "image_url" for part in content)
        return SimpleNamespace(
            completion_text="frame based summary",
            usage=SimpleNamespace(input_other=500, input_cached=25, output=60),
        )

    provider.text_chat = fake_text_chat
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "auto",
            "max_base64_mb": 10,
        },
    )

    event = make_event(
        session_id="platform:group:111",
        message_id="query_frame_fallback",
        message_chain=[Reply(id="r_frame", chain=[Video.fromFileSystem(str(video_file))])],
        message_str="这个视频在讲什么？",
    )
    req = ProviderRequest(prompt="这个视频在讲什么？")

    with patch.object(plugin_module.logger, "info") as mock_logger_info, patch.object(
        plugin,
        "_extract_frame_data_urls",
        return_value=["data:image/jpeg;base64,AAAA"],
    ):
        await plugin.inject_quoted_video(event, req)

    assert len(provider.calls) == 2
    assert req.contexts == []
    assert req.prompt == event.message_str
    rewritten = await _assembled_content(req)
    assert any(
        part.get("type") == "text"
        and "frame based summary" in part.get("text", "")
        for part in rewritten
    )
    assert not any(part.get("type") == "video_url" for part in rewritten)
    mock_logger_info.assert_any_call(
        "video-reference-vision: %s API 实际 token 用量%s：输入=%s，输出=%s，总计=%s，缓存输入=%s",
        "抽帧转述",
        "，帧数=1",
        "525",
        "60",
        "585",
        "25",
    )


@pytest.mark.asyncio
async def test_kimicode_current_provider_uses_frame_caption_first(tmp_path: Path):
    video_file = tmp_path / "kimicode_frames.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {
            "id": "chat_kimi_code",
            "api_base": "https://api.kimi.com/coding/v1",
            "model": "kimi-k2.6",
        }
    )

    async def fake_text_chat(**kwargs):
        provider.calls.append(kwargs)
        content = kwargs["contexts"][0]["content"]
        assert not any(part.get("type") == "video_url" for part in content)
        assert any(part.get("type") == "image_url" for part in content)
        return SimpleNamespace(completion_text="kimicode frame summary")

    provider.text_chat = fake_text_chat
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "auto",
            "video_caption_frame_fallback": False,
        },
    )

    event = make_event(
        session_id="platform:group:111_kimicode",
        message_id="query_frame_kimicode",
        message_chain=[Reply(id="r_frame_kimicode", chain=[Video.fromFileSystem(str(video_file))])],
        message_str="这个视频在讲什么？",
    )
    req = ProviderRequest(prompt="这个视频在讲什么？")

    with patch.object(
        plugin,
        "_extract_frame_data_urls",
        return_value=["data:image/jpeg;base64,AAAA"],
    ):
        await plugin.inject_quoted_video(event, req)

    assert len(provider.calls) == 1
    rewritten = await _assembled_content(req)
    assert any(
        part.get("type") == "text"
        and "kimicode frame summary" in part.get("text", "")
        for part in rewritten
    )
    assert not any(part.get("type") == "video_url" for part in rewritten)


@pytest.mark.asyncio
async def test_current_provider_media_rejection_skips_native_video_injection(tmp_path: Path):
    video_file = tmp_path / "reject_all.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {"id": "chat_kimi", "api_base": "https://api.moonshot.cn/v1", "model": "kimi-k2.5"}
    )

    async def fake_text_chat(**kwargs):
        provider.calls.append(kwargs)
        content = kwargs["contexts"][0]["content"]
        if any(part.get("type") == "video_url" for part in content):
            raise RuntimeError("No endpoints found that support input video")
        raise RuntimeError("supported types: ['text']")

    provider.text_chat = fake_text_chat
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "auto",
            "max_base64_mb": 10,
        },
    )

    event = make_event(
        session_id="platform:group:112",
        message_id="query_skip_injection",
        message_chain=[Reply(id="r_skip", chain=[Video.fromFileSystem(str(video_file))])],
        message_str="这个视频在讲什么？",
    )
    req = ProviderRequest(prompt="这个视频在讲什么？")

    with patch.object(
        plugin,
        "_extract_frame_data_urls",
        return_value=["data:image/jpeg;base64,BBBB"],
    ):
        await plugin.inject_quoted_video(event, req)

    assert len(provider.calls) == 2
    assert req.contexts == []
    assert req.prompt == "这个视频在讲什么？"


@pytest.mark.asyncio
async def test_explicit_current_caption_provider_id_still_skips_native_video_injection(tmp_path: Path):
    video_file = tmp_path / "reject_same_provider.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    provider = DummyProvider(
        {"id": "QINGYI-Normal", "api_base": "https://api.example.com/v1", "model": "kimi-k2.5"}
    )

    async def fake_text_chat(**kwargs):
        provider.calls.append(kwargs)
        content = kwargs["contexts"][0]["content"]
        if any(part.get("type") == "video_url" for part in content):
            raise RuntimeError("Error code: 400 - {'error': {'message': 'Error from provider: No endpoints found that support input video', 'code': 404}}")
        raise RuntimeError("ffmpeg fallback unavailable")

    provider.text_chat = fake_text_chat
    plugin = Main(
        DummyContext(provider),
        config={
            "enabled": True,
            "mode": "auto",
            "video_caption_provider_id": "QINGYI-Normal",
            "max_base64_mb": 10,
        },
    )

    event = make_event(
        session_id="platform:group:113",
        message_id="query_same_provider_skip",
        message_chain=[Reply(id="r_same", chain=[Video.fromFileSystem(str(video_file))])],
        message_str="这个视频在讲什么？",
    )
    req = ProviderRequest(prompt="这个视频在讲什么？")

    with patch.object(plugin, "_extract_frame_data_urls", return_value=[]):
        await plugin.inject_quoted_video(event, req)

    assert len(provider.calls) == 1
    assert req.contexts == []
    assert req.prompt == "这个视频在讲什么？"


def test_global_llm_metadata_is_used_for_strategy_detection():
    provider = DummyProvider(
        {
            "id": "chat_custom",
            "provider": "openai_chat_completion",
            "api_base": "https://example.com/v1",
            "modalities": None,
        },
        model="custom-video-model",
    )

    with patch.dict(
        plugin_module.LLM_METADATAS,
        {
            "custom-video-model": {
                "id": "custom-video-model",
                "reasoning": False,
                "tool_call": False,
                "knowledge": "none",
                "release_date": "",
                "modalities": {"input": ["text", "video"], "output": ["text"]},
                "open_weights": False,
                "limit": {"context": 0, "output": 0},
            }
        },
        clear=False,
    ):
        strategy = plugin_module._detect_video_strategy(
            provider,
            mode="auto",
            prefer_model_metadata_video=True,
        )

    assert strategy == "generic"


X_LINK = "https://x.com/example/status/123?s=20"
X_MP4 = "https://video.twimg.com/ext_tw_video/123/vid/avc1/1280x720/sample.mp4"


def _x_post():
    return {
        "__typename": "Tweet",
        "id_str": "123",
        "possibly_sensitive": False,
        "user": {"screen_name": "example"},
        "mediaDetails": [{
            "type": "video",
            "ext_media_availability": {"status": "Available"},
            "video_info": {
                "duration_millis": 12000,
                "variants": [{"content_type": "video/mp4", "url": X_MP4}],
            },
        }],
    }


@pytest.mark.parametrize("link", [
    X_LINK.replace("https:", "http:"), X_LINK.replace("x.com", "x.com.invalid"),
    X_LINK.replace("x.com", "name@x.com"), X_LINK.replace("x.com", "x.com:443"),
    X_LINK.replace("?s=20", "/video/2"), X_LINK + " " + X_LINK, "text " + X_LINK,
])
def test_x_status_requires_single_https_link(link):
    assert plugin_module._x_status_id([Plain(link)]) is None


def test_x_status_is_public_and_unambiguous():
    choose = plugin_module._x_video_url
    post = _x_post()
    media = post["mediaDetails"][0]
    assert choose(post, "123") == X_MP4
    assert choose(post, "124") is None
    for change in (
        {"possibly_sensitive": True}, {"possibly_sensitive": None},
        {"user": {"protected": True}}, {"isStaleEdit": True},
        {"limitedActionResults": [1]}, {"mediaDetails": [media, media]},
        {"mediaDetails": [], "quoted_tweet": post}, {"mediaDetails": [None]},
    ):
        assert choose({**post, **change}, "123") is None
    video = media["video_info"]
    for url in (
        X_MP4.replace(".com/", ".com.invalid/"), X_MP4.replace("https:", "http:"),
        X_MP4.replace("1280x720", "3840x2160"), X_MP4 + "/../other.mp4",
    ):
        video["variants"][0]["url"] = url
        assert choose(post, "123") is None
    video["variants"][0]["url"] = X_MP4
    video["duration_millis"] = 1_800_001
    assert choose(post, "123") is None


@pytest.mark.asyncio
async def test_x_quote_requires_cached_source_and_question():
    plugin = Main(DummyContext(DummyProvider({})), config={})
    source = make_event(session_id="s", message_id="a", message_chain=[Plain(X_LINK)])
    reply = Reply(id="a", chain=[Plain(X_LINK)])
    event = make_event(session_id="s", message_id="b", message_chain=[reply, Plain("?")])
    await plugin.capture_video_message(source)
    plugin.config["enable_quoted_x_video"] = True
    assert plugin._quoted_x_status(event, "a") is None  # No record while disabled.
    await plugin.capture_video_message(source)
    assert plugin._quoted_x_status(event, "a") == "123"
    event.message_obj.message = [Reply(id="a", sender_id="u1", message_str=X_LINK), Plain("?")]
    assert plugin._quoted_x_status(event, "a") == "123"
    event.unified_msg_origin = "elsewhere"
    assert plugin._quoted_x_status(event, "a") is None
    event.unified_msg_origin = "s"
    event.message_obj.message = [reply]
    assert plugin._quoted_x_status(event, "a") is None
    event.message_obj.message = [Reply(id="a", chain=[Plain("other")]), Plain("?")]
    assert plugin._quoted_x_status(event, "a") is None
    event.message_obj.message = [reply, Plain("?")]
    with patch.object(plugin_module.time, "time", return_value=10**12):
        assert plugin._quoted_x_status(event, "a") is None


class XResponse:
    def __init__(self, data, mime):
        self.status, self.content_type, self.headers = 200, mime, {}
        self.content_length = len(data)
        self.data, self.content = data, self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def iter_chunked(self, size):
        yield self.data[:3]
        yield self.data[3:]


@pytest.mark.asyncio
async def test_x_quote_uses_local_frame_fallback_and_cleans_up():
    provider = DummyProvider({"id": "chat", "model": "qwen-vl-max"})
    plugin = Main(DummyContext(provider), config={"enable_quoted_x_video": True, "mode": "force"})
    source = make_event(session_id="s", message_id="a", message_chain=[Plain(X_LINK)])
    event = make_event(session_id="s", message_id="b", message_chain=[Reply(id="a", chain=[]), Plain("?")])
    req = ProviderRequest(prompt="?")
    files = []

    async def frames(item):
        files.append(Path(item.path))
        assert files[0].read_bytes() == b"\x00\x00\x00\x18ftypmp42"
        return ["data:image/jpeg;base64,AAAA"]

    responses = [
        XResponse(json.dumps(_x_post()).encode(), "application/json"),
        XResponse(b"\x00\x00\x00\x18ftypmp42", "video/mp4"),
    ]
    with (
        patch.object(plugin_module.aiohttp.ClientSession, "get", side_effect=responses) as get,
        patch.object(plugin, "_extract_frame_data_urls", frames),
        patch.object(provider, "text_chat", side_effect=[
            RuntimeError("No endpoints found that support input video"),
            SimpleNamespace(completion_text="frame summary"),
        ]),
    ):
        await plugin.capture_video_message(source)
        get.assert_not_called()
        await plugin.inject_quoted_video(event, req)
    assert get.call_count == 2
    assert all(c.kwargs["allow_redirects"] is False for c in get.call_args_list)
    assert "?id=123&" in get.call_args_list[0].args[0]
    assert get.call_args_list[1].args[0] == X_MP4
    assert not files[0].exists()
    assert "frame summary" in str(await _assembled_content(req))


@pytest.mark.asyncio
@pytest.mark.parametrize("status,size,limit", [(302, 4, 10), (200, 5, 10), (200, None, 3)])
async def test_x_resource_rejects_redirect_short_and_oversize(status, size, limit):
    response = XResponse(b"data", "video/mp4")
    response.status, response.content_length = status, size
    client = SimpleNamespace(get=lambda *args, **kwargs: response)
    with pytest.raises(ValueError):
        await plugin_module._read_x_resource(client, X_MP4, "video/mp4", limit, io.BytesIO())


@pytest.mark.asyncio
async def test_x_resolver_rejects_mixed_dns_answers():
    resolver = plugin_module._PublicResolver()
    try:
        with patch.object(
            plugin_module.aiohttp.ThreadedResolver, "resolve",
            return_value=[{"host": "8.8.8.8"}, {"host": "127.0.0.1"}],
        ), pytest.raises(OSError):
            await resolver.resolve("video.twimg.com", 443)
    finally:
        await resolver.close()


@pytest.mark.asyncio
async def test_x_unavailable_keeps_text_and_tools_without_retry():
    provider = DummyProvider({"id": "chat"})
    plugin = Main(DummyContext(provider), config={"enable_quoted_x_video": True})
    source = make_event(session_id="s", message_id="a", message_chain=[Plain(X_LINK)])
    event = make_event(session_id="s", message_id="b", message_chain=[Reply(id="a", chain=[]), Plain("?")])
    req = ProviderRequest(prompt="?")
    tools = req.func_tool = SimpleNamespace(tools=[])
    await plugin.capture_video_message(source)
    with patch.object(plugin_module, "_download_x_video", return_value=False) as download:
        async with plugin._x_slots, plugin._x_slots:
            await plugin.inject_quoted_video(event, req)
        download.assert_not_called()
        await plugin.inject_quoted_video(event, req)
        download.assert_awaited_once()
    assert req.prompt == "?" and req.func_tool is tools
    assert not provider.calls and not event.stopped


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [
    {"message_str": "https://x.com/example/status/456"},
    {"message_str": "not a status"},
    {"sender_id": "another"},
    {"message_str": X_LINK, "sender_id": "another"},
    {"chain": [Plain(X_LINK)], "message_str": "different"},
    {"chain": [Plain(X_LINK)], "sender_id": "another"},
])
async def test_x_conflicting_reply_never_downloads(fields):
    plugin = Main(DummyContext(DummyProvider({})), config={"enable_quoted_x_video": True})
    source = make_event(session_id="s", message_id="a", message_chain=[Plain(X_LINK)])
    await plugin.capture_video_message(source)
    reply = Reply(id="a", **fields)
    event = make_event(session_id="s", message_id="b", message_chain=[reply, Plain("?")])
    with patch.object(plugin_module, "_download_x_video", return_value=False) as download:
        await plugin.inject_quoted_video(event, ProviderRequest(prompt="?"))
    download.assert_not_called()


def test_x_rejects_video_from_other_status():
    post = _x_post()
    media = post["mediaDetails"][0]
    media["source_status_id_str"] = "123"
    assert plugin_module._x_video_url(post, "123") == X_MP4
    for invalid in ("456", "", None, 123):
        media["source_status_id_str"] = invalid
        assert plugin_module._x_video_url(post, "123") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("caption", [True, False])
async def test_video_rewrite_keeps_question_attachments(caption):
    plugin = Main(DummyContext(DummyProvider({})), config={})
    req = ProviderRequest(prompt="?", image_urls=["image"], audio_urls=["audio"])
    if caption:
        await plugin._rewrite_request_with_caption_text(req, "caption")
    else:
        await plugin._rewrite_request_with_video_parts(
            req, [{"type": "video_url", "video_url": {"url": X_MP4}}],
        )
    assert req.image_urls == ["image"] and req.audio_urls == ["audio"]
    assert req.extra_user_content_parts


@pytest.mark.asyncio
async def test_cancelled_x_frame_workers_keep_files_and_slots_until_exit():
    plugin = Main(DummyContext(DummyProvider({"id": "chat"})), config={"enable_quoted_x_video": True})
    source = make_event(session_id="s", message_id="a", message_chain=[Plain(X_LINK)])
    await plugin.capture_video_message(source)
    release = threading.Event()
    both_started = asyncio.Event()
    loop = asyncio.get_running_loop()
    paths = []

    def extract(*, local_path):
        paths.append(Path(local_path))
        if len(paths) == 2:
            loop.call_soon_threadsafe(both_started.set)
        release.wait(5)
        return []

    async def download(status_id, path):
        path.write_bytes(b"fixture")
        return True

    async def request():
        event = make_event(session_id="s", message_id="b", message_chain=[Reply(id="a"), Plain("?")])
        await plugin.inject_quoted_video(event, ProviderRequest(prompt="?"))

    with (
        patch.object(plugin_module, "_download_x_video", side_effect=download) as fetch,
        patch.object(plugin, "_extract_frame_data_urls_sync", extract),
    ):
        tasks = [asyncio.create_task(request()) for _ in range(2)]
        try:
            await asyncio.wait_for(both_started.wait(), 3)
            for _ in range(2):
                for task in tasks:
                    task.cancel()
                await asyncio.sleep(0)
            assert plugin._x_slots.locked()
            assert all(p.exists() for p in paths)
            await request()
            assert fetch.await_count == 2
        finally:
            release.set()
            results = await asyncio.gather(*tasks, return_exceptions=True)
        assert all(isinstance(result, asyncio.CancelledError) for result in results)
        assert all(not p.exists() for p in paths)
        assert not plugin._x_slots.locked()
