import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mapp.parse_document.adapter.grpc.parse_document_service import ParseDocumentServiceServicer

TEST_FILE_PATH = "/data/ComfyUI/output/test.pdf"
TEST_IMAGE_URL = (
    "http://192.168.1.10:7011/attachment/upload/2026/04/"
    "8f6b355dcbc7af430694a60a71c6a32a7a2d25e68fcb0023342c9abb8454ecd9.jpeg"
)


class FakeContext:
    """测试用 gRPC context，只保留服务内需要的取消判断能力。"""

    def is_active(self):
        return True


class FakeFileParser:
    """测试用文件解析器，模拟 FileParser.parse() 的返回结构。"""

    parsed_paths = []

    def __init__(self, file_path):
        self.file_path = file_path

    def parse(self):
        self.parsed_paths.append(self.file_path)
        return {
            "text": f"解析文本:{self.file_path}",
            "images": [
                {
                    "path": f"document_extract/{self.file_path}/test.png",
                    "description": "文档内图片",
                }
            ],
            "metadata": {"image_count": 1},
        }


class FakeHTTPResponse:
    """测试用 vLLM SSE 响应。"""

    def __init__(self, lines):
        self.lines = lines
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def raise_for_status(self):
        return None

    def iter_lines(self, decode_unicode=True):
        return iter(self.lines)

    def close(self):
        self.closed = True


class FakeHTTPClient:
    """测试用 HTTP client，记录发给 vLLM 的 payload。"""

    def __init__(self):
        self.calls = []

    def post(self, url, json, stream, timeout):
        self.calls.append(
            {
                "url": url,
                "json": json,
                "stream": stream,
                "timeout": timeout,
            }
        )
        return FakeHTTPResponse(
            [
                'data: {"choices":[{"delta":{"content":"你好"}}]}',
                'data: {"choices":[{"delta":{"content":"，世界"}}]}',
                "data: [DONE]",
            ]
        )


class FakeCompleteHTTPResponse:
    """测试用 vLLM 非流式响应。"""

    def raise_for_status(self):
        return None

    def json(self):
        return {
            "choices": [
                {
                    "message": {"content": "完整回答"},
                    "finish_reason": "stop",
                }
            ]
        }


class FakeCompleteHTTPClient:
    """测试用非流式 HTTP client。"""

    def __init__(self):
        self.calls = []

    def post(self, url, json, stream, timeout):
        self.calls.append(
            {
                "url": url,
                "json": json,
                "stream": stream,
                "timeout": timeout,
            }
        )
        return FakeCompleteHTTPResponse()


def test_build_image_urls_accepts_http_url_and_prefixes_relative_paths(monkeypatch):
    monkeypatch.setenv("DOCUMENT_IMAGE_BASE_URL", "http://10.0.0.8:9000/assets")
    service = ParseDocumentServiceServicer(file_parser_cls=FakeFileParser)

    urls = service._build_image_urls(
        [
            {"path": TEST_IMAGE_URL},
            {"path": "uploads/test.jpeg"},
        ]
    )

    assert urls == [
        TEST_IMAGE_URL,
        "http://10.0.0.8:9000/assets/uploads/test.jpeg",
    ]


def test_analyze_document_streams_parsed_text_and_prefixed_images_to_vllm(monkeypatch):
    monkeypatch.setenv("OUTPUT_PATH", "/data/ComfyUI/output")
    monkeypatch.setenv("DOCUMENT_IMAGE_BASE_URL", "http://10.0.0.8:9000")
    monkeypatch.setenv("VLLM_BASE_URL", "http://192.168.1.11:8101")
    monkeypatch.setenv("VLLM_MODEL", "qwen-test")
    FakeFileParser.parsed_paths = []
    http_client = FakeHTTPClient()
    service = ParseDocumentServiceServicer(
        file_parser_cls=FakeFileParser,
        http_client=http_client,
    )
    request = SimpleNamespace(
        request_id="req-1",
        file_path=[TEST_FILE_PATH],
        images_path=[TEST_IMAGE_URL],
        user_prompt="请总结文档",
        model="",
        temperature=0.0,
        top_p=0.0,
        stream=True,
        enable_thinking=False,
    )

    responses = list(service.AnalyzeDocument(request, FakeContext()))

    assert FakeFileParser.parsed_paths == ["test.pdf"]
    assert [response.content for response in responses] == ["你好", "，世界", ""]
    assert responses[-1].finished is True
    assert responses[-1].finish_reason == "stop"

    payload = http_client.calls[0]["json"]
    assert http_client.calls[0]["url"] == "http://192.168.1.11:8101/v1/chat/completions"
    assert payload["model"] == "qwen-test"
    assert payload["stream"] is True
    assert payload["messages"][1]["content"][0]["text"] == (
        "用户问题:\n请总结文档\n\n"
        "文档文本:\n解析文本:test.pdf"
    )
    assert payload["messages"][1]["content"][1:] == [
        {
            "type": "image_url",
            "image_url": {"url": "http://10.0.0.8:9000/document_extract/test.pdf/test.png"},
        },
        {
            "type": "image_url",
            "image_url": {"url": TEST_IMAGE_URL},
        },
    ]


def test_analyze_document_returns_single_complete_response_when_stream_false(monkeypatch):
    monkeypatch.setenv("DOCUMENT_IMAGE_BASE_URL", "http://10.0.0.8:9000")
    monkeypatch.setenv("VLLM_BASE_URL", "http://192.168.1.11:8101")
    monkeypatch.setenv("VLLM_MODEL", "qwen-test")
    http_client = FakeCompleteHTTPClient()
    service = ParseDocumentServiceServicer(
        file_parser_cls=FakeFileParser,
        http_client=http_client,
    )
    request = SimpleNamespace(
        request_id="req-2",
        file_path=["a.pdf"],
        images_path=[],
        user_prompt="请总结文档",
        model="",
        temperature=0.0,
        top_p=0.0,
        stream=False,
        enable_thinking=True,
    )

    responses = list(service.AnalyzeDocument(request, FakeContext()))

    assert len(responses) == 1
    assert responses[0].content == "完整回答"
    assert responses[0].finished is True
    assert responses[0].finish_reason == "stop"
    assert http_client.calls[0]["url"] == "http://192.168.1.11:8101/v1/chat/completions"
    assert http_client.calls[0]["json"]["stream"] is False
    assert http_client.calls[0]["json"]["chat_template_kwargs"] == {"enable_thinking": True}


def test_analyze_document_returns_error_response_when_image_base_url_missing(monkeypatch):
    monkeypatch.delenv("DOCUMENT_IMAGE_BASE_URL", raising=False)
    monkeypatch.setenv("VLLM_MODEL", "qwen-test")
    service = ParseDocumentServiceServicer(file_parser_cls=FakeFileParser)
    request = SimpleNamespace(
        request_id="req-3",
        file_path=["test.pdf"],
        images_path=[],
        user_prompt="请看图片",
        model="",
        temperature=0.0,
        top_p=0.0,
        stream=True,
        enable_thinking=False,
    )

    responses = list(service.AnalyzeDocument(request, FakeContext()))

    assert len(responses) == 1
    assert responses[0].parse_success is False
    assert responses[0].finished is True
    assert responses[0].finish_reason == "error"
    assert "文档分析失败" in responses[0].content


def run_parse_document_service_tests() -> int:
    """供 test.py 总控调用本文件的 pytest 用例。"""
    import pytest

    return pytest.main(["-q", __file__])
