"""文档解析 + vLLM 推理 gRPC 服务。"""
import json
import os
from urllib.parse import quote, urljoin, urlparse

import requests

from .proto import parse_document_pb2
from .proto import parse_document_pb2_grpc
from ...model.file_parser import FileParser


class ParseDocumentServiceServicer(parse_document_pb2_grpc.ParseDocumentServiceServicer):
    """ParseDocumentService 实现：解析文件后把文本和图片 URL 传给 vLLM。"""

    def __init__(self, file_parser_cls=FileParser, http_client=requests):
        self.file_parser_cls = file_parser_cls
        self.http_client = http_client

    def AnalyzeDocument(self, request, context):
        """端到端分析文档，并按请求参数选择流式或非流式返回。"""
        request_id = request.request_id

        try:
            document_text, parsed_images = self._parse_documents(request.file_path)
            all_images = parsed_images + self._build_request_images(request.images_path)
            messages = self._build_messages(
                document_text=document_text,
                images=all_images,
                user_prompt=request.user_prompt,
            )

            model = request.model or os.environ["VLLM_MODEL"]
            temperature = request.temperature or 0.7
            top_p = request.top_p or 0.9

            if request.stream:
                for delta in self._stream_vllm_chat(
                    messages=messages,
                    model=model,
                    temperature=temperature,
                    top_p=top_p,
                    enable_thinking=request.enable_thinking,
                    context=context,
                ):
                    if not context.is_active():
                        return
                    yield self._response(request_id, True, content=delta)

                yield self._response(request_id, True, finished=True, finish_reason="stop")
                return

            content, finish_reason = self._complete_vllm_chat(
                messages=messages,
                model=model,
                temperature=temperature,
                top_p=top_p,
                enable_thinking=request.enable_thinking,
            )
            yield self._response(
                request_id,
                True,
                content=content,
                finished=True,
                finish_reason=finish_reason,
            )

        except Exception as e:
            yield self._response(
                request_id,
                False,
                content=f"文档分析失败: {str(e)}",
                finished=True,
                finish_reason="error",
            )

    def _parse_documents(self, file_paths):
        """逐个调用 FileParser，合并多文档文本和文档内图片路径。"""
        texts = []
        images = []

        for file_path in file_paths:
            normalized_path = self._normalize_file_path(file_path)
            parse_result = self.file_parser_cls(normalized_path).parse()
            text = parse_result.get("text", "")
            if text:
                texts.append(text)
            images.extend(parse_result.get("images", []))

        return "\n\n".join(texts), images

    def _build_request_images(self, image_paths):
        """把请求图片路径转换成内部统一图片结构，支持相对路径或完整 HTTP URL。"""
        return [{"path": self._normalize_image_path(path)} for path in image_paths]

    def _build_messages(self, document_text, images, user_prompt):
        """构建 OpenAI 兼容的多模态 messages。"""
        image_urls = self._build_image_urls(images)
        user_content = [
            {
                "type": "text",
                "text": (
                    f"用户问题:\n{user_prompt}\n\n"
                    f"文档文本:\n{document_text}"
                ),
            }
        ]

        for image_url in image_urls:
            # vLLM 进程需要能访问这里的 HTTP URL；不要把本机 absolute_path 直接传给模型。
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": image_url},
                }
            )

        return [
            {
                "role": "system",
                "content": "你是文档解析与问答助手，请只基于解析文本、图片内容和用户问题作答。",
            },
            {"role": "user", "content": user_content},
        ]

    def _build_image_urls(self, images):
        """把图片后缀、相对路径或完整 HTTP URL 转成模型可访问 URL。"""
        if not images:
            return []

        image_base_url = None
        image_urls = []

        for image in images:
            image_path = image.get("path") if isinstance(image, dict) else str(image)
            image_path = self._normalize_image_path(image_path)
            if self._is_http_url(image_path):
                image_urls.append(image_path)
                continue

            if image_base_url is None:
                image_base_url = os.environ["DOCUMENT_IMAGE_BASE_URL"].rstrip("/") + "/"
            image_urls.append(urljoin(image_base_url, quote(image_path, safe="/%")))

        return image_urls

    def _stream_vllm_chat(self, messages, model, temperature, top_p, enable_thinking, context):
        """调用 vLLM OpenAI Chat Completions 流式接口，并逐段返回 content。"""
        payload = self._build_vllm_payload(
            messages=messages,
            model=model,
            temperature=temperature,
            top_p=top_p,
            stream=True,
            enable_thinking=enable_thinking,
        )
        url = self._vllm_chat_url()

        with self.http_client.post(url, json=payload, stream=True, timeout=(5, 120)) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines(decode_unicode=True):
                if not context.is_active():
                    response.close()
                    return
                if not raw_line or not raw_line.startswith("data: "):
                    continue

                data = raw_line.removeprefix("data: ").strip()
                if data == "[DONE]":
                    return

                chunk = json.loads(data)
                delta = chunk["choices"][0].get("delta", {})
                content = delta.get("content")
                if content:
                    yield content

    def _complete_vllm_chat(self, messages, model, temperature, top_p, enable_thinking):
        """调用 vLLM 非流式接口，返回完整内容和结束原因。"""
        payload = self._build_vllm_payload(
            messages=messages,
            model=model,
            temperature=temperature,
            top_p=top_p,
            stream=False,
            enable_thinking=enable_thinking,
        )
        response = self.http_client.post(
            self._vllm_chat_url(),
            json=payload,
            stream=False,
            timeout=(5, 120),
        )
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        message = choice.get("message", {})
        return message.get("content", ""), choice.get("finish_reason", "stop")

    def _build_vllm_payload(self, messages, model, temperature, top_p, stream, enable_thinking):
        """组装 vLLM OpenAI 兼容请求体。"""
        return {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "stream": stream,
            # qwen3 系列在 vLLM 中通常通过 chat_template_kwargs 控制思考过程。
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }

    def _vllm_chat_url(self):
        """读取服务端 vLLM 地址，不允许调用方通过请求覆盖 base_url。"""
        base_url = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
        return f"{base_url}/v1/chat/completions"

    def _normalize_relative_path(self, path):
        """校验并规范化图片或文件相对路径，避免外部 URL 和目录穿越。"""
        normalized = str(path or "").strip().replace("\\", "/").lstrip("/")
        parsed = urlparse(normalized)
        if not normalized:
            raise ValueError("路径不能为空")
        if parsed.scheme or parsed.netloc:
            raise ValueError("只允许传入图片或文件后缀，不允许传入完整 URL")

        parts = [part for part in normalized.split("/") if part]
        if any(part == ".." for part in parts):
            raise ValueError("路径不允许包含目录穿越")
        return "/".join(parts)

    def _normalize_file_path(self, path):
        """规范化文件路径：允许 OUTPUT_PATH 下的绝对路径，也允许普通相对路径。"""
        raw_path = str(path or "").strip().replace("\\", "/")
        if not raw_path:
            raise ValueError("路径不能为空")

        parsed = urlparse(raw_path)
        if parsed.scheme or parsed.netloc:
            raise ValueError("文件路径不允许传入 URL")

        if os.path.isabs(raw_path):
            output_path = os.environ.get("OUTPUT_PATH", "").strip()
            if not output_path:
                raise ValueError("绝对文件路径需要配置 OUTPUT_PATH")

            output_root = os.path.abspath(output_path)
            absolute_path = os.path.abspath(raw_path)
            if os.path.commonpath([output_root, absolute_path]) != output_root:
                raise ValueError("文件路径必须位于 OUTPUT_PATH 内")
            return os.path.relpath(absolute_path, output_root).replace(os.sep, "/")

        return self._normalize_relative_path(raw_path)

    def _normalize_image_path(self, path):
        """规范化图片路径：HTTP(S) URL 原样保留，相对路径继续走前缀拼接。"""
        normalized = str(path or "").strip().replace("\\", "/")
        if not normalized:
            raise ValueError("路径不能为空")

        parsed = urlparse(normalized)
        if parsed.scheme or parsed.netloc:
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError("图片 URL 只支持 http 或 https")
            return normalized

        return self._normalize_relative_path(normalized)

    def _is_http_url(self, path):
        """判断路径是否为可直接传给模型的 HTTP(S) 图片 URL。"""
        parsed = urlparse(path)
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)

    def _response(self, request_id, parse_success, content="", finished=False, finish_reason=""):
        """构造统一响应，兼容 当前 proto 字段。"""
        return parse_document_pb2.AnalyzeDocumentResponse(
            request_id=request_id,
            parse_success=parse_success,
            content=content,
            finished=finished,
            finish_reason=finish_reason,
        )
