"""文件解析模块：提取 PDF 与 DOCX 的纯文本，并返回文件内图片路径。"""
import os
import re
import warnings
from io import BytesIO
from pathlib import Path
from typing import Dict, List

import docx
import fitz
import pytesseract
from pdfminer.high_level import extract_text
from PIL import Image
from pytesseract import TesseractError, TesseractNotFoundError

try:
    from ftfy import fix_text
except ImportError:
    fix_text = None


class FileParser:
    """独立文件解析器：只负责文本抽取、图片落盘与乱码清理，不参与语义分块。"""

    def __init__(self, file_path: str):
        """
        文件解析器初始化。

        参数:
            file_path (str): 待解析文件路径；与现有 Document 保持一致，优先拼接 OUTPUT_PATH。
        """
        path_prefix = os.environ.get("OUTPUT_PATH", "")
        self.path_prefix = path_prefix
        self.output_root = Path(path_prefix) if path_prefix else Path.cwd()
        self.file_path = os.path.join(path_prefix, file_path.lstrip("/"))
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")

    def parse(self) -> Dict:
        """
        解析文件并返回完整结构。

        返回:
            dict: 包含 `text`、`images`、`metadata`，其中图片会保存为文件并返回路径。
        """
        ext = os.path.splitext(self.file_path)[1].lower()

        if ext == ".pdf":
            text = self._parse_pdf_text()
            images = self._parse_pdf_images()
        elif ext == ".docx":
            text = self._parse_docx_text()
            images = self._parse_docx_images()
        else:
            raise ValueError(f"不支持的文件类型: {ext}")

        clean_text = self._clean_text(text)
        return {
            "text": clean_text,
            "images": images,
            "metadata": {
                "extension": ext,
                "text_length": len(clean_text),
                "image_count": len(images),
            },
        }

    def _parse_pdf_text(self) -> str:
        """
        提取 PDF 文本。

        说明:
            - 普通 PDF 优先走文本层抽取，速度更快。
            - 如果文本层为空，则按扫描版 PDF 处理，渲染页面后交给 Tesseract OCR。
        """
        text = self._extract_pdf_text_layer()
        if text.strip():
            return text
        return self._extract_pdf_ocr_text()

    def _extract_pdf_text_layer(self) -> str:
        """使用 pdfminer 与 PyPDF2 双解析引擎读取 PDF 文本层。"""
        try:
            text = extract_text(self.file_path) or ""
            if text.strip():
                return text

            # pdfminer 对部分 PDF 文本层支持不完整，保留 PyPDF2 作为兜底解析器。
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                import PyPDF2

            with open(self.file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            raise ValueError(f"PDF文本解析失败: {str(e)}")

    def _extract_pdf_ocr_text(self) -> str:
        """扫描版 PDF 的 OCR 后备解析，适用于没有可抽取文本层的 PDF。"""
        try:
            doc = fitz.open(self.file_path)
            texts = []
            for page in doc:
                # 提高渲染倍率能显著改善 OCR 识别率，但仍保持单页内存占用可控。
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                image = Image.open(BytesIO(pix.tobytes("png")))
                texts.append(self._image_to_text(image))
            doc.close()
            return "\n".join(texts)
        except (TesseractError, TesseractNotFoundError) as e:
            raise ValueError(f"PDF OCR解析失败: {str(e)}")
        except Exception as e:
            raise ValueError(f"PDF OCR处理失败: {str(e)}")

    def _image_to_text(self, image: Image.Image) -> str:
        """使用中英文 OCR 识别图片文本；语言包缺失时降级为英文识别。"""
        try:
            return pytesseract.image_to_string(image, lang="chi_sim+eng")
        except TesseractError:
            return pytesseract.image_to_string(image, lang="eng")

    def _parse_pdf_images(self) -> List[Dict]:
        """提取 PDF 内嵌图片，保存为真实图片文件，并返回路径信息。"""
        images = []
        seen_xrefs = set()

        try:
            with fitz.open(self.file_path) as doc:
                for page in doc:
                    for image_info in page.get_images(full=True):
                        xref = image_info[0]
                        if xref in seen_xrefs:
                            continue
                        seen_xrefs.add(xref)

                        extracted = doc.extract_image(xref)
                        image_bytes = extracted.get("image", b"")
                        image_ext = extracted.get("ext", "png")
                        mime_type = self._get_image_mime_type(image_ext)
                        images.append(
                            self._build_image_data(
                                index=len(images) + 1,
                                mime_type=mime_type,
                                image_bytes=image_bytes,
                                image_ext=image_ext,
                            )
                        )
            return images
        except Exception as e:
            raise ValueError(f"PDF图片解析失败: {str(e)}")

    def _parse_docx_text(self) -> str:
        """提取 DOCX 段落与表格中的纯文本内容。"""
        try:
            doc = docx.Document(self.file_path)
            texts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

            # 表格内容也是文档正文的一部分，单独补充，避免只读段落导致信息缺失。
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        cell_text = cell.text.strip()
                        if cell_text:
                            texts.append(cell_text)

            return "\n".join(texts)
        except Exception as e:
            raise ValueError(f"Word文本解析失败: {str(e)}")

    def _parse_docx_images(self) -> List[Dict]:
        """从 DOCX 包内 media 资源提取图片，保存为真实图片文件，并返回路径信息。"""
        try:
            doc = docx.Document(self.file_path)
            images = []
            image_parts = []

            for rel in doc.part.rels.values():
                if getattr(rel, "is_external", False):
                    continue
                target_part = getattr(rel, "target_part", None)
                if not target_part:
                    continue

                # python-docx 会把内嵌图片作为 image/* part 暴露，直接读取二进制最稳定。
                content_type = getattr(target_part, "content_type", "")
                if content_type.startswith("image/"):
                    image_parts.append((rel.rId, content_type, target_part.blob))

            for _, mime_type, image_bytes in sorted(image_parts, key=lambda item: item[0]):
                images.append(
                    self._build_image_data(
                        index=len(images) + 1,
                        mime_type=mime_type,
                        image_bytes=image_bytes,
                        image_ext=self._get_image_extension(mime_type),
                    )
                )

            return images
        except Exception as e:
            raise ValueError(f"Word图片解析失败: {str(e)}")

    def _build_image_data(self, index: int, mime_type: str, image_bytes: bytes, image_ext: str) -> Dict:
        """保存图片并构建统一返回结构，供后续模型服务按路径读取图片。"""
        output_dir = self._get_image_output_dir()
        image_suffix = self._normalize_image_extension(image_ext)
        image_name = f"image_{index:03d}.{image_suffix}"
        absolute_path = output_dir / image_name
        absolute_path.write_bytes(image_bytes)

        relative_path = os.path.relpath(absolute_path, self.output_root).replace(os.sep, "/")
        return {
            "index": index,
            "mime_type": mime_type,
            "path": relative_path,
            "absolute_path": str(absolute_path),
            "description": f"文档内第{index}张图片，路径: {relative_path}",
        }

    def _get_image_output_dir(self) -> Path:
        """根据源文件名创建图片输出目录，避免不同文件的图片互相覆盖。"""
        source_path = Path(self.file_path)
        suffix = source_path.suffix.lower().lstrip(".") or "file"
        safe_name = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", source_path.stem).strip("_")
        dir_name = f"{safe_name or 'document'}_{suffix}"
        output_dir = self.output_root / "document_extract" / dir_name
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def _get_image_mime_type(self, image_ext: str) -> str:
        """根据图片扩展名推断 MIME 类型，未知类型按 PNG 兜底。"""
        ext = image_ext.lower().lstrip(".")
        if ext in ("jpg", "jpeg"):
            return "image/jpeg"
        if ext == "png":
            return "image/png"
        if ext == "gif":
            return "image/gif"
        if ext == "webp":
            return "image/webp"
        return f"image/{ext or 'png'}"

    def _get_image_extension(self, mime_type: str) -> str:
        """根据 MIME 类型推断图片扩展名，DOCX 图片落盘时使用。"""
        mime = mime_type.lower()
        if mime == "image/jpeg":
            return "jpg"
        if mime == "image/png":
            return "png"
        if mime == "image/gif":
            return "gif"
        if mime == "image/webp":
            return "webp"
        return mime.split("/", 1)[1] if "/" in mime else "png"

    def _normalize_image_extension(self, image_ext: str) -> str:
        """规范化图片扩展名，避免输出文件名出现空扩展或奇怪后缀。"""
        ext = image_ext.lower().lstrip(".")
        if ext == "jpeg":
            return "jpg"
        return ext or "png"

    def _clean_text(self, text: str) -> str:
        """
        清理提取结果中的明显乱码。

        策略:
            - 先用 ftfy 尝试修复常见编码错乱，能修复的内容尽量保留。
            - 再按行过滤明显不可读内容，避免误删正常的中英文、数字和业务标点。
        """
        fixed_text = fix_text(text or "") if fix_text else (text or "")
        fixed_text = re.sub(r"\r\n?", "\n", fixed_text)
        fixed_text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", fixed_text)
        fixed_text = re.sub(r"[ \t]+", " ", fixed_text)

        lines = []
        for raw_line in fixed_text.split("\n"):
            line = raw_line.strip()
            if not line:
                continue
            if self._is_garbled_line(line):
                continue
            lines.append(line)

        return "\n".join(lines)

    def _is_garbled_line(self, line: str) -> bool:
        """判断单行是否为明显乱码，保守过滤，尽量避免误删正常业务文本。"""
        if re.fullmatch(r"(?:\(cid:\d+\)\s*)+", line):
            return True

        replacement_count = line.count("\ufffd")
        if replacement_count and replacement_count / max(len(line), 1) > 0.2:
            return True

        line = line.replace("\ufffd", "").strip()
        if not line:
            return True

        readable_chars = re.findall(
            r"[\u4e00-\u9fffA-Za-z0-9。，、；：！？,.!?;:()（）\[\]【】《》<>“”\"'/%+\-_=#@&*·…\s]",
            line,
        )
        readable_ratio = len(readable_chars) / max(len(line), 1)
        return readable_ratio < 0.45
