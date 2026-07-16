"""通用文档解析模块：支持 txt/pdf/word/pptx 的文本抽取与语义分块。"""
from typing import Optional, Tuple, Generator, Dict
import os
import re
import docx
from pptx import Presentation
import PyPDF2
from pdfminer.high_level import extract_text
import pkuseg

class Document:
    """文档处理器：读取文件、语义切分、重叠构造与元数据聚合。"""
    def __init__(self, file_path: str):
        """
        文档处理器初始化
        :param file_path: 文件路径（支持环境变量OUTPUT_PATH作为前缀）
        """
        path_prefix = os.environ.get('OUTPUT_PATH', '')

        self.file_path = os.path.join(path_prefix, file_path.lstrip("/"))
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        # 初始化统计变量
        self.chunk_count = 0
        self.total_chars = 0

        self.seg = pkuseg.pkuseg()  # 初始化时加载一次

    def parse(self, 
             chunk_range: Tuple[int, int] = (800, 3000), 
             overlap_percentage: float = 0.1) -> Generator[Dict[str, Optional[str]], None, None]:
        """
        主解析方法，返回标准化分块数据
        :param chunk_range: (最小块大小, 最大块大小)
        :param overlap_percentage: 重叠比例(0.0-1.0)
        :yield: {
            "text": 当前块内容,
            "overlap": 前驱块重叠内容,
            "error": 错误信息(正常时为None),
            "metadata": 元数据
        }
        """
        try:
            # 参数校验
            if not 0 <= overlap_percentage <= 0.3:
                raise ValueError("重叠比例应在0-0.3之间")
            if chunk_range[0] >= chunk_range[1]:
                raise ValueError("最小块大小应小于最大块大小")

            text = self._read_file()
            yield from self._semantic_chunking(text, chunk_range, overlap_percentage)

        except Exception as e:
            yield {
                "text": None,
                "overlap": None,
                "error": str(e),
                "metadata": None
            }

    def _build_chunk_data(self, content: str, overlap: str, chunk_id: int) -> Dict:
        """构建标准化的块数据格式"""
        self.chunk_count += 1
        self.total_chars += len(content)
        
        return {
            "text": content.strip(),
            "overlap": overlap.strip() if overlap else "",
            "error": None,
            "metadata": {
                "chunk_id": chunk_id,
                "length": len(content),
                "source": os.path.basename(self.file_path)
            }
        }


    def _semantic_chunking(self, text: str, chunk_range: Tuple[int, int], overlap_percentage: float):
        """
        语义分块：以“句子”为基本单位累加，生成接近 chunk_range(最小/最大) 的文本块。
        说明：
        - 非按字符硬切片；先达到 min_size，再在不超过 max_size 的前提下尽量合并句子。
        - 若某个“单句”本身超出 max_size，当前实现不会细分该句，可能形成超长块。
        -(改动：***在语义分块中集成'超长句二次拆分'***，此前问题是此测试ppt文本没有句末符号本身就会当成一个'句子'，从而形成超长块)
        - overlap_percentage 决定从前一块末尾提取的重叠内容，用于上下文连续性。
        """
        min_size, max_size = chunk_range
        overlap_size = int(max_size * overlap_percentage)
        paragraphs = self._split_paragraphs(text)

        previous_paragraph_end = ""
        chunk_id = 0
        current_chunk = ""

        for para in paragraphs:
            sentences = self._split_sentences(para)
            
            for sent in sentences:
                if len(sent) > max_size:
                    if current_chunk:
                        yield self._build_chunk_data(current_chunk, previous_paragraph_end, chunk_id)
                        chunk_id += 1
                        previous_paragraph_end = self._get_clean_overlap(current_chunk, overlap_size)
                        current_chunk = ""
                    for part in self._split_oversized_sentence(
                        sentence=sent,
                        max_size=max_size,
                        overlap=previous_paragraph_end,
                        base_id=chunk_id,
                    ):
                        yield part
                    chunk_id += 1
                    previous_paragraph_end = self._get_clean_overlap(sent, overlap_size)
                    continue
                # 强制合并短句子直到满足 min_size
                if len(current_chunk) < min_size:
                    current_chunk = f"{current_chunk} {sent}".strip()
                    continue

                new_chunk = f"{current_chunk} {sent}".strip()
                
                if len(new_chunk) > max_size:
                    # 若单句本身超过 max_size，则进行二次切分
                    if len(sent) > max_size:
                        for part in self._split_oversized_sentence(
                            sentence=sent,
                            max_size=max_size,
                            overlap=self._get_clean_overlap(current_chunk, overlap_size),
                            base_id=chunk_id,
                        ):
                            yield part
                        # 二次切分后，重置 current_chunk，推进 chunk_id 与重叠
                        chunk_id += 1
                        previous_paragraph_end = self._get_clean_overlap(current_chunk, overlap_size)
                        current_chunk = ""
                        continue
                    yield self._build_chunk_data(current_chunk, previous_paragraph_end, chunk_id)
                    chunk_id += 1
                    previous_paragraph_end = self._get_clean_overlap(current_chunk, overlap_size)
                    current_chunk = sent  # 新句子作为下一个 chunk 的开始
                else:
                    current_chunk = new_chunk

            # 处理段落末尾未达到 min_size 的内容
            if len(current_chunk) >= min_size:
                yield self._build_chunk_data(current_chunk, previous_paragraph_end, chunk_id)
                chunk_id += 1
                previous_paragraph_end = self._get_clean_overlap(current_chunk, overlap_size)
                current_chunk = ""
            elif current_chunk:  # 保留短内容，合并到下一个段落
                continue

        # 处理最后剩余的短内容
        if current_chunk:
            yield self._build_chunk_data(current_chunk, previous_paragraph_end, chunk_id)


    def _get_clean_overlap(self, text: str, overlap_size: int) -> str:
        """从前一个段落的末尾提取语义完整的重叠内容"""
        if overlap_size <= 0:
            return ""

        sentences = self._split_sentences(text)
        tail = []
        total = 0
        for s in reversed(sentences):
            if total + len(s) > overlap_size:
                if total == 0:
                    tail.append(s[:overlap_size])
                    total = overlap_size
                break
            tail.append(s)
            total += len(s)
        joined = " ".join(reversed(tail))
        return joined[:overlap_size]
        

    def _split_oversized_sentence(self, sentence: str, max_size: int, overlap: str, base_id: int):
        """将超长句子拆分为多个语义相对完整的 chunk（优先按子句拆分）
        改动：将超长句子（单句长度 > max_size）拆分为多个语义相对完整的 chunk，核心设计：
            1. 优先按「语义停顿标点」拆分子句（如逗号、顿号、分号），保证子句完整性；
            2. 仅当单个子句本身超过 max_size 时，才退化为按词语拆分（避免超长子句）；
            3. 保留前一块末尾 10% 长度的重叠内容，维持上下文连续性。
        """
        # 定义次要停顿标点（用于拆分语义相对完整的子句）
        sub_clause_endings = {'，', '、', '；', '，', ';', ','}  # 中英文逗号、顿号、分号
        sub_clauses = []  # 存储拆分后的子句
        current_sub_clause = ""

        # 第一步：按次要停顿标点拆分出子句（保留标点）
        for char in sentence:
            current_sub_clause += char
            if char in sub_clause_endings:
                sub_clauses.append(current_sub_clause)
                current_sub_clause = ""
        if current_sub_clause:  # 剩余内容作为最后一个子句
            sub_clauses.append(current_sub_clause)

        current_chunk = ""
        overlap_size = int(max_size * 0.1)  # 保持原重叠比例，可后续改为参数传入
        chunk_index = 0

        # 第二步：按子句累加，优先保证子句完整性
        for sub_clause in sub_clauses:
            # 若当前子句本身就超过max_size，退化为按词语拆分（避免单个子句过长）
            if len(sub_clause) > max_size:
                # 先处理当前已累积的内容
                if current_chunk:
                    yield self._build_chunk_data(current_chunk, overlap, f"{base_id}.{chunk_index}")
                    overlap = self._get_clean_overlap(current_chunk, overlap_size)
                    current_chunk = ""
                    chunk_index += 1
                # 按词语拆分超长子句
                words = list(self.seg.cut(sub_clause))
                word_chunk = ""
                for word in words:
                    if len(word_chunk) + len(word) > max_size:
                        if word_chunk:
                            yield self._build_chunk_data(word_chunk, overlap, f"{base_id}.{chunk_index}")
                            overlap = self._get_clean_overlap(word_chunk, overlap_size)
                            word_chunk = ""
                            chunk_index += 1
                    word_chunk += word
                if word_chunk:
                    yield self._build_chunk_data(word_chunk, overlap, f"{base_id}.{chunk_index}")
                    overlap = self._get_clean_overlap(word_chunk, overlap_size)
                    chunk_index += 1
                continue

            # 累加子句到当前块，若超过max_size则拆分
            new_chunk = current_chunk + sub_clause
            if len(new_chunk) > max_size:
                if current_chunk:  # 输出当前块（不含当前子句）
                    yield self._build_chunk_data(current_chunk, overlap, f"{base_id}.{chunk_index}")
                    overlap = self._get_clean_overlap(current_chunk, overlap_size)
                    chunk_index += 1
                    current_chunk = sub_clause  # 当前子句作为新块起点
                else:  # 极端情况：单个子句未超max_size，但累加后超了（仅可能是current_chunk为空时）
                    current_chunk = sub_clause
            else:
                current_chunk = new_chunk

        # 处理剩余内容
        if current_chunk:
            yield self._build_chunk_data(current_chunk, overlap, f"{base_id}.end")

    def _handle_oversized_para(self, para: str, max_size: int, overlap_size: int, base_id: int):
        """处理超大段落的分割"""
        sentences = self._split_sentences(para)
        current_chunk = ""
        last_overlap = ""
        
        for i, sent in enumerate(sentences):
            if len(current_chunk) + len(sent) > max_size:
                if current_chunk:
                    yield self._build_chunk_data(current_chunk, last_overlap, f"{base_id}.{i}")
                    last_overlap = self._get_clean_overlap(current_chunk, overlap_size)
                    current_chunk = ""
            current_chunk += sent

        if current_chunk:
            yield self._build_chunk_data(current_chunk, last_overlap, f"{base_id}.end")

    # 以下是文本处理工具方法
    def _preprocess_text(self, text: str) -> str:
        """文本预处理"""
        text = re.sub(r'\r\n', '\n', text)  # 统一换行符
        text = re.sub(r'[ \t]+', ' ', text)  # 压缩空格
        text = re.sub(r'\n{3,}', '\n\n', text)  # 标准化段落间距
        return text.strip()

    def _split_paragraphs(self, text: str) -> list:
        """按段落分割"""
        return [p.strip() for p in text.split('\n\n') if p.strip()]

    def _split_sentences(self, text: str) -> list:
        """使用pkuseg进行中文句子分割"""
        sentences = self.seg.cut(text)  # 使用pkuseg进行分词，返回词语列表

        # pkuseg会返回分词后的结果，这里我们可以通过一些规则进一步拼接成句子
        sentence_endings = {'。', '！', '？', '\n'}  # 中文句子的结束标点
        result = []
        sentence = ""

        for word in sentences:
            sentence += word
            if sentence[-1] in sentence_endings:  # 如果遇到句子结束符号
                result.append(sentence.strip())
                sentence = ""

        if sentence:  # 处理最后一部分没有结束的句子
            result.append(sentence.strip())

        return result

    # 以下是文件读取方法
    def _read_file(self) -> str:
        """自动识别文件类型并读取内容"""
        ext = os.path.splitext(self.file_path)[1].lower()
        
        if ext == '.txt':
            with open(self.file_path, 'r', encoding='utf-8') as f:
                return f.read()
        elif ext == '.pdf':
            return self._parse_pdf()
        elif ext in ('.doc', '.docx'):
            return self._parse_word()
        elif ext == '.pptx':
            return self._parse_ppt()
        else:
            raise ValueError(f"不支持的文件类型: {ext}")

    def _parse_pdf(self) -> str:
        """PDF双解析引擎"""
        try:
            # 优先使用pdfminer
            text = extract_text(self.file_path)
            if len(text.strip()) > 100:
                return text
                
            # 备选方案PyPDF2
            with open(self.file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            raise ValueError(f"PDF解析失败: {str(e)}")

    def _parse_word(self) -> str:
        """Word文档解析"""
        try:
            doc = docx.Document(self.file_path)
            return "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
        except Exception as e:
            raise ValueError(f"Word解析失败: {str(e)}")

    def _parse_ppt(self) -> str:
        """PPT解析"""
        try:
            prs = Presentation(self.file_path)
            texts = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        texts.append(shape.text.strip())
            return "\n".join(texts)
        except Exception as e:
            raise ValueError(f"PPT解析失败: {str(e)}")
