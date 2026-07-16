import os
import sys
from pathlib import Path
from marmot.mapp.education.model.document import Document

def run_document_tests() -> int:
    """正确传递路径的文档分块测试（不修改 document.py）"""
    # 1. 正确获取根路径（OUTPUT_PATH）：优先从环境变量取，默认 /data/ComfyUI/output
    root = os.environ.get("OUTPUT_PATH", "/data/ComfyUI/output")
    # 关键：确保环境变量 OUTPUT_PATH 设为根路径（让 document.py 用这个前缀拼接）
    os.environ["OUTPUT_PATH"] = root

    # 2. 定义测试文件的「相对路径」（相对于 root 的路径）
    # 格式：attachment/upload/test/文件名（因为文件实际在 root/attachment/upload/test/ 下）
    test_files = {
        "pptx": "attachment/upload/test/test.pptx",
        "pdf": "attachment/upload/test/test.pdf",
        "docx": "attachment/upload/test/test.docx"
    }
    failed_files = []

    # 3. 遍历测试文件
    for file_type, relative_path in test_files.items():
        # 构建绝对路径（用于检查文件是否存在，测试代码内部使用）
        absolute_path = os.path.join(root, relative_path)
        
        # 检查文件是否存在
        if not os.path.exists(absolute_path):
            print(f"错误：{file_type} 测试文件不存在 - {absolute_path}", file=sys.stderr)
            failed_files.append(f"{file_type}({relative_path})")
            continue

        try:
            print(f"开始测试 {file_type} 文件：{relative_path}")
            # 关键：传给 Document 的是「相对路径」，不是绝对路径！
            doc = Document(relative_path)
            # 执行分块（根据需求调整 chunk_range 和 overlap_percentage）
            chunks = list(doc.parse(chunk_range=(300, 400), overlap_percentage=0.1))

            # 验证分块结果
            if not chunks:
                raise ValueError("未生成任何分块")
            
            has_error = any(chunk.get("error") is not None for chunk in chunks)
            if has_error:
                errors = [chunk["error"] for chunk in chunks if chunk["error"]]
                raise ValueError(f"分块错误：{'; '.join(errors)}")

            # 4. 保存测试结果（输出目录仍用绝对路径）
            out_dir = os.path.join(root, "attachment", "upload", "test", "out")
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            output_file = os.path.join(out_dir, f"test_{file_type}_chunks.txt")
            
            # 统计当前文件所有分块的总字符数
            total_text_chars = 0
            total_overlap_chars = 0

            with open(output_file, "w", encoding="utf-8") as f:
                # 写入文件级统计头
                f.write(f"===== {file_type.upper()} 文件分块统计（{relative_path}） =====\n")
                f.write(f"总分数：{len(chunks)}\n\n")

                # 遍历每个分块，写入详细信息（含字符数）
                for i, chunk in enumerate(chunks):
                    chunk_text = chunk.get('text', '')
                    chunk_overlap = chunk.get('overlap', '')
                    # 计算当前分块的字符数
                    text_char_count = len(chunk_text)
                    overlap_char_count = len(chunk_overlap)
                    # 累加总字符数
                    total_text_chars += text_char_count
                    total_overlap_chars += overlap_char_count

                    # 写入分块详情
                    f.write(f"===== 分块 {i+1} =====\n")
                    f.write(f"分块ID：{chunk.get('metadata', {}).get('chunk_id', '未知')}\n")
                    f.write(f"文本字符数：{text_char_count}\n")  # 新增：文本字符数
                    f.write(f"内容（前200字符）：{chunk_text[:200]}...\n")
                    f.write(f"重叠内容字符数：{overlap_char_count}\n")  # 新增：重叠内容字符数
                    f.write(f"重叠内容（前100字符）：{chunk_overlap[:100]}...\n\n")

                # 写入文件总字符数汇总
                f.write(f"===== 总统计 =====\n")
                f.write(f"所有分块文本总字符数：{total_text_chars}\n")
                f.write(f"所有分块重叠内容总字符数：{total_overlap_chars}\n")
                f.write(f"去重后文本总字符数（估算）：{total_text_chars - total_overlap_chars}\n")

            print(f"{file_type} 文件测试通过，生成 {len(chunks)} 个分块，结果保存至：{output_file}")
            print(f"  - 文本总字符数：{total_text_chars} | 重叠内容总字符数：{total_overlap_chars}")

        except Exception as e:
            print(f"{file_type} 文件测试失败：{str(e)}", file=sys.stderr)
            failed_files.append(f"{file_type}({relative_path})")

    if failed_files:
        print(f"\n文档分块测试失败，失败文件：{', '.join(failed_files)}", file=sys.stderr)
        return 1
    print("\n所有文档分块测试通过！")
    return 0

if __name__ == "__main__":
    # 修复：调用正确的函数名（原错误：run_document_chunking_from_env）
    sys.exit(run_document_tests())