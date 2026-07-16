import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mapp.parse_document.model.file_parser import FileParser


def _print_parser_text(file_type: str, result: dict) -> None:
    """打印解析结果"""

    print(f"\n===== {file_type.upper()} 解析结果 =====")

    print("\n解析文本:")
    print(result.get("text", ""))

    print("\n元数据:")
    print(result.get("metadata", {}))

    images = result.get("images", [])
    for img in images:

        print("\n----------------------")
        print("图片索引:", img.get("index"))
        print("MIME:", img.get("mime_type"))
        print("图片相对路径:", img.get("path"))
        print("图片绝对路径:", img.get("absolute_path"))
        print("图片路径描述:", img.get("description"))

        if img.get("base64"):
            raise ValueError("FileParser 不应返回 Base64 图片数据")

        absolute_path = img.get("absolute_path")
        if not absolute_path or not os.path.exists(absolute_path):
            raise FileNotFoundError(f"图片文件不存在: {absolute_path}")

    print("\n图片数量:")
    print(
        result.get("metadata", {}).get(
            "image_count",
            0,
        )
    )


def run_file_parser_tests() -> int:
    """读取 OUTPUT_PATH 下真实文件"""

    failed_files = []

    try:

        output_path = os.environ.get("OUTPUT_PATH")

        print("\n===================================")
        print("当前 OUTPUT_PATH:")
        print(output_path)
        print("===================================")

        if not output_path:
            print(
                "未设置 OUTPUT_PATH 环境变量",
                file=sys.stderr,
            )
            return 1

        # =====================================================
        # 检查文件是否存在
        # =====================================================

        docx_real_path = os.path.join(
            output_path,
            "test1.docx",
        )

        pdf_real_path = os.path.join(
            output_path,
            "test1.pdf",
        )

        print("\nDOCX真实路径:")
        print(docx_real_path)

        print("\nPDF真实路径:")
        print(pdf_real_path)

        if not os.path.exists(docx_real_path):
            print(
                f"文件不存在: {docx_real_path}",
                file=sys.stderr,
            )
            return 1

        if not os.path.exists(pdf_real_path):
            print(
                f"文件不存在: {pdf_real_path}",
                file=sys.stderr,
            )
            return 1

        # =====================================================
        # DOCX
        # =====================================================

        print("\n开始解析 DOCX...")

        docx_result = FileParser(
            "test1.docx"
        ).parse()

        _print_parser_text(
            "docx",
            docx_result,
        )

        if not docx_result.get("text"):
            failed_files.append("docx")

        # =====================================================
        # PDF
        # =====================================================

        print("\n开始解析 PDF...")

        pdf_result = FileParser(
            "test1.pdf"
        ).parse()

        _print_parser_text(
            "pdf",
            pdf_result,
        )

        if not pdf_result.get("text"):
            failed_files.append("pdf")

        # =====================================================
        # 扫描版 PDF（可选）
        # =====================================================

        scanned_real_path = os.path.join(
            output_path,
            "scanned.pdf",
        )

        if os.path.exists(scanned_real_path):

            print("\n开始解析 scanned.pdf...")

            scanned_result = FileParser(
                "scanned.pdf"
            ).parse()

            _print_parser_text(
                "scanned_pdf",
                scanned_result,
            )

            if not scanned_result.get("text"):
                failed_files.append(
                    "scanned_pdf"
                )

    except Exception as e:

        print(
            f"\n文件解析测试失败: {str(e)}",
            file=sys.stderr,
        )

        return 1

    # =====================================================
    # 最终结果
    # =====================================================

    if failed_files:

        print(
            f"\n文件解析失败: {','.join(failed_files)}",
            file=sys.stderr,
        )

        return 1

    print("\n===================================")
    print("文件解析测试通过")
    print("===================================")

    return 0


if __name__ == "__main__":
    sys.exit(run_file_parser_tests())
