"""PPTX → PDF → PNG，并提取备注，返回结构化结果。"""
import os
import subprocess
from pptx import Presentation
from pathlib import Path

class Courseware:
    """封装课件转换与解析流程；路径前缀由环境变量 `OUTPUT_PATH` 决定。"""
    def __init__(self, pptx_path, output_dir):
        path_prefix = os.environ.get('OUTPUT_PATH', '')
        self.pptx_path = os.path.join(path_prefix, pptx_path.lstrip("/"))
        self.output_dir = os.path.join(path_prefix, output_dir)
        self.pdf_dir = os.path.join(self.output_dir, "pdf")
        self.slides_dir = os.path.join(self.output_dir, "slides")
        Path(self.pdf_dir).mkdir(parents=True, exist_ok=True)
        Path(self.slides_dir).mkdir(parents=True, exist_ok=True)

    def convert_pptx_to_pdf(self):
        """
        将 PPTX 转换为 PDF

        改动2.0:问题：LibreOffice实例会共用一个全局配置目录，多请求并行会抢锁冲突。
        解决：创建配置目录，引入lo_profile(output_dir+ppt名称无后缀)的可独立配置目录

        依赖:
            - `libreoffice` 可执行程序（headless 模式）
        返回:
            str: 生成的 PDF 文件路径。
        异常:
            subprocess.CalledProcessError: 转换失败时抛出。
        """
        print(f"[convert_pptx_to_pdf] Converting: {self.pptx_path} -> {self.pdf_dir}")
        pdf_path = os.path.join(self.pdf_dir, os.path.basename(self.pptx_path).replace(".pptx", ".pdf"))
        ppt_basename=os.path.splitext(os.path.basename(self.pptx_path))[0]
        lo_profile = os.path.join(self.output_dir, f"{ppt_basename}.lo_profile")
        Path(lo_profile).mkdir(parents=True, exist_ok=True)
        subprocess.run(["libreoffice", "--headless",f"-env:UserInstallation=file://{lo_profile}","--convert-to", "pdf", "--outdir", self.pdf_dir, self.pptx_path], check=True)
        print(f"[convert_pptx_to_pdf] Done: {pdf_path}")
        return pdf_path

    def convert_pdf_to_images(self, pdf_path):
        """
        将 PDF 每页转换为 PNG 图片。

        依赖:
            - `pdftoppm` 可执行程序

        参数:
            pdf_path (str): 输入 PDF 路径。

        返回:
            list[str]: 按页排序的 PNG 文件路径列表。
        """
        print(f"[convert_pdf_to_images] Converting: {pdf_path} -> {self.slides_dir}")
        output_prefix = os.path.join(self.slides_dir, "slide")
        subprocess.run(["pdftoppm", "-png", pdf_path, output_prefix], check=True)
        return sorted([os.path.join(self.slides_dir, f) for f in os.listdir(self.slides_dir) if f.endswith(".png")])

    def extract_notes(self):
        """
        提取 PPTX 中每页备注文本。

        返回:
            list[str]: 与幻灯片索引对应的备注文本列表。
        """
        print(f"[extract_notes] Reading notes from: {self.pptx_path}")
        prs = Presentation(self.pptx_path)
        return [slide.notes_slide.notes_text_frame.text.strip() if slide.has_notes_slide else "" for slide in prs.slides]

    def process(self):
        """
        执行课件处理完整流程：PPTX→PDF→图片→备注提取→结构化输出。

        返回:
            list[dict]: 每页的结构化结果，包含 `notes` 与 `picAddress` 字段。

        说明:
            - 若设置了 `OUTPUT_PATH`，`picAddress` 会移除该前缀以便外部访问。
        """
        pdf_path = self.convert_pptx_to_pdf()
        image_files = self.convert_pdf_to_images(pdf_path)
        print("image_files:", image_files)
        notes = self.extract_notes()

        path_prefix = os.environ.get('OUTPUT_PATH', '')

        result = []
        for i in range(len(image_files)):
            pic_path = image_files[i]
            if path_prefix and pic_path.startswith(path_prefix):
                pic_path = pic_path[len(path_prefix):].lstrip("/")  # 去除前缀和前导斜杠

            note = notes[i] if i < len(notes) else ""
            result.append({
                "notes": note,
                "picAddress": pic_path
            })

        return result
