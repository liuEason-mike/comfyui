"""
测试说明：
- 目标：以真实命令链路测试 Courseware 的 4 个核心方法（convert_pptx_to_pdf、convert_pdf_to_images、extract_notes、process）。
- 测试发起多个请求，确保改后的并发成功处理(lo_profile)。
- 新增：测试多个PPT文件（test.pptx、test2.pptx、test3.pptx），仅传递相对路径，模型内部拼接绝对路径。
- 环境变量：
  - OUTPUT_PATH：输入/输出前缀目录（需包含 test.pptx/test2.pptx/test3.pptx）。
  - LIBREOFFICE_CMD：PPTX→PDF 的命令（默认 "libreoffice"）。
  - PDFTOPPM_CMD：PDF→PNG 的命令（默认 "pdftoppm"，来自 Poppler）。
- 外部依赖：系统需安装 LibreOffice 与 Poppler 并在 PATH 中可执行；Python 需安装 python-pptx。
"""

import os
import shutil
import threading
from pathlib import Path
from marmot.mapp.education.model.courseware import Courseware


def _check_commands() -> bool:
    # LibreOffice/soffice 命令；默认使用 "libreoffice"，在 Windows 上建议设置为 "soffice"
    lo_cmd = os.environ.get("LIBREOFFICE_CMD", "libreoffice")
    # Poppler 的图像转换命令；默认使用 "pdftoppm"
    ppm_cmd = os.environ.get("PDFTOPPM_CMD", "pdftoppm")
    ok = True
    if shutil.which(lo_cmd) is None:
        print("courseware_missing_cmd:", lo_cmd)
        ok = False
    if shutil.which(ppm_cmd) is None:
        print("courseware_missing_cmd:", ppm_cmd)
        ok = False
    return ok


def _ensure_input(relative_pptx: str) -> bool:
    """
    校验输入PPTX是否存在（仅传相对路径，通过环境变量拼接绝对路径）
    :param relative_pptx: 相对路径（如 test.pptx/test2.pptx）
    :return: 是否存在
    """
    base = os.environ.get("OUTPUT_PATH", "")
    abs_pptx = os.path.join(base, relative_pptx)
    if not Path(abs_pptx).exists():
        print("courseware_input_missing:", abs_pptx)
        return False
    return True


def test_convert_pptx_to_pdf(relative_pptx: str, out_dir: str) -> str | None:
    """
    调用 Courseware.convert_pptx_to_pdf（仅传相对路径，模型内部拼接绝对路径）
    :param relative_pptx: PPT相对路径（如 test.pptx）
    :param out_dir: 输出目录绝对路径
    :return: PDF绝对路径 | None
    """
    # 仅传递相对路径给模型，绝对路径由模型内部读取环境变量拼接
    cw = Courseware(relative_pptx, out_dir)
    pdf_path = cw.convert_pptx_to_pdf()
    
    # 校验PDF是否存在
    if not Path(pdf_path).exists():
        print("courseware_pdf_not_found:", pdf_path)
        return None
    return pdf_path


def test_concurrent_conversion(relative_pptx: str, num_threads: int = 3) -> tuple[bool, int]:
    """
    测试单个PPT的并发转换（仅传相对路径，验证lo_profile隔离性）
    :param relative_pptx: PPT相对路径（如 test.pptx/test2.pptx）
    :return: (是否整体成功, 成功转换的数量)
    """
    base = os.environ.get("OUTPUT_PATH", "")
    threads = []
    success_count = 0  # 统计成功转换的线程数
    error = None

    def thread_func(thread_id):
        nonlocal error, success_count
        try:
            # 输出目录隔离：包含PPT名称+线程ID，避免多PPT冲突
            ppt_basename = os.path.splitext(relative_pptx)[0]
            out_dir = os.path.join(base, f"{ppt_basename}_out_concurrent_{thread_id}")
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            
            # 仅传递相对路径给转换函数
            pdf_path = test_convert_pptx_to_pdf(relative_pptx, out_dir)
            if pdf_path and Path(pdf_path).exists():
                success_count += 1  # 转换成功则计数+1
                print(f"[并发测试-{relative_pptx}] 线程 {thread_id} 转换成功 → {pdf_path}")
            else:
                raise Exception(f"Thread {thread_id} conversion failed")
        except Exception as e:
            error = f"Thread {thread_id} error: {str(e)}"
            print(f"[并发测试-{relative_pptx}] 线程 {thread_id} 转换失败 → {error}")

    # 启动多个线程并发转换
    print(f"\n[并发测试-{relative_pptx}] 启动 {num_threads} 个线程并发转换...")
    for i in range(num_threads):
        t = threading.Thread(target=thread_func, args=(i,))
        threads.append(t)
        t.start()

    # 等待所有线程完成
    for t in threads:
        t.join()

    # 打印单个PPT的并发测试统计结果
    print(f"\n[并发测试统计-{relative_pptx}] 总线程数：{num_threads} | 成功转换数：{success_count} | 失败数：{num_threads - success_count}")

    if error:
        print(f"concurrent_conversion_error-{relative_pptx}: {error}")
        return False, success_count

    # 验证所有成功的PDF都存在（兜底校验）
    if success_count != num_threads:
        print(f"[并发测试-{relative_pptx}] 部分转换失败：成功{success_count}/{num_threads}")
        return False, success_count

    return True, success_count


def test_convert_pdf_to_images(pdf_path: str, out_dir: str) -> tuple[list[str] | None, int]:
    """
    调用 Courseware.convert_pdf_to_images，返回 (图片路径列表, 成功生成的图片数量)
    """
    base = os.environ.get("OUTPUT_PATH", "")
    # 仅传递dummy相对路径，模型内部拼接绝对路径
    cw = Courseware("dummy.pptx", out_dir)  
    images = cw.convert_pdf_to_images(pdf_path)
    image_count = len(images) if images and all(Path(p).exists() for p in images) else 0
    if image_count == 0:
        print("courseware_images_not_found")
        return None, 0
    print(f"[PDF转图片] 成功生成 {image_count} 张图片")
    return images, image_count


def test_extract_notes(relative_pptx: str, out_dir: str) -> tuple[list[str] | None, int]:
    """
    调用 Courseware.extract_notes（仅传相对路径），返回 (备注列表, 非空备注数量)
    """
    # 仅传递相对路径给模型
    cw = Courseware(relative_pptx, out_dir)
    notes = cw.extract_notes()
    note_count = len([n for n in notes if n.strip()]) if notes else 0  # 统计非空备注数
    if notes is None:
        print(f"courseware_notes_none-{relative_pptx}")
        return None, 0
    print(f"[备注提取-{relative_pptx}] 总页数：{len(notes)} | 非空备注数：{note_count}")
    return notes, note_count


def test_process(relative_pptx: str, out_dir: str) -> tuple[list[dict] | None, int]:
    """
    调用 Courseware.process（仅传相对路径），返回 (处理结果列表, 成功处理的条目数)
    """
    # 仅传递相对路径给模型
    cw = Courseware(relative_pptx, out_dir)
    result = cw.process()
    process_count = len(result) if result else 0
    if process_count == 0:
        print(f"courseware_process_empty-{relative_pptx}")
        return None, 0
    print(f"[综合处理-{relative_pptx}] 成功处理条目数：{process_count}")
    return result, process_count


def run() -> int:
    # 总控：执行多PPT测试；失败打印具体原因并返回非 0
    # 统一读取环境变量（模型内部也依赖该变量拼接绝对路径）
    root = os.environ.get("OUTPUT_PATH", "/data/ComfyUI/output")
    base = os.path.join(root, "attachment", "upload", "test")
    os.environ["OUTPUT_PATH"] = base  # 设置环境变量，供模型内部读取
    Path(base).mkdir(parents=True, exist_ok=True)

    # 定义要测试的PPT列表（相对路径）
    pptx_list = ["test.pptx", "test2.pptx", "test3.pptx"]
    
    # 初始化整体统计（跨所有PPT）
    total_success = 0  # 整体测试步骤成功数
    total_steps = 0    # 整体测试步骤总数
    total_concurrent_success = 0  # 所有PPT的并发成功总数
    total_concurrent_threads = 0   # 所有PPT的并发线程总数

    # 检查依赖命令
    if not _check_commands():
        return 1

    # 遍历所有PPT，逐个执行测试
    for relative_pptx in pptx_list:
        print(f"\n{'='*60}")
        print(f"开始测试PPT：{relative_pptx}")
        print(f"{'='*60}")
        
        # 校验PPT是否存在
        if not _ensure_input(relative_pptx):
            print(f"跳过PPT测试：{relative_pptx}（文件不存在）")
            continue

        try:
            # -------------------------- 1. 测试并发转换 --------------------------
            total_steps += 1
            num_threads = 3
            total_concurrent_threads += num_threads
            concurrent_ok, concurrent_success = test_concurrent_conversion(relative_pptx, num_threads)
            total_concurrent_success += concurrent_success
            if concurrent_ok:
                total_success += 1

            # -------------------------- 2. 单例转 PDF --------------------------
            total_steps += 1
            ppt_basename = os.path.splitext(relative_pptx)[0]
            out_dir = os.path.join(base, f"{ppt_basename}_out")
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            
            print(f"\n[单例测试-{relative_pptx}] 开始转换到 PDF...")
            pdf_path = test_convert_pptx_to_pdf(relative_pptx, out_dir)
            if pdf_path:
                total_success += 1
                print(f"[单例测试-{relative_pptx}] PDF转换成功 → {pdf_path}")
            else:
                print(f"[单例测试-{relative_pptx}] PDF转换失败")
                continue  # 后续步骤依赖PDF，跳过当前PPT

            # -------------------------- 3. PDF 转图片 --------------------------
            total_steps += 1
            print(f"\n[PDF转图片-{relative_pptx}] 开始转换到图片...")
            images, image_count = test_convert_pdf_to_images(pdf_path, out_dir)
            if images:
                total_success += 1
            else:
                print(f"[PDF转图片-{relative_pptx}] 图片转换失败")
                continue

            # -------------------------- 4. 提取备注 --------------------------
            total_steps += 1
            print(f"\n[备注提取-{relative_pptx}] 开始提取备注...")
            notes, note_count = test_extract_notes(relative_pptx, out_dir)
            if notes is not None:
                total_success += 1
            else:
                print(f"[备注提取-{relative_pptx}] 备注提取失败")
                continue

            # -------------------------- 5. 综合处理（图片+备注） --------------------------
            total_steps += 1
            print(f"\n[综合处理-{relative_pptx}] 开始处理（图片+备注）...")
            result, process_count = test_process(relative_pptx, out_dir)
            if result and len(result) == len(images):
                total_success += 1
                print(f"[综合处理-{relative_pptx}] 成功处理 {process_count} 条数据（与图片数量一致）")
            else:
                print(f"courseware_result_invalid-{relative_pptx}")
                continue

            # -------------------------- 额外：测试自带PDF（st.pdf） --------------------------
            st_pdf = os.path.join(base, "st.pdf")
            if Path(st_pdf).exists():
                total_steps += 1
                print(f"\n[额外测试-{relative_pptx}] 开始转换自带PDF {st_pdf} 到图片...")
                images2, image2_count = test_convert_pdf_to_images(st_pdf, out_dir)
                if images2:
                    total_success += 1
                    print(f"[额外测试-{relative_pptx}] 成功生成 {image2_count} 张图片")
                else:
                    print(f"[额外测试-{relative_pptx}] 自带PDF转图片失败")

        except Exception as e:
            print(f"courseware_error-{relative_pptx} = {str(e)}")
            continue

    # -------------------------- 打印最终整体统计结果（跨所有PPT） --------------------------
    print(f"\n{'='*60}")
    print(f"[最终测试统计-所有PPT]")
    print(f"{'='*60}")
    print(f"测试PPT总数：{len(pptx_list)}")
    print(f"总测试步骤数：{total_steps} | 成功步骤数：{total_success} | 失败步骤数：{total_steps - total_success}")
    print(f"并发测试总线程数：{total_concurrent_threads} | 并发成功总数：{total_concurrent_success} | 并发成功率：{total_concurrent_success/total_concurrent_threads*100:.2f}%" if total_concurrent_threads >0 else "无并发测试")
    print(f"{'='*60}")
    print("courseware_ok")
    return 0 if total_success == total_steps else 1


# 执行测试
if __name__ == "__main__":
    exit_code = run()
    os._exit(exit_code)