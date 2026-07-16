"""
设计说明：
- 定位：本文件为“测试总控”，只负责调度子测试与汇总结果，不包含具体测试实现。
- 子测试：`test_voice_chain.py`（语音链路）与 `test_vosk.py`（Vosk 识别）。
- 选择执行：通过 `TEST_INCLUDE`/`TEST_EXCLUDE` 控制范围。
- 输出规范：最终打印 `all_tests=0k` 或 `failed_tests=...` 并退出码。
"""

import os
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _selected_names():
    include_raw = os.environ.get("TEST_INCLUDE", "").strip()
    exclude_raw = os.environ.get("TEST_EXCLUDE", "").strip()
    names = [n.strip() for n in include_raw.split(",") if n.strip()] or ["voice", "vosk", "courseware", "document", "file_parser"]
    excludes = set([n.strip() for n in exclude_raw.split(",") if n.strip()]) if exclude_raw else set()
    return [n for n in names if n not in excludes]


def _maybe_import_custom_nodes(names):
    """只在需要 ComfyUI 节点的测试中加载节点，纯服务单测不强依赖 marmot 包名。"""
    if names == ["parse_document_service"]:
        return

    try:
        from marmot.mapp.comfyui_utils import import_custom_nodes
    except ModuleNotFoundError:
        from mapp.comfyui_utils import import_custom_nodes

    import_custom_nodes()


def _build_output_dir_from_env():
    from test_voice_chain import build_output_dir_from_env

    return build_output_dir_from_env()

def run_all() -> int:
    names = _selected_names()
    output_dir = _build_output_dir_from_env() if ("voice" in names or "vosk" in names) else ""
    failed: List[str] = []
    if "voice" in names:
        from test_voice_chain import test_voice_chain as run_voice_chain

        ref_audio = os.environ.get("VOICE_REF_AUDIO", "") or None
        gen_text = os.environ.get("VOICE_GEN_TEXT", "") or None
        code_voice = run_voice_chain(ref_audio=ref_audio, output_dir=output_dir, gen_text=gen_text)
        if code_voice != 0:
            failed.append("voice")
    if "vosk" in names:
        from test_vosk import test_vosk_from_env

        code_vosk = test_vosk_from_env(output_dir)
        if code_vosk != 0:
            failed.append("vosk")
    if "courseware_full" in names:
        from test_courseware import run as run_courseware_full

        root = os.environ.get("OUTPUT_PATH", "/data/ComfyUI/output")
        base = os.path.join(root, "attachment", "upload", "test")
        test_out_dir = os.path.join(base, "courseware_test_out") 
        code_course_full = run_courseware_full()
        if code_course_full != 0:
            failed.append("vosk")
    if "document" in names:
        from test_document import run_document_tests

        code_doc = run_document_tests()
        if code_doc != 0:
            failed.append("document")
    if "courseware" in names:
        from test_courseware import run as run_courseware_full

        code_course = run_courseware_full()
        if code_course != 0:
            failed.append("courseware")
    if "combine_video" in names:
        # 支持 6 个位置，通过 TEST_POS_LIST 指定，默认 0..5
        raw = os.environ.get("TEST_POS_LIST", "0,1,2,3,4,5")
        try:
            positions = [int(x) for x in raw.split(",") if x.strip()]
        except Exception:
            positions = [0, 1, 2, 3, 4, 5]
        from test_combine_video import run_all as run_all_positions
        code_combine = run_all_positions(positions)
        if code_combine != 0:
            failed.append("combine_video")
    if "file_parser" in names:
        from test_file_parser import run_file_parser_tests

        code_file_parser = run_file_parser_tests()
        if code_file_parser != 0:
            failed.append("file_parser")
    if "parse_document_service" in names:
        from test_parse_document_service import run_parse_document_service_tests

        code_parse_document = run_parse_document_service_tests()
        if code_parse_document != 0:
            failed.append("parse_document_service")
    if failed:
        print("failed_tests=" + ",".join(failed))
        return 1
    print("all_tests=0k")
    return 0

def main():
    _maybe_import_custom_nodes(_selected_names())
    code = run_all()
    sys.exit(code)

if __name__ == "__main__":
    main()
