"""
设计说明：
- 定位：Vosk 子测试，依据环境变量 `OUTPUT_PATH` 作为根目录定位 WAV。
- 路径策略：仅读取 `OUTPUT_PATH`，相对路径固定为 `attachment/upload/test/test.wav`。
- 输出规范：识别文本原样打印；成功打印 `vosk_test=0k`，失败打印 `vosk_test=failed`。
"""

from pathlib import Path
import os
import sys
from marmot.mapp.utils.model.utils import Utils


def test_vosk_from_env(output_dir: str = "") -> int:
    """仅基于 `OUTPUT_PATH` 解析 WAV 路径并进行识别"""
    prefix = os.environ.get("OUTPUT_PATH", "").strip()
    rel = os.path.join("attachment", "upload", "test", "test.wav")
    path = os.path.join(prefix, rel) if prefix else rel
    if not Path(path).exists():
        print("wav not found")
        return 1
    u = Utils()
    text = u.translate_wav_to_chinese(path)
    print(text)
    if isinstance(text, str) and len(text.strip()) > 0 and "滚滚" in text:
        print("vosk_test=0k")
        return 0
    print("vosk_test=failed")
    return 1


def main():
    """命令行入口：按环境变量执行 Vosk 子测试"""
    code = test_vosk_from_env(os.environ.get("OUTPUT_PATH", ""))
    sys.exit(code)


if __name__ == "__main__":
    main()
