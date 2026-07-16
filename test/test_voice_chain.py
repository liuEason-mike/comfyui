"""
设计说明：
- 定位：语音链路子测试，包含两项校验：生成的 FLAC 格式与非空、FLAC→WAV 转换后的格式与非空。
- 输入与路径：参考音频 `ref_audio`，输出与资源路径均以 `OUTPUT_PATH` 为根进行解析。
- 输出规范：各子项成功打印 `0k`；整体成功打印 `voice_chain=0k`，失败打印 `voice_chain_failed=...`。
"""

import os
import soundfile as sf
from typing import Callable, Dict, Tuple, List, Any, Optional
from marmot.mapp.education.model.voice import Voice


def build_output_dir_from_env() -> str:
    """从环境变量 `OUTPUT_PATH` 推导默认输出目录"""
    root = os.environ.get("OUTPUT_PATH", ".")
    return os.path.join(root, "courseware", "test", "voice")


def _to_abs(path: str) -> str:
    prefix = os.environ.get("OUTPUT_PATH", "").strip()
    return os.path.join(prefix, str(path).lstrip("/").lstrip("\\")) if prefix else path


def generate_audio(ref_audio: str, output_dir: str, gen_text: str, ref_text: str = "", emo_vector: str = "") -> str:
    """调用语音生成，返回生成的 FLAC 文件路径"""
    v = Voice()
    os.makedirs(output_dir, exist_ok=True)
    ref_abs = _to_abs(ref_audio)
    path = v.generate(ref_audio=ref_abs, ref_text=ref_text, gen_text=gen_text, output_dir=output_dir, emo_vector=emo_vector)
    path_abs = path if os.path.isabs(path) else os.path.join(output_dir, str(path).lstrip("/").lstrip("\\"))
    print(f"生成的音频：{path_abs}")
    return path_abs


def is_flac(path: str) -> bool:
    info = sf.info(path)
    return str(getattr(info, "format", "")).upper() == "FLAC"


def is_empty_flac(path: str) -> bool:
    info = sf.info(path)
    if getattr(info, "frames", 0) <= 0:
        return True
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    try:
        return len(data) == 0
    except Exception:
        return False


def is_wav(path: str) -> bool:
    info = sf.info(path)
    return str(getattr(info, "format", "")).upper() == "WAV"


def is_empty_wav(path: str) -> bool:
    info = sf.info(path)
    if getattr(info, "frames", 0) <= 0:
        return True
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    try:
        return len(data) == 0
    except Exception:
        return False


def test_generated_audio_from_path(flac_path: str) -> int:
    errors = []
    if not isinstance(flac_path, str) or not flac_path:
        errors.append("audio_file_missing")
    elif not os.path.isfile(flac_path):
        errors.append("audio_file_missing")
    else:
        if not is_flac(flac_path):
            errors.append("flac_format=false")
        if is_empty_flac(flac_path):
            errors.append("flac_empty=true")
    if errors:
        print(",".join(errors))
        return 1
    print("0k")
    return 0


def test_flac_to_wav_from_path(flac_path: str, output_dir: str) -> int:
    errors = []
    prefix = os.environ.get("OUTPUT_PATH", "").strip()
    flac_abs = os.path.join(prefix, str(flac_path).lstrip("/").lstrip("\\")) if prefix else flac_path
    if not isinstance(flac_path, str) or not flac_path or not os.path.isfile(flac_abs):
        errors.append("flac_source_missing")
    else:
        wav_path = convert_flac_to_wav(flac_path, output_dir)
        if not isinstance(wav_path, str) or not wav_path:
            errors.append("wav_path_invalid")
        elif not os.path.isfile(wav_path):
            errors.append("wav_file_missing")
        else:
            if not is_wav(wav_path):
                errors.append("wav_format=false")
            if is_empty_wav(wav_path):
                errors.append("wav_empty=true")
    if errors:
        print(",".join(errors))
        return 1
    print("0k")
    return 0


def convert_flac_to_wav(flac_path: str, output_dir: str, mono: bool = True) -> str:
    v = Voice()
    prefix = os.environ.get("OUTPUT_PATH", "").strip()
    wav_rel = os.path.splitext(flac_path)[0] + ".wav"
    out_rel = v.flac_to_wav(flac_path, wav_rel, mono=mono)
    print(f"wav_rel={wav_rel}")
    print(f"out_rel={out_rel}")
    abs_out = os.path.join(prefix, str(out_rel).lstrip("/").lstrip("\\")) if prefix else out_rel
    print(f"abs_out={abs_out}")
    return abs_out


TestSpec = Tuple[str, Callable[..., int], Tuple[Any, ...], Dict[str, Any]]


def build_voice_chain_specs(ref_audio: str, output_dir: str, gen_text: str) -> List[TestSpec]:
    """构建语音链路的测试规格列表"""
    path = generate_audio(ref_audio, output_dir, gen_text)
    prefix = os.environ.get("OUTPUT_PATH", "").strip()
    flac_rel = os.path.relpath(path, prefix) if prefix else str(path).lstrip("/").lstrip("\\")
    return [
        ("generated_audio", test_generated_audio_from_path, (path,), {}),
        ("flac_to_wav", test_flac_to_wav_from_path, (flac_rel, output_dir), {}),
    ]


def test_voice_chain(ref_audio: Optional[str] = None, output_dir: Optional[str] = None, gen_text: Optional[str] = None) -> int:
    """执行语音链路子测试，返回 0 表示成功、非 0 表示失败"""
    ref = ref_audio or os.path.join("attachment", "upload", "test", "test.wav")
    out = output_dir or build_output_dir_from_env()
    txt = gen_text or "仅凭这一点，慈圣太后也不可能再对张居正有任何好感。"
    tests: List[TestSpec] = build_voice_chain_specs(ref, out, txt)
    failed: List[str] = []
    for name, fn, args, kwargs in tests:
        code = fn(*args, **kwargs)
        if code != 0:
            failed.append(name)
    if failed:
        print("voice_chain_failed=" + ",".join(failed))
        return 1
    print("voice_chain=0k")
    return 0
