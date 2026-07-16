# 三脚本互调与使用指南（`optimized_video_extractor.py` / `video_image.py` / `detect_single.py`）

- 目标：梳理三者的互相调用关系、核心代码逻辑与使用方式，帮助快速集成与排查。
- 角色分工：
  - `video_image.py`：基础视频帧提取器（I 帧优先 + 人物驱动自适应采样）。
  - `optimized_video_extractor.py`：在基础提取器之上加入“背景建模 + 帧差异过滤”。
  - `detect_single.py`：单图检测与裁剪，可被两类提取器在保存帧后调用。

---

## 互调关系
- 基类 → 单图检测：
  - `video_image.py` 在保存帧后，若启用 `use_detect_single`，调用 `detect_single` 并将裁剪/标签信息附加到记录。
  - 引用位置：`yolov8/video_image.py:248-279`。
- 优化器 → 基类 + 单图检测：
  - `optimized_video_extractor.py` 继承自 `VideoFrameExtractor` 并重写部分流程；在保存帧后同样调用 `detect_single`。
  - 引用位置：
    - 继承关系：`yolov8/optimized_video_extractor.py:8, 31`。
    - 调用 `detect_single`：`yolov8/optimized_video_extractor.py:250-277`。
- 单图检测 → Ultralytics：
  - `detect_single.py` 封装 `YOLO.predict` 并生成裁剪/标签/JSON 记录与统计信息。
  - 引用位置：`yolov8/detect_single.py:60-77, 257-351`。

---

## 代码逻辑梳理
- `video_image.py`（基础流程）
  - 初始化与设备选择：`yolov8/video_image.py:28-57`。
  - I 帧解析（`ffprobe`）：`yolov8/video_image.py:124-189`。
  - 人物检测（帧级）：`yolov8/video_image.py:192-211`（`imgsz=640, conf=0.3, classes=None`）。
  - 保存帧与附加单图检测：`yolov8/video_image.py:213-279`。
  - 主循环（I 帧优先 + 活动窗口 + 采样间隔）：`yolov8/video_image.py:280-387`。
  - 结果写盘：`extraction_info.json`（`yolov8/video_image.py:372-387`）。
- `optimized_video_extractor.py`（优化流程）
  - 预处理与背景初始化：`yolov8/optimized_video_extractor.py:51-78`。
  - 背景更新（静态段落）：`yolov8/optimized_video_extractor.py:79-90`。
  - 差异计算与动态判定：`yolov8/optimized_video_extractor.py:91-131`。
  - 主循环（静态过滤 + I 帧优先 + 活动窗口）：`yolov8/optimized_video_extractor.py:133-204`。
  - 保存帧与附加单图检测：`yolov8/optimized_video_extractor.py:228-277`。
  - 结果写盘：`optimized_extraction_info.json`（`yolov8/optimized_video_extractor.py:207-223`）。
- `detect_single.py`（单图检测）
  - 设备解析与模型加载：`yolov8/detect_single.py:25-57`。
  - 推理封装：`yolov8/detect_single.py:60-77`。
  - 路径解析与裁剪（按检测框）：`yolov8/detect_single.py:80-151`。
  - 标签裁剪与 JSON：`yolov8/detect_single.py:154-238, 353-418`。
  - 主入口与返回结构：`yolov8/detect_single.py:257-351, 421-436`。

---

## 环境要求
- Python：3.11(或最新版)
- 系统依赖：`ffmpeg`（视频 I 帧分析需要 `ffprobe`）
- Python 依赖：
  - `ultralytics`（YOLOv8）
  - `torch`、`torchvision`（可选 GPU 版，当前脚本默认 CPU）
  - `opencv-python`
  - `numpy`、`pillow`

## 安装步骤
- 创建并激活虚拟环境（任选其一）：
  - conda：
    - `conda create -n yolov8_env python=3.11 -y`
    - `conda activate yolov8_env`
- 执行安装（清华镜像加速，避免官方源慢）：
    - `pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simpleu`
- 安装 `ffmpeg`（提供 `ffprobe`）：
    - conda：`conda install -c conda-forge ffmpeg -y`
