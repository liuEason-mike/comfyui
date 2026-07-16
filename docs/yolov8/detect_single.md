# YOLOv8 单图检测脚本说明（`yolov8/detect_single.py`）

- 目标：基于 Ultralytics YOLOv8 完成单张/多张图片的人体检测、裁剪与可视化。
- 适用：需要快速生成按人物框裁剪的小图、YOLO 标签与 JSON 标注文件的场景。
- 关联：视频帧提取脚本可复用本模块的检测逻辑（`yolov8/video_image.py:12`）。

---

## 快速开始
- 直接运行：`python yolov8/detect_single.py`
- 作为函数使用：
  ```python
  from yolov8.detect_single import detect_single
  res = detect_single(
      image="/path/to/img.jpg",
      weights="/home/eason/workspace/yolov8/yolov8x.pt",
      device="cuda",
      imgsz=1280,
      conf=0.25,
      classes=[0],
      save=True,
      save_txt=True,
      save_conf=True,
      save_crop=True,
  )
  ```
- 默认输出目录由 Ultralytics 创建：`runs/detect/predict*`。

---

## 核心参数
- `image`（路径或 `numpy.ndarray`）：输入图片或列表输入；列表时受 `batch` 影响（`yolov8/detect_single.py:257`）。
- `model`（`YOLO` 实例）：已加载模型可复用，避免重复加载（`yolov8/detect_single.py:49`）。
- `weights`（字符串）：Ultralytics 权重路径或型号（如 `yolov8x.pt`），在 `model is None` 时使用（`yolov8/detect_single.py:49-57`）。
- `device`（`"cpu"|"cuda"|"npu"|None`）：推理设备；`None` 自动探测 CUDA→CPU；支持读取环境变量（`YOLO_DEVICE`/`DEVICE`）（`yolov8/detect_single.py:25-47`）。
  - 说明：传入 `"npu"` 需要相应适配环境（如 `torch_npu`）；Ultralytics 原生设备选择不保证支持 `"npu"`。
- `imgsz`（整数或列表）：输入尺寸；越大精度越高、速度越慢（`yolov8/detect_single.py:60-77`）。
- `conf`（浮点）：置信度阈值；低于此值的框被过滤（`yolov8/detect_single.py:60-77`）。
- `classes`（列表）：保留类别 id；默认 `[0]` 仅保留 COCO 的 `person`（`yolov8/detect_single.py:257-292`）。
- `save`（布尔）：是否保存渲染后的检测图到 `runs/detect/predict*`（`yolov8/detect_single.py:60-77`）。
- `save_txt`（布尔）：是否保存 YOLO 标签到 `labels/` 子目录（`yolov8/detect_single.py:60-87`）。
- `save_conf`（布尔）：是否在标签末写入置信度（`yolov8/detect_single.py:60-77`）。
- `save_crop`（布尔）：是否由 Ultralytics 自动保存 `crops/` 小图（`yolov8/detect_single.py:60-77`）。
- `half`（布尔）：半精度推理；降低显存占用，部分后端有效（`yolov8/detect_single.py:60-77`）。
- `batch`（整数）：批大小；对列表输入有效（`yolov8/detect_single.py:60-77`）。
- `augment`（布尔）：推理中启用数据增强；若启动，整体时间更慢（`yolov8/detect_single.py:60-77`）。
- `visualize_prefix`（字符串）：可视化文件名前缀，默认 `v_`（`yolov8/detect_single.py:271`）。
- `img_index`（整数或字符串）：用于 `crops_json` 子目录命名；不传则回退为图片 stem 或 stem 的前缀序号（`yolov8/detect_single.py:365-387`）。

---

## 程序设计
- 设备选择（`_resolve_device`）：
  - 优先使用显式参数；否则读取环境变量；最后探测 CUDA 可用性（`yolov8/detect_single.py:25-47`）。
  - 环境变量：`YOLO_DEVICE` 或 `DEVICE`，支持 `"cuda"|"cpu"|"0"|"cuda:0"` 等（`yolov8/detect_single.py:8-23`）。
- 模型加载（`_load_model`）：传入模型则复用；否则按 `weights` 实例化 `YOLO`（`yolov8/detect_single.py:49-57`）。
- 推理执行（`_run_predict`）：封装 `YOLO.predict` 的核心参数调用（`yolov8/detect_single.py:60-77`）。
- 路径解析（`_extract_paths_from_result`）：抽取 `src_path`、`save_dir`、`out_img`、`out_txt`（`yolov8/detect_single.py:80-87`）。
- 按检测框裁剪与可视化（`_save_crops_from_boxes`）：
  - 仅保留 `person`（类 id=0）；写入 `crops_person_boxes` 与 `crop_metadata.json`；生成叠框可视化图（`yolov8/detect_single.py:90-151`）。
- 标签驱动裁剪（`_collect_label_crops`）：
  - 若存在 `labels/xxx.txt`，解析归一化框并裁剪到 `crops_person_labels`；写入 `label_crop_metadata.json`（`yolov8/detect_single.py:154-207`）。
- 标签解析为 JSON（`_parse_label_to_records`）：
  - 将 `cls cx cy w h [conf]` 逐行转换为结构化记录（`yolov8/detect_single.py:210-238`）。
- JSON 写盘与再裁剪（`_write_json_records`、`_crops_from_json_records`）：
  - 同名 `.json` 存于 `save_dir`；按 JSON 矩阵在 `crops_json/<index>/` 输出逐条裁剪与独立 JSON（`yolov8/detect_single.py:353-418`）。
- 统计信息（`_collect_detection_stats`）：
  - 提取类别名映射、检测到的类与置信度、框数量（`yolov8/detect_single.py:241-254`）。
- 主流程（`detect_single`）：
  - 组合上述步骤并返回字典结果；打印 `Inference time`（`yolov8/detect_single.py:257-351`）。

---

## 输出约定
- Ultralytics 默认目录：`runs/detect/predict*`。
- 自定义子目录：
  - `crops_person_boxes/`：按检测框保存裁剪图，含 `crop_metadata.json`。
  - `crops_person_labels/`：按标签文件裁剪图，含 `label_crop_metadata.json`。
  - `crops_json/<index>/`：按 JSON 记录逐条裁剪与配套 JSON。
- 标注文件：与 `out_img` 同名的 `.json`（矩阵记录）。
- 可视化图：`<save_dir>/<visualize_prefix><stem>.jpg`（带框与编号）。

---

## 与 Ultralytics `detect.py` 的差异点
- 无 CLI 参数解析；以函数参数直传取代命令行选项。
- 默认聚焦 `person` 类（`classes=[0]`），并额外生成裁剪与可视化输出。
- 增强标注管线：将 YOLO `.txt` 解析为结构化 JSON，并支持二次裁剪输出。
- 设备选择支持环境变量，且在代码层面预留对 `npu` 的传递（实际依赖部署环境支持）。

---

## 返回结果字典
- `input`：输入图片路径（`yolov8/detect_single.py:337-341`）。
- `save_dir`：Ultralytics 创建的输出目录。
- `out_img`：渲染后的检测图像路径。
- `out_txt`：YOLO 标签文件路径（可能不存在）。
- `person_crops`：按检测框裁剪的小图路径列表。
- `visualized_path`：叠框可视化图路径。
- `label_crops`：按标签文件裁剪的小图路径列表。
- `json_crops`：按 JSON 记录裁剪的小图路径列表。
- `json_crop_jsons`：与每个裁剪对应的单条 JSON 路径列表。
- `detected_boxes`：检测到的框数量。
- `classes`：每个框的类别 id 列表。
- `confs`：每个框的置信度列表。
- `names`：模型的 `id→name` 映射。
- `inference_time`：当前调用的耗时秒数。

---

## 使用建议与规范
- `classes=[0]` 适用于 COCO 人体检测；若权重使用自定义数据集，请同步调整类别 id。
- `device` 建议：
  - GPU：`device="cuda"`；可通过环境变量控制：`YOLO_DEVICE=cuda` 或 `DEVICE=0`。
  - CPU：`device="cpu"`；自动回退在无 CUDA 时生效。
  - NPU：`device="npu"` 仅在完成相应适配时使用（可能不被 Ultralytics 原生识别）。
- `imgsz` 与 `conf` 需结合业务场景调优；人脸/小目标建议提高 `imgsz` 并降低 `conf`。
- 输出目录可能包含较多文件；建议定期清理历史 `predict*` 目录或设置专用工作目录。
- OpenCV 使用 BGR 通道；若后续以 PIL/Matplotlib 显示需转换为 RGB。

---

## 源码定位
- 设备选择：`yolov8/detect_single.py:25-47`，环境变量解析：`yolov8/detect_single.py:8-23`。
- 模型加载：`yolov8/detect_single.py:49-57`；推理执行：`yolov8/detect_single.py:60-77`。
- 裁剪与可视化：`yolov8/detect_single.py:90-151`；标签裁剪：`yolov8/detect_single.py:154-207`。
- 标签转 JSON：`yolov8/detect_single.py:210-238`；JSON 写盘与再裁剪：`yolov8/detect_single.py:353-418`。
- 统计信息：`yolov8/detect_single.py:241-254`；主流程：`yolov8/detect_single.py:257-351`；入口示例：`yolov8/detect_single.py:421-436`。