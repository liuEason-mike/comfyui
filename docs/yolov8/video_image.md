# 视频帧提取脚本说明（`yolov8/video_image.py`）

- 目标：读取视频并进行关键帧提取（I 帧优先）与人物驱动的自适应采样，支持在保存后对帧运行单图检测与裁剪。
- 适用：希望快速抽取代表性帧并生成附加的检测/裁剪结果，便于后续检索、标注或分析。

---

## 快速开始
- 脚本运行：
  - 编辑底部示例的 `video_path` 与 `output_dir`
  - `python yolov8/video_image.py`
- 典型输出：
  - `basic_frames/` 与 `person_frames/` 两类目录
  - `extraction_info.json`（包含视频信息、保存记录与参数）

---

## 构造参数与设备
- 构造函数（`yolov8/video_image.py:28-35`）：
  - `video_path`：输入视频路径
  - `output_dir`：输出根目录（内部创建 `basic_frames/` 与 `person_frames/` 子目录）
  - `model_weights`：Ultralytics YOLO 权重文件路径
  - `use_detect_single`：是否在保存帧后调用 `detect_single` 生成裁剪/可视化结果
- 模型与设备（`yolov8/video_image.py:48-57`）：
  - 模型：`YOLO(model_weights)`
  - 设备自动选择：优先 `cuda`，否则 `cpu`

---

## 采样与检测参数
- 采样参数（秒）（`yolov8/video_image.py:67-71`）：
  - `base_interval=1.0`：基础采样间隔
  - `sensitive_interval=0.5`：人物活动窗口期间采样间隔
  - `person_duration=5`：检测到人物后维持敏感采样的持续时长
- 人物检测（`yolov8/video_image.py:192-211`）：
  - `imgsz=640, conf=0.3, classes=None`（默认所有类别；如只检测人可设 `[0]`）
- I 帧获取（`yolov8/video_image.py:124-189`）：
  - 使用 `ffprobe` 解析 `pict_type,pkt_pts_time`，将时间戳乘以 `fps` 转换为帧号，去重排序

---

## 主流程与保存
- 主流程（`yolov8/video_image.py:280-387`）：
  - 初始化视频信息与 I 帧列表
  - 每帧运行人物检测，命中后进入人物活动窗口（维持 `person_duration` 秒），窗口期间使用敏感间隔
  - 总是优先保存 I 帧；其他情况下依据最近一次保存与间隔判定是否保存
  - 保存后更新 `last_saved_frame`；根据状态推进到下一帧位置
  - 释放句柄并写出 `extraction_info.json`
- 保存帧（`yolov8/video_image.py:213-279`）：
  - 命名规则：基于当前秒数构造 `<sec>.jpg`
  - 目录选择：`person_frames/`（活动窗口）或 `basic_frames/`
  - 记录字段：`frame_num`、`timestamp`、`save_path`、`is_person_frame`、`is_i_frame`
  - 若启用 `use_detect_single`：
    - 调用 `detect_single(save_path, model=self.model, device=self.device, imgsz=640, conf=0.3, classes=None, ...)`
    - 在记录中追加 `detect` 字段，包含 `boxes/out_img/out_txt/person_crops/json_crops/json_crop_jsons`
- 结果写盘（`yolov8/video_image.py:372-387`）：
  - `extraction_info.json`：
    - `video_info`：`fps/frame_count/duration/width/height/resolution/i_frames`
    - `extracted_frames`：帧记录列表
    - `parameters`：`base_interval/sensitive_interval/person_duration`

---

## 输出约定
- 目录结构（相对于 `output_dir`）：
  - `basic_frames/`：基础采样保存目录
  - `person_frames/`：人物活动窗口保存目录
- JSON：`extraction_info.json` 汇总视频信息、参数与帧记录
- 可选 `detect_single` 输出：保存至 Ultralytics 的 `runs/detect/predict*` 目录，并包含裁剪与标签

---

## 设计说明（与代码一致）
- 采样与活动窗口：以人物检测驱动采样敏感度，保证活动期间更密集地保存帧；同时 I 帧优先确保关键帧不丢失
- 设备选择：在 CUDA 可用时优先使用 GPU，加速人物检测；否则回退至 CPU。
- 可扩展性：
  - 上层可替换 YOLO 权重或类别选择，适配业务检测目标
  - 输出记录含 `i_frames` 与 `detect` 附加信息，便于后续检索、标注与二次加工

---

## 源码定位
- 构造与设备：`yolov8/video_image.py:28-57`
- 采样参数：`yolov8/video_image.py:67-71`
- I 帧解析：`yolov8/video_image.py:124-189`
- 人物检测：`yolov8/video_image.py:192-211`
- 保存帧：`yolov8/video_image.py:213-279`
- 主流程：`yolov8/video_image.py:280-387`