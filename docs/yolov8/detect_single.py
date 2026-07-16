from ultralytics import YOLO
import torch
import os
import cv2
import json
import time

def _get_env_device():
    """根据环境变量推断设备后端。

    优先读取 `YOLO_DEVICE` 或 `DEVICE`，支持取值：
    - "cuda"：NVIDIA GPU
    - "cpu"：CPU
    - "0"/"1"/"2"/"cuda:0" 等将归一化为 "cuda"
    返回值为空字符串表示未在环境中指定。
    """
    dv = os.environ.get("YOLO_DEVICE") or os.environ.get("DEVICE") or ""
    dv = str(dv).strip().lower()
    if dv in ("cuda", "cpu"):
        return dv
    if dv in ("0", "1", "2", "cuda:0", "cuda:1", "cuda:2"):
        return "cuda"
    return ""

def _resolve_device(device_arg):
    """选择推理设备。
    优先级：
    1.- 显式传入 `device_arg`(cuda，cpu)
    2.- 环境变量 ``DEVICE`
    3.-自动检测GPU>CPU
    参数：
    - device_arg：用户显式传入的设备（"cpu"/"cuda"/None）。
    逻辑：
    - 若显式传入则直接使用；否则读取环境变量；
    - 若 CUDA 可用则用 "cuda"；否则回退到 "cpu"。
    """
    if device_arg:
        return device_arg
    dv = _get_env_device()
    if dv:
        return dv
    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"

def _load_model(model, weights):
    """加载或复用 YOLO 模型。

    参数：
    - model：已加载模型实例；如提供则直接复用。
    - weights：Ultralytics 权重路径或型号字符串（如 "yolov8x.pt"）。
    返回：YOLO 模型实例。
    """
    return model or YOLO(weights)


def _run_predict(m, image, device, imgsz, conf, 
                 save, save_txt, save_conf, save_crop, half, batch, augment,classes=None):
    """执行推理并返回结果列表。"""
    return m.predict(
        source=image,
        device=device,
        imgsz=imgsz,
        conf=conf,
        save=save,
        save_txt=save_txt,
        save_conf=save_conf,
        save_crop=save_crop,
        half=half,
        batch=batch,
        augment=augment,
        classes=classes,
        verbose=False,
    )


def _extract_paths_from_result(r):
    """从 Ultralytics 结果对象中提取常用路径。"""
    src_path = r.path if isinstance(r.path, str) else str(r.path)
    save_dir = str(getattr(r, "save_dir", ""))
    base = os.path.basename(src_path) if src_path else ""
    out_img = os.path.join(save_dir, base) if save_dir and base else ""
    out_txt = os.path.join(save_dir, "labels", f"{os.path.splitext(base)[0]}.txt") if save_dir and base else ""
    return src_path, save_dir, base, out_img, out_txt


def _save_crops_from_boxes(r, save_dir, base, visualize_prefix):
    """根据检测框裁剪人物并可视化标注。

    输出：
    - person_crops：按检测框裁剪保存的小图路径列表。
    - visualized_path：在原图上绘制框与序号的可视化图路径（可能为空）。
    同时在 `crops_person_boxes` 目录写入 `crop_metadata.json`。
    """
    person_crops = []
    visualized_path = ""
    try:
        img = r.orig_img
        h, w = img.shape[:2]
        crop_dir = os.path.join(save_dir, "crops_person_boxes")
        os.makedirs(crop_dir, exist_ok=True)

        crop_metadata = []
        for i in range(len(r.boxes)):
            x1, y1, x2, y2 = map(int, r.boxes.xyxy[i].tolist())
            x1 = max(0, x1); y1 = max(0, y1); x2 = min(w - 1, x2); y2 = min(h - 1, y2)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            out_crop = os.path.join(crop_dir, f"{os.path.splitext(base)[0]}_{i}.jpg")
            cv2.imwrite(out_crop, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            person_crops.append(out_crop)
            crop_metadata.append({
                "crop_path": out_crop,
                "original_img_path": r.path if isinstance(r.path, str) else str(r.path),
                "bbox": [x1, y1, x2, y2]
            })

        # 写入裁剪元信息并生成可视化图
        if crop_metadata:
            metadata_path = os.path.join(crop_dir, "crop_metadata.json")
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(crop_metadata, f, indent=2)
            visualized_img = img.copy()
            for meta in crop_metadata:
                x1, y1, x2, y2 = meta["bbox"]
                crop_basename = os.path.basename(meta["crop_path"])
                crop_name_without_ext = os.path.splitext(crop_basename)[0]
                cv2.rectangle(visualized_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    visualized_img,
                    crop_name_without_ext,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )
            stem = os.path.splitext(base)[0]
            visualized_filename = f"{visualize_prefix}{stem}.jpg"
            visualized_path = os.path.join(save_dir, visualized_filename)
            cv2.imwrite(visualized_path, visualized_img)
    except Exception:
        pass
    return person_crops, visualized_path


def _collect_label_crops(label_src):
    """读取 YOLO 标签文件，按标注框裁剪并保存人物小图。"""
    label_crops = []
    img_dir = os.path.dirname(os.path.dirname(label_src))
    stem = os.path.splitext(os.path.basename(label_src))[0]
    candidates = [os.path.join(img_dir, stem + ext) for ext in (".jpg", ".png", ".jpeg")]
    img_path2 = ""
    for c in candidates:
        if os.path.exists(c):
            img_path2 = c
            break
    if not img_path2:
        return label_crops

    img2 = cv2.imread(img_path2)
    h2, w2 = img2.shape[:2]
    out_dir2 = os.path.join(img_dir, "crops_person_labels")
    os.makedirs(out_dir2, exist_ok=True)
    label_crop_metadata = []
    with open(label_src, "r", encoding="utf-8") as f:
        k = 0
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            cls_id = int(float(parts[0]))
            cx = float(parts[1]) * w2
            cy = float(parts[2]) * h2
            bw = float(parts[3]) * w2
            bh = float(parts[4]) * h2
            x1 = int(cx - bw / 2)
            y1 = int(cy - bh / 2)
            x2 = int(cx + bw / 2)
            y2 = int(cy + bh / 2)
            x1 = max(0, x1); y1 = max(0, y1); x2 = min(w2 - 1, x2); y2 = min(h2 - 1, y2)
            crop2 = img2[y1:y2, x1:x2]
            if crop2.size == 0:
                continue
            out2 = os.path.join(out_dir2, f"{stem}_{k}.jpg")
            cv2.imwrite(out2, crop2)
            label_crops.append(out2)
            label_crop_metadata.append({
                "crop_path": out2,
                "original_img_path": img_path2,
                "bbox": [x1, y1, x2, y2]
            })
            k += 1
    if label_crop_metadata:
        label_metadata_path = os.path.join(out_dir2, "label_crop_metadata.json")
        with open(label_metadata_path, "w", encoding="utf-8") as f:
            json.dump(label_crop_metadata, f, indent=2)
    return label_crops


def _parse_label_to_records(label_src):
    """将 YOLO 标签文件解析为 JSON 记录（归一化矩阵）。"""
    json_records = []
    lines = []
    if label_src and os.path.exists(label_src):
        with open(label_src, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
    for i, ln in enumerate(lines):
        parts = ln.split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx = float(parts[1])
        cy = float(parts[2])
        bw = float(parts[3])
        bh = float(parts[4])
        conf = float(parts[5]) if len(parts) >= 6 else 0.0
        json_records.append({
            "id": i + 1,
            "type": cls_id,
            "confidence": conf,
            "matrix": [
                round(cx, 6),
                round(cy, 6),
                round(bw, 6),
                round(bh, 6)
            ]
        })
    return json_records


def _collect_detection_stats(m, r):
    """收集类别名、类别 id、置信度与框数量。"""
    try:
        names = getattr(m.model, "names", {})
    except Exception:
        names = {}
    detected_boxes = len(getattr(r, "boxes", []))
    classes_out = []
    confs_out = []
    if detected_boxes:
        for i in range(detected_boxes):
            classes_out.append(int(r.boxes.cls[i].item()))
            confs_out.append(float(r.boxes.conf[i].item()))
    return names, classes_out, confs_out, detected_boxes


def detect_single(image,
                  model=None,
                  weights="/data/ComfyUI/marmot/docs/yolov8/yolov5x6u.pt",
                  device="cuda",
                  imgsz=640,
                  conf=0.3,
                  save=True,
                  save_txt=True,
                  save_conf=True,
                  save_crop=True,
                  half=False,
                  batch=4,
                  augment=False,
                  visualize_prefix="v_",
                  img_index=None,
                  classes=None):
    """单图检测与裁剪主流程。

    参数说明：
    - image：输入图片路径或内存图像（`numpy.ndarray`）。
    - model：可选，已初始化的 `YOLO` 模型实例，传入可复用。
    - weights：当 `model is None` 时使用的权重路径/型号。
    - device：设备选择（`"cpu"`/`"cuda"`/`"npu"`），`None` 时自动探测。
    - imgsz：输入尺寸（整数或列表），影响推理速度与精度。
    - conf：置信度阈值，过滤低置信度框。
    - classes：仅保留的类别 id 列表，默认 `[0]`（COCO 的 `person`）。
    - save：是否保存渲染后的检测图像到 `runs/detect/predict*`。
    - save_txt：是否保存 YOLO 标签到 `labels/` 子目录。
    - save_conf：是否在标签行末写入置信度。
    - save_crop：是否由 Ultralytics 自动保存 `crops/` 小图。
    - half：半精度推理，减少显存占用（部分后端有效）。
    - batch：批大小（对列表输入有效）。
    - augment：推理时应用数据增强（更慢）。
    - visualize_prefix：可视化文件名前缀，例如 `v_`。
    - img_index：用于 `crops_json` 输出目录的索引（可选）。

    返回：包含输入路径、保存目录、裁剪结果与统计信息的字典。
    """
    start_time = time.time()
    m = _load_model(model, weights)
    resolved_device = _resolve_device(device)
    results = _run_predict(
        m, image, resolved_device, imgsz, conf, 
        save, save_txt, save_conf, save_crop, half, batch, augment,classes=classes)
    r = results[0]
    src_path, save_dir, base, out_img, out_txt = _extract_paths_from_result(r)

    # 按检测框裁剪与可视化
    person_crops, visualized_path = _save_crops_from_boxes(r, save_dir, base, visualize_prefix)

    # 从标签文件（若存在）生成额外裁剪与 JSON 记录
    manual_label_txt = ""
    label_src = manual_label_txt or out_txt
    label_crops = []
    try:
        if label_src and os.path.exists(label_src):
            label_crops = _collect_label_crops(label_src)
    except Exception:
        label_crops = []

    json_records = []
    try:
        json_records = _parse_label_to_records(label_src)
    except Exception:
        json_records = []

    _write_json_records(save_dir, out_img, json_records)

    img0 = r.orig_img
    json_crops, json_crop_jsons = _crops_from_json_records(img0, json_records, save_dir, base, img_index)

    names, classes_out, confs_out, detected_boxes = _collect_detection_stats(m, r)

    end_time = time.time()
    inference_time = end_time - start_time
    print(f"Inference time: {inference_time:.4f} seconds")

    return {
        "input": src_path,
        "save_dir": save_dir,
        "out_img": out_img,
        "out_txt": out_txt,
        "person_crops": person_crops,
        "visualized_path": visualized_path,
        "label_crops": label_crops,
        "json_crops": json_crops,
        "json_crop_jsons": json_crop_jsons,
        "detected_boxes": detected_boxes,
        "classes": classes_out,
        "confs": confs_out,
        "names": names,
        "inference_time": inference_time,
    }

def _write_json_records(save_dir, out_img, json_records):
    """写出与图片同名的 JSON 标注文件。"""
    try:
        base_for_json = os.path.basename(out_img) if out_img else ""
        stem_for_json = os.path.splitext(base_for_json)[0] if base_for_json else ""
        if save_dir and stem_for_json:
            json_path = os.path.join(save_dir, f"{stem_for_json}.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(json_records, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def _crops_from_json_records(img0, json_records, save_dir, base, img_index):
    """按 JSON 记录裁剪并为每条记录单独写出一个 JSON 文件。"""
    json_crops = []
    json_crop_jsons = []
    try:
        if img0 is not None and json_records:
            h0, w0 = img0.shape[:2]
            folder_index = None
            if img_index is not None:
                try:
                    folder_index = int(img_index)
                except Exception:
                    folder_index = None
            if folder_index is None:
                stem = os.path.splitext(base)[0] if base else ""
                try:
                    folder_index = int(stem.split("_")[0]) if stem else None
                except Exception:
                    folder_index = None
            dir_name = str(folder_index) if folder_index is not None else (os.path.splitext(base)[0] if base else "")
            out_dir_json = os.path.join(save_dir, "crops_json", dir_name)
            os.makedirs(out_dir_json, exist_ok=True)
            for rec in json_records:
                try:
                    matrix_vals = rec.get("matrix", [])
                    if len(matrix_vals) < 4:
                        continue
                    cx = float(matrix_vals[0])
                    cy = float(matrix_vals[1])
                    bw = float(matrix_vals[2])
                    bh = float(matrix_vals[3])
                    x1 = int(cx * w0 - (bw * w0) / 2)
                    y1 = int(cy * h0 - (bh * h0) / 2)
                    x2 = int(cx * w0 + (bw * w0) / 2)
                    y2 = int(cy * h0 + (bh * h0) / 2)
                    x1 = max(0, x1); y1 = max(0, y1); x2 = min(w0 - 1, x2); y2 = min(h0 - 1, y2)
                    crop0 = img0[y1:y2, x1:x2]
                    if crop0.size == 0:
                        continue
                    rid_val = rec.get("id", 0)
                    rid = int(rid_val) if isinstance(rid_val, (int, float, str)) and str(rid_val).isdigit() else rid_val
                    rid_str = str(rid) if rid is not None else "0"
                    outp = os.path.join(out_dir_json, f"{rid_str}.jpg")
                    cv2.imwrite(outp, crop0)
                    json_crops.append(outp)
                    outj = os.path.join(out_dir_json, f"{rid_str}.json")
                    with open(outj, "w", encoding="utf-8") as jf:
                        json.dump([rec], jf, ensure_ascii=False, indent=2)
                    json_crop_jsons.append(outj)
                except Exception:
                    continue
    except Exception:
        pass
    return json_crops, json_crop_jsons


if __name__ == "__main__":
    overall_start_time = time.time()
    print(f"torch={torch.__version__}, cuda={torch.cuda.is_available()}")
    images = [
    "/data/ComfyUI/marmot/docs/yolov8/test/test9.png",
    "/data/ComfyUI/marmot/docs/yolov8/test/test10.png",]
    device0 = _resolve_device(None)
    res = detect_single(images, weights="/data/ComfyUI/marmot/docs/yolov8/yolov5x6u.pt", device=device0, imgsz=640, conf=0.3)
    overall_end_time = time.time()
    overall_inference_time = overall_end_time - overall_start_time
    print(json.dumps({
        "input": res.get("input"),
        "save_dir": res.get("save_dir"),
        "out_img": res.get("out_img"),
        "out_txt": res.get("out_txt"),
        "detected_boxes": res.get("detected_boxes"),
        "inference_time": res.get("inference_time"),
        "overall_inference_time": overall_inference_time,
    }, ensure_ascii=False, indent=2))