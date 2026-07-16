import cv2
import numpy as np
from video_image import VideoFrameExtractor
from detect_single import detect_single
import os
import json

class OptimizedVideoFrameExtractor(VideoFrameExtractor):
    """优化版视频帧提取器：先用背景建模做帧差异过滤，再结合采样策略与 I 帧优先保存。
    目标是在不丢失关键信息的前提下显著减少检测次数与 IO 开销。"""
    def __init__(self, video_path, output_dir, model_weights, 
                 background_mode='previous',
                 diff_threshold=0.02,
                 background_update_rate=0.1,
                 pixel_threshold=25,
                 blur_kernel_size=5,
                 blur_sigma=0,
                 morph_kernel_size=3):
        """初始化提取器及背景建模参数
        参数：
        - video_path：视频路径
        - output_dir：输出目录
        - model_weights：YOLO 权重文件路径
        - background_mode：背景模式，'previous'（前一帧）或 'median'（前 N 帧中值）
        - diff_threshold：(阈值判断是否为动态)帧差异占比阈值，超过视为动态（0.003–0.02 建议）(目前的0.02对于人物出现捕捉刚好_值越小触发更多)
        - background_update_rate：静态段落下背景缓慢更新的权重（0.01–0.1 建议）(值越小，适用于绝对的光照实验/光照变化频繁0.1-0.2，光照稳定0.01-0.05)
        - pixel_threshold：像素差的二值化阈值（8–32 常用）(当前帧与背景的绝对差，进行二值化)(取值范围(0~255)值越小，屏幕反光_热噪声都会触发，目前25适用于有稳定摄像头)
        - blur_kernel_size：高斯模糊核大小（0/1 关闭；正奇数 >=3）(值越大(7)，可能会抹掉边缘小目标/推荐值5.平衡去噪，与细节保留)
        - blur_sigma：高斯模糊 sigma（0 自动；>0 指定强度）(无需手动改，推荐值0)
        - morph_kernel_size：形态学开运算核大小（0/1 关闭；奇数 >=3）(推荐值3可去除1~2像素的噪点，5+强去噪，导致漏判)"""
        super().__init__(video_path, output_dir, model_weights)
        
        # 帧差异参数
        self.background_mode = background_mode
        self.diff_threshold = diff_threshold  # 0.005表示0.5%的像素变化即视为动态
        self.background_update_rate = background_update_rate  # 背景更新权重
        
        # 背景模型相关变量
        self.background = None  # 背景帧（灰度图）
        self.prev_frame_gray = None  # 前一帧灰度图（用于previous模式）
        self.initial_background_frames = []  # 初始背景帧集合（用于median模式）
        self.initial_frame_count = 30  # 初始背景采样帧数
        self.saved_index = 0
        self.last_dynamic_flag = 0
        self.in_static_segment = False
        self.pixel_threshold = int(pixel_threshold)
        self.blur_kernel_size = int(blur_kernel_size)
        self.blur_sigma = int(blur_sigma)
        self.morph_kernel_size = int(morph_kernel_size)

    def _preprocess_frame(self, frame):
        """帧预处理：转灰度并可选高斯模糊降噪
        使用 `blur_kernel_size` 与 `blur_sigma` 控制模糊强度，降低噪点与光照抖动。
        返回灰度或模糊后的灰度图（uint8）。"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        k = self.blur_kernel_size if self.blur_kernel_size and self.blur_kernel_size > 1 else 0
        if k:
            if k % 2 == 0:
                k += 1
            return cv2.GaussianBlur(gray, (k, k), self.blur_sigma)
        return gray

    def _init_background_model(self, frame):
        """初始化背景模型
        - 'median'：累积 `initial_frame_count` 帧灰度图，逐像素取中值作为初始背景。
        - 'previous'：以当前预处理帧作为背景。"""
        gray = self._preprocess_frame(frame)
        if self.background_mode == 'median':
            # 收集初始帧用于计算中值背景
            self.initial_background_frames.append(gray)
            if len(self.initial_background_frames) >= self.initial_frame_count:
                # 取前N帧的中值作为初始背景
                self.background = np.median(self.initial_background_frames, axis=0).astype(np.uint8)
                print("中值背景模型初始化完成")
        else:  # previous模式
            self.background = gray
            print("前一帧对比模式初始化完成")

    def _update_background(self, frame_gray):
        """更新背景模型（静态段落下缓慢跟随环境变化）
        通过加权平均将 `frame_gray` 融入背景，权重由 `background_update_rate` 控制。"""
        if self.background is None:
            self.background = frame_gray
            return
        # 加权平均更新背景（静态场景下适应缓慢光线变化）
        self.background = cv2.addWeighted(
            self.background, 1 - self.background_update_rate,
            frame_gray, self.background_update_rate, 0
        ).astype(np.uint8)

    def _calculate_frame_diff(self, frame):
        """计算当前帧与背景的差异占比
        步骤：预处理→绝对差→二值化（`pixel_threshold`）→可选形态学开运算（`morph_kernel_size`）→
        统计非零像素比值作为动态程度。`previous` 模式下会用当前帧更新背景。"""
        frame_gray = self._preprocess_frame(frame)
        if self.background is None:
            self._init_background_model(frame)
            return 0.0  # 初始帧无差异
        
        # 计算绝对差
        diff = cv2.absdiff(frame_gray, self.background)
        # 二值化
        _, diff_mask = cv2.threshold(diff, self.pixel_threshold, 255, cv2.THRESH_BINARY)
        mk = self.morph_kernel_size if self.morph_kernel_size and self.morph_kernel_size > 1 else 0
        if mk:
            if mk % 2 == 0:
                mk += 1
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (mk, mk))
            diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        # 计算非零像素占比（动态程度）
        total_pixels = diff_mask.size
        non_zero_ratio = cv2.countNonZero(diff_mask) / total_pixels
        
        # previous模式下更新前一帧
        if self.background_mode == 'previous':
            self.background = frame_gray
        
        return non_zero_ratio

    def is_dynamic_frame(self, frame):
        """判断是否为动态帧
        返回：(is_dynamic, diff_ratio)，其中 `diff_ratio` 为动态占比。
        在 'median' 模式下，如果判为静态，会缓慢更新背景以适应环境变化。"""
        diff_ratio = self._calculate_frame_diff(frame)
        is_dynamic = diff_ratio > self.diff_threshold
        
        # 静态帧时更新背景（仅median模式）
        if not is_dynamic and self.background_mode == 'median':
            self._update_background(self._preprocess_frame(frame))
        
        return is_dynamic, diff_ratio

    def process_video(self):
        """主流程：先过滤静态帧，再按采样与 I 帧策略保存
        - 基于 `base_interval`/`sensitive_interval` 计算步长；
        - 对动态帧：I 帧优先保存；必要时做人物检测开启敏感采样窗口；
        - 对静态帧：首次进入静态段落保存一次，其后按基础步长跳过。"""
        if not self.cap:
            self.get_video_info()
        
        fps = self.video_info['fps']
        frame_count = self.video_info['frame_count']
        i_frames = self.video_info['i_frames']
        
        base_frame_interval = int(fps * self.base_interval)
        sensitive_frame_interval = int(fps * self.sensitive_interval)
        
        current_frame = 0
        person_active = False
        person_end_frame = 0
        
        while current_frame < frame_count:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            ret, frame = self.cap.read()
            if not ret:
                break
            
            timestamp = current_frame / fps
            save_frame = False
            is_person_frame = False
            
            is_dynamic, diff_ratio = self.is_dynamic_frame(frame)
            self.last_dynamic_flag = 1 if is_dynamic else 0

            if not is_dynamic:
                if not self.in_static_segment:
                    save_frame = True
                    is_person_frame = False
                    self.in_static_segment = True
                else:
                    next_frame = current_frame + base_frame_interval
                    current_frame = min(next_frame, frame_count - 1)
                    continue
            else:
                self.in_static_segment = False
                if current_frame in i_frames:
                    save_frame = True
                    if person_active:
                        is_person_frame = True
                has_person = False
                if not save_frame:
                    has_person = self.detect_persons(frame)
                    if has_person:
                        person_active = True
                        person_end_frame = current_frame + int(fps * self.person_duration)
                if not save_frame:
                    frame_interval = sensitive_frame_interval if person_active else base_frame_interval
                    if (current_frame - self.last_saved_frame) >= frame_interval:
                        save_frame = True
                        is_person_frame = person_active
            
            # 保存帧
            if save_frame:
                self.save_frame(frame, current_frame, timestamp, is_person_frame)
                self.last_saved_frame = current_frame
    
            # 更新人物活动状态
            if person_active and current_frame >= person_end_frame:
                person_active = False
            
            # 计算下一帧
            next_frame = current_frame + (sensitive_frame_interval if person_active else base_frame_interval)
            current_frame = min(next_frame, frame_count - 1)
        
        self.cap.release()
        # 保存结果（复用父类逻辑）
        info_path = os.path.join(self.output_dir, "optimized_extraction_info.json")
        with open(info_path, "w", encoding="utf-8") as f:
            params = {
                "base_interval": self.base_interval,
                "sensitive_interval": self.sensitive_interval,
                "person_duration": self.person_duration,
                "background_mode": self.background_mode,
                "diff_threshold": self.diff_threshold,
                "background_update_rate": self.background_update_rate,
                "initial_frame_count": self.initial_frame_count,
                "device": self.device,
            }
            json.dump({
                "video_info": self.video_info,
                "extracted_frames": self.extracted_frames,
                "parameters": params,
            }, f, indent=2)
        
        print(f"优化后处理完成，共提取 {len(self.extracted_frames)} 帧")
        return self.extracted_frames

    def save_frame(self, frame, frame_num, timestamp, is_person_frame=False):
        """保存当前帧到磁盘并记录元信息
        - 文件命名含序号、动态标志与毫秒时间戳；
        - 根据 `is_person_frame` 分别写入 basic/person 目录；
        - 可选调用 `detect_single` 生成可视化与裁剪等结果并附加到记录。"""
        idx = self.saved_index + 1
        self.saved_index = idx
        ms = int(round(timestamp * 1000))
        dynamic_flag = self.last_dynamic_flag
        frame_name = f"{idx}_{dynamic_flag}_{ms}_0.jpg"
        save_dir = self.person_frames_dir if is_person_frame else self.basic_frames_dir
        save_path = os.path.join(save_dir, frame_name)
        cv2.imwrite(save_path, frame)
        self.extracted_frames.append({
            "frame_num": frame_num,
            "timestamp": timestamp,
            "save_path": save_path,
            "is_person_frame": is_person_frame,
            "is_i_frame": frame_num in self.video_info['i_frames'],
            "dynamic_flag": dynamic_flag,
        })
        print(f"保存帧: {save_path} (时间: {timestamp:.2f}s, 帧数: {frame_num})")
        if getattr(self, "use_detect_single", True):
            try:
                det = detect_single(
                    save_path,
                    model=self.model,
                    device=self.device,
                    imgsz=640,
                    conf=0.3,
                    classes=None,
                    save=True,
                    save_txt=True,
                    save_conf=True,
                    save_crop=True,
                    visualize_prefix="visualized_",
                    img_index=idx,
                )
                self.extracted_frames[-1]["detect"] = {
                    "boxes": det.get("detected_boxes"),
                    "save_dir": det.get("save_dir"),
                    "out_img": det.get("out_img"),
                    "out_txt": det.get("out_txt"),
                    "person_crops": det.get("person_crops"),
                    "json_crops": det.get("json_crops"),
                    "json_crop_jsons": det.get("json_crop_jsons"),
                }
            except Exception:
                pass
        return save_path


if __name__ == "__main__":
    # 示例用法
    video_path = "/data/yolov8/t01.mp4"
    output_dir = "/data/yolov8/runs/detect/predict50"
    model_weights = "/data/yolov8/yolov8x.pt"
    
    # 初始化优化提取器（使用前一帧对比模式）
    extractor = OptimizedVideoFrameExtractor(
        video_path, 
        output_dir, 
        model_weights,
        background_mode='previous',
        diff_threshold=0.02
    )
    extractor.get_video_info()
    extractor.process_video()