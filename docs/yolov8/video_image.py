import cv2
import os
import json
import time
from ultralytics import YOLO
import torch
import sys

sys.path.append(os.path.dirname(__file__))
from detect_single import detect_single

class VideoFrameExtractor:
    """视频帧提取器（基础版）
    作用：
    - 打开视频流，获取基本信息与 I 帧位置
    - 使用 Ultralytics YOLO 进行目标检测（默认检测所有类别）
    - 依据基础/敏感采样策略保存图片并记录元数据
    - 可选调用单图检测 `detect_single` 做裁剪与可视化
    关键参数：
    - base_interval：基础采样间隔（秒）
    - sensitive_interval：人物活动期间的敏感采样间隔（秒）
    - person_duration：检测到人物后维持敏感采样的持续时长（秒）
    - output_dir：输出根目录（包含 basic_frames/ 与 person_frames/）
    - model_weights：YOLO 权重路径
    - use_detect_single：保存帧后是否对该帧进行单图检测与裁剪
    - device：推理设备（尝试兼容昇腾 NPU；当前实现以 CUDA 优先）
    """
    def __init__(self, video_path, output_dir="/data/yolov8/predict50", model_weights="/data/yolov8/yolov8x.pt", use_detect_single=True):
        """初始化提取器
        参数：
        - video_path：输入视频路径
        - output_dir：输出根目录；内部创建 `basic_frames/` 与 `person_frames/` 子目录
        - model_weights：Ultralytics YOLO 权重文件路径
        - use_detect_single：是否在保存帧后调用 `detect_single` 生成裁剪/可视化结果
        成员变量：
        - model：YOLO 模型实例
        - device：推理设备（尝试导入 `torch_npu` 以兼容环境；CUDA 可用则优先，否则使用 CPU）
        - base_interval/sensitive_interval/person_duration：采样策略参数（单位：秒）
        - video_info：视频元信息（fps、frame_count、resolution、i_frames 等）
        - cap：OpenCV 视频句柄
        - extracted_frames：保存的帧记录列表
        - basic_frames_dir/person_frames_dir：保存路径
        - last_saved_frame：最近一次保存的帧号（避免过密保存）
        - saved_index：用于命名与记录的递增序号
        """
        self.video_path = video_path
        self.output_dir = output_dir
        self.model = YOLO(model_weights)
        try:
            import torch_npu
            if torch.cuda.is_available():
                self.device = 'cuda'
            else:
                self.device = 'cpu'
        except Exception:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"使用设备: {self.device}")
        self.use_detect_single = use_detect_single
        
        # 创建输出目录/home/eason/workspace/yolov8/yolov8n.pt
        os.makedirs(self.output_dir, exist_ok=True)
        self.basic_frames_dir = os.path.join(self.output_dir, "basic_frames/t01")
        self.person_frames_dir = os.path.join(self.output_dir, "person_frames/t01")
        os.makedirs(self.basic_frames_dir, exist_ok=True)
        os.makedirs(self.person_frames_dir, exist_ok=True)
        
        # 采样参数
        self.base_interval = 1.0  # 基础采样间隔(秒)
        self.sensitive_interval = 0.5  # 敏感场景采样间隔(秒)
        self.person_duration = 5  # 检测到人物后持续采样时长(秒)
        
        # 视频信息
        self.video_info = {}
        self.cap = None
        self.frame_count = 0
        self.person_detected = False
        self.person_start_time = 0
        self.last_saved_frame = -1
        
        # 结果记录
        self.extracted_frames = []
        self.saved_index = 0
    
    
    def get_video_info(self):
        """打开视频并采集基本信息
        返回：
        - dict：包含 fps、frame_count、duration、width、height、resolution、i_frames
        说明：
        - `i_frames` 通过 `get_i_frames` 使用 ffprobe 解析得到
        - 若无法打开视频则抛出异常
        """
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise ValueError(f"无法打开视频文件: {self.video_path}")
        
        # 获取视频属性
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        self.video_info = {
            "fps": fps,
            "frame_count": frame_count,
            "duration": duration,
            "width": width,
            "height": height,
            "resolution": f"{width}x{height}",
            "i_frames": self.get_i_frames()  # 获取I帧位置
        }
        
        print(f"视频信息:")
        print(f"  帧率(FPS): {fps:.2f}")
        print(f"  总帧数: {frame_count}")
        print(f"  总时长: {duration:.2f}秒")
        print(f"  分辨率: {width}x{height}")
        print(f"  检测到I帧数量: {len(self.video_info['i_frames'])}")
        
        return self.video_info


    def get_i_frames(self):
        """解析视频中的 I 帧位置（帧号）
        实现要点：
        - 调用 ffprobe 输出每帧的时间戳与帧类型
        - 仅保留类型为 'I' 的帧，将时间戳乘以 fps 转换为帧号
        - 对结果去重并排序；异常时打印错误并回退到常规采样
        返回：
        - list[int]：I 帧的帧号列表
        """
        import subprocess
        import re
        
        i_frames = []
        try:
            # 命令保持和你验证的一致（pict_type,pkt_pts_time），因为你的输出是 时间戳,I
            # 注意：你的ffprobe输出是「时间戳在前，帧类型在后」，和命令参数顺序无关，解析时对应即可
            cmd = [
                'ffprobe',
                '-v', 'error',
                '-select_streams', 'v:0',
                '-show_entries', 'frame=pict_type,pkt_pts_time',  # 保持和你验证的命令一致
                '-of', 'csv=p=0',
                self.video_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            output = result.stdout
            
            # 解析输出，重点处理空行和异常字段
            for line in output.splitlines():
                # 步骤1：去除行首尾空格，跳过空行（关键！你的输出里有空行）
                line_stripped = line.strip()
                if not line_stripped:
                    continue
                
                # 步骤2：拆分字段，只保留有2个字段的行
                parts = line_stripped.split(',')
                if len(parts) != 2:
                    continue  # 跳过格式异常的行
                
                # 步骤3：明确字段对应关系（你的输出是：parts[0]=时间戳，parts[1]=帧类型）
                frame_time_str = parts[0]
                frame_type = parts[1]
                
                # 步骤4：安全转换时间戳为浮点数，避免转换失败
                try:
                    frame_time = float(frame_time_str)
                except ValueError:
                    continue  # 跳过时间戳无法转数字的行
                
                # 步骤5：只收集I帧的帧数
                if frame_type == 'I':
                    # 兜底帧率（避免fps为0/None）
                    fps = self.video_info.get('fps', 25)
                    fps = fps if fps > 0 else 25
                    frame_num = int(frame_time * fps)
                    i_frames.append(frame_num)
            
        except Exception as e:
            print(f"获取I帧时出错: {e}")
            print("将使用常规帧采样")
        
        # 去重（避免重复的I帧）
        i_frames = list(set(i_frames))
        i_frames.sort()  # 按帧数升序排列
        return i_frames


    def detect_persons(self, frame):
        """运行 YOLO 推理以判断当前帧是否存在目标
        参数：
        - frame：OpenCV BGR 帧
        返回：
        - bool：是否检测到至少一个目标框
        说明：
        - 默认 `classes=None` 表示检测所有类别；如只检测人可设为 `[0]`
        """
        results = self.model.predict(
            source=frame,
            device=self.device,
            imgsz=640,
            conf=0.3,
            # classes=[0],仅检测人
            classes=None,
            verbose=False
        )
        
        return len(results[0].boxes) > 0
    
    def save_frame(self, frame, frame_num, timestamp, is_person_frame=False):
        """保存当前帧到磁盘并记录元信息
        参数：
        - frame：BGR 图像（OpenCV）
        - frame_num：帧号
        - timestamp：时间（秒）
        - is_person_frame：是否属于人物活跃窗口（决定保存子目录）
        行为：
        - 文件名采用当前秒 `sec`，按 `is_person_frame` 保存到不同子目录
        - 在 `extracted_frames` 追加记录；包含是否为 I 帧
        - 若启用 `use_detect_single`，调用单图检测并把输出与裁剪信息附加到记录
        返回：
        - str：图片保存路径
        """
        # 构造文件名
        sec = int(timestamp) % 60
        frame_name = f"{sec:02d}.jpg"
        
        # 选择保存目录
        save_dir = self.person_frames_dir if is_person_frame else self.basic_frames_dir
        save_path = os.path.join(save_dir, frame_name)
        
        # 保存帧
        cv2.imwrite(save_path, frame)
        
        # 记录信息
        self.extracted_frames.append({
            "frame_num": frame_num,
            "timestamp": timestamp,
            "save_path": save_path,
            "is_person_frame": is_person_frame,
            "is_i_frame": frame_num in self.video_info['i_frames']
        })
        
        print(f"保存帧: {save_path} (时间: {timestamp:.2f}s, 帧数: {frame_num})")
        if self.use_detect_single:
            try:
                idx = self.saved_index + 1
                self.saved_index = idx
                det = detect_single(
                    save_path,
                    model=self.model,
                    device=self.device,
                    imgsz=640,
                    conf=0.3,
                    # classes=0,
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
    
    def process_video(self):
        """主流程：按采样策略遍历视频并保存帧
        逻辑：
        - 读取视频信息与 I 帧列表
        - 每帧运行人物检测，命中后进入人物活动窗口（维持 `person_duration` 秒），窗口期间使用敏感间隔
        - 总是优先保存 I 帧；其他情况下依据最近一次保存帧与间隔判定是否保存
        - 保存后更新 `last_saved_frame`；按当前场景（活动/非活动）推进到下一帧位置
        - 结束后释放视频句柄并写出 `extraction_info.json`
        返回：
        - list[dict]：所有已保存帧的记录
        """
        if not self.cap:
            self.get_video_info()
        
        fps = self.video_info['fps']
        frame_count = self.video_info['frame_count']
        i_frames = self.video_info['i_frames']
        
        # 计算基础采样间隔（帧数）
        base_frame_interval = int(fps * self.base_interval)
        sensitive_frame_interval = int(fps * self.sensitive_interval)
        
        current_frame = 0
        person_active = False  # 人物活跃标志
        person_end_frame = 0   # 人物活动结束帧数
        
        while current_frame < frame_count:
            # 设置当前帧位置
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            ret, frame = self.cap.read()
            
            if not ret:
                break
            
            # 计算当前时间戳
            timestamp = current_frame / fps
            
            # 检测人物
            has_person = self.detect_persons(frame)
            
            # 更新人物活动状态
            if has_person:
                person_active = True
                person_end_frame = current_frame + int(fps * self.person_duration)
            
            # 检查是否需要保存当前帧
            save_frame = False
            is_person_frame = False
            
            # 优先保存I帧
            if current_frame in i_frames:
                save_frame = True
                # 如果I帧在人物活动期间，标记为人物帧
                if person_active:
                    is_person_frame = True
            
            # 根据采样策略决定是否保存帧
            if not save_frame:
                # 确定当前采样间隔
                if person_active:
                    frame_interval = sensitive_frame_interval
                    is_person_frame = True
                else:
                    frame_interval = base_frame_interval
                
                # 检查是否达到采样间隔
                if (current_frame - self.last_saved_frame) >= frame_interval:
                    save_frame = True
            
            # 保存帧
            if save_frame:
                self.save_frame(frame, current_frame, timestamp, is_person_frame)
                self.last_saved_frame = current_frame
            
            # 更新人物活动状态（如果已超过人物活动结束帧）
            if person_active and current_frame >= person_end_frame:
                person_active = False
            
            # 计算下一帧位置
            if person_active:
                # 人物活跃时使用敏感间隔
                next_frame = current_frame + sensitive_frame_interval
            else:
                # 否则使用基础间隔
                next_frame = current_frame + base_frame_interval
            
            # 确保下一帧不超过总帧数
            current_frame = min(next_frame, frame_count - 1)
        
        # 释放资源
        self.cap.release()
        
        # 保存提取结果信息
        info_path = os.path.join(self.output_dir, "extraction_info.json")
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump({
                "video_info": self.video_info,
                "extracted_frames": self.extracted_frames,
                "parameters": {
                    "base_interval": self.base_interval,
                    "sensitive_interval": self.sensitive_interval,
                    "person_duration": self.person_duration
                }
            }, f, indent=2)
        
        print(f"视频处理完成，共提取 {len(self.extracted_frames)} 帧")
        print(f"结果信息保存至: {info_path}")
        return self.extracted_frames

if __name__ == "__main__":
    # 示例用法
    video_path = "/data/yolov8/t01.mp4"  # 输入视频路径yolov8  
    output_dir = "/data/yolov8/predict50"  # 输出目录
    CALL_DETECT_SINGLE = True
    extractor = VideoFrameExtractor(video_path, output_dir, use_detect_single=CALL_DETECT_SINGLE)
    extractor.get_video_info()
    extractor.process_video()