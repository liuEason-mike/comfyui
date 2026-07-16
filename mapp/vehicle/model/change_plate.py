"""车牌更换模块。用于在车辆图片中检测并替换车牌区域。"""
import cv2
import numpy as np
from PIL import Image
import glob
import random
import os

class ChangePlate:
    """提供车牌检测与替换能力，支持基于形态学与轮廓分析的定位。
    环境变量:
        OUTPUT_PATH: 作为输入/输出路径前缀
        DEBUG: 设为 '1' 可输出调试信息
    """
    def __init__(self):
        self.debug = os.environ.get('DEBUG', '0') == '1'

    def gray_guss(self, image):
        """灰度 + 高斯模糊"""
        return cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), 0), cv2.COLOR_RGB2GRAY)

    def score_contour(self, w, h, aspect_ratio):
        """对轮廓打分，越接近车牌比例越高"""
        score = 0
        # 长宽比评分，理想约3.2
        score += max(0, 2 - abs(3.2 - aspect_ratio))
        # 尺寸评分
        if 35 <= h <= 70:
            score += 1
        if 120 <= w <= 400:
            score += 1
        return score

    def change_plate(self, src_image: str, plate_image: str, save_path: str, desint=2) -> str:
        """
        在输入车辆图片上替换指定车牌图片。

        参数:
            src_image (str): 原始车辆图片相对路径。
            plate_image (str): 车牌图片相对路径（支持透明背景）。
            save_path (str): 输出图片相对路径。
            desint (int): 替换区域的尺寸微调量。

        返回:
            str: 保存后的完整路径或空字符串。

        说明:
            - 采用 Sobel 边缘、腐蚀/膨胀等形态学操作提取车牌候选区域
            - 通过长宽比与尺寸评分选择最佳轮廓
            - 在 Windows 环境下 `os.chown` 可能无效，保留原逻辑不改动
        """
        try:
            path_prefix = os.environ.get('OUTPUT_PATH', '')
            src_image_path = os.path.join(path_prefix, src_image)
            plate_image_path = os.path.join(path_prefix, plate_image)
            save_path_full = os.path.join(path_prefix, save_path)

            origin_image = np.array(Image.open(src_image_path))

            # 灰度 + Sobel + 二值化
            gray_image = self.gray_guss(origin_image)
            sobel_x = cv2.convertScaleAbs(cv2.Sobel(gray_image, cv2.CV_16S, 1, 0))
            _, binary_image = cv2.threshold(sobel_x, 0, 255, cv2.THRESH_OTSU)

            # 形态学处理
            kernel_x = cv2.getStructuringElement(cv2.MORPH_RECT, (48, 1))
            kernel_y = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 18))
            processed_image = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE,
                                               cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
            processed_image = cv2.dilate(processed_image, kernel_x)
            processed_image = cv2.erode(processed_image, kernel_x)
            processed_image = cv2.erode(processed_image, kernel_y)
            processed_image = cv2.dilate(processed_image, kernel_y)
            processed_image = cv2.medianBlur(processed_image, 1)

            # 查找轮廓
            contours, _ = cv2.findContours(processed_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                print(f"⚠️ 没有找到任何轮廓: {src_image_path}")
                return ""

            # 遍历轮廓，计算分数
            best_score = -1
            best_contour = None
            best_bbox = None
            for i, contour in enumerate(contours):
                x, y, w, h = cv2.boundingRect(contour)
                if y == 0:  # 排除顶部异常
                    continue
                aspect_ratio = w / h
                score = self.score_contour(w, h, aspect_ratio)
                if self.debug:
                    print(f"🔹 轮廓 {i}: 位置=({x},{y}), 尺寸=({w}x{h}), 长宽比={aspect_ratio:.2f}, 得分={score:.2f}")
                # 优先满足基本条件
                if 2.0 < aspect_ratio < 3.5 and h > 35 and w > 120:
                    best_contour = contour
                    best_bbox = (x, y, w, h)
                    break
                # 否则选分数最高的轮廓
                if score > best_score:
                    best_score = score
                    best_contour = contour
                    best_bbox = (x, y, w, h)

            if best_contour is None:
                print(f"⚠️ 找不到合适的轮廓: {src_image_path}")
                return ""

            x, y, w, h = best_bbox
            if self.debug:
                print(f"✅ 选择轮廓: 位置=({x},{y}), 尺寸=({w}x{h})")

            # 读取 plate 图片并 resize
            plate_img = Image.open(plate_image_path).convert('RGBA')
            plate_img = plate_img.resize((w + desint, h + desint), Image.LANCZOS)

            # 透明背景处理
            data = np.array(plate_img)
            if data.shape[2] == 4:
                transparent_mask = (data[:, :, 3] == 0)
                data[transparent_mask, 3] = 0
                plate_img = Image.fromarray(data)

            # 粘贴到原图
            final_image = Image.open(src_image_path).convert('RGBA')
            final_image.paste(plate_img, (x, y), mask=plate_img.split()[3])

            # 保存
            save_dir = os.path.dirname(save_path_full)
            if not os.path.exists(save_dir):
                os.makedirs(save_dir, mode=0o770)
                os.chown(save_dir, 33, 33)

            _, ext = os.path.splitext(save_path_full)
            image_format = 'JPEG' if ext.lower() in ['.jpg', '.jpeg'] else ext.replace('.', '').upper()
            final_image.convert('RGB').save(save_path_full, format=image_format)

            print(f"替换车牌成功: {save_path_full}")
            return save_path_full

        except Exception as e:
            print(f"❌ Error processing {src_image}: {e}")
            import traceback
            traceback.print_exc()
            return ""
