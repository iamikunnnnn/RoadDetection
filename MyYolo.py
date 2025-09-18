
from ultralytics import YOLO
import torch
import numpy as np
import cv2
import sqlite3
import time
from deep_sort_realtime.deepsort_tracker import DeepSort
from collections import deque


import time
import sqlite3
import torch

import cv2
# 先加载模型一次，不要每帧都加载
model = YOLO('yolov8n.pt')
def YOLO_mask_with_tracking(img, db_path=None, target_classes=None ,face_id=None ,status = None):
    """
    :param img: BGR 图像 (numpy array)
    :param db_path: SQLite 数据库路径，如果提供，则写入检测记录
    :param target_classes: 可选，列表，只对指定类别生成掩膜
    :param face_id: 正在进行操作的用户的脸的专属id
    :param status: 数据库只保留用户的上次记录，status用于记录是否在新的记录加入前已经删除前一个记录，
    如果已删除就不操作了，误防止删除新纪录
    :return:
    """

    if status ==1 :
        # 连接数据库，避免重复连接
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        # '只保存用户上一次的记录，如果记录已存在，提前删除'
        cursor.execute("""
            SELECT COUNT(*) FROM detections WHERE face_id = ?
        """, (face_id,))  # 注意这里的逗号
        count = cursor.fetchone()[0]
        if count > 0:
            cursor.execute("""
                DELETE FROM detections
                WHERE face_id = ?
            """, (face_id,))
        # 插入完成后提交
        conn.commit()
        conn.close()
        status =0

    with torch.no_grad():
        results = model(img, conf=0.4)[0]

    # 可视化图像
    annotated_frame = results.plot()

    # 创建掩膜，默认全 255（表示全区域保留）
    mask = np.ones(img.shape[:2], dtype=np.uint8) * 255

    # 检查是否有检测框
    if hasattr(results, 'boxes') and len(results.boxes) > 0:
        boxes = results.boxes.xyxy.cpu().numpy()  # 左上右下坐标
        class_ids = results.boxes.cls.cpu().numpy()  # 类别id
        confs = results.boxes.conf.cpu().numpy()  # 置信度

        # '数据库操作'
        # 连接数据库，避免重复连接
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # 遍历检测框
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box.astype(int)
            x1 = int(x1)
            y1 = int(y1)
            x2 = int(x2)
            y2 = int(y2)
            # 生成掩膜
            if target_classes is None or class_ids[i] in target_classes:
                cv2.rectangle(mask, (x1, y1), (x2, y2), color=0, thickness=cv2.FILLED)
            # 写入数据库
            if db_path is not None:
                ts = time.time()
                cursor.execute('''
                    INSERT INTO detections (timestamp, class_id, x1, y1, x2, y2, conf,face_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?,?)
                    
                ''', (ts, int(class_ids[i]), x1, y1, x2, y2, float(confs[i]), face_id))
        # 提交
        conn.commit()
        conn.close()
    return annotated_frame, mask, results


def YOLO_lite(img):
    """
    轻量版 YOLO 可视化，专门用来是显示检测框，因为之前那个yolo必须在绘制车道线之前就把路上的物品去掉，所以无法正常显示检测框
    这里写一个只有显示检测框功能的YOLO函数，以此来提高效率，避免无用操作
    :param img: BGR 图像
    :return: annotated_frame: 带检测框的图像
    """
    results = model(img, conf=0.4)[0]  # YOLO 检测
    annotated_frame = results.plot()  # 绘制框
    return annotated_frame  # 返回带框图像
