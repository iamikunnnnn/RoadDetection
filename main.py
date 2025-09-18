from deep_sort_realtime.deepsort_tracker import DeepSort

import LainDetection
import cv2
import MyYolo
import numpy as np
import sys
import os

# 1 各种初始化

# 初始化状态来记录'在新纪录插入前是否删除用户上一次记录'操作是否进行
status = 1
# 出现了一些不必要的报错影响了运行，这里设置一下
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 这是一个用于给UI界面调用的脚本，在这里接收UI界面发送的三个参数
input_file = sys.argv[1]  # 从命令行获取输入视频路径
face_id = sys.argv[2]  # 获取当前进行操作的用户id
output_file = sys.argv[3]  # 从命令行获取输出视频路径
# 接收参数
sx_binary_thresh = int(float(sys.argv[4]))
s_binary_thresh = int(float(sys.argv[5]))
top_right = float(sys.argv[6])
top = float(sys.argv[7])
bottom_left = float(sys.argv[8])
bottom = float(sys.argv[9])
margin = int(float(sys.argv[10]))
minpix = int(float(sys.argv[11]))

# 获取视频
cap = cv2.VideoCapture(input_file)

# 获取视频宽、高
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)  # 帧率

# 指定编码器，这里用 mp4v（.mp4 文件），用于后去结果的保存
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_file, fourcc, fps, (w, h))

# 2 开始循环
while cap.isOpened():

    ret, frame = cap.read()
    if not ret:
        break

    # 获得YOLO的各种参数，存入数据库，并返回一个掩码来遮挡检测到的无关元素
    annotated_frame, mask, results = MyYolo.YOLO_mask_with_tracking(frame, db_path="detections.db",
                                                                    face_id=face_id, status=status)  # 返回带框的图片

    img_shape = frame.shape
    lane_Detection = LainDetection.LaneDetection(frame)

    print("fps", fps)
    if not ret:
        break

    # 3 正式开始车道线检测
    # 基本处理获得二值化图像
    thresh = lane_Detection.basic_processing(sx_binary_thresh, s_binary_thresh)
    # 应用yolo返回的掩膜，防止无关物体干扰车道识别
    thresh = cv2.bitwise_and(thresh, mask)
    # 获得透视变换源点
    lane_Detection.get_perspective_points(frame.shape, top_right, top, bottom_left, bottom)
    # 在图像上绘制一个黑色的矩形框 屏蔽图像中间部分 减少非车道区域的干扰
    cv2.rectangle(thresh, [int(img_shape[1] * 0.4 + 20), int(img_shape[0] * 0.7)],
                  [int(img_shape[1] * 0.6 - 20), int(img_shape[0])],
                  color=(0, 0, 0), thickness=cv2.FILLED)
    # 透视变换
    warped = lane_Detection.wrapPerspectiveTransform(thresh, mode=0)
    # 开闭运算
    closed = lane_Detection.open_close(warped)
    # 在此处提前获取霍夫变换的线，后面就获取不了了
    lines = lane_Detection.Hough_lane(closed)

    left_fit, right_fit, left_lane_points, right_lane_points = lane_Detection.getLRfits(closed, margin, minpix)
    if left_fit is not None or right_fit is not None:
        # 绘制车道线
        output_image = lane_Detection.draw_lane(closed, left_fit, right_fit)
        # 然后补上霍夫变换的线，提供更多车道线信息
        Hough_img = lane_Detection.draw_Hough_lines(output_image, lines)
        # 逆向透视变换
        warped_inv = lane_Detection.wrapPerspectiveTransform(Hough_img, mode=1)
        # 将原图像和绘制了车道线的图像进行按位或操作，将刚刚识别处理的车道线叠加在原图上
        out_img = cv2.bitwise_or(frame, warped_inv)
    else:
        out_img = frame

    # 最后运行轻量版的YOLO来显示物体的检测框
    out_img = MyYolo.YOLO_lite(out_img)

    out.write(out_img)

    lane_Detection.upgrade_db(left_lane_points, right_lane_points, left_fit, right_fit, face_id, status=status)

    # 防止一直删除数据，与初始化的status对应，保证只执行一次删除记录的行为
    # 这个status同时用于lane和yolo 的数据库
    status = 0
cap.release()
cv2.destroyAllWindows()
