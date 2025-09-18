import json
import sys
from PyQt6 import uic
from PyQt6.QtWidgets import QApplication, QMainWindow, QPushButton, QLabel, QFileDialog, QMessageBox, QLineEdit, \
    QTextEdit, QDoubleSpinBox
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QPixmap, QImage
import cv2
import subprocess
import os
import tempfile


class myWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        ui = uic.loadUi('./CV2_UI.ui', self)

        # 定义按键
        self.label_video: QLabel = ui.label_video
        self.btn_loadFile: QPushButton = ui.btn_loadFile
        self.btn_process: QPushButton = ui.btn_stratDetection
        self.btn_playAgain: QPushButton = ui.btn_playAgain
        self.btn_openCap: QPushButton = ui.btn_openCap
        self.btn_saveFace: QPushButton = ui.btn_saveFace
        self.lineEdit_username: QLineEdit = ui.lineEdit_username
        self.lineEdit_username.setPlaceholderText("请先输入帐号")
        self.btn_usenameOk: QPushButton = ui.btn_usenameOk
        self.btn_recgonizeFace: QPushButton = ui.btn_recgonizeFace
        self.btn_get_YOLO_result: QPushButton = ui.btn_get_YOLO_result
        self.btn_get_lane_result: QPushButton = ui.btn_get_lane_result

        # 参数输入框赋值
        self.sx_binary_thresh: QDoubleSpinBox = ui.sx_binary_thresh
        self.s_binary_thresh: QDoubleSpinBox = ui.s_binary_thresh
        self.top_right: QDoubleSpinBox = ui.top_right
        self.top: QDoubleSpinBox = ui.top
        self.bottom_left: QDoubleSpinBox = ui.bottom_left
        self.bottom: QDoubleSpinBox = ui.bottom
        self.margin: QDoubleSpinBox = ui.margin
        self.minpix: QDoubleSpinBox = ui.minpix
        self.btn_confirm: QPushButton = ui.btn_confirm

        # 批量设定默认值
        self.sx_binary_thresh.setValue(115)
        self.s_binary_thresh.setValue(110)
        self.top_right.setValue(0.72)
        self.top.setValue(0.65)
        self.bottom_left.setValue(0)
        self.bottom.setValue(0.93)
        self.margin.setValue(70)
        self.minpix.setValue(60)

        # 定义按钮
        self.btn_loadFile.clicked.connect(self.btn_loadFile_slot)
        self.btn_process.clicked.connect(self.btn_process_slot)
        self.btn_playAgain.clicked.connect(self.play_output_video)
        self.btn_openCap.clicked.connect(self.btn_openCap_lot)
        self.btn_saveFace.clicked.connect(self.btn_saveFace_slot)
        self.btn_usenameOk.clicked.connect(self.btn_usenameOk_slot)
        self.btn_recgonizeFace.clicked.connect(self.btn_recgonizeFace_slot)
        self.btn_confirm.clicked.connect(self.btn_confirm_slot)
        self.btn_get_YOLO_result.clicked.connect(self.btn_get_YOLO_result_slot)
        self.btn_get_lane_result.clicked.connect(self.btn_get_lane_result_slot)

        # 初始化
        # 表示此时窗口的数据(是视频还是摄像头)
        self.cap = None
        # 用于触发摄像头播放
        self.timer_face = None
        # 用于触发视频播放
        self.timer_video = None
        # 获得的视频文件
        self.input_file = None
        self.output_file = "output.mp4"
        # self.output_id = None
        # self.output_faceRet = None
        # 判断此时是视频还是摄像头
        self.cap_mode = None
        # 记录帐号
        self.account = None
        # 记录人脸检测和人脸识别后的脸部id
        self.face_id = None
        # 标记是否完成了人脸识别
        self.status = None
        # 是否确认了参数
        self.confirm_status = False
        # 判断视频处理是否完成，完成后才可以获取相对应的解析(结果参数)结果
        self.progress_status = False

    # 上传文件
    def btn_loadFile_slot(self):
        """
        读取文件
        :return:
        """
        if self.status:
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "选择视频文件",
                "./",
                "Video(*.mp4)"
            )
            if file_path:
                if self.timer_face is not None:
                    self.timer_face.stop()
                self.input_file = file_path
                QMessageBox.information(self, "提示", f"文件已选择：{file_path}")

                self.label_video.setPixmap(QPixmap("six1.jpg"))

        else:
            QMessageBox.information(self, "提示", "请先进行人脸识别登录")

    # ----------------- 启动独立处理 -----------------
    def btn_process_slot(self):
        """
        车道线识别
        :return:
        """
        if self.confirm_status == False:
            QMessageBox.warning(self, "提示", "请先确定参数")
            return

        if self.status:
            if self.face_id is None:
                QMessageBox.warning(self, "提示", "请先检测人脸")
                return
            if self.input_file is None:
                QMessageBox.warning(self, "提示", "请先选择输入文件")
                return


            self.cap_mode = "video"
            QMessageBox.information(self, "提示", "开始处理视频，请稍等...")

            # 使用 subprocess 启动独立 Python 脚本处理视频
            cmd = [sys.executable, "main.py", self.input_file, str(self.face_id), self.output_file,
                   str(self.sx_binary_thresh_value),
                   str(self.s_binary_thresh_value),
                   str(self.top_right_value),
                   str(self.top_value),
                   str(self.bottom_left_value),
                   str(self.bottom_value),
                   str(self.margin_value),
                   str(self.minpix_value),
                   ]
            # capture_output表示接收子进程的错误输出和标准输出，text表示接收的输出的是字符串而不是字节

            # 阻塞等待处理完成（如果想异步也可以用 Popen）
            subprocess.run(cmd)

            # 处理完成，自动播放输出视频
            self.play_output_video()

        else:
            QMessageBox.information(self, "提示", "请先进行人脸识别登录")
        self.progress_status = True

    def play_output_video(self):
        """
        用于播放视频，当main.py运行结束后自动播放
        :return:
        """

        if not os.path.exists(self.output_file):
            QMessageBox.warning(self, "提示", "输出文件不存在")
            return

        self.cap = cv2.VideoCapture(self.output_file)
        self.timer_video = QTimer(self)
        self.timer_video.timeout.connect(self.next_frame)
        self.timer_video.start(30)

    def next_frame(self):
        """
        用于视频帧的更新，同时负责人脸识别模块和播放视频模块
        :return:
        """
        if self.cap_mode == "video":
            if self.cap is None:
                return
            ok, self.frame = self.cap.read()
            if not ok or self.frame is None:
                self.timer_video.stop()
                self.cap.release()
                return
            rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
            h, w, c = rgb.shape
            bytes_per_line = c * w
            image = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            self.label_video.setPixmap(QPixmap.fromImage(image))
            self.label_video.setScaledContents(True)

        if self.cap_mode == "face":
            if self.cap is None:
                return
            ok, self.frame = self.cap.read()
            if not ok or self.frame is None:
                self.timer_face.stop()
                self.cap.release()
                return
            image_gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)  # 灰度化
            # 加载级联分类器
            classifier = cv2.CascadeClassifier('./recognize_face/haarcascades/haarcascade_frontalface_alt2.xml')
            # 检测人脸
            faces = classifier.detectMultiScale(image_gray, 1.1,
                                                5, 0, (50, 50), (500, 500))
            # 历所以的人脸坐标 并将其框选出来
            for face in faces:
                # 获取人脸的起始坐标x,y(左上角坐标)，宽度 高度
                (x, y, w, h) = face
                # 绘制矩形框
                cv2.rectangle(self.frame, (x, y), (x + w, y + h), color=(173, 128, 242), thickness=2)

            self.frame = cv2.flip(self.frame, 1)
            rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
            h, w, c = rgb.shape
            bytes_per_line = c * w
            image = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            self.label_video.setPixmap(QPixmap.fromImage(image))
            self.label_video.setScaledContents(True)

    def btn_openCap_lot(self):
        """
        当按下打开摄像头按钮时，获取摄像头保存为cap
        :return:
        """
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "警告", "打开摄像头失败。")
            return

        self.cap_mode = "face"
        # 使用 QTimer 定时刷新
        self.timer_face = QTimer()
        self.timer_face.timeout.connect(self.next_frame)
        self.timer_face.start(50)  # 每30ms刷新一次

        # 如果先上传了文件，此时又用人脸替代了，需要将input_file重新置为None
        self.input_file = None

    def btn_saveFace_slot(self):
        """
        检测并保存脸部图像，根据新图像更新模型
        :return:
        """
        if self.account is None:
            QMessageBox.warning(self, "提示", "请先输入帐号并确定")
            return
        if self.cap is None:
            QMessageBox.warning(self, "提示", "请先选择输入文件")
            return

        QMessageBox.information(self, "提示", "开始保存脸，请稍等...")

        tmp_path = tempfile.mktemp(suffix=".png")
        cv2.imwrite(tmp_path, self.frame)

        cmd = [sys.executable, "./recognize_face/training_model.py", tmp_path, str(self.account)]

        # 阻塞等待处理完成
        # Popen 可以处理异步，这里暂不使用
        result = subprocess.run(cmd, capture_output=True, text=True)
        stdout = result.stdout.strip()

        # 加入异常判断，解决有时无人脸无法返回face_id的情况
        try:
            face_id = int(stdout)
            if face_id == -1:
                # 没有检测到人脸
                self.face_id = None
                QMessageBox.warning(self, "提示", "未检测到人脸")
            else:
                self.face_id = face_id
                QMessageBox.information(self, "提示", "保存成功")
        except ValueError:
            # 子进程没有输出或输出异常
            self.face_id = None
            QMessageBox.warning(self, "提示", "保存失败或子进程输出异常")

    def btn_usenameOk_slot(self):
        """
        帐号输入
        :return:
        """

        account = self.lineEdit_username.text().strip()  # 去掉首尾空格
        if not account:  # 空串提醒
            QMessageBox.warning(self, "提示", "账号不能为空")
            return

        QMessageBox.information(self, "提示", "帐号输入成功，接下来根据帐号进行人脸识别即可获得您的参数记录")
        self.account = account

    def btn_recgonizeFace_slot(self):
        """
        人脸识别
        :return:
        """
        if self.account is None:
            QMessageBox.warning(self, "提示", "请先输入帐号并确定")
            return
        if self.cap is None:
            QMessageBox.warning(self, "提示", "请先选择输入文件")
            return

        QMessageBox.information(self, "提示", "开始识别，请稍等...")

        # 创建临时路径用于给子程序传输当前画面，因为主进程只能向子进程传输字符串
        # 如果直接传输数组是做不到的，需要通过一个临时路径来负责临时的保存数据和供接收数据
        tmp_path = tempfile.mktemp(suffix=".png")
        cv2.imwrite(tmp_path, self.frame)
        cmd = [sys.executable, "./recognize_face/recognize_face.py", tmp_path, str(self.account)]
        # 阻塞UI等待处理完成
        result = subprocess.run(cmd, capture_output=True, text=True)
        stdout = result.stdout.strip()
        # 加入异常判断，解决之前有时无法检测到人脸的况情
        try:
            face_id = int(stdout)
            if face_id == 1:
                # 没有检测到人脸
                self.face_id = None
                QMessageBox.warning(self, "提示", "未检测到人脸")
            elif face_id == -1:
                # 没有检测到人脸
                self.face_id = None
                QMessageBox.warning(self, "提示", "置信度未通过")
            elif face_id == -2:
                self.face_id = None
                QMessageBox.warning(self, "提示", "用户id不匹配，请先注册")
            else:
                self.face_id = face_id
                self.status = True
                QMessageBox.information(self, "提示", "识别成功")
        except ValueError:
            # 子进程没有输出或输出异常
            self.face_id = None
            QMessageBox.warning(self, "提示", "识别失败或子进程输出异常")

    def btn_confirm_slot(self):
        """
        确认参数
        :return:
        """
        self.sx_binary_thresh_value = self.sx_binary_thresh.value()
        self.s_binary_thresh_value = self.s_binary_thresh.value()
        self.top_right_value = self.top_right.value()
        self.top_value = self.top.value()
        self.bottom_left_value = self.bottom_left.value()
        self.bottom_value = self.bottom.value()
        self.margin_value = self.margin.value()
        self.minpix_value = self.minpix.value()

        self.confirm_status = True
        QMessageBox.information(self, "提示", "参数确定完毕，可以开始检测车道线")

    def btn_get_YOLO_result_slot(self):
        """
        获取YOLO的识别结果
        """
        # 确定需要保存到的路径
        YOLO_save_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存YOLO识别结果",
            "./yolo_result.csv",  # 默认保存路径
            "CSV (*.csv)"
        )

        # 用户取消保存
        if not YOLO_save_path:
            return

        # 检查是否完成前置操作（即完整的车道线检测）
        if self.progress_status:  # True 表示可以获取结果
            table = 'detections'
            # 定义子进程触发命令
            cmd = [
                sys.executable,
                "./get_parsed_result.py",
                str(self.face_id),  # 确保传入字符串
                YOLO_save_path,
                table
            ]

            # 4️调用子进程执行 YOLO 脚本
            try:
                subprocess.run(cmd)
                QMessageBox.information(self, "完成", "YOLO识别结果已保存至:\n" + YOLO_save_path)

            except subprocess.CalledProcessError as e:
                QMessageBox.critical(self, "错误", f"YOLO脚本执行失败:\n{e.stderr}")
        else:
            QMessageBox.warning(
                self,
                "提示",
                "请完成所有操作(车道线检测完毕)后再获取结果"
            )

    def btn_get_lane_result_slot(self):
        """
        获取lane识别结果
        """
        # 确定需要保存到的路径
        lane_save_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存lane识别结果",
            "./lane_result.csv",  # 默认保存路径
            "CSV (*.csv)"
        )

        # 用户取消保存
        if not lane_save_path:
            return

        # 检查是否完成前置操作（即完整的车道线检测）
        if self.progress_status:  # True 表示可以获取结果
            table = 'lane_detections'

            # 定义子进程触发命令
            cmd = [
                sys.executable,
                "./get_parsed_result.py",
                str(self.face_id),  # 确保传入字符串
                lane_save_path,
                table
            ]

            # 4️调用子进程执行 lane 脚本
            try:
                subprocess.run(cmd)
                QMessageBox.information(self, "完成", "YOLO识别结果已保存至:\n" + lane_save_path)

            except subprocess.CalledProcessError as e:
                QMessageBox.critical(self, "错误", f"YOLO脚本执行失败:\n{e.stderr}")
        else:
            QMessageBox.warning(
                self,
                "提示",
                "请完成所有操作(车道线检测完毕)后再获取结果"
            )


# ----------------- 启动应用 -----------------
if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = myWindow()
    window.show()
    sys.exit(app.exec())
