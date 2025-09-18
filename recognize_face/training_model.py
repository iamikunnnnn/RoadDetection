import json
import sqlite3

import cv2
import os
import sys
import numpy as np

frame_path = sys.argv[1]  # 从命令行获取输入视频路径
account = sys.argv[2]  # 从命令行获取输出视频路径

db_path = r"./detections.db"

## 注意！：这里的路径一定是跟着UI的，因为training_model是跟着UI而作用的脚本，工作目录在UI那里
classifier = cv2.CascadeClassifier('./recognize_face/haarcascades/haarcascade_frontalface_alt2.xml')
frame = cv2.imread(frame_path)
image_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
# 在灰度图中去识别人脸  然后将识别到的人脸坐标（左上角下x，y和右下角x,y）保存在faces中
faces = classifier.detectMultiScale(image_gray, 1.1,
                                    5, 0,
                                    (100, 100), (500, 500))
if len(faces) == 0:
    print(-1, flush=True)  # 或者 sys.exit(1)
    sys.exit(2)  # 0 表示正常退出，非0表示异常退出
(x, y, w, h) = faces[0]
roi = image_gray[y:y + h, x:x + w]
roi = cv2.resize(roi, (200, 200))  # 统一尺寸

# 转成字符串存数据库
face_array = np.asarray(roi).tolist()
face_json = json.dumps(face_array)

conn = sqlite3.connect(db_path)
cursor = conn.cursor()
cursor.execute('''
    INSERT INTO userFace (face, account)
    VALUES (?, ?);
''', (face_json, account))

# 获取刚插入记录的自增 id
userface_id = cursor.lastrowid
conn.commit()

# 只取最新的那一条
cursor.execute('SELECT id, face FROM userFace ORDER BY id DESC LIMIT 1')
row = cursor.fetchone()

ids, faces = [], []
if row and row[1]:  # 确保有数据
    _id, face_str = row
    face = np.array(json.loads(face_str), dtype=np.uint8)
    faces.append(face)
    ids.append(_id)
cursor.close()
conn.close()

# 转 numpy 不转会有问题
faces = np.array(faces, dtype=np.uint8)
ids = np.array(ids, dtype=np.int32)

# 开始训练 LBPH
recognizer = cv2.face.LBPHFaceRecognizer_create()

try:
    recognizer.read("./train.yml")
    model_exists = True
except:
    model_exists = False

if model_exists:
    recognizer.update(faces, ids)
else:
    recognizer.train(faces, ids)

recognizer.write("./train.yml")

print(userface_id, flush=True)
