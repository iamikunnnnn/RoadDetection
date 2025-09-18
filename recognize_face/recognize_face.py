import sqlite3

import  cv2
import sys

frame_path = sys.argv[1]
account = int(sys.argv[2])

frame = cv2.imread(frame_path)
db_path = "./detections.db"

# 加载训练好的模型
recoginzer = cv2.face.LBPHFaceRecognizer_create()
recoginzer.read('./train.yml')

# 加载Haar级联分类器算法库
frame = cv2.flip(frame, 1)
classifier = cv2.CascadeClassifier('./recognize_face/haarcascades/haarcascade_frontalface_alt2.xml')

# 对图片进行灰度处理
image_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
# 检测人脸
faces = classifier.detectMultiScale(image_gray, 1.1,
                                    5, 0,
                                    (100, 100), (500, 500))
if len(faces) == 0:
    print(1, flush=True)  # 或者 sys.exit(1)
    sys.exit(1)   # 0 表示正常退出，非0表示异常退出


# 获得第一个人脸的坐标：x, y, w, h
(x, y, w, h) = faces[0]

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

cursor.execute('''
    SELECT id FROM userFace WHERE account = ?''', (account,))
face_id = cursor.fetchone()[0]

cursor.close()
conn.close()

# 获得id和置信度，confidence越小越好
model_face_id,confidence = recoginzer.predict(image_gray[y:y+h,x:x+w])
if confidence<60 and model_face_id==face_id:
    print(model_face_id)
elif confidence>=100:
    print(-1, flush=True)  # 或者 sys.exit(1)
    sys.exit(2)  # 0 表示正常退出，非0表示异常退出
elif model_face_id!=face_id:
    print(-2, flush=True)  # 或者 sys.exit(1)
    sys.exit(3)  # 0 表示正常退出，非0表示异常退出