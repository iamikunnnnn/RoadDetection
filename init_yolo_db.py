import sqlite3


# 初始化数据库
def init_db(db_path="detections.db"):
    """
    初始化存储yolo检测结果的数据库
    :param db_path:
    :return:
    """

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    # # # '在开发阶段每次运行都清空表，防止数据重复之类的奇怪问题'
    # cursor.execute('''
    #             DELETE
    #             FROM
    #             detections;
    #     ''')
    # # 重置AUTOINCREMENT计数器
    # cursor.execute('''DELETE FROM sqlite_sequence WHERE name='detections' ''')

    cursor.execute('''
create table detections
(
    id        INTEGER
        primary key autoincrement,
    timestamp REAL,
    class_id  INTEGER,
    x1        INTEGER,
    y1        INTEGER,
    x2        INTEGER,
    y2        INTEGER,
    conf      REAL,
    face_id   TEXT
        constraint detections_userFace_id_fk
            references userFace
);


    ''')
    conn.commit()
    conn.close()

init_db()