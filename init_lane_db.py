import sqlite3

def init_db(db_path="./detections.db"):
    """
    初始化存储车道线检测结果的数据库
    :param db_path: str, 数据库文件路径
    """
    # 连接数据库（如果不存在会自动创建）
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # 创建表，包含 face_id、测试图像、左右车道线拟合结果
    # 使用 TEXT 类型存储 JSON 字符串
    create_table_sql = """
create table lane_detections
(
    left_lane_points_json  TEXT,
    right_lane_points_json TEXT,
    left_fit               TEXT,
    right_fit              TEXT,
    face_id                INTEGER
        constraint lane_detections_userFace_id_fk
            references userFace
);


    """
    cursor.execute(create_table_sql)

    # 提交并关闭连接
    conn.commit()
    conn.close()

    print(f"数据库已初始化: {db_path}")

init_db("./detections.db")