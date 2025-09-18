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
create table userFace
(  id      integer not null
        constraint userFace_pk
            primary key autoincrement,
    face    TEXT    not null,
    account TEXT    not null
        constraint userFace_pk_2
            unique
);
    ''')
    conn.commit()
    conn.close()

init_db()