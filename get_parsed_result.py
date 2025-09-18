import sqlite3
import pandas as pd
import sys

face_id = sys.argv[1]
save_path = sys.argv[2]
table = sys.argv[3]
db_path = "./detections.db"
def export_face_data(db_path, face_id,save_path,table):
    """
    根据face_id从数据库查询记录并导出为CSV文件（不包含face_id列）
    参数:
    db_path (str): 数据库文件路径
    face_id: 要查询的face_id值
    """
    try:
        # 连接到SQLite数据库
        conn = sqlite3.connect(db_path)

        # 构建查询语句，排除face_id列
        query = f"""
        SELECT * FROM (
            SELECT * FROM {table} WHERE face_id = ?
        ) AS subquery
        """

        # 执行查询
        df = pd.read_sql_query(query, conn, params=(face_id))

        # 检查是否有查询结果
        if df.empty:
            print(f"没有找到face_id为{face_id}的记录")
            return

        # 删除face_id列
        if 'face_id' in df.columns:
            df = df.drop(columns=['face_id'])

        # 保存为CSV文件
        df.to_csv(f'{save_path}', index=False)
        print(f"查询结果已成功保存到{save_path}")

    except sqlite3.Error as e:
        print(f"数据库操作错误: {e}")
    except Exception as e:
        print(f"发生错误: {e}")
    finally:
        # 确保数据库连接关闭
        if conn:
            conn.close()


export_face_data(db_path, face_id, save_path,table=table)
