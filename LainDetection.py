import json
import sqlite3

import cv2
import numpy as np


class LaneDetection:
    def __init__(self, img):
        self.img = img


    def basic_processing(self, sx_binary_thresh=115, s_binary_thresh=110):
        """
        功能：将输入的BGR格式的图像转化为HLS颜色空间，并基于亮度和饱和度通道进行一些列处理，并最终生成二值化图像
        :param img: img输入的图像是彩色图(bgr)
        :return: 二值化图像
        """

        # 将输入的图像从bgr转化为hls
        hls = cv2.cvtColor(self.img, cv2.COLOR_BGR2HLS)

        # 分别提取HLS图像中的三个通道,提取出来的维度作为图像的宽度*高度
        channels_h = hls[:, :, 0]
        channels_l = hls[:, :, 1]
        channels_s = hls[:, :, 2]

        # 使用Scharr算子根据亮度提取边缘
        # 车道是纵向延申的，
        abs_Scharr_x = np.absolute(cv2.Scharr(channels_l, -1, 1, 0))

        # 亮度归一化
        scaled_Scharr = np.uint8(abs_Scharr_x / np.max(abs_Scharr_x) * 255)

        # 亮度二值化
        sx_binary = np.zeros_like(scaled_Scharr)
        # 亮度二值化阈值
        self.sx_binary_thresh = sx_binary_thresh
        sx_binary[
            (sx_binary_thresh <= scaled_Scharr) & (
                    scaled_Scharr <= 255)] = 255  # 先是取出<170和>255的元素,取出的均为布尔值,再根据布尔值为True的填充为255(在灰度图中即为白色)

        # 饱和度二值化阈值
        self.s_binary_thresh = s_binary_thresh
        # 提高饱和度区域
        s_binary = np.zeros_like(channels_s)
        s_binary[(s_binary_thresh <= channels_s) & (channels_s <= 255)] = 255
        # 115
        # 合并处理
        color_binary = (sx_binary | s_binary)

        #
        # gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        # _,color_binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        return color_binary

    def get_perspective_points(self, img_shape, top_right=0.72, top=0.65, bottom_left=0, bottom=0.93):
        img_height = img_shape[0]
        img_width = img_shape[1]

        # 535, 370
        # 784, 373
        # 36, 707
        # 1268, 711

        #     定义图像偏移时的变化量
        offset_x = 160
        offset_y = 0

        top_left = 1 - top_right
        bottom_right = 1 - bottom_left

        self.src_pst1 = np.float32([
            [img_shape[1] * top_right, img_shape[0] * top],
            [img_shape[1] * top_left, img_shape[0] * top],
            [img_shape[1] * bottom_left, img_shape[0] * bottom],
            [img_shape[1] * bottom_right, img_shape[0] * bottom]
        ])
        #     定义两个新的坐标点
        self.dst_pst2 = np.float32([[img_shape[1] - offset_x, offset_y],
                                    [offset_x, offset_y],
                                    [offset_x, img_shape[0] - offset_y],
                                    [img_shape[1] - offset_x, img_shape[0] - offset_y]])

    def wrapPerspectiveTransform(self, thresh, mode=None):
        img_shape = self.img.shape
        # 获取透视变换矩阵
        if mode == 1:
            M = cv2.getPerspectiveTransform(self.dst_pst2, self.src_pst1)
        else:
            M = cv2.getPerspectiveTransform(self.src_pst1, self.dst_pst2)
        # 5 使用warpPerspective进行透视变换 , M 表示透视变换矩阵, dsize表示希望输出的图像的大小,

        debug_img = self.img.copy()
        pts = self.src_pst1.astype(int)
        cv2.polylines(debug_img, [pts], isClosed=True, color=(0, 255, 0), thickness=3)
        # cv2.imshow("src region", debug_img)

        warped = cv2.warpPerspective(thresh,
                                     M,
                                     dsize=(img_shape[1],  # dsize先weight后height
                                            img_shape[0]))

        return warped

    def open_close(self, warped):
        """
        分别进行一个开运算和闭运算去除噪点
        :param warped:
        :return:
        """
        kernel = cv2.getStructuringElement(shape=cv2.MORPH_RECT, ksize=(3, 3))
        opened = cv2.morphologyEx(src=warped,
                                  op=cv2.MORPH_OPEN,
                                  kernel=kernel,
                                  iterations=1,
                                  )
        closed = cv2.morphologyEx(src=opened,
                                  op=cv2.MORPH_CLOSE,
                                  kernel=kernel,
                                  iterations=1,
                                  )
        return closed

    def getLRfits(self, eroded_image,margin = 70,minpix = 60):

        """
        功能：通过滑动窗口算法在处理图像中寻找对应的左右车道的像素点。然后使用二次多项式拟合，找到对应的像素点

        此算法最核心的原因,为什么一定要滑动窗口?  解释: 直线情况下确实可以一整个大窗口来逐步更新,但是一旦车道弯曲,一整个窗口的非0值的均值可能会直接到曲线的中间,此时有可能导致左右车道区分错误
        还有一个优势就是窗口可以动态跟随车道,只聚焦于车道,忽略其他无关要素(例如路上横着的白色杠杠就能忽略)
        :param eroded_image: 经过形态学处理后的图像
        :return: 多项式拟合系数
        """
        "1 划分左右车道"
        # 累加每一列，最后结果只剩一行，其实就是x轴为每一列像素，y轴为像素值的和的直方图
        histogram = np.sum(eroded_image, axis=0)
        # 计算histogram的中点位置，用于分割左右车道
        midpoint = histogram.shape[0] // 2
        # 根据中点划分左右车道

        # argmax找到直方图左/右半边中 像素数最多的 x 位置，作为左车道的起始位置
        left_base_x = np.argmax(histogram[:midpoint])
        right_base_x = np.argmax(histogram[midpoint:]) + midpoint

        "2 初始化"
        # 设置滑动窗口数量
        m_windows = 9
        # 计算每个滑动窗口的高度
        window_height = int(eroded_image.shape[0] / m_windows)

        '2.1 提前获取图中的非0像素,这一步是为了最后对车道像素索引时提升效率,其实直接创建一个原图大小的全0数组也可能,但是计算量会升高'
        # 获取图像中像素值不为0的点的横纵坐标
        non_zero = eroded_image.nonzero()
        # 图像中非零像素的 行索引（对应 y 坐标）。
        non_zero_y = np.array(non_zero[0])
        # 图像中非零像素的 列索引（对应 x 坐标）。
        non_zero_x = np.array(non_zero[1])

        '2.2 初始化车道相关数值'
        # 初始化车道线的当前x位置
        left_x_current = left_base_x
        right_x_current = right_base_x
        # 设置滑动窗口的x轴检测范围
        margin = margin
        # 设置最小像素点阈值
        minpix = minpix
        # 记录左右车道线的非零点索引
        left_lane_inds = []
        right_lane_inds = []

        "3 开始移动窗口进行搜索"
        "注意这个窗口的左右范围是动态跟着left_x_current和right_x_current的"
        "而上下范围(y)是逐步从下往上的"
        for window in range(m_windows):
            "# 3.1定义滑动窗口大小"
            # 先定义窗口的上下边界
            win_y_low = eroded_image.shape[0] - (window + 1) * window_height
            win_y_high = eroded_image.shape[0] - window * window_height

            # 再定义窗口的左车道的左边界和右边界
            win_x_left_low = left_x_current - margin
            win_x_left_high = left_x_current + margin

            # 最后定义窗口的右车道的左边界和右边界
            win_x_right_low = right_x_current - margin
            win_x_right_high = right_x_current + margin

            '# 3.2 找出当前滑动窗口内在上面定义的左/右车道线范围内的像素点'
            # non_zero_y >= win_y_low和non_zero_y < win_y_high 用于找到窗口 y 范围内内的点.
            # non_zero_x >= win_x_left_low) & (non_zero_x < win_x_left_high) 进一步过滤得到左车道窗口 x 范围内
            good_left_inds = ((non_zero_y >= win_y_low) & (non_zero_y < win_y_high) &
                              (non_zero_x >= win_x_left_low) & (non_zero_x < win_x_left_high)).nonzero()
            # non_zero_y >= win_y_low和non_zero_y < win_y_high 用于找到窗口 y 范围内内的点.
            # non_zero_x >= win_x_left_low) & (non_zero_x < win_x_left_high) 进一步过滤得到右车道窗口 x 范围内
            good_right_inds = ((non_zero_y >= win_y_low) & (non_zero_y < win_y_high) &
                               (non_zero_x >= win_x_right_low) & (non_zero_x < win_x_right_high)).nonzero()

            '# 3.3 把上面的这些点记录下来,分别记录为左 右车道的点,在每次循环中都会得到一个包含所有车道像素点的数组,并在在这里记录'
            left_lane_inds.append(good_left_inds)  # 这里的good_left_inds是一个数组,
            right_lane_inds.append(good_right_inds)

            ' 3.4 如果当前窗口里找到的车道像素数 > minpix，说明这个窗口确实捕捉到了车道。那么就更新车道线的x位置,为下个窗口的计算作准备'
            image_center = eroded_image.shape[1] // 2  # 图像水平中心

            # 左车道
            if len(good_left_inds) > minpix:
                x_vals = non_zero_x[good_left_inds]
                weights = 1 / (1 + np.abs(x_vals - image_center))  # 越靠中间权重越大
                left_x_current = int(np.sum(x_vals * weights) / np.sum(weights))

            # 右车道
            if len(good_right_inds) > minpix:
                x_vals = non_zero_x[good_right_inds]
                weights = 1 / (1 + np.abs(x_vals - image_center))
                right_x_current = int(np.sum(x_vals * weights) / np.sum(weights))

        '4 此时已经通过left_lane_inds和right_lane_inds获取了所有车道线的像素的索引,但是这些索引是分散的数组,列表的每个元素都是一个数组,代表每次得到的所有车道线像素的索引'
        '索引现在要通过concatenate把它们拼接起来,left_lane_inds和right_lane_inds的最终结果都是一个n列1行的大数组'
        left_lane_inds = np.concatenate(left_lane_inds, axis=1)
        right_lane_inds = np.concatenate(right_lane_inds, axis=1)

        '5索引来获得真正的车道线的像素,这里的non_zero_x里的非0元素其实没有意义,之前这么做是为了索引时减少计算量,因为left_lane_inds一定是所有非0像素的子集,前面提前缩小索引返回可以减少计算量'
        # 这里的non_zero_x和non_zero_y是上面记录的所有点的横纵坐标
        # 目前这是值还是一维的，需要把x和y组合起来才是已知的二维
        left_x = non_zero_x[left_lane_inds]
        left_y = non_zero_y[left_lane_inds]
        right_x = non_zero_x[right_lane_inds]
        right_y = non_zero_y[right_lane_inds]

        # 合并储存,用于最后存到数据库，表示左右车道的每个像素的坐标
        # 合并左车道线的x/y坐标：得到 shape=(N, 2) 的二维数组，每行是 (x, y)
        left_lane_points = np.column_stack((left_x, left_y))  # N是左车道线像素点数量

        # 合并右车道线的x/y坐标：同理，shape=(M, 2)，M是右车道线像素点数量
        right_lane_points = np.column_stack((right_x, right_y))


        '6 此时已经获得了真正的车道线像素,进行拟合,或者进行霍夫变换获得直线'
        if any(v is None or len(v) == 0 for v in [left_y[0], left_x[0], right_y[0], right_x[0]]):
            self.left_fit = None
            self.right_fit = None
        else:
            # 如果没有 None，继续拟合
            self.left_fit = np.polyfit(left_y[0], left_x[0], 1)
            self.right_fit = np.polyfit(right_y[0], right_x[0], 1)
            #
            # left_fit = np.polyfit(left_y[0], left_x[0], 2)
            # right_fit = np.polyfit(right_y[0], right_x[0], 2)

        return self.left_fit, self.right_fit,left_lane_points, right_lane_points

    def Hough_lane(self, img):
        "霍夫变换"
        lines = cv2.HoughLinesP(img,
                                rho=1,  # 距离分辨率，单位为像素。就是统计投票数时参数ρ的精细度，一般设为1
                                theta=np.pi / 180,  # 角度分辨率，单位为弧度。就是统计投票数时参数θ的精细度，一般设为np.pi/180
                                threshold=80,  # 累加器阈值，只有累加器值大于该阈值的直线才会被检测。
                                minLineLength=50,  # 检测到的直线的最小长度，小于该长度的直线会被忽略，默认值为 0。
                                maxLineGap=30  # 同一行点之间的最大允许间隔，小于该间隔的点会被认为在同一条直线上，默认值为 0。
                                )

        return lines

    def draw_Hough_lines(self,img,lines):
        # 遍历检测到的线段，并绘制
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
        return img

    def draw_lane(self, eroded_image, left_fit, right_fit):
        """
        功能：根据上个函数得到的多项式系数，在图像中绘制可视化的车道线
        :param eroded_image: 输入图像，二值化图像（车道线的像素为1，背景为0）
        :param left_fit: 左车道线的多项式系数 [Abandoned_case, b, c]
        :param right_fit: 右车道线的多项式系数 [Abandoned_case, b, c]
        :return: 绘制后的图像
        """
        # 获取图像行数
        y_max = eroded_image.shape[0]
        # 获取图像列数
        x_max = eroded_image.shape[1]

        # 将图像转换为可以显示颜色的三通道图像，并且初始化为白色
        out_img = np.dstack((eroded_image, eroded_image, eroded_image)) * 255

        "这里是一次项拟合"
        left_points = [[left_fit[0] * y + left_fit[1], y] for y in range(y_max)]
        right_points = [[right_fit[0] * y + right_fit[1], y] for y in range(y_max)]
        "这里是二次项拟合"
        # 根据左右车道线的多项式系数计算图像中每个垂直坐标点对应的左右车道线位置
        # left_points = [[left_fit[0] * y ** 2 + left_fit[1] * y + left_fit[2], y] for y in range(y_max)]
        # right_points = [[right_fit[0] * y ** 2 + right_fit[1] * y + right_fit[2], y] for y in range(y_max)]

        # 限制x坐标在图像的有效范围内
        left_points = [(min(max(x, 0), x_max - 1), y) for x, y in left_points]
        right_points = [(min(max(x, 0), x_max - 1), y) for x, y in right_points]

        # 将左右车道线像素点合并，形成纵坐标点用于一起绘制
        line_points = np.vstack((right_points, left_points))

        # 对合并后的坐标点进行随机打乱，更加均匀地展示
        np.random.shuffle(line_points)

        # 遍历每一个车道线，在输出图像上绘制出每一个点，模拟车道线效果
        for point in line_points.astype(dtype=np.int32):
            cv2.circle(out_img, tuple(point), 10, color=(255, 0, 0), thickness=10)

        return out_img

    def upgrade_db(self, left_lane_points,right_lane_points, left_fit, right_fit, face_id, db_path="./detections.db",status=None):
        """
        向数据库插入新记录，包含车道线拟合结果、测试图像和对应的face_id
        :param test_img: np.ndarray, 测试图像（灰度或RGB）
        :param left_fit: np.ndarray, 左车道线拟合系数或像素点
        :param right_fit: np.ndarray, 右车道线拟合系数或像素点
        :param face_id: int, 关联的face_id
        :param db_path: str, SQLite 数据库路径
        :return: None
        """
        if status == 1:
            # 连接数据库，避免重复连接
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            # '只保存用户上一次的记录，如果记录已存在，提前删除'
            cursor.execute("""
                SELECT COUNT(*) FROM lane_detections WHERE face_id = ?
            """, (face_id,))  # 注意这里的逗号
            count = cursor.fetchone()[0]
            if count > 0:
                cursor.execute("""
                    DELETE FROM lane_detections
                    WHERE face_id = ?
                """, (face_id,))
            # 插入完成后提交
            conn.commit()
            conn.close()
            status = 0

        # 序列化 numpy 数组，处理可能的 None 值
        # 对于left_fit的处理
        if left_fit is not None and isinstance(left_fit, np.ndarray):
            left_fit_list = left_fit.tolist()
        else:
            left_fit_list = []  # 或 None，根据数据库字段类型选择

        # 对于right_fit的处理
        if right_fit is not None and isinstance(right_fit, np.ndarray):
            right_fit_list = right_fit.tolist()
        else:
            right_fit_list = []  # 或 None

        # 对于left_lane_points的处理
        if left_lane_points is not None and isinstance(left_lane_points, np.ndarray):
            left_lane_points_list = left_lane_points.tolist()
        else:
            left_lane_points_list = []  # 或 None

        # 对于right_lane_points的处理
        if right_lane_points is not None and isinstance(right_lane_points, np.ndarray):
            right_lane_points_list = right_lane_points.tolist()
        else:
            right_lane_points_list = []  # 或 None

        left_fit_json = json.dumps(left_fit_list)
        right_fit_json = json.dumps(right_fit_list)
        left_lane_points_json = json.dumps(left_lane_points_list)
        right_lane_points_json = json.dumps(right_lane_points_list)

        # 连接数据库
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # 插入新记录，包含face_id
        query = """
        INSERT INTO  lane_detections (left_lane_points_json,right_lane_points_json, left_fit, right_fit,face_id)
        VALUES (?, ?, ?, ?,?)
        """
        cursor.execute(query, (left_lane_points_json,right_lane_points_json, left_fit_json, right_fit_json,face_id))

        # 提交并关闭连接
        conn.commit()
        conn.close()

