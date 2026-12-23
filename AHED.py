from __future__ import print_function
import os
import glob
import csv
import time
import numpy as np
import cv2
from PIL import Image
from pathlib import Path
from sklearn.model_selection import train_test_split

# ================= 0. CUDA DLL 路径必须在 import tensorflow 之前配置 =================
# 与 model-compare.py 一致，避免 Windows 上 list_physical_devices('GPU') 返回空列表
from src.utils.cuda_runtime import configure_cuda_search_paths
configure_cuda_search_paths()

import tensorflow as tf
from src.utils.device import configure_device

from keras import backend as K
from keras import callbacks
from keras import optimizers
from keras.losses import binary_crossentropy
from openpyxl import Workbook

# 导入你的模型 (确保 src 目录在你的 Python 环境路径下)
from src.networks.ahed import hed


# ================= 0.0 随机种子（仅此一项改动） =================
# 与 model-compare.py 对齐：支持 CRACK_SEED 环境变量，默认 42
SEED = int(os.environ.get('CRACK_SEED', '42'))


def set_global_seed(seed):
    """固定 Python / NumPy / TensorFlow 的全局随机种子。
    必须在构建模型（hed() 权重初始化）之前调用。
    注意：如需更强的跨设备可复现性，可另行启用
    tf.config.experimental.enable_op_determinism()（可能降低 GPU 速度）。"""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    print(f"[SEED] 已固定随机种子: {seed}", flush=True)


# ================= 0.1 设备选择：强制 GPU =================
# 默认要求 GPU。设 CRACK_REQUIRE_GPU=0 才允许在无 GPU 时使用 CPU。
REQUIRE_GPU = os.environ.get('CRACK_REQUIRE_GPU', '1') != '0'
GPU_INDEX = int(os.environ.get('CRACK_GPU_INDEX', '0'))
COMPUTE_DEVICE = None


def get_compute_device():
    """惰性解析并缓存计算设备（如 /GPU:0 或 /CPU:0）。
    默认 require_gpu=True：检测不到 GPU 直接抛错，绝不静默回退 CPU。"""
    global COMPUTE_DEVICE
    if COMPUTE_DEVICE is None:
        COMPUTE_DEVICE = configure_device(require_gpu=REQUIRE_GPU, gpu_index=GPU_INDEX)
        print(f"[DEVICE] 使用计算设备: {COMPUTE_DEVICE}", flush=True)
    return COMPUTE_DEVICE


# ================= 1. 全局路径与参数配置（相对路径） =================
# 所有路径均基于本脚本文件所在目录解析，避免硬编码盘符
BASE_DIR = Path(__file__).resolve().parent          # .../csam-hed-paper
PROJECT_DIR = BASE_DIR                        # .../methods-paper

IMG_DIR = PROJECT_DIR / 'data' / 'expanded_data'    # 训练图像
GT_DIR = PROJECT_DIR / 'data' / 'expanded_gt'       # 标注 mask
PRED_FOLDER = PROJECT_DIR / 'predictions-AHED-GPU-seed'
OUTPUT_CSV_FILE = PRED_FOLDER / 'evaluation_results.csv'
LOSS_EXCEL_FILE = PRED_FOLDER / 'training_loss.xlsx'

IMG_SIZE = 480
BATCH_SIZE = 4
EPOCHS = 50
LEARNING_RATE = 1e-3

PRED_FOLDER.mkdir(parents=True, exist_ok=True)


# ================= 2. 数据加载与 8:2 划分 =================
def load_and_split_data():
    print("=== 正在扫描并划分数据集 (8:2) ===")
    img_dir_str = str(IMG_DIR)
    img_paths = sorted(glob.glob(os.path.join(img_dir_str, '*.jpg')) +
                       glob.glob(os.path.join(img_dir_str, '*.png')))

    data_pairs = []
    for img_path in img_paths:
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        gt_path = None
        for ext in ['.png', '.jpg', '.jpeg']:
            temp_gt = os.path.join(str(GT_DIR), base_name + ext)
            if os.path.exists(temp_gt):
                gt_path = temp_gt
                break
        if gt_path:
            data_pairs.append((img_path, gt_path))

    print(f"共找到 {len(data_pairs)} 组有效图像-标签对。")

    train_pairs, test_pairs = train_test_split(data_pairs, test_size=0.2, random_state=42)
    print(f"训练集: {len(train_pairs)} 组, 测试集: {len(test_pairs)} 组")
    return train_pairs, test_pairs


# ================= 3. 图像预处理与生成器 =================
def preprocess_image(img_path, target_size=(IMG_SIZE, IMG_SIZE), is_mask=False):
    im = Image.open(img_path)
    im = im.convert('L') if is_mask else im.convert('RGB')
    im = im.resize(target_size)
    im_arr = np.array(im, dtype=np.float32)

    if is_mask:
        _, im_arr = cv2.threshold(im_arr, 127, 255, cv2.THRESH_BINARY)
        im_arr = im_arr / 255.0
        return im_arr[..., np.newaxis]
    else:
        im_arr = im_arr[..., ::-1]
        R, G, B = im_arr[..., 0].mean(), im_arr[..., 1].mean(), im_arr[..., 2].mean()
        im_arr[..., 0] -= R
        im_arr[..., 1] -= G
        im_arr[..., 2] -= B
        return im_arr


def data_generator(data_pairs, batch_size, is_train=True):
    while True:
        if is_train:
            np.random.shuffle(data_pairs)

        for i in range(0, len(data_pairs), batch_size):
            batch_pairs = data_pairs[i:i + batch_size]
            X, Y = [], []
            for img_path, gt_path in batch_pairs:
                X.append(preprocess_image(img_path, is_mask=False))
                Y.append(preprocess_image(gt_path, is_mask=True))

            X = np.array(X)
            Y = np.array(Y)
            yield X, [Y, Y, Y, Y, Y, Y]


# ================= 4. 回调：记录 epoch 时间与学习率 =================
class TrainingMetricsCallback(callbacks.Callback):
    """记录每个 epoch 的训练耗时，并把当前学习率注入 logs。"""

    def __init__(self):
        super().__init__()
        self.epoch_times = []
        self._epoch_start = None

    def on_epoch_begin(self, epoch, logs=None):
        self._epoch_start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        if self._epoch_start is not None:
            self.epoch_times.append(time.perf_counter() - self._epoch_start)
            self._epoch_start = None
        if logs is not None:
            try:
                logs['lr'] = float(K.get_value(self.model.optimizer.lr))
            except Exception:
                pass


# ================= 5. 模型训练 + 损失/耗时写入 Excel =================
def save_losses_to_excel(history, epoch_times, total_time):
    """把每个 epoch 的损失、耗时、学习率以及总耗时写入 Excel。"""
    print("=== 正在将训练损失与耗时写入 Excel ===")

    loss_keys = [k for k in history.history.keys() if 'loss' in k]
    has_lr = 'lr' in history.history
    num_epochs = len(history.history['loss'])

    wb = Workbook()
    ws = wb.active
    ws.title = "训练损失"

    header = ['Epoch'] + loss_keys + ['EpochTime(s)']
    if has_lr:
        header.append('LearningRate')
    ws.append(header)

    for i in range(num_epochs):
        row = [i + 1]
        for key in loss_keys:
            row.append(float(history.history[key][i]))
        row.append(round(float(epoch_times[i]), 3) if i < len(epoch_times) else None)
        if has_lr:
            row.append(float(history.history['lr'][i]))
        ws.append(row)

    # 汇总信息（追加在表格下方）
    ws.append([])
    ws.append(['TotalTrainingTime(s)', round(float(total_time), 2)])
    ws.append(['AverageEpochTime(s)',
               round(float(total_time) / max(1, num_epochs), 2)])
    ws.append(['Epochs', num_epochs])

    wb.save(str(LOSS_EXCEL_FILE))
    print(f"=== 训练损失与耗时已保存到: {LOSS_EXCEL_FILE} ===")


def train_model(train_pairs):
    print("=== 开始模型训练 ===")
    device = get_compute_device()

    with tf.device(device):
        model = hed()

        model.compile(
            optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
            loss=binary_crossentropy,
            loss_weights=[1.0, 0.5, 0.5, 0.5, 0.5, 0.5]
        )

        steps_per_epoch = max(1, len(train_pairs) // BATCH_SIZE)
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='loss', factor=0.5, patience=5, min_lr=1e-6
        )
        metrics_cb = TrainingMetricsCallback()

        t0 = time.perf_counter()
        history = model.fit(
            data_generator(train_pairs, BATCH_SIZE, is_train=True),
            steps_per_epoch=steps_per_epoch,
            epochs=EPOCHS,
            callbacks=[reduce_lr, metrics_cb],
            verbose=1
        )
        total_time = time.perf_counter() - t0

    print(f"=== 训练完成，总耗时 {total_time:.1f} 秒 "
          f"(平均 {total_time / max(1, EPOCHS):.1f} 秒/epoch) ===")

    save_losses_to_excel(history, metrics_cb.epoch_times, total_time)
    return model


# ================= 6. 模型测试 (输出图片) =================
def predict_images(model, test_pairs):
    print("=== 开始测试并输出图像 ===")
    device = get_compute_device()

    for img_path, _ in test_pairs:
        name = os.path.basename(img_path)
        im = Image.open(img_path)
        (w, h) = im.size

        x_input = preprocess_image(img_path, is_mask=False)
        x_batch = np.expand_dims(x_input, axis=0)

        with tf.device(device):
            prediction = model.predict(x_batch, verbose=0)

        mask = np.zeros((IMG_SIZE, IMG_SIZE))
        for p in prediction:
            mask += np.reshape(p, (IMG_SIZE, IMG_SIZE))

        threshold = 1.1 * np.mean(mask) + 1.5 * np.std(mask)
        _, mask_bin = cv2.threshold(mask, threshold, 255, cv2.THRESH_BINARY)

        out_mask = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_CUBIC)
        out_name = os.path.splitext(name)[0] + '.jpg'
        cv2.imwrite(os.path.join(str(PRED_FOLDER), out_name), out_mask)

    print(f"=== 测试图像已全部保存至 {PRED_FOLDER} ===")


# ================= 7. 评估指标计算 =================
def calculate_metrics(pred_mask_bin, true_mask_bin):
    TP = np.sum((pred_mask_bin == 255) & (true_mask_bin == 255))
    TN = np.sum((pred_mask_bin == 0)   & (true_mask_bin == 0))
    FP = np.sum((pred_mask_bin == 255) & (true_mask_bin == 0))
    FN = np.sum((pred_mask_bin == 0)   & (true_mask_bin == 255))

    A = (TP + TN) / (TP + TN + FP + FN + 1e-6) if (TP + TN + FP + FN) > 0 else 0
    P = TP / (TP + FP + 1e-6) if (TP + FP) > 0 else 0
    R = TP / (TP + FN + 1e-6) if (TP + FN) > 0 else 0
    F1 = 2 * P * R / (P + R + 1e-6) if (P + R) > 0 else 0
    return A, P, R, F1


def evaluate_results(test_pairs):
    print("=== 开始计算评价指标 ===")
    results = []
    total_A = total_P = total_R = total_F1 = 0
    count = 0

    for img_path, gt_path in test_pairs:
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        pred_path = os.path.join(str(PRED_FOLDER), base_name + '.jpg')

        if os.path.exists(pred_path):
            pred_mask = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
            true_mask = cv2.imread(gt_path,  cv2.IMREAD_GRAYSCALE)

            if pred_mask.shape != true_mask.shape:
                pred_mask = cv2.resize(pred_mask, (true_mask.shape[1], true_mask.shape[0]))

            _, pred_mask_bin = cv2.threshold(pred_mask, 150, 255, cv2.THRESH_BINARY)
            _, true_mask_bin = cv2.threshold(true_mask, 150, 255, cv2.THRESH_BINARY)

            A, P, R, F1 = calculate_metrics(pred_mask_bin, true_mask_bin)
            results.append((base_name, A, P, R, F1))

            total_A += A; total_P += P; total_R += R; total_F1 += F1
            count += 1
            print(f"文件: {base_name}, Acc: {A:.4f}, Precision: {P:.4f}, Recall: {R:.4f}, F1: {F1:.4f}")

    if count > 0:
        avg_A, avg_P = total_A / count, total_P / count
        avg_R, avg_F1 = total_R / count, total_F1 / count
        print(f"\n平均指标值: Acc: {avg_A:.4f}, Precision: {avg_P:.4f}, Recall: {avg_R:.4f}, F1: {avg_F1:.4f}")
        results.append(("平均值", avg_A, avg_P, avg_R, avg_F1))

        with open(str(OUTPUT_CSV_FILE), 'w', newline='') as csvfile:
            csvwriter = csv.writer(csvfile)
            csvwriter.writerow(['文件名', '准确率(Acc)', '精确率(Precision)', '召回率(Recall)', 'F1分数'])
            for result in results:
                csvwriter.writerow(result)
        print(f"结果已保存到: {OUTPUT_CSV_FILE}")


# ================= 8. 主程序运行 =================
if __name__ == "__main__":
    # 1) 显式解析并校验设备（必须在 Keras 后端初始化之前）
    get_compute_device()

    K.set_image_data_format('channels_last')

    train_pairs, test_pairs = load_and_split_data()

    if len(train_pairs) > 0 and len(test_pairs) > 0:
        trained_model = train_model(train_pairs)
        predict_images(trained_model, test_pairs)
        evaluate_results(test_pairs)
