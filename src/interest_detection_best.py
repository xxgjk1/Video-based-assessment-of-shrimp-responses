import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset
from sklearn.metrics import r2_score, mean_absolute_error
import warnings
import glob
import itertools

warnings.filterwarnings('ignore')

# 设置环境变量减少显存碎片
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# ===================== 数据集：允许各多边形帧数不一致，填充并生成mask =====================
class ShrimpVideoDataset(Dataset):
    """
    从单个视频文件夹加载数据：
    - 读取 polygon_1~5_coordinates.txt
    - 对每个多边形，每帧采样固定点数（points_per_frame）
    - 生成形状为 (5, points_per_frame, 2, total_frames) 的张量，其中 total_frames 为5个多边形中的最大帧数
    - 同时生成 mask (5, total_frames) 标记有效帧
    - 标签 [10,20,30,40,50]
    """

    def __init__(self, video_folder, points_per_frame=50, normalize_coords=True):
        self.video_folder = video_folder
        self.points_per_frame = points_per_frame
        self.normalize_coords = normalize_coords

        self.labels = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32)

        # 收集每个多边形的帧数据
        self.polygon_frames = []  # 每个元素为 (num_frames_i, N_frame, 2) 的列表
        for pid in range(1, 6):
            file_path = os.path.join(video_folder, f"polygon_{pid}_coordinates.txt")
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"缺失文件: {file_path}")

            df = pd.read_csv(file_path, comment='#', header=0,
                             names=['frame_id', 'rel_x', 'rel_y', 'abs_x', 'abs_y'])
            # 按 frame_id 分组
            frame_groups = df.groupby('frame_id')
            frames_data = []
            for frame_id, group in frame_groups:
                points = group[['abs_x', 'abs_y']].values.astype(np.float32)
                frames_data.append(points)

            # 归一化坐标（基于所有帧的全局最小最大值）
            if self.normalize_coords and frames_data:
                all_points = np.vstack([pts for pts in frames_data])
                x_min, x_max = all_points[:, 0].min(), all_points[:, 0].max()
                y_min, y_max = all_points[:, 1].min(), all_points[:, 1].max()
                for i in range(len(frames_data)):
                    pts = frames_data[i]
                    if x_max > x_min:
                        pts[:, 0] = (pts[:, 0] - x_min) / (x_max - x_min)
                    if y_max > y_min:
                        pts[:, 1] = (pts[:, 1] - y_min) / (y_max - y_min)

            self.polygon_frames.append(frames_data)

        # 确定最大帧数（所有多边形中的最大值）
        self.total_frames = max(len(frames) for frames in self.polygon_frames)

        # 构建最终张量 (5, points_per_frame, 2, total_frames) 和 mask (5, total_frames)
        self.tensor = np.zeros((5, self.points_per_frame, 2, self.total_frames), dtype=np.float32)
        self.mask = np.zeros((5, self.total_frames), dtype=bool)

        for pid in range(5):
            frames_data = self.polygon_frames[pid]
            num_frames = len(frames_data)
            self.mask[pid, :num_frames] = True  # 有效帧标记
            for t in range(num_frames):
                pts = frames_data[t]
                n_pts = len(pts)
                if n_pts == 0:
                    continue
                # 采样点：如果点数不足，则补零（即保留原有数量，剩余位置保持零）
                if n_pts >= self.points_per_frame:
                    idx = np.random.choice(n_pts, self.points_per_frame, replace=False)
                    self.tensor[pid, :, :, t] = pts[idx]
                else:
                    # 点数不足，全部保留，剩余位置补零（已经初始化为零）
                    self.tensor[pid, :n_pts, :, t] = pts
                    # 注意：n_pts 可能小于 points_per_frame，剩余部分保持零

        print(
            f"[{os.path.basename(video_folder)}] 构建完成，形状 {self.tensor.shape}，有效帧mask shape {self.mask.shape}")

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return (torch.tensor(self.tensor, dtype=torch.float32),
                torch.tensor(self.mask, dtype=torch.bool),
                torch.tensor(self.labels, dtype=torch.float32))


# ===================== 改进的置换不变性模型（保留时间维度 + 时序建模） =====================
class PermutationInvariantModel(nn.Module):
    """
    输入: (batch, 5, points_per_frame, 2, time_dim)
    输出: (batch, 5) 每个框的预测值
    特点：
    - 共享3D卷积提取每个框的时空特征，保留时间维度
    - 时序模型（LSTM）处理帧间动态
    - 全局最大池化聚合框间信息，与局部特征融合
    """

    def __init__(self, points_per_frame=50, time_dim=36000, feat_dim=256, time_steps=16, lstm_hidden=128):
        super().__init__()
        self.time_steps = time_steps
        self.feat_dim = feat_dim

        # 3D卷积：逐步压缩空间（points, 2）并保留时间维度，最终输出 (batch, feat_dim, 1, 1, time_steps)
        self.box_encoder = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=(3, 1, 5), padding=(1, 0, 2)),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 1, 2)),  # 时间维减半

            nn.Conv3d(16, 32, kernel_size=(3, 1, 5), padding=(1, 0, 2)),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 1, 2)),

            nn.Conv3d(32, 64, kernel_size=(3, 1, 5), padding=(1, 0, 2)),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 1, 2)),

            nn.Conv3d(64, 128, kernel_size=(3, 1, 5), padding=(1, 0, 2)),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 1, 2)),

            nn.Conv3d(128, feat_dim, kernel_size=(3, 1, 5), padding=(1, 0, 2)),
            nn.BatchNorm3d(feat_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 1, time_steps))  # 输出 (batch, feat_dim, 1, 1, time_steps)
        )

        # 时序模型：双向LSTM处理时间序列
        self.lstm = nn.LSTM(
            input_size=feat_dim,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )
        # LSTM输出维度为 lstm_hidden * 2（双向）
        lstm_out_dim = lstm_hidden * 2

        # 将LSTM输出映射回 feat_dim
        self.lstm_proj = nn.Linear(lstm_out_dim, feat_dim)

        # 融合局部和全局特征
        self.fusion = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(feat_dim, 1)
        )

    def forward(self, x, mask):
        """
        x: (batch, 5, points, 2, time)
        mask: (batch, 5, time) 布尔，有效帧标记（此处暂未使用）
        """
        batch_size, num_boxes = x.shape[0], x.shape[1]

        # 合并 batch 和 box 维度，独立处理每个框（共享权重）
        x_reshaped = x.view(batch_size * num_boxes, 1, x.shape[2], x.shape[3], x.shape[4])
        box_feats = self.box_encoder(x_reshaped)  # (batch*5, feat_dim, 1, 1, time_steps)

        # 重塑：去掉空间维度 (1,1)，得到 (batch*5, feat_dim, time_steps)
        box_feats = box_feats.view(batch_size * num_boxes, self.feat_dim, self.time_steps)
        # 转换为 LSTM 需要的格式 (batch*5, time_steps, feat_dim)
        box_feats = box_feats.permute(0, 2, 1)

        # 时序建模（LSTM）
        lstm_out, (h_n, c_n) = self.lstm(box_feats)  # lstm_out: (batch*5, time_steps, lstm_out_dim)
        # 取最后一个时间步的输出（已编码整个序列）
        last_step = lstm_out[:, -1, :]  # (batch*5, lstm_out_dim)
        temporal_feat = self.lstm_proj(last_step)  # (batch*5, feat_dim)

        # 恢复形状 (batch, 5, feat_dim)
        temporal_feat = temporal_feat.view(batch_size, num_boxes, -1)

        # 全局最大池化（置换不变）
        global_feat, _ = torch.max(temporal_feat, dim=1, keepdim=True)  # (batch, 1, feat_dim)
        global_feat = global_feat.expand(-1, num_boxes, -1)  # (batch, 5, feat_dim)

        # 拼接局部时序特征和全局特征
        concat_feats = torch.cat([temporal_feat, global_feat], dim=-1)  # (batch, 5, feat_dim*2)
        concat_feats = concat_feats.view(batch_size * num_boxes, -1)
        out = self.fusion(concat_feats)  # (batch*5, 1)
        out = out.view(batch_size, num_boxes)  # (batch, 5)
        return out


# ===================== 评估函数（支持置换测试） =====================
def evaluate_single_video(model, dataset, video_name, dataset_type="Unknown", save_dir="evaluation_results",
                          return_only_metrics=False, epoch=None, permutation_test=False, num_permutations=10):
    model.eval()
    with torch.no_grad():
        tensor, mask, labels = dataset[0]
        tensor = tensor.unsqueeze(0).to(device)  # (1,5,points,2,time)
        mask = mask.unsqueeze(0).to(device)

        # 原始顺序预测
        pred_original = model(tensor, mask).squeeze(0).cpu().numpy()  # (5,)

        if permutation_test:
            # 生成随机排列
            all_perms = [list(p) for p in itertools.permutations(range(5))]
            if len(all_perms) > num_permutations:
                perm_indices = np.random.choice(len(all_perms), num_permutations, replace=False)
                perms = [all_perms[i] for i in perm_indices]
            else:
                perms = all_perms

            perm_preds = []
            for perm in perms:
                perm_tensor = tensor[:, perm, :, :, :]
                perm_mask = mask[:, perm, :]
                pred = model(perm_tensor, perm_mask).squeeze(0).cpu().numpy()
                # 逆排列对齐到原始顺序
                inv_perm = [perm.index(i) for i in range(5)]
                pred_aligned = pred[inv_perm]
                perm_preds.append(pred_aligned)
            perm_preds = np.array(perm_preds)  # (num_perm, 5)

            # 统计量
            mean_perm = np.mean(perm_preds, axis=0)
            std_perm = np.std(perm_preds, axis=0)
            max_diff = np.max(np.abs(perm_preds - pred_original), axis=0)
            mean_std = np.mean(std_perm)
            max_std = np.max(std_perm)
            max_abs_diff = np.max(max_diff)

    y_true = labels.numpy()
    y_pred = pred_original

    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)

    if return_only_metrics:
        result = {'video_name': video_name, 'r2': r2, 'mae': mae, 'y_true': y_true, 'y_pred': y_pred}
        if permutation_test:
            result.update({
                'perm_mean_std': mean_std,
                'perm_max_std': max_std,
                'perm_max_abs_diff': max_abs_diff,
                'perm_std_per_region': std_perm.tolist(),
                'perm_max_diff_per_region': max_diff.tolist()
            })
        return result

    os.makedirs(save_dir, exist_ok=True)
    epoch_info = f" (Epoch {epoch})" if epoch else ""
    print(f"\n=== {dataset_type} - {video_name}{epoch_info} ===")
    print(f"真实: {y_true}")
    print(f"预测: {np.round(y_pred, 2)}")
    print(f"R²: {r2:.4f}, MAE: {mae:.4f}")

    if permutation_test:
        print(f"置换不变性测试（{len(perm_preds)}个排列）：")
        print(f"  各区域预测标准差: {np.round(std_perm, 3)}")
        print(f"  与原始预测最大差异: {np.round(max_diff, 3)}")
        print(f"  平均标准差: {mean_std:.4f}, 最大标准差: {max_std:.4f}, 最大绝对差异: {max_abs_diff:.4f}")

    # 绘图
    interest_cols = ['10%', '20%', '30%', '40%', '50%']
    plt.figure(figsize=(10, 6))
    plt.plot(interest_cols, y_true, 'o-', color='blue', label='True', markersize=8, linewidth=2)
    plt.plot(interest_cols, y_pred, 's--', color='orange', label='Pred (original)', markersize=8, linewidth=2)
    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        plt.text(i, t + 1, f'{t}', ha='center', fontsize=10, fontweight='bold')
        plt.text(i, p - 1.5, f'{p:.2f}', ha='center', fontsize=10, color='orange', fontweight='bold')
    if permutation_test:
        plt.errorbar(interest_cols, mean_perm, yerr=std_perm, fmt='none', ecolor='red', capsize=5,
                     label='Permutation std')
    plt.title(f"{dataset_type} - {video_name}{epoch_info}\nR²={r2:.4f}, MAE={mae:.4f}")
    plt.xlabel('Region')
    plt.ylabel('Interest Value')
    plt.ylim(0, 60)
    plt.legend()
    plt.grid(alpha=0.3)

    epoch_suffix = f"_epoch{epoch}" if epoch else ""
    plot_path = os.path.join(save_dir, f'{dataset_type}_{video_name}{epoch_suffix}_Prediction.png')
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"可视化保存至: {plot_path}")

    result = {'video_name': video_name, 'r2': r2, 'mae': mae, 'y_true': y_true, 'y_pred': y_pred}
    if permutation_test:
        result.update({
            'perm_mean_std': mean_std,
            'perm_max_std': max_std,
            'perm_max_abs_diff': max_abs_diff,
            'perm_std_per_region': std_perm.tolist(),
            'perm_max_diff_per_region': max_diff.tolist()
        })
    return result


def evaluate_dataset(model, datasets, video_names, dataset_type, return_all=False):
    """
    评估整个数据集
    return_all: 如果为True，返回 (平均MAE, 平均R², 所有样本的预测值列表, 所有样本的真实值列表)
    """
    total_mae = 0.0
    total_r2 = 0.0
    all_preds = []
    all_trues = []
    for ds, name in zip(datasets, video_names):
        tensor, mask, labels = ds[0]
        tensor = tensor.unsqueeze(0).to(device)
        mask = mask.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(tensor, mask).squeeze(0).cpu().numpy()
        true = labels.numpy()
        mae = mean_absolute_error(true, pred)
        r2 = r2_score(true, pred)
        total_mae += mae
        total_r2 += r2
        if return_all:
            all_preds.append(pred)
            all_trues.append(true)
    n = len(datasets)
    if return_all:
        return total_mae / n, total_r2 / n, all_preds, all_trues
    else:
        return total_mae / n, total_r2 / n


# ===================== 新增：绘制每轮汇总图 =====================
def plot_epoch_summary(train_preds, train_trues, test_preds, test_trues, epoch, save_dir="evaluation_results"):
    """
    绘制训练集和测试集在某一轮的平均预测曲线（带标准差误差条）
    train_preds: 列表，每个元素是一个样本的预测值 (5,)
    train_trues: 列表，每个元素是一个样本的真实值 (5,)
    类似 test_preds, test_trues
    """
    os.makedirs(save_dir, exist_ok=True)
    interest_cols = ['10%', '20%', '30%', '40%', '50%']

    # 转换为数组 (num_samples, 5)
    train_preds = np.array(train_preds)
    train_trues = np.array(train_trues)
    test_preds = np.array(test_preds)
    test_trues = np.array(test_trues)

    # 计算平均值和标准差
    train_pred_mean = np.mean(train_preds, axis=0)
    train_pred_std = np.std(train_preds, axis=0)
    train_true_mean = np.mean(train_trues, axis=0)
    train_true_std = np.std(train_trues, axis=0)

    test_pred_mean = np.mean(test_preds, axis=0)
    test_pred_std = np.std(test_preds, axis=0)
    test_true_mean = np.mean(test_trues, axis=0)
    test_true_std = np.std(test_trues, axis=0)

    # 创建子图：训练集和测试集左右并排
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # 训练集
    ax1.errorbar(interest_cols, train_true_mean, yerr=train_true_std, fmt='o-', color='blue',
                 label='True (mean±std)', capsize=5, markersize=6)
    ax1.errorbar(interest_cols, train_pred_mean, yerr=train_pred_std, fmt='s--', color='orange',
                 label='Pred (mean±std)', capsize=5, markersize=6)
    ax1.set_title(f'Training Set (Epoch {epoch})\nSamples: {len(train_preds)}')
    ax1.set_xlabel('Region')
    ax1.set_ylabel('Interest Value')
    ax1.set_ylim(0, 60)
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 测试集
    ax2.errorbar(interest_cols, test_true_mean, yerr=test_true_std, fmt='o-', color='blue',
                 label='True (mean±std)', capsize=5, markersize=6)
    ax2.errorbar(interest_cols, test_pred_mean, yerr=test_pred_std, fmt='s--', color='orange',
                 label='Pred (mean±std)', capsize=5, markersize=6)
    ax2.set_title(f'Test Set (Epoch {epoch})\nSamples: {len(test_preds)}')
    ax2.set_xlabel('Region')
    ax2.set_ylabel('Interest Value')
    ax2.set_ylim(0, 60)
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, f'Epoch_{epoch}_Summary.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"轮次 {epoch} 汇总图已保存至: {save_path}")


# ===================== 训练循环（增加每轮绘图） =====================
def train_model(model, train_datasets, train_names, test_datasets, test_names,
                epochs=100, lr=0.001, plot_interval=100):
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    loss_history = []
    train_mae_history = []
    train_r2_history = []
    test_mae_history = []
    test_r2_history = []

    best_test_mae = float('inf')
    best_epoch = 0
    patience = 1000
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for ds, _ in zip(train_datasets, train_names):
            tensor, mask, labels = ds[0]
            tensor = tensor.unsqueeze(0).to(device)  # (1,5,points,2,time)
            mask = mask.unsqueeze(0).to(device)
            labels = labels.to(device)

            pred = model(tensor, mask)
            loss = criterion(pred, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_datasets)
        loss_history.append(avg_loss)

        scheduler.step()

        # 评估训练集和测试集（只获取平均指标）
        train_mae, train_r2 = evaluate_dataset(model, train_datasets, train_names, "Training", return_all=False)
        test_mae, test_r2 = evaluate_dataset(model, test_datasets, test_names, "Test", return_all=False)

        train_mae_history.append(train_mae)
        train_r2_history.append(train_r2)
        test_mae_history.append(test_mae)
        test_r2_history.append(test_r2)

        print(f"Epoch [{epoch + 1}/{epochs}] | Loss: {avg_loss:.6f} | "
              f"Train MAE: {train_mae:.4f} R²: {train_r2:.4f} | "
              f"Test MAE: {test_mae:.4f} R²: {test_r2:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

        # 每隔 plot_interval 轮绘制一次汇总图
        if (epoch + 1) % plot_interval == 0:
            # 重新获取带所有预测值的评估结果
            _, _, train_preds, train_trues = evaluate_dataset(
                model, train_datasets, train_names, "Training", return_all=True)
            _, _, test_preds, test_trues = evaluate_dataset(
                model, test_datasets, test_names, "Test", return_all=True)
            plot_epoch_summary(train_preds, train_trues, test_preds, test_trues, epoch + 1)

        if test_mae < best_test_mae:
            best_test_mae = test_mae
            best_epoch = epoch + 1
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"  → 保存最佳模型 (Test MAE: {best_test_mae:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n早停！最佳测试MAE: {best_test_mae:.4f} (Epoch {best_epoch})")
                break

    if os.path.exists('best_model.pth'):
        model.load_state_dict(torch.load('best_model.pth'))

    return model, {
        'loss': loss_history,
        'train_mae': train_mae_history,
        'train_r2': train_r2_history,
        'test_mae': test_mae_history,
        'test_r2': test_r2_history,
        'best_epoch': best_epoch,
        'best_test_mae': best_test_mae
    }


# ===================== 绘图与汇总 =====================
def plot_curves(history, save_dir="evaluation_results"):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure()
    plt.plot(history['loss'], color='red')
    plt.title('Training Loss (MSE)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'Loss_Curve.png'), dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    epochs = range(1, len(history['train_mae']) + 1)
    plt.plot(epochs, history['train_mae'], 'o-', color='green', label='Train MAE')
    plt.plot(epochs, history['test_mae'], 's--', color='red', label='Test MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.title('MAE over Epochs')
    plt.savefig(os.path.join(save_dir, 'MAE_Curve.png'), dpi=300)
    plt.close()
    print(f"曲线保存至 {save_dir}")


def save_summary(results, dataset_type, save_dir="evaluation_results"):
    df_data = [{
        'Video': r['video_name'],
        'R2': r['r2'],
        'MAE': r['mae'],
        **{f'Pred_{i + 1}': r['y_pred'][i] for i in range(5)},
        **{f'True_{i + 1}': r['y_true'][i] for i in range(5)}
    } for r in results]

    if 'perm_mean_std' in results[0]:
        for i, r in enumerate(results):
            df_data[i].update({
                'Perm_Mean_Std': r['perm_mean_std'],
                'Perm_Max_Std': r['perm_max_std'],
                'Perm_Max_Abs_Diff': r['perm_max_abs_diff'],
                **{f'Perm_Std_{j + 1}': r['perm_std_per_region'][j] for j in range(5)},
                **{f'Perm_MaxDiff_{j + 1}': r['perm_max_diff_per_region'][j] for j in range(5)}
            })

    df = pd.DataFrame(df_data)
    path = os.path.join(save_dir, f'{dataset_type}_Summary.csv')
    df.to_csv(path, index=False, encoding='utf-8-sig')
    print(f"{dataset_type} 汇总保存至 {path}")
    return df


def plot_best_model_summary(model, test_datasets, test_names, best_epoch, save_dir="evaluation_results"):
    """绘制最佳模型在测试集上的平均预测曲线（带标准差）"""
    _, _, test_preds, test_trues = evaluate_dataset(
        model, test_datasets, test_names, "Test", return_all=True)

    os.makedirs(save_dir, exist_ok=True)
    interest_cols = ['10%', '20%', '30%', '40%', '50%']
    test_preds = np.array(test_preds)
    test_trues = np.array(test_trues)

    pred_mean = np.mean(test_preds, axis=0)
    pred_std = np.std(test_preds, axis=0)
    true_mean = np.mean(test_trues, axis=0)
    true_std = np.std(test_trues, axis=0)

    plt.figure(figsize=(10, 6))
    plt.errorbar(interest_cols, true_mean, yerr=true_std, fmt='o-', color='blue',
                 label='True (mean±std)', capsize=5, markersize=8, linewidth=2)
    plt.errorbar(interest_cols, pred_mean, yerr=pred_std, fmt='s--', color='orange',
                 label='Pred (mean±std)', capsize=5, markersize=8, linewidth=2)

    for i, (t, p) in enumerate(zip(true_mean, pred_mean)):
        plt.text(i, t + 1, f'{t:.1f}', ha='center', fontsize=10, fontweight='bold', color='blue')
        plt.text(i, p - 1.5, f'{p:.1f}', ha='center', fontsize=10, color='orange', fontweight='bold')

    plt.title(f'Best Model (Epoch {best_epoch}) - Test Set Summary\nSamples: {len(test_preds)}')
    plt.xlabel('Region')
    plt.ylabel('Interest Value')
    plt.ylim(0, 60)
    plt.legend()
    plt.grid(alpha=0.3)

    save_path = os.path.join(save_dir, 'Best_Model_Summary.png')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"最佳模型汇总图已保存至: {save_path}")


# ===================== 主程序 =====================
if __name__ == '__main__':
    ROOT_DIR = "/media/xxgjk/ZX2 1TB/视频5_蓝大_正常_result"
    all_videos = [d for d in os.listdir(ROOT_DIR) if os.path.isdir(os.path.join(ROOT_DIR, d))]
    np.random.seed(42)
    np.random.shuffle(all_videos)
    split = int(0.8 * len(all_videos))
    train_videos = all_videos[:split]
    test_videos = all_videos[split:]
    print(f"自动划分：训练集 {len(train_videos)} 个视频，测试集 {len(test_videos)} 个视频")

    # 超参数
    # POINTS_PER_FRAME = 50
    # FEAT_DIM = 128  # 降低特征维以平衡LSTM增加的计算量
    # TIME_STEPS = 16  # 保留的时间步数
    # LSTM_HIDDEN = 64  # LSTM隐藏层维度
    # EPOCHS = 1000
    # LR = 0.0005
    # PLOT_INTERVAL = 100


    # best
    POINTS_PER_FRAME = 25
    FEAT_DIM = 256  # 降低特征维以平衡LSTM增加的计算量
    TIME_STEPS = 16  # 保留的时间步数
    LSTM_HIDDEN = 128  # LSTM隐藏层维度
    EPOCHS = 1000
    LR = 0.0005
    PLOT_INTERVAL = 100

    # POINTS_PER_FRAME = 30
    # FEAT_DIM = 256  # 降低特征维以平衡LSTM增加的计算量
    # TIME_STEPS = 32  # 保留的时间步数
    # LSTM_HIDDEN = 128  # LSTM隐藏层维度
    # EPOCHS = 1000
    # LR = 0.0005
    # PLOT_INTERVAL = 100

    print("\n=== 加载训练集 ===")
    train_datasets, train_names = [], []
    for v in train_videos:
        folder = os.path.join(ROOT_DIR, v)
        try:
            ds = ShrimpVideoDataset(folder, points_per_frame=POINTS_PER_FRAME, normalize_coords=True)
            train_datasets.append(ds)
            train_names.append(v)
        except Exception as e:
            print(f"跳过 {v}: {e}")

    print("\n=== 加载测试集 ===")
    test_datasets, test_names = [], []
    for v in test_videos:
        folder = os.path.join(ROOT_DIR, v)
        try:
            ds = ShrimpVideoDataset(folder, points_per_frame=POINTS_PER_FRAME, normalize_coords=True)
            test_datasets.append(ds)
            test_names.append(v)
        except Exception as e:
            print(f"跳过 {v}: {e}")

    if len(train_datasets) == 0 or len(test_datasets) == 0:
        raise ValueError("训练集或测试集为空，请检查文件夹路径和文件完整性")

    print(f"\n训练集样本数: {len(train_datasets)}，测试集样本数: {len(test_datasets)}")

    # 初始化改进后的模型
    model = PermutationInvariantModel(
        points_per_frame=POINTS_PER_FRAME,
        time_dim=36000,
        feat_dim=FEAT_DIM,
        time_steps=TIME_STEPS,
        lstm_hidden=LSTM_HIDDEN
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n模型参数量: {total_params:,}")

    print("\n=== 开始训练 ===")
    model, history = train_model(
        model, train_datasets, train_names,
        test_datasets, test_names,
        epochs=EPOCHS, lr=LR, plot_interval=PLOT_INTERVAL
    )

    plot_curves(history)

    print("\n=== 最终评估（不含置换测试） ===")
    train_results = []
    for ds, name in zip(train_datasets, train_names):
        res = evaluate_single_video(model, ds, name, "Training", epoch=history['best_epoch'])
        train_results.append(res)
    test_results = []
    for ds, name in zip(test_datasets, test_names):
        res = evaluate_single_video(model, ds, name, "Test", epoch=history['best_epoch'])
        test_results.append(res)

    save_summary(train_results, "Training_Set")
    save_summary(test_results, "Test_Set")

    print("\n=== 测试集置换不变性测试 ===")
    test_perm_results = []
    for ds, name in zip(test_datasets, test_names):
        res = evaluate_single_video(model, ds, name, "Test_Perm", epoch=history['best_epoch'],
                                    permutation_test=True, num_permutations=20)
        test_perm_results.append(res)
    save_summary(test_perm_results, "Test_Set_Permutation")

    # 绘制最佳模型汇总图
    plot_best_model_summary(model, test_datasets, test_names, history['best_epoch'])

    print(f"\n训练完成！最佳测试MAE: {history['best_test_mae']:.4f} (Epoch {history['best_epoch']})")