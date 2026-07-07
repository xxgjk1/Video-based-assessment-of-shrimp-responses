import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score, mean_absolute_error
import warnings
import itertools

warnings.filterwarnings('ignore')

# 设置环境变量减少显存碎片
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# ===================== 数据集：从预处理后的.pt 文件加载 =====================
class PreprocessedShrimpDataset(Dataset):
    """
    从预处理后的.pt 文件加载数据
    每个.pt 文件包含：tensor, mask, labels, video_name

    corrupt_prob:
        用于控制是否模拟“框不足5个”的情况。
        若触发，则随机选 1~2 个框，将对应 tensor / mask / label 全部置 0。
    """

    def __init__(self, pt_file_path, corrupt_prob=1.0):
        self.pt_file_path = pt_file_path
        data = torch.load(pt_file_path)

        # clone，避免直接修改原始加载内容
        self.tensor = data['tensor'].clone()   # (5, points_per_frame, 2, total_frames)
        self.mask = data['mask'].clone()       # (5, total_frames)
        self.labels = data['labels'].clone()   # (5,)

        # ========== 模拟“框不足5个” ==========
        # 按概率决定是否进行缺框模拟
        if np.random.rand() < corrupt_prob:
            # 随机选 1~2 个框的索引
            num_corrupt = np.random.choice([1, 2])
            corrupt_indices = np.random.choice(5, num_corrupt, replace=False)

            for idx in corrupt_indices:
                # 缺失框：对应框的所有坐标置 0
                self.tensor[idx].zero_()

                # 对应框的时间掩码也置 0，表示该框整体无效
                self.mask[idx].zero_()

                # 对应标签置 0
                self.labels[idx] = 0.0

        self.video_name = data.get(
            'video_name',
            os.path.basename(pt_file_path).replace('.pt', '')
        )

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return (self.tensor, self.mask, self.labels)


class PreprocessedShrimpDatasetBatched(Dataset):
    """
    从多个.pt 文件加载数据，支持批量加载
    """

    def __init__(self, pt_file_paths):
        """
        Args:
            pt_file_paths: .pt 文件路径列表
        """
        self.pt_file_paths = pt_file_paths
        self.samples = []

        for pt_path in pt_file_paths:
            data = torch.load(pt_path)
            self.samples.append({
                'tensor': data['tensor'],
                'mask': data['mask'],
                'labels': data['labels'],
                'video_name': data.get('video_name', os.path.basename(pt_path).replace('.pt', ''))
            })

        print(f"已加载 {len(self.samples)} 个样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return (sample['tensor'], sample['mask'], sample['labels'], sample['video_name'])


# ===================== 改进的置换不变性模型（保留时间维度 + 时序建模） =====================
class PermutationInvariantModel(nn.Module):
    """
    输入：(batch, 5, points_per_frame, 2, time_dim)
    输出：(batch, 5) 每个框的预测值
    特点：
    - 共享 3D 卷积提取每个框的时空特征，保留时间维度
    - 时序模型（LSTM）处理帧间动态
    - 全局最大池化聚合框间信息，与局部特征融合
    """

    def __init__(self, points_per_frame=50, time_dim=36000, feat_dim=256, time_steps=16, lstm_hidden=128):
        super().__init__()
        self.time_steps = time_steps
        self.feat_dim = feat_dim

        # 3D 卷积：逐步压缩空间（points, 2）并保留时间维度，最终输出 (batch, feat_dim, 1, 1, time_steps)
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

        # 时序模型：双向 LSTM 处理时间序列
        self.lstm = nn.LSTM(
            input_size=feat_dim,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )
        # LSTM 输出维度为 lstm_hidden * 2（双向）
        lstm_out_dim = lstm_hidden * 2

        # 将 LSTM 输出映射回 feat_dim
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
def evaluate_single_video(model, dataset, video_name, dataset_type="Unknown", save_dir="evaluation_results2",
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
    print(f"真实：{y_true}")
    print(f"预测：{np.round(y_pred, 2)}")
    print(f"R²: {r2:.4f}, MAE: {mae:.4f}")

    if permutation_test:
        print(f"置换不变性测试（{len(perm_preds)}个排列）：")
        print(f"  各区域预测标准差：{np.round(std_perm, 3)}")
        print(f"  与原始预测最大差异：{np.round(max_diff, 3)}")
        print(f"  平均标准差：{mean_std:.4f}, 最大标准差：{max_std:.4f}, 最大绝对差异：{max_abs_diff:.4f}")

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
    print(f"可视化保存至：{plot_path}")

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
    return_all: 如果为 True，返回 (平均 MAE, 平均 R², 所有样本的预测值列表，所有样本的真实值列表)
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
def plot_epoch_summary(train_preds, train_trues, test_preds, test_trues, epoch, save_dir="evaluation_results2"):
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
    print(f"轮次 {epoch} 汇总图已保存至：{save_path}")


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

    # ========== 关键修改1：删除最佳模型相关变量 ==========
    # 移除 best_test_mae、best_epoch、patience、patience_counter 定义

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

        # ========== 关键修改2：删除最佳模型保存/早停逻辑 ==========
        # 移除整个 if test_mae < best_test_mae: 分支及早停判断

    # ========== 关键修改3：删除加载最佳模型逻辑，改为保存最后一轮模型 ==========
    # 移除 if os.path.exists('best_model.pth'): 分支
    torch.save(model.state_dict(), 'last_epoch_model.pth')  # 保存最后一轮模型
    print(f"已保存最后一轮模型至 last_epoch_model.pth")

    return model, {
        'loss': loss_history,
        'train_mae': train_mae_history,
        'train_r2': train_r2_history,
        'test_mae': test_mae_history,
        'test_r2': test_r2_history,
        # ========== 关键修改4：移除 best_epoch/best_test_mae，补充最后一轮信息 ==========
        'last_epoch': epochs,
        'last_test_mae': test_mae,
        'last_test_r2': test_r2
    }


# ===================== 绘图与汇总 =====================
def plot_curves(history, save_dir="evaluation_results2"):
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


def save_summary(results, dataset_type, save_dir="evaluation_results3"):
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


def plot_best_model_summary(model, test_datasets, test_names, best_epoch, save_dir="evaluation_results2"):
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
    print(f"最佳模型汇总图已保存至：{save_path}")


# ===================== 主程序 =====================
if __name__ == '__main__':
    # 配置路径
    DATASET_DIR = "dataset"  # 预处理后的数据集目录

    # 超参数（与 preprocess_dataset.py 保持一致）
    POINTS_PER_FRAME = 25
    FEAT_DIM = 256
    TIME_STEPS = 16
    LSTM_HIDDEN = 128
    EPOCHS = 1000
    LR = 0.0005
    PLOT_INTERVAL = 100

    print("\n=== 加载预处理后的数据集 ===")

    # 加载划分信息
    split_info_path = os.path.join(DATASET_DIR, 'split_info.pt')
    if not os.path.exists(split_info_path):
        raise FileNotFoundError(f"未找到划分信息文件：{split_info_path}")

    split_info = torch.load(split_info_path)
    train_videos = split_info['train_videos']
    test_videos = split_info['test_videos']

    print(f"训练集：{len(train_videos)} 个视频")
    print(f"测试集：{len(test_videos)} 个视频")

    # 加载训练集
    print("\n=== 加载训练集数据 ===")
    train_datasets, train_names = [], []
    for video_name in train_videos:
        pt_path = os.path.join(DATASET_DIR, f"{video_name}.pt")
        if os.path.exists(pt_path):
            ds = PreprocessedShrimpDataset(pt_path, corrupt_prob=1.0)  # 训练集模拟缺框
            train_datasets.append(ds)
            train_names.append(video_name)
        else:
            print(f"警告：{video_name} 的.pt 文件不存在，跳过")

    # 加载测试集
    print("\n=== 加载测试集数据 ===")
    test_datasets, test_names = [], []
    for video_name in test_videos:
        pt_path = os.path.join(DATASET_DIR, f"{video_name}.pt")
        if os.path.exists(pt_path):
            ds = PreprocessedShrimpDataset(pt_path, corrupt_prob=1.0)  # 测试集也模拟缺框，验证缺框预测表现
            # ds = PreprocessedShrimpDataset(pt_path, corrupt_prob=0.0)  # 测试集不模拟缺框，验证泛化
            test_datasets.append(ds)
            test_names.append(video_name)
        else:
            print(f"警告：{video_name} 的.pt 文件不存在，跳过")

    if len(train_datasets) == 0 or len(test_datasets) == 0:
        raise ValueError("训练集或测试集为空，请检查数据集是否已正确预处理")

    print(f"\n训练集样本数：{len(train_datasets)}，测试集样本数：{len(test_datasets)}")

    # 初始化模型
    model = PermutationInvariantModel(
        points_per_frame=POINTS_PER_FRAME,
        time_dim=36000,
        feat_dim=FEAT_DIM,
        time_steps=TIME_STEPS,
        lstm_hidden=LSTM_HIDDEN
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n模型参数量：{total_params:,}")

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
        # ========== 关键修改5：将 history['best_epoch'] 改为 history['last_epoch'] ==========
        res = evaluate_single_video(model, ds, name, "Training", epoch=history['last_epoch'])
        train_results.append(res)
    test_results = []
    for ds, name in zip(test_datasets, test_names):
        res = evaluate_single_video(model, ds, name, "Test", epoch=history['last_epoch'])
        test_results.append(res)

    save_summary(train_results, "Training_Set")
    save_summary(test_results, "Test_Set")

    print("\n=== 测试集置换不变性测试 ===")
    test_perm_results = []
    for ds, name in zip(test_datasets, test_names):
        res = evaluate_single_video(model, ds, name, "Test_Perm", epoch=history['last_epoch'],
                                    permutation_test=True, num_permutations=20)
        test_perm_results.append(res)
    save_summary(test_perm_results, "Test_Set_Permutation")

    # ========== 关键修改6：绘制最后一轮模型汇总图 ==========
    plot_best_model_summary(model, test_datasets, test_names, history['last_epoch'])

    # ========== 关键修改7：打印最后一轮信息而非最佳模型 ==========
    print(f"\n训练完成！最后一轮测试 MAE: {history['last_test_mae']:.4f} (Epoch {history['last_epoch']})")