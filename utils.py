# *_*coding:utf-8 *_*
import os
import numpy as np
import torch
from torch.autograd import Variable
from tqdm import tqdm
from collections import defaultdict
import pandas as pd
from torch.utils.data import DataLoader
from dataloader import generate_plyfile, plydataset
from Bifocal import Bifocal

import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm import tqdm
import torch
from torch.autograd import Variable
import os
from scipy.spatial import KDTree
import torch.nn.functional as F

def compute_cat_iou(pred,target,iou_tabel):  # pred [B,N,C] target [B,N]
    iou_list = []
    target = target.cpu().data.numpy()
    for j in range(pred.size(0)):
        batch_pred = pred[j]  # batch_pred [N,C]
        batch_target = target[j]  # batch_target [N]
        batch_choice = batch_pred.data.max(1)[1].cpu().data.numpy()  # index of max value  batch_choice [N]
        for cat in np.unique(batch_target):
            # intersection = np.sum((batch_target == cat) & (batch_choice == cat))
            # union = float(np.sum((batch_target == cat) | (batch_choice == cat)))
            # iou = intersection/union if not union ==0 else 1
            I = np.sum(np.logical_and(batch_choice == cat, batch_target == cat))
            U = np.sum(np.logical_or(batch_choice == cat, batch_target == cat))
            if U == 0:
                iou = 1  # If the union of groundtruth and prediction points is empty, then count part IoU as 1
            else:
                iou = I / float(U)
            iou_tabel[cat,0] += iou
            iou_tabel[cat,1] += 1
            iou_list.append(iou)
    return iou_tabel,iou_list

def compute_overall_iou(pred, target, num_classes):
    shape_ious = []
    pred_np = pred.cpu().data.numpy()
    target_np = target.cpu().data.numpy()
    for shape_idx in range(pred.size(0)):
        part_ious = []
        for part in range(num_classes):
            I = np.sum(np.logical_and(pred_np[shape_idx].max(1) == part, target_np[shape_idx] == part))
            U = np.sum(np.logical_or(pred_np[shape_idx].max(1) == part, target_np[shape_idx] == part))
            if U == 0:
                iou = 1 #If the union of groundtruth and prediction points is empty, then count part IoU as 1
            else:
                iou = I / float(U)
            part_ious.append(iou)
        shape_ious.append(np.mean(part_ious))
    return shape_ious
# 确保已经导入了必要的库
import torch
import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm import tqdm
from torch.autograd import Variable
import os

# 假设您有 generate_plyfile 和 compute_cat_iou 这两个函数
# from your_utils import generate_plyfile, compute_cat_iou

def test_semseg(model, loader, num_classes=8, gpu=True, generate_ply=False, epoch=-1, time="-1"):
    '''
    Input
    :param model:
    :param loader:
    :param num_classes:
    :param pointnet2:
    Output
    metrics: metrics['accuracy']-> overall accuracy
             metrics['iou']-> overall mean Iou
    mIoU: overall mean IoU calculated from category IoUs
    cat_iou: IoU for each category
    per_sample_results: A dict containing acc, mIoU, mDice for each sample.
    '''
    # --- 原有的变量初始化 ---
    iou_tabel = np.zeros((num_classes, 3))
    metrics = defaultdict(lambda: list())
    hist_acc = []
    
    # --- 新增：用于存储每个样本指标的字典 ---
    per_sample_results = {}

    model.eval() # 设置为评估模式

    for batch_id, (index, points, label_face, label_face_onehot, name, raw_points_face) in tqdm(enumerate(loader),
                                                                                                total=len(loader),
                                                                                                smoothing=0.9):
        batchsize, num_point, _ = points.size()
        # 假设 batch_size 始终为 1，这在点云评估中很常见
        sample_name = name[0] 
        
        points_face = raw_points_face[0].numpy()
        index_face = index[0].numpy()
        coordinate = points.transpose(2, 1)
        # normal = points[:, :, 12:] # 这几行在原始代码中未被使用
        # centre = points[:, :, 9:12]
        label_face = label_face[:, :, 0]

        if gpu:
            coordinate, label_face = Variable(coordinate.float()).cuda(), Variable(label_face.long()).cuda()
        else:
            coordinate, label_face = Variable(coordinate.float()), Variable(label_face.long())

        with torch.no_grad():
            pred = model(coordinate)

        # --- 原有的整体指标计算部分 (保持不变) ---
        iou_tabel, iou_list = compute_cat_iou(pred, label_face, iou_tabel)
        pred_flat = pred.contiguous().view(-1, num_classes)
        label_flat = label_face.view(-1, 1)[:, 0]
        pred_choice = pred_flat.data.max(1)[1]
        correct = pred_choice.eq(label_flat.data).cpu().sum()
        metrics['accuracy'].append(correct.item() / (batchsize * num_point))
        
        # --- 新增：为当前样本计算 acc, mIoU, mDice ---
        # 1. 计算当前样本的 acc
        sample_acc = correct.item() / (batchsize * num_point)

        # 2. 计算当前样本的 mIoU 和 mDice
        pred_np = pred_choice.cpu().numpy()
        label_np = label_flat.cpu().numpy()
        
        # 为当前样本构建混淆矩阵
        sample_conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)
        np.add.at(sample_conf_mat, (label_np, pred_np), 1)
        
        # 从混淆矩阵计算 IoU
        intersection = np.diag(sample_conf_mat)
        union = np.sum(sample_conf_mat, axis=1) + np.sum(sample_conf_mat, axis=0) - np.diag(sample_conf_mat)
        # 避免除以零
        iou = intersection / (union + 1e-8)
        sample_miou = np.nanmean(iou) # 使用 nanmean 忽略NaN值 (当某个类别在真值和预测中都未出现时)

        # 从混淆矩阵计算 Dice Score
        dice = (2 * intersection) / (np.sum(sample_conf_mat, axis=1) + np.sum(sample_conf_mat, axis=0) + 1e-8)
        sample_mdice = np.nanmean(dice)
        
        # 3. 存储并打印当前样本的结果
        per_sample_results[sample_name] = {
            'acc': sample_acc,
            'mIoU': sample_miou,
            'mDice': sample_mdice
        }
        print(f"  - Sample: {sample_name} | Acc: {sample_acc:.4f}, mIoU: {sample_miou:.4f}, mDice: {sample_mdice:.4f}")
        
        # --- 原有的 PLY 文件生成部分 (保持不变) ---
        label_face_for_ply = pred_choice.cpu().reshape(pred_choice.shape[0], 1)
        if generate_ply and epoch % 20 == 0:
            output_dir = f"inference_results_ply/{time}"
            os.makedirs(output_dir, exist_ok=True)
            save_path = f"{output_dir}/epoch{epoch}_{name[0].rsplit('.', 1)[0]}.ply"
            generate_plyfile(index_face, points_face, label_face_for_ply, path=save_path)

    # --- 原有的整体指标后处理 (保持不变) ---
    iou_tabel[:, 2] = iou_tabel[:, 0] / iou_tabel[:, 1]
    hist_acc += metrics['accuracy']
    metrics['accuracy'] = np.mean(metrics['accuracy'])
    metrics['iou'] = np.mean(iou_tabel[:, 2])
    iou_tabel = pd.DataFrame(iou_tabel, columns=['iou', 'count', 'mean_iou'])
    iou_tabel['Category_IOU'] = ["label%d" % (i) for i in range(num_classes)]
    cat_iou = iou_tabel.groupby('Category_IOU')['mean_iou'].mean()
    mIoU = np.mean(cat_iou)

    # --- 修改返回值，增加 per_sample_results ---
    return metrics, mIoU, cat_iou, per_sample_results


# def _post_process_by_cluster_size(pos, pred_labels, min_points_threshold):
#     """Core logic to filter small, isolated clusters."""
#     pos_np = pos.numpy()
#     labels_np = pred_labels.numpy()
#     background_label = 0
#     processed_labels = np.copy(labels_np)
#     kdtree = KDTree(pos_np)
#     unique_labels = np.unique(labels_np)

#     for label in unique_labels:
#         if label == background_label:
#             continue
#         class_indices = np.where(labels_np == label)[0]
#         if len(class_indices) == 0:
#             continue

#         visited = set()
#         clusters = []
#         for i in range(len(class_indices)):
#             idx = class_indices[i]
#             if idx not in visited:
#                 cluster = []
#                 q = [idx]
#                 visited.add(idx)
#                 head = 0
#                 while head < len(q):
#                     current_idx = q[head]
#                     head += 1
#                     cluster.append(current_idx)
#                     _, neighbors_indices = kdtree.query(pos_np[current_idx], k=20)
#                     for neighbor_idx in neighbors_indices:
#                         if neighbor_idx not in visited and labels_np[neighbor_idx] == label:
#                             visited.add(neighbor_idx)
#                             q.append(neighbor_idx)
#                 clusters.append(cluster)

#         for cluster in clusters:
#             if len(cluster) < min_points_threshold:
#                 for point_idx in cluster:
#                     _, neighbor_indices = kdtree.query(pos_np[point_idx], k=6)
#                     neighbor_labels = [processed_labels[n_idx] for n_idx in neighbor_indices[1:] if processed_labels[n_idx] != label]
#                     if len(neighbor_labels) > 0:
#                         processed_labels[point_idx] = max(set(neighbor_labels), key=neighbor_labels.count)
#                     else:
#                         processed_labels[point_idx] = background_label

#     return torch.from_numpy(processed_labels)

# def post_process_predictions(pred_labels, pos_3d, min_points_threshold=50):
#     """Wrapper to apply post-processing on a batch."""
#     processed_labels_list = []
#     for i in range(pred_labels.shape[0]):
#         pos_i = pos_3d[i].transpose(0, 1).cpu()
#         labels_i = pred_labels[i].cpu()
#         processed_labels_i = _post_process_by_cluster_size(pos_i, labels_i, min_points_threshold)
#         processed_labels_list.append(processed_labels_i)
#     return torch.stack(processed_labels_list, dim=0).to(pred_labels.device)


# ==============================================================================
# Your Modified test_semseg Function
# ==============================================================================

# def test_semseg(model, loader, num_classes=8, gpu=True, generate_ply=False, epoch=-1, time="-1"):
#     iou_tabel = np.zeros((num_classes, 3))
#     metrics = defaultdict(lambda: list())
#     hist_acc = []
    
#     # ---[MODIFICATION]--- Add model.eval() and torch.no_grad() for safety and efficiency
#     model.eval()
#     with torch.no_grad():
#         for batch_id, (index, points, label_face, label_face_onehot, name, raw_points_face) in tqdm(enumerate(loader), total=len(loader), smoothing=0.9):
#             batchsize, num_point, _ = points.size()
#             points_face = raw_points_face[0].numpy()
#             index_face = index[0].numpy()

#             coordinate = points.transpose(2, 1).float().cuda()
#             target_labels = label_face[:, :, 0].long().cuda() # Ground truth labels

#             # ---[MODIFICATION]--- This block is rewritten for clarity and to add post-processing
#             # 1. Get raw scores from the model
#             pred_scores = model(coordinate) # Shape: [B, C, N]
#             pred_scores = pred_scores.transpose(1,2)
#             # 2. Get initial predictions from scores
#             pred_labels_initial = torch.argmax(pred_scores, dim=1) # Shape: [B, N]

#             # 3. Apply post-processing to get clean labels
#             pos_3d = coordinate[:, 9:12, :]
#             final_pred_labels = post_process_predictions(pred_labels_initial, pos_3d) # Shape: [B, N]

#             # 4. Calculate IoU using the CLEANED labels
#             # We convert cleaned labels back to one-hot scores to use your existing `compute_cat_iou`
#             final_pred_scores = F.one_hot(final_pred_labels, num_classes=num_classes).permute(0, 2, 1).float()
#             iou_tabel, iou_list = compute_cat_iou(final_pred_scores.transpose(1,2), target_labels, iou_tabel)

#             # 5. Calculate Accuracy using the CLEANED labels
#             correct = final_pred_labels.eq(target_labels.data).cpu().sum()
#             metrics['accuracy'].append(correct.item() / (batchsize * num_point))
            
#             # 6. Prepare labels for PLY generation using the CLEANED labels
#             labels_for_ply = final_pred_labels.view(-1, 1).cpu()
#             # ---[MODIFICATION END]---

#             if generate_ply and epoch % 20 == 0:
#                 output_dir = f"inference_results_ply/{time}"
#                 os.makedirs(output_dir, exist_ok=True)
#                 save_path = f"{output_dir}/epoch{epoch}_{name[0].rsplit('.', 1)[0]}.ply"
#                 generate_plyfile(index_face, points_face, labels_for_ply, path=save_path)

#     # ---[NO CHANGE BELOW THIS LINE]---
#     iou_tabel[:, 2] = iou_tabel[:, 0] / iou_tabel[:, 1]
#     hist_acc += metrics['accuracy']
#     metrics['accuracy'] = np.mean(metrics['accuracy'])
#     metrics['iou'] = np.mean(iou_tabel[:, 2])
#     iou_tabel = pd.DataFrame(iou_tabel, columns=['iou', 'count', 'mean_iou'])
#     iou_tabel['Category_IOU'] = ["label%d" % (i) for i in range(num_classes)]
#     cat_iou = iou_tabel.groupby('Category_IOU')['mean_iou'].mean()
#     mIoU = np.mean(cat_iou)

#     return metrics, mIoU, cat_iou

if __name__ == "__main__":
    model = Bifocal(in_channels=12, output_channels=15, k=16)
    model.cuda()  # 使用GPU
    model.eval()  
    
    
    model_ckpt = "./experiment/maiqi/checkpoints/2025-07-15_20-44/coordinate_200_0.984203.pth"
    state_dict = torch.load(model_ckpt)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_k = k[7:]  # 去除 module.
        else:
            new_k = k
        new_state_dict[new_k] = v
    model.load_state_dict(new_state_dict)
    
    test_dataset = plydataset("/home/twinkle/数据集/牙齿点云/ToothDataFromLab/ObjFile/raw/ply/test")  # 替换为你的测试数据路径
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True, num_workers=1)

    # ---------- 4. 执行预测 ----------
    from datetime import datetime
    time_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics, mIoU, cat_iou = test_semseg(model, test_loader, num_classes=15, generate_ply=True, epoch=0, time=time_tag)

    print("==> Evaluation Results:")
    print("Overall Accuracy:", metrics['accuracy'])
    print("Mean IoU:", mIoU)
    print("Per-class IoU:")
    print(cat_iou)