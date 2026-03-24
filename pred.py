import torch
from torch.utils.data import DataLoader
from dataloader import plydataset, generate_plyfile
from Bifocal import Bifocal
from tqdm import tqdm
import numpy as np
import datetime
import os
import pandas as pd

def calculate_and_update_metrics(pred, target, global_iou_table, global_dice_table, num_classes):
    pred_choice = pred.data.max(1)[1].cpu().numpy()
    target_np = target.cpu().numpy()
    
    correct_points = np.sum(pred_choice == target_np)
    total_points = target_np.size
    per_tooth_acc = correct_points / float(total_points) if total_points != 0 else 1.0

    per_tooth_iou_list = []
    per_tooth_dice_list = []
    present_classes = np.unique(target_np)
    
    if present_classes.size == 0:
        per_tooth_miou = 1.0
        per_tooth_mdice = 1.0
    else:
        for cat in present_classes:
            I = np.sum(np.logical_and(pred_choice == cat, target_np == cat))
            U = np.sum(np.logical_or(pred_choice == cat, target_np == cat))
            iou = I / float(U) if U != 0 else 1.0
            per_tooth_iou_list.append(iou)
            
            gt_size = np.sum(target_np == cat)
            pred_size = np.sum(pred_choice == cat)
            dice = (2.0 * I) / (gt_size + pred_size) if (gt_size + pred_size) != 0 else 1.0
            per_tooth_dice_list.append(dice)

        per_tooth_miou = np.mean(per_tooth_iou_list)
        per_tooth_mdice = np.mean(per_tooth_dice_list)

    for cat in range(num_classes):
        gt_mask = (target_np == cat)
        pred_mask = (pred_choice == cat)
        
        if np.sum(gt_mask) > 0 or np.sum(pred_mask) > 0:
            I = np.sum(np.logical_and(pred_mask, gt_mask))
            U = np.sum(np.logical_or(pred_mask, gt_mask))
            iou = I / float(U) if U != 0 else 1.0
            global_iou_table[cat, 0] += iou
            global_iou_table[cat, 1] += 1
            
            global_dice_table[cat, 0] += I
            global_dice_table[cat, 1] += np.sum(gt_mask)
            global_dice_table[cat, 2] += np.sum(pred_mask)
            
    return global_iou_table, global_dice_table, per_tooth_miou, per_tooth_mdice, per_tooth_acc


def main():
    MODEL_PATH = ""
    TEST_DATA_PATH = "data/test"
    NUM_CLASSES = 15
    IN_CHANNELS = 12
    K_NEIGHBORS = 24
    STATS_PATH = "Datalab_stats.pt"

    print(f"Loading model from: {MODEL_PATH}")
    model = Bifocal(in_channels=IN_CHANNELS, output_channels=NUM_CLASSES, k=K_NEIGHBORS).cuda()
    
    state_dict = torch.load(MODEL_PATH, map_location='cuda:0')
    if list(state_dict.keys())[0].startswith('module.'):
        model.load_state_dict({k[7:]: v for k, v in state_dict.items()})
    else:
        model.load_state_dict(state_dict)

    model.eval()

    print(f"Loading data from: {TEST_DATA_PATH}")
    test_dataset = plydataset(path=TEST_DATA_PATH, stats_path=STATS_PATH)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    global_iou_table = np.zeros((NUM_CLASSES, 2))
    global_dice_table = np.zeros((NUM_CLASSES, 3))
    per_tooth_results = []
    
    with torch.no_grad():
        for index, points, label_face, _, name, raw_points_face in tqdm(test_loader, desc="Testing"):
            coordinate = points.transpose(2, 1).float().cuda()
            target_labels = label_face.long().cuda()[:, :, 0]
            
            pred = model(coordinate)[0]
            target_labels_single = target_labels[0]
            
            global_iou_table, global_dice_table, per_tooth_miou, per_tooth_mdice, per_tooth_acc = calculate_and_update_metrics(
                pred, target_labels_single, global_iou_table, global_dice_table, NUM_CLASSES
            )

            per_tooth_results.append({
                'name': name[0], 
                'mIoU': per_tooth_miou, 
                'mDice': per_tooth_mdice,
                'Accuracy': per_tooth_acc
            })

    global_iou_table[:, 1][global_iou_table[:, 1] == 0] = 1
    class_ious = global_iou_table[:, 0] / global_iou_table[:, 1]
    overall_miou = np.mean(class_ious)

    denominator = global_dice_table[:, 1] + global_dice_table[:, 2]
    denominator[denominator == 0] = 1
    class_dices = (2 * global_dice_table[:, 0]) / denominator
    overall_mdice = np.mean(class_dices)

    if per_tooth_results:
        results_df = pd.DataFrame(per_tooth_results)
        sorted_df = results_df.sort_values(by='mIoU', ascending=False)
        overall_avg_acc = results_df['Accuracy'].mean()
    else:
        overall_avg_acc = 0.0

    print(f"\nFINAL Overall Mean IoU (mIoU): {overall_miou:.6f}")
    print(f"FINAL Overall Mean Dice (mDice):   {overall_mdice:.6f}")
    print(f"FINAL Overall Average Accuracy:  {overall_avg_acc:.6f}\n")

if __name__ == '__main__':
    main()