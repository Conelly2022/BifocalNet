from dataloader import plydataset
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import time
import numpy as np
import os
from tensorboardX import SummaryWriter
from torch.autograd import Variable
from pathlib import Path
import torch.nn.functional as F
import datetime
import logging
from utils import test_semseg
from Bifocal import Bifocal
from Bifocal import knn
import random
import datetime
from torch.amp import autocast, GradScaler

import torch
import torch.nn as nn
import torch.nn.functional as F

class SmoothnessLoss(nn.Module):
    def __init__(self, k=16, weight=0.1):
        super(SmoothnessLoss, self).__init__()
        self.k = k
        self.weight = weight

    def forward(self, pos, log_probs):
        knn_idx = knn(pos, k=self.k)
        B, N, C = log_probs.shape
        log_probs = log_probs.transpose(1,2)
        knn_idx_flat = knn_idx.reshape(B, 1, N * self.k).expand(B, C, N * self.k)
        log_probs_neighbors = torch.gather(log_probs, 2, knn_idx_flat).view(B, C, N, self.k)
        log_probs_neighbors_mean = log_probs_neighbors.mean(dim=3)
        log_probs_center = log_probs
        loss = F.mse_loss(log_probs_center, log_probs_neighbors_mean)
        return self.weight * loss


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = '0,1'

    """-------------------------- parameters --------------------------------------"""
    batch_size = 2
    k = 24

    """--------------------------- create Folder ----------------------------------"""
    timestr = str(datetime.datetime.now().strftime('%Y-%m-%d_%H-%M'))
    experiment_dir = Path('./experiment/')
    experiment_dir.mkdir(exist_ok=True)
    current_time = str(datetime.datetime.now().strftime('%m-%d_%H-%M'))
    file_dir = Path(str(experiment_dir) + '/maiqi')
    file_dir.mkdir(exist_ok=True)
    log_dir, checkpoints = file_dir.joinpath('logs/'), file_dir.joinpath('checkpoints').joinpath(timestr)
    log_dir.mkdir(exist_ok=True)
    checkpoints.mkdir(exist_ok=True)

    formatter = logging.Formatter('%(name)s - %(message)s')
    logger = logging.getLogger("all")
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(str(log_dir) + '/log.txt')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    writer = SummaryWriter(file_dir.joinpath('tensorboard').joinpath(timestr))

    """-------------------------------- Dataloader --------------------------------"""
    train_dataset = plydataset("data/train")
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    test_dataset = plydataset("data/test")
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True, num_workers=1)

    """--------------------------- Build Network and optimizer----------------------"""
    model = Bifocal(in_channels=12, output_channels=15, k=k)
    model = torch.nn.DataParallel(model, device_ids=[0])
    model.cuda()
    optimizer = torch.optim.Adam(
    model.parameters(),
        lr=1e-3,
        betas=(0.9, 0.999),
        weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    main_criterion = torch.nn.NLLLoss()
    smooth_criterion = SmoothnessLoss(k=k, weight=0.1)

    """------------------------------------- train --------------------------------"""
    logger.info("------------------train------------------")
    logger.info(timestr)
    best_acc = 0
    LEARNING_RATE_CLIP = 1e-5
    his_loss = []
    his_smotth = []


    for epoch in range(0, 201):
        lr = max(optimizer.param_groups[0]['lr'], LEARNING_RATE_CLIP)
        optimizer.param_groups[0]['lr'] = lr
        for i, data in tqdm(enumerate(train_loader, 0), total=len(train_loader), smoothing=0.9):
            _, points_face, label_face, label_face_onehot, name, _ = data
            coordinate = points_face.transpose(2,1)
            coordinate, label_face = Variable(coordinate.float()), Variable(label_face.long())
            label_face_onehot = Variable(label_face_onehot)
            coordinate, label_face, label_face_onehot = coordinate.cuda(), label_face.cuda(), label_face_onehot.cuda()
            optimizer.zero_grad()
            
            pred = model(coordinate) 

            pos = coordinate[:, 9:12, :].contiguous()

            label_face_flat = label_face.view(-1)
            pred_flat = pred.contiguous().view(-1, 15)
            main_loss = main_criterion(pred_flat, label_face_flat)

            if torch.isnan(pos).any() or torch.isinf(pos).any():
                print(f"WARING")
                smooth_loss = torch.tensor(0.0, device=coordinate.device)
            else:
                smooth_loss = smooth_criterion(pos, pred)

            loss = main_loss
            
            del coordinate,label_face_onehot,points_face
            torch.cuda.empty_cache()
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            his_loss.append(loss.cpu().data.numpy())
            his_smotth.append(smooth_loss.cpu().data.numpy())

        if epoch % 10 == 0:
            print('Learning rate: %f' % (lr))
            mean_total_loss = np.mean(his_loss)
            mean_smooth_loss = np.mean(his_smotth)
            mean_main_loss = mean_total_loss - mean_smooth_loss
            print(f"Epoch {epoch} | Total Loss: {mean_total_loss:.4f} (Main: {mean_main_loss:.4f}, Smooth: {mean_smooth_loss:.4f})")
            writer.add_scalar("loss/total", mean_total_loss, epoch)
            writer.add_scalar("loss/main", mean_main_loss, epoch)
            writer.add_scalar("loss/smooth", mean_smooth_loss, epoch)
            
            metrics, mIoU, cat_iou ,per_sample_results= test_semseg(model, test_loader, num_classes=15, generate_ply=True,epoch=epoch,time=timestr)
            print("Epoch %d, accuracy= %f, mIoU= %f " % (epoch, metrics['accuracy'], mIoU))
            print("per_sample_results",per_sample_results)
            logger.info("Epoch: %d, accuracy= %f, mIoU= %f loss= %f" % (epoch, metrics['accuracy'], mIoU, mean_total_loss))
            writer.add_scalar("accuracy", metrics['accuracy'], epoch)
            writer.add_scalar("mIou", mIoU, epoch)
            if (metrics['accuracy'] > best_acc):
                best_acc = metrics['accuracy']
                print("best accuracy: %f best mIoU :%f" % (best_acc, mIoU))
                print(cat_iou)
                torch.save(model.state_dict(), '%s/coordinate_%d_%f.pth' % (checkpoints, epoch, best_acc))
                best_pth = '%s/coordinate_%d_%f.pth' % (checkpoints, epoch, best_acc)
                logger.info(cat_iou)
            
            his_loss.clear()
            his_smotth.clear()
            writer.close()