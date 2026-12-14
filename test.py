import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import copy
import numpy as np

from datautil.datasplit import define_pretrain_dataset
from datautil.prepare_data import get_whole_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
import math
from sklearn.metrics import balanced_accuracy_score

def accuracy(output, target, topk=(1,)):

    maxk = max(topk)
    batch_size = target.size(0)

    unq, unq_cnt = np.unique(target.cpu(), return_counts=True) 
    total_class = {int(unq[i]): unq_cnt[i] for i in range(len(unq))}     # {class: class_num}

    class_acc = {int(unq[i]): 0 for i in range(len(unq))}  # {class: 0}
    _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)    # output values=[batch_size,maxk]  indices
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    for label, prediction in zip(target, pred.t()):
        if label == prediction[:1]:
            class_acc[int(label)] = class_acc[int(label)] + 1


    res = []
    for k in topk:
        correct_k = correct[:k].contiguous().view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))

    if len(res) == 1:
        return res[0],class_acc   #
    else:
        return (res[0], res[1], correct[0], pred[0], class_acc)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score


def test(model, data_loader, loss_fun, device):
    # 兼容 DataParallel / 单卡
    if isinstance(model, nn.DataParallel):
        core_model = model.module
    else:
        core_model = model

    core_model.eval()
    loss_all = 0
    total = 0
    correct = 0
    all_targets = []
    all_preds = []

    data_loader = DataLoader(data_loader.dataset, batch_size=32, shuffle=False)

    with torch.no_grad():
        for i, (data, target) in enumerate(data_loader):
            data, target = data.to(device), target.to(device)
            output = core_model.classifier_test(data)  

            loss = loss_fun(output, target)
            loss_all += loss.item()
            total += target.size(0)

            pred = output.data.max(1)[1]
            correct += pred.eq(target.view(-1)).sum().item()

            all_targets.extend(target.cpu().numpy())
            all_preds.extend(pred.cpu().numpy())

    accuracy = correct / total
    balanced_acc = balanced_accuracy_score(all_targets, all_preds)
    return loss_all / len(data_loader), accuracy, balanced_acc


def global_test(model, data_loader, loss_fun, device):
    # 兼容 DataParallel / 单卡
    if isinstance(model, nn.DataParallel):
        core_model = model.module
    else:
        core_model = model

    core_model.eval()
    loss_all = 0
    total = 0
    correct = 0
    all_targets = []
    all_preds = []

    data_loader = DataLoader(data_loader.dataset, batch_size=32, shuffle=False)

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(data_loader):
            data, target = data.to(device), target.to(device)
            output = core_model.classifier_test(data)  

            loss = loss_fun(output, target)
            loss_all += loss.item()
            total += target.size(0)

            pred = output.data.max(1)[1]
            correct += pred.eq(target.view(-1)).sum().item()

            all_targets.extend(target.cpu().numpy())
            all_preds.extend(pred.cpu().numpy())

    accuracy = correct / total
    balanced_acc = balanced_accuracy_score(all_targets, all_preds)
    return loss_all / len(data_loader), accuracy, balanced_acc


