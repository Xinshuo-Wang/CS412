import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from scipy.stats import hmean

device = 'cuda' if torch.cuda.is_available() else 'cpu'
START_EPS = 16/255

def found_affinity_unseen_paris(seen_pairs, unseen_pairs):
    similarity = seen_pairs @ unseen_pairs.T
    _, pairs_index = torch.max(similarity, dim=1)
    return pairs_index

def fgsm_attack(init_input, epsilon, data_grad):
    # random start init_input
    init_input = init_input + torch.empty_like(init_input).uniform_(0, START_EPS)

    sign_data_grad = data_grad.sign()
    adv_input = init_input + epsilon * sign_data_grad
    return adv_input


def consistency_loss(scoresM1, scoresM2, type='euclidean'):
    scoresM1 = scoresM1.float()
    scoresM2 = scoresM2.float()
    if (type == 'euclidean'):
        avg_pro = (scoresM1 + scoresM2) / 2.0
        matrix1 = torch.sqrt(torch.sum((scoresM1 - avg_pro) ** 2, dim=1))
        matrix2 = torch.sqrt(torch.sum((scoresM2 - avg_pro) ** 2, dim=1))
        dis1 = torch.mean(matrix1)
        dis2 = torch.mean(matrix2)
        dis = (dis1 + dis2) / 2.0
    elif (type == 'KL1'):
        avg_pro = (scoresM1 + scoresM2) / 2.0
        matrix1 = torch.sum(
            F.softmax(scoresM1, dim=-1) * (F.log_softmax(scoresM1, dim=-1) - F.log_softmax(avg_pro, dim=-1)), 1)
        matrix2 = torch.sum(
            F.softmax(scoresM2, dim=-1) * (F.log_softmax(scoresM2, dim=-1) - F.log_softmax(avg_pro, dim=-1)), 1)
        dis1 = torch.mean(matrix1)
        dis2 = torch.mean(matrix2)
        dis = (dis1 + dis2) / 2.0
    elif (type == 'KL2'):
        matrix = torch.sum(
            F.softmax(scoresM2, dim=-1) * (F.log_softmax(scoresM2, dim=-1) - F.log_softmax(scoresM1, dim=-1)), 1)
        dis = torch.mean(matrix)
    elif (type == 'KL3'):
        matrix = torch.sum(
            F.softmax(scoresM1, dim=-1) * (F.log_softmax(scoresM1, dim=-1) - F.log_softmax(scoresM2, dim=-1)), 1)
        dis = torch.mean(matrix)
    else:
        return
    return dis