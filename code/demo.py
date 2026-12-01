# -*- coding: utf-8 -*-
"""
Cotadv 单图 / 随机抽样 Demo(完全按照本仓库 test.py 的加载流程)

  python demo.py                                   # 测评 1.jpg
  python demo.py --image 1.jpg --gt "Leather Boots.Ankle"
  python demo.py --random 10                       # 随机抽测试集 10 张,自动判对错
  python demo.py --cfg config/ut-zappos.yml --load logs/checkpoints/ut-zappos_124/model_epoch8.pth
"""
import argparse
import os
import random

import torch
from PIL import Image

from models.cotadv2 import COT
from dataset import CompositionDataset
from config import cfg

REPO = os.path.dirname(os.path.abspath(__file__))
DEVICE = 'cuda:0'


def setup(cfg_path, ckpt_path):
    cfg.merge_from_file(cfg_path)
    # ut-zappos.yml 里写的是 img_dim,而 COT 读取的是 img_emb_dim(其它数据集 yml 都是 768)
    if 'img_emb_dim' not in cfg.MODEL:
        cfg.MODEL.img_emb_dim = cfg.MODEL.get('img_dim', 768)

    print('Prepare dataset')
    trainset = CompositionDataset(phase='train', split=cfg.DATASET.splitname, cfg=cfg)
    testset = CompositionDataset(phase='test', split=cfg.DATASET.splitname, cfg=cfg)

    print('Build model & load', ckpt_path)
    model = COT(trainset, cfg)
    model.to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE), strict=True)
    model.eval()

    # 与 test.py 的 validate_ge 相同:在全部 pairs 上打分
    val_attrs, val_objs = zip(*testset.pairs)
    model.val_attrs = torch.LongTensor([testset.attr2idx[a] for a in val_attrs]).to(DEVICE)
    model.val_objs = torch.LongTensor([testset.obj2idx[o] for o in val_objs]).to(DEVICE)
    model.val_pairs = testset.pairs
    return model, trainset, testset


@torch.no_grad()
def predict(model, imgs):
    """imgs: [B,3,224,224] -> pred: [B, n_pairs](列顺序 = dset.pairs)"""
    n = imgs.size(0)
    if n == 1:
        # val_forward 里有 .squeeze(),batch=1 时会把 batch 维也挤掉,这里复制一份凑成 2
        imgs = imgs.repeat(2, 1, 1, 1)
    out = model({'img': imgs.to(DEVICE)})
    return out['pred'][:n].float().cpu()


def show_topk(pred_row, dset, topk, temp):
    prob = torch.softmax(pred_row / temp, dim=0)
    vals, idxs = prob.topk(topk)
    for r, (p, i) in enumerate(zip(vals.tolist(), idxs.tolist()), 1):
        attr, obj = dset.pairs[i]
        tag = 'seen' if (attr, obj) in dset.train_pair2idx else 'unseen'
        print(f'  #{r}  {attr:<22s} {obj:<45s} {p * 100:6.2f}%  ({tag})')
    return dset.pairs[idxs[0].item()]


def find_gt(image_path, dset):
    """按相对路径后缀在全部 metadata(train/val/test)里查真实标签。"""
    norm = image_path.replace('\\', '/')
    for data in (dset.test_data, dset.val_data, dset.train_data):
        for name, attr, obj in data:
            if norm.endswith('/' + name) or norm == name:
                return attr, obj
    return None


def run_image(model, dset, image_path, gt, topk, temp):
    img = Image.open(image_path).convert('RGB')
    x = dset.transform(img).unsqueeze(0)
    pred = predict(model, x)[0]

    print(f'\nImage: {image_path}')
    top1 = show_topk(pred, dset, topk, temp)

    if gt:
        parts = gt.split()
        if len(parts) != 2:
            raise ValueError('--gt 格式应为 "属性 物体",例如 "Leather Boots.Ankle"')
        gt = tuple(parts)
        if gt not in dset.pair2idx:
            print(f'  [警告] {gt} 不在数据集 pairs 里,请检查拼写')
    else:
        gt = find_gt(image_path, dset)

    if gt is None:
        print('  (该图片不在数据集中,无真实标签;可用 --gt "属性 物体" 指定)')
        return
    ok = lambda b: '✅' if b else '❌'
    print(f'  GT: {gt[0]} {gt[1]}')
    print(f'  pair {ok(top1 == gt)}   attr {ok(top1[0] == gt[0])}   obj {ok(top1[1] == gt[1])}')


def run_random(model, dset, n, topk, temp, bs=16):
    samples = random.sample(dset.data, min(n, len(dset.data)))
    hit_p = hit_a = hit_o = 0
    for s in range(0, len(samples), bs):
        chunk = samples[s:s + bs]
        x = torch.stack([dset.transform(dset.loader(name)) for name, _, _ in chunk])
        preds = predict(model, x)
        for (name, attr, obj), row in zip(chunk, preds):
            print(f'\nImage: {name}')
            top1 = show_topk(row, dset, topk, temp)
            gt = (attr, obj)
            tag = 'seen' if gt in dset.train_pair2idx else 'unseen'
            mark = '✅' if top1 == gt else '❌'
            print(f'  GT: {attr} {obj} ({tag})  {mark}')
            hit_p += top1 == gt
            hit_a += top1[0] == attr
            hit_o += top1[1] == obj
    m = len(samples)
    print(f'\n==== {m} 张  pair acc {hit_p / m:.2%} | attr acc {hit_a / m:.2%} | obj acc {hit_o / m:.2%} ====')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cfg', default=os.path.join(REPO, 'config', 'ut-zappos.yml'))
    p.add_argument('--load', default=os.path.join(REPO, 'logs', 'checkpoints', 'ut-zappos_124', 'model_epoch8.pth'))
    p.add_argument('--image', default=os.path.join(REPO, '2.jpg'))
    p.add_argument('--gt', default=None, help='真实标签 "属性 物体"')
    p.add_argument('--random', type=int, default=0, help='随机抽测试集 N 张')
    p.add_argument('--topk', type=int, default=5)
    p.add_argument('--temp', type=float, default=0.05, help='softmax 温度(与 cosine_cls_temp 一致)')
    p.add_argument('--seed', type=int, default=None)
    a = p.parse_args()

    if a.seed is not None:
        random.seed(a.seed)
    model, _, testset = setup(a.cfg, a.load)
    if a.random > 0:
        run_random(model, testset, a.random, a.topk, a.temp)
    else:
        run_image(model, testset, a.image, a.gt, a.topk, a.temp)


if __name__ == '__main__':
    main()
