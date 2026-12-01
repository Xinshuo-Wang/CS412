# -*- coding: utf-8 -*-
"""
Cotadv 图形界面 Demo:左侧上传图片,右侧显示 Top-K 预测

  python demo_gui.py
  python demo_gui.py --load logs/checkpoints/ut-zappos_124/open.pth
"""
import argparse
import os
import threading
import tkinter as tk
from tkinter import filedialog, ttk

import torch
from PIL import Image, ImageTk

from demo import REPO, setup, predict, find_gt

PREVIEW = 360


class App:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.model = self.dset = None
        self.photo = None

        root.title('Compositional Zero-Shot Learning Demo (UT-Zappos)')
        root.geometry('1240x600')
        root.minsize(1100, 540)

        self.status = tk.StringVar(value='Loading dataset and model, please wait...')
        ttk.Label(root, textvariable=self.status, relief='sunken', anchor='w').pack(side='bottom', fill='x')

        # ---------- 左侧:图片 ----------
        left = ttk.Frame(root, padding=12)
        left.pack(side='left', fill='y')
        self.btn = ttk.Button(left, text='Upload image', command=self.choose, state='disabled')
        self.btn.pack(fill='x')
        self.canvas = tk.Label(left, width=PREVIEW, height=PREVIEW, bg='#f0f0f0',
                               text='Loading model...', relief='groove')
        self.canvas.pack(pady=10)
        self.path_var = tk.StringVar()
        ttk.Label(left, textvariable=self.path_var, wraplength=PREVIEW,
                  foreground='#666').pack(fill='x')

        ttk.Separator(root, orient='vertical').pack(side='left', fill='y')

        # ---------- 右侧:结果 ----------
        right = ttk.Frame(root, padding=12)
        right.pack(side='left', fill='both', expand=True)
        ttk.Label(right, text='Predictions (top-5)', font=('Microsoft YaHei', 14, 'bold')).pack(anchor='w')

        gt_row = ttk.Frame(right)
        gt_row.pack(fill='x', pady=(8, 4))
        ttk.Label(gt_row, text='Ground truth (optional, "attribute object"):').pack(side='left')
        self.gt_var = tk.StringVar()
        ent = ttk.Entry(gt_row, textvariable=self.gt_var)
        ent.pack(side='left', fill='x', expand=True, padx=6)
        ent.bind('<Return>', lambda e: self.run())

        self.rows = ttk.Frame(right)
        self.rows.pack(fill='both', expand=True, pady=6)
        self.verdict = ttk.Label(right, text='', font=('Microsoft YaHei', 11))
        self.verdict.pack(anchor='w')


        self.img_path = None
        threading.Thread(target=self.load_model, daemon=True).start()

    # ---------- 后台加载 ----------
    def load_model(self):
        try:
            self.model, _, self.dset = setup(self.args.cfg, self.args.load)
            self.root.after(0, self.ready)
        except Exception as e:
            self.root.after(0, lambda: self.status.set(f'Failed to load: {e}'))

    def ready(self):
        self.btn.config(state='normal')
        self.canvas.config(text='Click the button above to choose an image')
        self.status.set(f'Model ready: {os.path.basename(self.args.load)}')

    # ---------- 交互 ----------
    def choose(self):
        init = os.path.join(self.dset.cfg.DATASET.root_dir, 'images')
        path = filedialog.askopenfilename(
            initialdir=init if os.path.isdir(init) else REPO,
            filetypes=[('Images', '*.jpg *.jpeg *.png *.bmp *.webp'), ('All files', '*.*')])
        if not path:
            return
        self.img_path = path
        img = Image.open(path).convert('RGB')
        img.thumbnail((PREVIEW, PREVIEW))
        self.photo = ImageTk.PhotoImage(img)
        self.canvas.config(image=self.photo, text='', width=PREVIEW, height=PREVIEW)
        self.path_var.set(path)
        self.gt_var.set('')
        self.run()

    def run(self):
        if not self.img_path or self.model is None:
            return
        self.btn.config(state='disabled')
        self.status.set('Running inference...')
        threading.Thread(target=self.infer, args=(self.img_path,), daemon=True).start()

    def infer(self, path):
        try:
            x = self.dset.transform(Image.open(path).convert('RGB')).unsqueeze(0)
            pred = predict(self.model, x)[0]
            prob = torch.softmax(pred / self.args.temp, dim=0)
            vals, idxs = prob.topk(self.args.topk)
            res = [(self.dset.pairs[i], p) for p, i in zip(vals.tolist(), idxs.tolist())]
            self.root.after(0, lambda: self.show(path, res))
        except Exception as e:
            self.root.after(0, lambda: self.status.set(f'Inference failed: {e}'))
            self.root.after(0, lambda: self.btn.config(state='normal'))

    def show(self, path, res):
        for w in self.rows.winfo_children():
            w.destroy()
        for r, ((attr, obj), p) in enumerate(res, 1):
            seen = (attr, obj) in self.dset.train_pair2idx
            row = ttk.Frame(self.rows)
            row.pack(fill='x', pady=3)
            font = ('Microsoft YaHei', 11, 'bold' if r == 1 else 'normal')
            ttk.Label(row, text=f'#{r}', width=3, font=font).pack(side='left')
            ttk.Label(row, text=f'{attr}  +  {obj}', width=34, font=font).pack(side='left')
            bar = ttk.Progressbar(row, length=150, maximum=100, value=p * 100)
            bar.pack(side='left', padx=6)
            ttk.Label(row, text=f'{p * 100:5.1f}%', width=7).pack(side='left')
            ttk.Label(row, text='seen' if seen else 'unseen',
                      foreground='#888' if seen else '#c47a00').pack(side='left')

        # 真实标签:手动输入优先,否则按文件路径在数据集里查
        gt_txt = self.gt_var.get().split()
        gt = tuple(gt_txt) if len(gt_txt) == 2 else find_gt(path, self.dset)
        top1 = res[0][0]
        if gt is None:
            self.verdict.config(text='Image not in the dataset: no ground truth (type one above and press Enter)',
                                foreground='#666')
        else:
            if len(gt_txt) != 2:
                self.gt_var.set(f'{gt[0]} {gt[1]}')
            mk = lambda b: '✅' if b else '❌'
            self.verdict.config(
                text=f'GT: {gt[0]} + {gt[1]}     pair {mk(top1 == gt)}   '
                     f'attribute {mk(top1[0] == gt[0])}   object {mk(top1[1] == gt[1])}',
                foreground='#1a7f37' if top1 == gt else '#b42318')
        self.status.set(f'Done: {os.path.basename(path)}')
        self.btn.config(state='normal')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cfg', default=os.path.join(REPO, 'config', 'ut-zappos.yml'))
    p.add_argument('--load', default=os.path.join(REPO, 'logs', 'checkpoints', 'ut-zappos_124', 'model_epoch8.pth'))
    p.add_argument('--topk', type=int, default=5)
    p.add_argument('--temp', type=float, default=0.05)
    args = p.parse_args()

    root = tk.Tk()
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)  # 高 DPI 屏幕下字体不发虚
    except Exception:
        pass
    App(root, args)
    root.mainloop()


if __name__ == '__main__':
    main()
