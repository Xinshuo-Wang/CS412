import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone import ViT
from .basic_layers import MLP, BasicConv, DyCls, MLP2
from .common import found_affinity_unseen_paris, fgsm_attack, consistency_loss
from .word_embedding_utils import initialize_wordembedding_matrix, load_word_embeddings
device = 'cuda:0'
epsilon_list = [0.0, 0.005, 0.05, 0.5]
def cross_entropy_loss(input, target, size_average=True):
    input = F.log_softmax(input, dim=1)
    loss = -torch.sum(input * target)
    if size_average:
        return loss / input.size(0)
    else:
        return loss


class CrossEntropyLoss(object):
    def __init__(self, size_average=True):
        self.size_average = size_average

    def __call__(self, input, target):
        return cross_entropy_loss(input, target, self.size_average)

class COT(nn.Module):
    """Object-Attribute Compositional Learning from Image Pair.
    """
    def __init__(self, dset, cfg):
        super(COT, self).__init__()
        self.cfg = cfg
        self.dset = dset
        self.num_attrs = len(dset.attrs)
        self.num_objs = len(dset.objs)
        self.pair2idx = dset.pair2idx
        pairs = [(dset.attr2idx[attr], dset.obj2idx[obj]) for attr, obj in dset.pairs]
        self.pairs = torch.LongTensor(pairs).cuda()

        self.num_attr_range = torch.arange(self.num_attrs)
        self.num_obj_range = torch.arange(self.num_objs)
        self.cos_scale_p = cfg.TRAIN.cosine_scale_p
        self.cos_scale_so = cfg.TRAIN.cosine_scale_so

        # Set training pairs.
        train_attrs, train_objs = zip(*dset.train_pairs)
        train_attrs = [dset.attr2idx[attr] for attr in train_attrs]
        train_objs = [dset.obj2idx[obj] for obj in train_objs]
        self.train_attrs = torch.LongTensor(train_attrs).cuda()
        self.train_objs = torch.LongTensor(train_objs).cuda()
        self.tot_attrs = torch.LongTensor(list(range(self.num_attrs))).cuda()
        self.tot_objs = torch.LongTensor(list(range(self.num_objs))).cuda()
        self.emb_dim = cfg.MODEL.emb_dim

        # Setup layers for word embedding composer.
        self._setup_word_composer(dset, cfg)

        if not cfg.TRAIN.use_precomputed_features and not cfg.TRAIN.comb_features:
            self.feat_extractor = ViT('B_16', pretrained=True)


        feat_dim = cfg.MODEL.img_emb_dim

        obj_emb_modules = [
            nn.Linear(feat_dim, self.emb_dim)
        ]
        attr_emb_modules = [
            nn.Linear(feat_dim*3, self.emb_dim),
        ]
        pair_emb_modules = [
            nn.Linear(feat_dim,self.emb_dim)
        ]#scd

        if cfg.MODEL.img_emb_drop > 0:
            attr_emb_modules += [nn.Dropout2d(cfg.MODEL.img_emb_drop)]
            obj_emb_modules += [nn.Dropout2d(cfg.MODEL.img_emb_drop)]
            pair_emb_modules +=[nn.Dropout2d(cfg.MODEL.img_emb_drop)]

        self.objc_embedder = nn.Sequential(*obj_emb_modules)
        self.attrc_embedder = nn.Sequential(*attr_emb_modules)
        self.pair_embedder = nn.Sequential(*pair_emb_modules)
        #
        self.img_avg_pool = nn.AdaptiveAvgPool2d((1,1))
        
        self.classifier = CosineClassifier(temp=cfg.MODEL.cosine_cls_temp) 
        self.attr_classifier = CosineClassifier(temp=cfg.MODEL.cosine_cls_temp)
        self.obj_classifier = CosineClassifier(temp=cfg.MODEL.cosine_cls_temp)

        #scd
        self.att_cls = DyCls(self.emb_dim, self.emb_dim, device, tmp=cfg.MODEL.cosine_cls_temp)
        self.obj_cls = DyCls(self.emb_dim, self.emb_dim, device, tmp=cfg.MODEL.cosine_cls_temp)

        self.pair_cls = nn.Linear(self.emb_dim, self.emb_dim)

        self.pair2att_cls = DyCls(self.emb_dim, self.emb_dim, device, tmp=cfg.MODEL.cosine_cls_temp)
        self.pair2obj_cls = DyCls(self.emb_dim, self.emb_dim, device, tmp=cfg.MODEL.cosine_cls_temp)

        self.enc_att = MLP(self.emb_dim, self.emb_dim, self.emb_dim)
        self.enc_obj = MLP(self.emb_dim, self.emb_dim, self.emb_dim)
        self.dec = MLP(self.emb_dim * 2, self.emb_dim, self.emb_dim)
        
        self.conv_3 = BasicConv(2, 1, 3, stride=1, padding=(3-1) // 2, relu=False)
        self.conv_2 = BasicConv(2, 1, 3, stride=1, padding=(3-1) // 2, relu=False)
        self.conv_1 = BasicConv(2, 1, 3, stride=1, padding=(3-1) // 2, relu=False)

        self.mlp_3 = nn.Sequential(
            nn.Linear(self.emb_dim + feat_dim, self.emb_dim + feat_dim // 16),
            nn.ReLU(),
            nn.Linear(self.emb_dim + feat_dim // 16, feat_dim)
            )
        
        self.mlp_2 = nn.Sequential(
            nn.Linear(self.emb_dim + feat_dim, self.emb_dim + feat_dim // 16),
            nn.ReLU(),
            nn.Linear(self.emb_dim + feat_dim // 16, feat_dim)
            )
        
        self.mlp_1 = nn.Sequential(
            nn.Linear(self.emb_dim+768, self.emb_dim+768 // 16),
            nn.ReLU(),
            nn.Linear(self.emb_dim+768 // 16, 768)
            )
        
        self.cross_entropy = CrossEntropyLoss()

        self.projection_1 = MLP(
                self.word_dim * 2, self.emb_dim, self.emb_dim, 2, batchnorm=False,
                drop_input=cfg.MODEL.wordemb_compose_dropout
            )

        self.w_attr = nn.Embedding(len(dset.attrs), self.emb_dim).to(device)
        self.w_obj = nn.Embedding(len(dset.objs), self.emb_dim).to(device)

        self.attr_dtg = MLP2(inp_dim=self.emb_dim, out_dim=self.emb_dim, num_layers=2,
                            dropout=True,
                            norm=self.cfg.MODEL.norm, layers=[2048], relu=True)
        self.v_attr_emb = nn.Sequential(
            nn.Linear(self.emb_dim, self.emb_dim),
            nn.ReLU()
        )
        self.obj_dtg = MLP2(inp_dim=self.emb_dim, out_dim=self.emb_dim, num_layers=2,
                           dropout=True,
                           norm=self.cfg.MODEL.norm, layers=[2048], relu=True)
        self.v_obj_emb = nn.Sequential(
            nn.Linear(self.emb_dim, self.emb_dim),
            nn.ReLU()
        )
        self.w_attr_emb = nn.Sequential(
            nn.Linear(self.word_dim, self.emb_dim),
            nn.ReLU()
        )
        self.w_obj_emb = nn.Sequential(
            nn.Linear(self.word_dim, self.emb_dim),
            nn.ReLU()
        )
        self.w_p_emb = nn.Sequential(
            nn.Linear(self.word_dim * 2, self.emb_dim),
            nn.ReLU()
        )
        self.v_compose_emb = nn.Sequential(
            nn.Linear(self.emb_dim * 2, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(2048, self.emb_dim),
        )

    def compose_visual(self, obj_feats, att_feats):
        inputs = torch.cat([obj_feats, att_feats], 1)
        output = self.projection_1(inputs)
        return output

    def compose_adv(self, attrs, objs, use_cge=False):
        attrs, objs = self.w_attr(attrs), self.w_obj(objs)
        inputs = torch.cat([attrs, objs], 1)
        output = self.w_p_emb(inputs)
        output = F.normalize(output, dim=1)
        return output

    def attr_attack(self, input_img, attr_truth):
        # eval
        self.attr_dtg.eval()
        self.v_attr_emb.eval()
        self.w_attr.eval()
        self.w_attr_emb.eval()

        # forward
        attr_feats = self.attr_dtg(input_img)
        attr_feats = torch.nn.Parameter(attr_feats)
        attr_feats.requires_grad_()
        attr_visual_emb = self.v_attr_emb(attr_feats)

        fc_embedding_attr = self.w_attr_emb(self.w_attr(self.num_attr_range.to(device)))
        attr_pred = torch.matmul(F.normalize(attr_visual_emb, dim=1), F.normalize(fc_embedding_attr, dim=1).T)
        loss_attr = F.cross_entropy(self.cos_scale_p * attr_pred, attr_truth)

        # backward loss
        self.attr_dtg.zero_grad()
        self.v_attr_emb.zero_grad()
        self.w_attr.zero_grad()
        self.w_attr_emb.zero_grad()

        loss_attr.backward()

        # collect datagrad
        grad_attr_feats = attr_feats.grad.detach()
        # fgsm style attack
        index = torch.randint(0, len(epsilon_list), (1,))[0]
        epsilon = epsilon_list[index]
        adv_attr_feats = fgsm_attack(attr_feats, epsilon, grad_attr_feats)

        # eval
        self.attr_dtg.train()
        self.v_attr_emb.train()
        self.w_attr.train()
        self.w_attr_emb.train()

        return adv_attr_feats

    def obj_attack(self, input_img, obj_truth):
        # eval
        self.obj_dtg.eval()
        self.v_obj_emb.eval()
        self.w_obj.eval()
        self.w_obj_emb.eval()

        # forward
        obj_feats = self.obj_dtg(input_img)
        obj_feats = torch.nn.Parameter(obj_feats)
        obj_feats.requires_grad_()
        obj_visual_emb = self.v_obj_emb(obj_feats)

        fc_embedding_obj = self.w_obj_emb(self.w_obj(self.num_obj_range.to(device)))
        obj_pred = torch.matmul(F.normalize(obj_visual_emb, dim=1), F.normalize(fc_embedding_obj, dim=1).T)
        loss_obj = F.cross_entropy(self.cos_scale_p * obj_pred, obj_truth)

        # backward loss
        self.obj_dtg.zero_grad()
        self.v_obj_emb.zero_grad()
        self.w_obj.zero_grad()
        self.w_obj_emb.zero_grad()
        loss_obj.backward()

        # collect datagrad
        grad_obj_feats = obj_feats.grad.detach()
        # fgsm style attack
        index = torch.randint(0, len(epsilon_list), (1,))[0]
        epsilon = epsilon_list[index]
        adv_obj_feats = fgsm_attack(obj_feats, epsilon, grad_obj_feats)

        # eval
        self.obj_dtg.train()
        self.v_obj_emb.train()
        self.w_obj.train()
        self.w_obj_emb.train()

        return adv_obj_feats

    def __Label_smooth(self, inputs, targets, smoothing=0.1):
        assert 0 <= smoothing < 1
        label_all = []
        for idx in targets:
            _attr, _obj = self.dset.train_pairs[idx]  # 找到真实标签包含的attr和obj
            label = torch.LongTensor([1 if (_attr == attr or _obj == obj) else 0 for attr, obj in
                                      self.dset.train_pairs])  # 找到semi-positive
            label = (smoothing / (label.sum() - 1)) * label
            label[idx] = 1 - smoothing
            label_all.append(label)
        label_all = torch.stack(label_all, 0).to(device)
        log_logits = F.log_softmax(inputs, dim=1)
        temp = -1 * (log_logits * label_all)
        loss = (temp.sum(1).sum(0)) / temp.shape[0]
        return loss

    def _setup_word_composer(self, dset, cfg):
        attr_wordemb, self.word_dim = \
            load_word_embeddings(cfg.MODEL.wordembs, dset.attrs, cfg)# initialize_wordembedding_matrix(cfg.MODEL.wordembs, dset.attrs, cfg)
        obj_wordemb, _ = \
            load_word_embeddings(cfg.MODEL.wordembs, dset.objs, cfg) # initialize_wordembedding_matrix(cfg.MODEL.wordembs, dset.objs, cfg)

        self.attr_embedder = nn.Embedding(self.num_attrs, self.word_dim)
        self.obj_embedder = nn.Embedding(self.num_objs, self.word_dim)
        self.attr_embedder.weight.data.copy_(attr_wordemb)
        self.obj_embedder.weight.data.copy_(obj_wordemb)

        self.wordemb_compose = cfg.MODEL.wordemb_compose
        
        self.compose = nn.Sequential(
                nn.Linear(self.word_dim *2 , self.word_dim *3),
                nn.BatchNorm1d(self.word_dim*3),
                nn.ReLU(0.1),
                nn.Linear(self.word_dim *3, self.word_dim * 2),
                nn.BatchNorm1d(self.word_dim*2),
                nn.ReLU(0.1),
                nn.Linear(self.word_dim * 2, self.emb_dim)
            )



    def compose_word_embeddings(self, mode='train'):
        if mode == 'train':
            attr_emb = self.attr_embedder(self.train_attrs) # [n_pairs, word_dim].
            obj_emb = self.obj_embedder(self.train_objs) # # [n_pairs, word_dim].
        elif mode == 'all':
            attr_emb = self.attr_embedder(self.all_attrs) # [n_pairs, word_dim].
            obj_emb = self.obj_embedder(self.all_objs)
        elif mode == 'unseen':
            attr_emb = self.attr_embedder(self.unseen_pair_attrs) # [n_pairs, word_dim].
            obj_emb = self.obj_embedder(self.unseen_pair_objs)
        else:
            attr_emb = self.attr_embedder(self.val_attrs) # [n_pairs, word_dim].
            obj_emb = self.obj_embedder(self.val_objs) # # [n_pairs, word_dim].

        concept_emb = torch.cat((obj_emb, attr_emb), dim=-1)
        concept_emb = self.compose(concept_emb)

        return concept_emb



    def train_forward_augment(self, batch, lam=0.5):
        img1 = batch['img']
        img2_o = batch['img1_o'] # Image that shares the same object


        # Labels of 1st image.
        attr_labels_a = batch['attr']
        attr_labels_b = batch['attr1_o']
        obj_labels_a = batch['obj']
        obj_labels_b = batch['obj1_o']
        pair_labels_a = batch['pair'] #64
        pair_labels_b = batch['idx1_o']

        # concat image & label
        img1 = torch.cat((img1, img2_o)) #128 3 224 224
        pair_labels = torch.cat((pair_labels_a, pair_labels_b)) #128
        obj_labels = torch.cat((obj_labels_a, obj_labels_b))
        attr_labels = torch.cat((attr_labels_a, attr_labels_b))

        # generate word embedding
        obj_weight = self.obj_embedder(self.tot_objs)
        attr_weight = self.attr_embedder(self.tot_attrs) # 440 300

        bs = img1.shape[0] #128
        concept = self.compose_word_embeddings(mode='train') # (n_pairs, emb_dim)

        
        img_feat_l3, img_feat_l6, img_feat_l9, img_feat_l12, cls_token = self.feat_extractor(img1)#128 768

        vis_obj = self.objc_embedder(cls_token)#128 300
        obj_pred = self.classifier(vis_obj, obj_weight) #128 674

        vis_obj_l9 = vis_obj.reshape((vis_obj.shape[0], vis_obj.shape[1], 1, 1)).repeat(
            1, 1, 14, 14
        )
        
        vis_obj_l6 = vis_obj.reshape((vis_obj.shape[0], vis_obj.shape[1], 1, 1)).repeat(
            1, 1, 14, 14
        )

        vis_obj_l3 = vis_obj.reshape((vis_obj.shape[0], vis_obj.shape[1], 1, 1)).repeat(
            1, 1, 14, 14
        )                

        relation1 = torch.cat((vis_obj, self.img_avg_pool(img_feat_l9).squeeze()), dim=1) 
        c_scale = F.sigmoid(self.mlp_3(relation1)).unsqueeze(2).unsqueeze(3).expand_as(img_feat_l9)
        relation1_inter = img_feat_l9 * c_scale
        
        relation1_s = torch.cat((torch.mean(vis_obj_l9, 1).unsqueeze(1), torch.mean(relation1_inter, 1).unsqueeze(1)), dim=1)
        s_scale = F.sigmoid(self.conv_3(relation1_s))
        
        img_feat_l9 = img_feat_l9 + relation1_inter * s_scale
        

        relation2 = torch.cat((vis_obj, self.img_avg_pool(img_feat_l6).squeeze()), dim=1)
        c_scale = F.sigmoid(self.mlp_2(relation2)).unsqueeze(2).unsqueeze(3).expand_as(img_feat_l6)
        relation2_inter = img_feat_l6 * c_scale
        
        relation2_s = torch.cat((torch.mean(vis_obj_l6, 1).unsqueeze(1), torch.mean(relation2_inter, 1).unsqueeze(1)), dim=1)
        s_scale = F.sigmoid(self.conv_2(relation2_s))
        
        img_feat_l6 = img_feat_l6 + relation2_inter * s_scale
        
        
        relation3 = torch.cat((vis_obj, self.img_avg_pool(img_feat_l3).squeeze()), dim=1) 
        c_scale = F.sigmoid(self.mlp_1(relation3)).unsqueeze(2).unsqueeze(3).expand_as(img_feat_l3)
        relation3_inter = img_feat_l3 * c_scale
        
        relation3_s = torch.cat((torch.mean(vis_obj_l3, 1).unsqueeze(1), torch.mean(relation3_inter, 1).unsqueeze(1)), dim=1)
        s_scale = F.sigmoid(self.conv_1(relation3_s))
        
        img_feat_l3 = img_feat_l3 + relation3_inter * s_scale

        fused_vis = torch.cat((self.img_avg_pool(img_feat_l9).squeeze(), self.img_avg_pool(img_feat_l6).squeeze(), self.img_avg_pool(img_feat_l3).squeeze()), dim=1)
        attr_emb = self.attrc_embedder(fused_vis)
        attr_pred = self.classifier(attr_emb, attr_weight) 
        vis_comp = self.compose_visual(vis_obj, attr_emb)
        img1_pair = vis_comp
        img1_att = attr_emb
        img1_obj = vis_obj

        # pure cot
        obj_loss = F.cross_entropy(obj_pred, obj_labels)  # object classification
        obj_pred = torch.max(obj_pred, dim=1)[1]
        attr_loss = F.cross_entropy(attr_pred, attr_labels)  # object classification
        attr_pred = torch.max(attr_pred, dim=1)[1]
        comp_pred = self.classifier(vis_comp, concept)
        comp_loss = F.cross_entropy(comp_pred, pair_labels)
        comp_pred = torch.max(comp_pred, dim=1)[1]


        # --attack attr feats
        attr_attack = self.attr_attack(img1_pair, attr_labels)
        fc_embedding_attr = self.w_attr_emb(self.w_attr(self.num_attr_range.to(device)))
        attr_attack_pred = torch.matmul(F.normalize(self.v_attr_emb(attr_attack), dim=1),
                                        F.normalize(fc_embedding_attr, dim=1).T)
        loss_attr_attack = F.cross_entropy(self.cos_scale_so * attr_attack_pred, attr_labels)

        # obj_attack
        obj_attack = self.obj_attack(img1_pair, obj_labels)
        fc_embedding_obj = self.w_obj_emb(self.w_obj(self.num_obj_range.to(device)))
        obj_attack_pred = torch.matmul(F.normalize(self.v_obj_emb(obj_attack), dim=1),
                                       F.normalize(fc_embedding_obj, dim=1).T)
        loss_obj_attack = F.cross_entropy(self.cos_scale_so * obj_attack_pred, obj_labels)

        # adv train
        X_adv = F.normalize(torch.cat((attr_attack, obj_attack), dim=-1), dim=-1)
        img_feats = F.normalize(self.v_compose_emb(X_adv), dim=-1)
        pair_embed = self.compose_adv(self.train_attrs, self.train_objs,use_cge=False)
        comp_adv_pred = torch.matmul(img_feats, pair_embed.T)
        comp_adv_loss = self.__Label_smooth(self.cos_scale_p * comp_adv_pred, pair_labels, smoothing=0.1)
        comp_adv_loss = self.cfg.TRAIN.attack_weight * comp_adv_loss

        loss_s = self.cfg.TRAIN.attack_weight*loss_obj_attack + self.cfg.TRAIN.attack_weight*loss_attr_attack + comp_adv_loss



        # mma augmentation
        
        lam = np.random.beta(1, 1)

        # mixing attribute vectors
        new_attr = attr_weight[attr_labels_a] * lam + attr_weight[attr_labels_b] * (1-lam) # 64 300
        new_obj = obj_weight[obj_labels_a]

        # virtual ground class
        concept_gt = torch.cat((new_obj, new_attr), dim=-1)
        concept_gt = self.compose(concept_gt) # 64 300

        # mixing visual vectors
        vis_comp_a, vis_comp_b = vis_comp.chunk(2,dim=0)
        vis_mix = lam * vis_comp_a + (1 - lam) * vis_comp_b
        
        # vector normalization
        vis_mix = F.normalize(vis_mix, dim=-1) 
        concept_gt = F.normalize(concept_gt, dim=-1)
        concept_all = F.normalize(concept, dim=-1)

        cpositive = torch.sum(vis_mix * concept_gt, dim=1, keepdim=True)
        cnegative = vis_mix @ concept_all.T
        clogits = torch.cat([cpositive, cnegative], dim=1)
        clabels = torch.zeros(len(clogits), dtype=torch.long, device=cpositive.device)
        mix_loss = F.cross_entropy(clogits / 0.1, clabels)   

        correct_obj = (obj_pred == obj_labels)
        correct_comp = (comp_pred == pair_labels)
        correct_attr = (attr_pred == attr_labels)




        loss = comp_loss + obj_loss + attr_loss  + mix_loss + loss_s
              
        out = {
            'loss_total': loss,
            'acc_attr': torch.div(correct_attr.sum(),float(bs)), 
            'acc_obj': torch.div(correct_obj.sum(),float(bs)), 
            'acc_pair': torch.div(correct_comp.sum(),float(bs)) 
        }

        return out


    def train_forward(self, batch):
        img1 = batch['img']

        # Labels of 1st image.
        attr_labels = batch['attr']
        obj_labels = batch['obj']
        pair_labels = batch['pair']


        bs = img1.shape[0]

        concept = self.compose_word_embeddings(mode='train') # (n_pairs, emb_dim)


        img_feat_l3, img_feat_l6, img_feat_l9, img_feat_l12, cls_token = self.feat_extractor(img1)

        obj_weight = self.obj_embedder(self.tot_objs)
        attr_weight = self.attr_embedder(self.tot_attrs)


        vis_obj = self.objc_embedder(cls_token)
        obj_pred = self.classifier(vis_obj, obj_weight) 
        
        vis_obj_l9 = vis_obj.reshape((vis_obj.shape[0], vis_obj.shape[1], 1, 1)).repeat(
            1, 1, 14, 14
        )
        
        vis_obj_l6 = vis_obj.reshape((vis_obj.shape[0], vis_obj.shape[1], 1, 1)).repeat(
            1, 1, 14, 14
        )

        vis_obj_l3 = vis_obj.reshape((vis_obj.shape[0], vis_obj.shape[1], 1, 1)).repeat(
            1, 1, 14, 14
        )                


        relation1 = torch.cat((vis_obj, self.img_avg_pool(img_feat_l9).squeeze()), dim=1) 
        c_scale = F.sigmoid(self.mlp_3(relation1)).unsqueeze(2).unsqueeze(3).expand_as(img_feat_l9)
        relation1_inter = img_feat_l9 * c_scale
        
        relation1_s = torch.cat((torch.mean(vis_obj_l9, 1).unsqueeze(1), torch.mean(relation1_inter, 1).unsqueeze(1)), dim=1)
        s_scale = F.sigmoid(self.conv_3(relation1_s))
        
        img_feat_l9 = img_feat_l9 + relation1_inter * s_scale
        

        relation2 = torch.cat((vis_obj, self.img_avg_pool(img_feat_l6).squeeze()), dim=1)
        c_scale = F.sigmoid(self.mlp_2(relation2)).unsqueeze(2).unsqueeze(3).expand_as(img_feat_l6)
        relation2_inter = img_feat_l6 * c_scale
        
        relation2_s = torch.cat((torch.mean(vis_obj_l6, 1).unsqueeze(1), torch.mean(relation2_inter, 1).unsqueeze(1)), dim=1)
        s_scale = F.sigmoid(self.conv_2(relation2_s))
        
        img_feat_l6 = img_feat_l6 + relation2_inter * s_scale
        
        
        relation3 = torch.cat((vis_obj, self.img_avg_pool(img_feat_l3).squeeze()), dim=1) 
        c_scale = F.sigmoid(self.mlp_1(relation3)).unsqueeze(2).unsqueeze(3).expand_as(img_feat_l3)
        relation3_inter = img_feat_l3 * c_scale
        
        relation3_s = torch.cat((torch.mean(vis_obj_l3, 1).unsqueeze(1), torch.mean(relation3_inter, 1).unsqueeze(1)), dim=1)
        s_scale = F.sigmoid(self.conv_1(relation3_s))
        
        img_feat_l3 = img_feat_l3 + relation3_inter * s_scale

        fused_vis = torch.cat((self.img_avg_pool(img_feat_l9).squeeze(), self.img_avg_pool(img_feat_l6).squeeze(), self.img_avg_pool(img_feat_l3).squeeze()), dim=1)
        attr_emb = self.attrc_embedder(fused_vis)

        attr_pred = self.classifier(attr_emb, attr_weight) 
        vis_comp = self.compose_visual(vis_obj, attr_emb)
        img1_pair = vis_comp
        img1_att = attr_emb
        img1_obj = vis_obj

        # pure cot
        obj_loss = F.cross_entropy(obj_pred, obj_labels)  # object classification
        obj_pred = torch.max(obj_pred, dim=1)[1]
        attr_loss = F.cross_entropy(attr_pred, attr_labels)  # object classification
        attr_pred = torch.max(attr_pred, dim=1)[1]
        comp_pred = self.classifier(vis_comp, concept)
        comp_loss = F.cross_entropy(comp_pred, pair_labels)
        comp_pred = torch.max(comp_pred, dim=1)[1]


        # --attack attr feats
        attr_attack = self.attr_attack(img1_pair, attr_labels)
        fc_embedding_attr = self.w_attr_emb(self.w_attr(self.num_attr_range.to(device)))
        attr_attack_pred = torch.matmul(F.normalize(self.v_attr_emb(attr_attack), dim=1),
                                        F.normalize(fc_embedding_attr, dim=1).T)
        loss_attr_attack = F.cross_entropy(self.cos_scale_so * attr_attack_pred, attr_labels)

        # obj_attack
        obj_attack = self.obj_attack(img1_pair, obj_labels)
        fc_embedding_obj = self.w_obj_emb(self.w_obj(self.num_obj_range.to(device)))
        obj_attack_pred = torch.matmul(F.normalize(self.v_obj_emb(obj_attack), dim=1),
                                       F.normalize(fc_embedding_obj, dim=1).T)
        loss_obj_attack = F.cross_entropy(self.cos_scale_so * obj_attack_pred, obj_labels)

        # adv train
        X_adv = F.normalize(torch.cat((attr_attack, obj_attack), dim=-1), dim=-1)
        img_feats = F.normalize(self.v_compose_emb(X_adv), dim=-1)
        pair_embed = self.compose_adv(self.train_attrs, self.train_objs,use_cge=False)
        comp_adv_pred = torch.matmul(img_feats, pair_embed.T)
        comp_adv_loss = self.__Label_smooth(self.cos_scale_p * comp_adv_pred, pair_labels, smoothing=0.1)
        comp_adv_loss = self.cfg.TRAIN.attack_weight * comp_adv_loss

        loss_s = self.cfg.TRAIN.attack_weight*loss_obj_attack + self.cfg.TRAIN.attack_weight*loss_attr_attack + comp_adv_loss

        correct_obj = (obj_pred == obj_labels)
        correct_comp = (comp_pred == pair_labels)
        correct_attr = (attr_pred == attr_labels)

        loss = comp_loss + obj_loss + attr_loss + loss_s
              
        out = {
            'loss_total': loss,
            'acc_attr': torch.div(correct_attr.sum(),float(bs)), 
            'acc_obj': torch.div(correct_obj.sum(),float(bs)), 
            'acc_pair': torch.div(correct_comp.sum(),float(bs)) 
        }


        return out

    def val_forward(self, batch):
        img = batch['img']

        concept = self.compose_word_embeddings(mode='val') # [n_pairs, emb_dim].
  
        img_feat_l3, img_feat_l6, img_feat_l9, img_feat_l12, cls_token = self.feat_extractor(img)

        obj_weight = self.obj_embedder(self.tot_objs)
        attr_weight = self.attr_embedder(self.tot_attrs)


        vis_obj = self.objc_embedder(cls_token)
        obj_pred = self.classifier(vis_obj, obj_weight) 
        
        vis_obj_l9 = vis_obj.reshape((vis_obj.shape[0], vis_obj.shape[1], 1, 1)).repeat(
            1, 1, 14, 14
        )
        
        vis_obj_l6 = vis_obj.reshape((vis_obj.shape[0], vis_obj.shape[1], 1, 1)).repeat(
            1, 1, 14, 14
        )

        vis_obj_l3 = vis_obj.reshape((vis_obj.shape[0], vis_obj.shape[1], 1, 1)).repeat(
            1, 1, 14, 14
        )                


        relation1 = torch.cat((vis_obj, self.img_avg_pool(img_feat_l9).squeeze()), dim=1) 
        c_scale = F.sigmoid(self.mlp_3(relation1)).unsqueeze(2).unsqueeze(3).expand_as(img_feat_l9)
        relation1_inter = img_feat_l9 * c_scale
        
        relation1_s = torch.cat((torch.mean(vis_obj_l9, 1).unsqueeze(1), torch.mean(relation1_inter, 1).unsqueeze(1)), dim=1)
        s_scale = F.sigmoid(self.conv_3(relation1_s))
        
        img_feat_l9 = img_feat_l9 + relation1_inter * s_scale
        

        relation2 = torch.cat((vis_obj, self.img_avg_pool(img_feat_l6).squeeze()), dim=1)
        c_scale = F.sigmoid(self.mlp_2(relation2)).unsqueeze(2).unsqueeze(3).expand_as(img_feat_l6)
        relation2_inter = img_feat_l6 * c_scale
        
        relation2_s = torch.cat((torch.mean(vis_obj_l6, 1).unsqueeze(1), torch.mean(relation2_inter, 1).unsqueeze(1)), dim=1)
        s_scale = F.sigmoid(self.conv_2(relation2_s))
        
        img_feat_l6 = img_feat_l6 + relation2_inter * s_scale
        
        
        relation3 = torch.cat((vis_obj, self.img_avg_pool(img_feat_l3).squeeze()), dim=1) 
        c_scale = F.sigmoid(self.mlp_1(relation3)).unsqueeze(2).unsqueeze(3).expand_as(img_feat_l3)
        relation3_inter = img_feat_l3 * c_scale
        
        relation3_s = torch.cat((torch.mean(vis_obj_l3, 1).unsqueeze(1), torch.mean(relation3_inter, 1).unsqueeze(1)), dim=1)
        s_scale = F.sigmoid(self.conv_1(relation3_s))
        
        img_feat_l3 = img_feat_l3 + relation3_inter * s_scale


        fused_vis = torch.cat((self.img_avg_pool(img_feat_l9).squeeze(), self.img_avg_pool(img_feat_l6).squeeze(), self.img_avg_pool(img_feat_l3).squeeze()), dim=1)
        attr_emb = self.attrc_embedder(fused_vis)
        vis_comp = self.compose_visual(vis_obj, attr_emb)

        obj_pred = self.classifier(vis_obj, obj_weight, scale=False)
        obj_pred = obj_pred.index_select(1, self.pairs[:, 1])

        attr_pred = self.classifier(attr_emb, attr_weight, scale=False)
        attr_pred = attr_pred.index_select(1, self.pairs[:, 0])

        comp_pred = self.classifier(vis_comp, concept, scale=False)


        pred = comp_pred + attr_pred + obj_pred


        out = {}
        out['pred'] = pred

        out['scores'] = {}
        for _, pair in enumerate(self.val_pairs):
            out['scores'][pair] = pred[:,self.pair2idx[pair]]

        return out
    
    def forward(self, x, flag=False):
        if self.training:
            if flag:
                out = self.train_forward_augment(x)
            else:
                out = self.train_forward(x)
        else:
            with torch.no_grad():
                out = self.val_forward(x)
        return out


    def compute_feasibility(self):
        scores = np.load(self.cfg.TRAIN.kbfile, allow_pickle=True).item()
        feasibility_scores = [0 for _ in range(len(self.dset.attrs) * len(self.dset.objs))]

        print(self.dset.pair2idx)

        for a in self.dset.attrs:
            for o in self.dset.objs:
                if (a, o) in scores:
                    try:
                        score = scores[(a, o)]
                        idx = self.dset.pair2idx[(a, o)]
                        feasibility_scores[idx] = score
                    except KeyError:
                        pass
                         #print(f"警告: 属性-对象对 ({a}, {o}) 在 pair2idx 或 scores 中未找到。")
                else:
                    try:
                        idx = self.dset.pair2idx[(a, o)]
                        feasibility_scores[idx] = 0
                    except KeyError:
                        pass
                          #print(f"警告: 属性-对象对 ({a}, {o}) 在 pair2idx 或 scores 中未找到。")


        self.feas_scores = feasibility_scores
        return feasibility_scores


class CosineClassifier(nn.Module):
    def __init__(self, temp=0.05):
        super(CosineClassifier, self).__init__()
        self.temp = temp

    def forward(self, img, concept, scale=True):
        """
        img: (bs, emb_dim)
        concept: (n_class, emb_dim)
        """
        img_norm = F.normalize(img, dim=-1)
        concept_norm = F.normalize(concept, dim=-1)
        pred = torch.matmul(img_norm, concept_norm.transpose(0, 1))
        if scale:
            pred = pred / self.temp
        return pred

def contra(num_negs, feat, neg, aim_labels, temp=0.05):

    feat, neg = F.normalize(feat, dim=-1), F.normalize(neg, dim=-1)
    batch_size, emb_dim = feat.shape[0], feat.shape[1]
    labels = torch.zeros(batch_size).long().to(device)
    pred = torch.zeros(batch_size, num_negs + 1).to(device)

    for item in range(batch_size):
        neg_idx = sample_negative(item, num_negs, aim_labels)
        anchor = neg[neg_idx, :].squeeze(1)
        #anchor = torch.cat((neg[item].unsqueeze(0), anchor), dim=0)
        #anchor = torch.cat((same_neg[item].unsqueeze(0), anchor), dim=0)
        anchor = torch.cat((neg[item, :].unsqueeze(0), anchor), dim=0)
        anchor = F.normalize(anchor, dim=1)
        pred[item, :] = torch.matmul(feat[item, :], anchor.transpose(0, 1))
    pred = pred / temp
    loss = F.cross_entropy(pred, labels)
    return loss


def sample_negative(idx, num_negs, aim_labels):
    batch_size = aim_labels.shape[0]
    aim_ = aim_labels[idx]

    neg_num = 0
    pos_idx = np.arange(0, batch_size, 1)
    pos_idx = np.delete(pos_idx, idx, 0)
    neg_idx = []

    while neg_num < num_negs:

        neg_idx_ = np.random.choice(pos_idx, 1)
        neg_position = np.where(pos_idx == neg_idx_)
        while (aim_labels[neg_idx_] == aim_):
            neg_idx_ = np.random.choice(pos_idx, 1)
            neg_position = np.where(pos_idx == neg_idx_)

        pos_idx = np.delete(pos_idx, neg_position, 0)
        neg_idx.append(neg_idx_)
        neg_num += 1

    return neg_idx

