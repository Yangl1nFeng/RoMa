"""VSE model"""
import numpy as np

import torch
import torch.nn as nn
import torch.nn.init
import torch.backends.cudnn as cudnn
from torch.nn.utils import clip_grad_norm_
import torch.nn.functional as F
# from lib.my_encoder import get_image_encoder, get_text_encoder
# from lib.pos_encoder import get_image_encoder, get_text_encoder
from lib.new_encoder import get_image_encoder, get_text_encoder
from lib.loss import ContrastiveLoss, CCL, UCCH_ContrastiveLoss
from lib.modules.mlp import MLP
import logging
from scipy.spatial import ConvexHull

logger = logging.getLogger(__name__)


def info_nce_loss(x, y, temperature=0.07):

    # 获取 batch size
    batch_size = x.size(0)
    
    # 对 x 和 y 做 L2 归一化
    # x = F.normalize(x, dim=1)
    # y = F.normalize(y, dim=1)
    
    # 计算相似度矩阵 (batch_size, batch_size)
    # x 和 y 的相似度矩阵的对角线元素是正样本，其它元素是负样本
    similarity_matrix = torch.mm(x, y.t()) / temperature
    
    # 创建标签，正样本的标签是对角线元素，即匹配的 (i, i)
    labels = torch.arange(batch_size).to(x.device)
    
    # 使用交叉熵损失函数计算 InfoNCE 损失
    loss = F.cross_entropy(similarity_matrix, labels)
    
    return loss


# def compute_iou_labels(bboxes1, bboxes2, lens, eps=1e-6):
#     """
#     计算bboxes1与bboxes2最为相似的bbox标签（one-hot形式）。
    
#     参数：
#     bboxes1: [batch_size, 128, 8, 3]  # 128个候选边界框，每个边界框由8个顶点的3D坐标定义
#     bboxes2: [batch_size, 8, 3]  # Ground truth边界框，每个边界框由8个顶点的3D坐标定义
#     lens: [batch_size]  # 每个batch中的有效候选边界框数量
#     eps: float  # 用于避免除以零的epsilon值
    
#     返回：
#     iou_labels: [batch_size, region_num]  # 每个batch的候选边界框的one-hot标签
#     """
    
#     batch_size = bboxes1.shape[0]
#     max_candidates = bboxes1.shape[1]  # 128个候选框
    
#     iou_labels = torch.zeros((batch_size, max_candidates), dtype=torch.float32)
    
#     for i in range(batch_size):
#         valid_bboxes1 = bboxes1[i, :int(lens[i]), :, :]  # 获取当前batch中有效的候选边界框
#         gt_bbox = bboxes2[i]  # 获取当前batch中的GT边界框
        
#         # 计算IoU
#         ious = compute_ious(valid_bboxes1, gt_bbox, eps)  # 计算iou
        
#         # 找到具有最大IoU的bbox的索引
#         max_iou_idx = torch.argmax(ious)
        
#         # 创建one-hot标签
#         iou_labels[i, max_iou_idx] = 1.0
    
#     return iou_labels

# def compute_ious(bboxes1, bboxes2, eps=1e-6):
#     """
#     计算两个3D边界框集合之间的IoU值。
    
#     参数：
#     bboxes1: [region_num, 8, 3]  # 候选边界框的顶点坐标
#     bboxes2: [8, 3]  # 单个GT边界框的顶点坐标
#     eps: float  # 用于避免除以零的epsilon值
    
#     返回：
#     ious: [region_num]  # 每个候选边界框与GT边界框的IoU值
#     """
    
#     region_num = bboxes1.shape[0]
#     ious = torch.zeros(region_num)

#     # 计算GT边界框的体积
#     volume_bboxes2 = convex_hull_volume(bboxes2)
    
#     for i in range(region_num):
#         bbox1 = bboxes1[i]
        
#         # 计算候选边界框的体积
#         volume_bbox1 = convex_hull_volume(bbox1)
        
#         # 计算交集体积
#         intersection_volume = convex_hull_intersection_volume(bbox1, bboxes2)
        
#         # 计算并集体积
#         union_volume = volume_bbox1 + volume_bboxes2 - intersection_volume
        
#         # 计算IoU
#         ious[i] = intersection_volume / (union_volume + eps)
    
#     return ious

# def convex_hull_volume(points):
#     """
#     计算给定3D点的凸包体积。
    
#     参数：
#     points: [8, 3]  # 8个顶点的3D坐标
    
#     返回：
#     volume: float  # 凸包的体积
#     """
#     hull = ConvexHull(points)
#     return hull.volume

# def convex_hull_intersection_volume(bbox1, bbox2):
#     """
#     计算两个3D边界框的交集凸包体积。
    
#     参数：
#     bbox1: [8, 3]  # 候选边界框的8个顶点坐标
#     bbox2: [8, 3]  # GT边界框的8个顶点坐标
    
#     返回：
#     intersection_volume: float  # 交集凸包的体积
#     """
#     # 合并两个bbox的顶点
#     combined_points = torch.cat((bbox1, bbox2), dim=0).numpy()
    
#     try:
#         # 尝试计算它们的交集凸包
#         hull = ConvexHull(combined_points)
#         return hull.volume
#     except:
#         # 如果没有形成有效的凸包（例如不相交），则返回0
#         return 0.0


def compute_iou_batch_3d(bboxes1, bboxes2, eps=1e-6):
    """
    bboxes1: [batch_size, region_num, 8, 3]  # 8个顶点的坐标
    bboxes2: [batch_size, 8, 3]  # Ground truth边界框，8个顶点的坐标
    return: IoU [batch_size, region_num]
    """
    # 获取每个bbox的最小和最大坐标
    min_b1 = torch.min(bboxes1, dim=2)[0]  # [batch_size, region_num, 3]
    max_b1 = torch.max(bboxes1, dim=2)[0]  # [batch_size, region_num, 3]
    
    min_b2 = torch.min(bboxes2, dim=1, keepdim=True)[0]  # [batch_size, 1, 3]
    max_b2 = torch.max(bboxes2, dim=1, keepdim=True)[0]  # [batch_size, 1, 3]
    
    # 计算交集的最小和最大坐标
    intersect_min = torch.max(min_b1, min_b2)  # [batch_size, region_num, 3]
    intersect_max = torch.min(max_b1, max_b2)  # [batch_size, region_num, 3]
    
    # 计算交集体积
    intersect_dims = torch.clamp(intersect_max - intersect_min, min=0)  # [batch_size, region_num, 3]
    intersection_volume = intersect_dims[:, :, 0] * intersect_dims[:, :, 1] * intersect_dims[:, :, 2]  # [batch_size, region_num]
    
    # 计算每个box的体积
    volume_b1 = (max_b1 - min_b1).prod(dim=2)  # [batch_size, region_num]
    volume_b2 = (max_b2 - min_b2).prod(dim=2).squeeze(1)  # [batch_size]
    
    # 计算并集体积
    union_volume = volume_b1 + volume_b2.unsqueeze(1) - intersection_volume  # [batch_size, region_num]

    
    # 计算 IoU
    iou = intersection_volume / union_volume  # [batch_size, region_num]
    
    return iou


class VSEModel(object):
    """
        The standard VSE model
    """

    def __init__(self, opt):
        # Build Models
        self.grad_clip = opt.grad_clip
        self.img_enc = get_image_encoder(opt.img_dim, opt.embed_size,
                                         no_imgnorm=opt.no_imgnorm)
        self.txt_enc = get_text_encoder(opt, use_bi_gru=True, no_txtnorm=opt.no_txtnorm)
        self.fusion_fc = nn.Sequential(
            nn.Linear(opt.embed_size, 2048), 
            nn.ReLU(),                         
            nn.Linear(2048, opt.embed_size),                           
        ).cuda()
        
        # nn.Linear(opt.embed_size, opt.embed_size).cuda()

        # self.classifier_fc = nn.Linear(opt.embed_size*2, 1).cuda()

        self.classifier_fc = nn.Sequential(
            nn.Linear(opt.embed_size * 2, 256), 
            nn.ReLU(),                         
            nn.Linear(256, 128),          
            nn.ReLU(),               
            nn.Linear(128, 64),              
            nn.ReLU(),                          
            nn.Linear(64, 1)                    
        ).cuda()

        if torch.cuda.is_available():
            self.img_enc.cuda()
            self.txt_enc.cuda()
            cudnn.benchmark = True
 
        # Loss and Optimizer
        # self.criterion = ContrastiveLoss(opt=opt,
        #                                  margin=opt.margin,
        #                                  max_violation=opt.max_violation)
        self.criterion = CCL(opt=opt)
        self.classify_criterion = nn.CrossEntropyLoss()
        # self.criterion = UCCH_ContrastiveLoss()

        params = list(self.txt_enc.parameters())
        params += list(self.img_enc.parameters())

        self.params = params
        self.opt = opt

        self.optimizer = torch.optim.AdamW(self.params, lr=opt.learning_rate)

        logger.info('Use {} as the optimizer, with init lr {}'.format(self.opt.optim, opt.learning_rate))

        self.Eiters = 0
        self.data_parallel = False

    def set_max_violation(self, max_violation):
        # if max_violation:
        #     self.criterion.max_violation_on()
        # else:
        #     self.criterion.max_violation_off()
        return

    def state_dict(self):
        state_dict = [self.img_enc.state_dict(), self.txt_enc.state_dict()]
        return state_dict

    def load_state_dict(self, state_dict):
        self.img_enc.load_state_dict(state_dict[0], strict=False)
        self.txt_enc.load_state_dict(state_dict[1], strict=False)

    def train_start(self):
        """switch to train mode
        """
        self.img_enc.train()
        self.txt_enc.train()

    def val_start(self):
        """switch to evaluate mode
        """
        self.img_enc.eval()
        self.txt_enc.eval()

    def make_data_parallel(self):
        self.img_enc = nn.DataParallel(self.img_enc)
        self.txt_enc = nn.DataParallel(self.txt_enc)
        self.data_parallel = True
        logger.info('Image encoder is data paralleled now.')

    @property
    def is_data_parallel(self):
        return self.data_parallel

    def forward_emb(self, pointclouds, pointcloud_lenghts, pointcloud_bbox, captions, caption_lens):
        """ 计算两个模态的embeddings 和 点云的预测框
        """
        # Set mini-batch dataset
        if torch.cuda.is_available():
            pointclouds = pointclouds.cuda()
            captions = captions.cuda()
            pointcloud_lenghts = pointcloud_lenghts.cuda()
            # caption_lens = caption_lens.cuda() 

        pt_emb, pt_region_embs = self.img_enc(pointclouds, pointcloud_lenghts)

        caption_lens = torch.Tensor(caption_lens).cuda()
        cap_emb, cap_word_embs = self.txt_enc(captions, caption_lens)

        ''' 新加的融合特征part 和 物体分类part '''
        z_feature = torch.add(pt_emb, cap_emb)
        z_feature = self.fusion_fc(z_feature)

        z_feature = F.normalize(z_feature, dim=1)

        # z_feature_epd = cap_emb.unsqueeze(1).expand(-1, pt_region_embs.shape[1], -1)  # ([32, 128, 1024])

        # # 1. 在最后一个维度拼接，得到 [32, 128, 2048] 的特征
        # concat_feature = torch.cat((pt_region_embs, z_feature_epd), dim=-1)
        # # print(cap_emb)
    

        # # 3. 将拼接的特征输入全连接层，得到输出形状 [32, 128, 1]
        # output = self.classifier_fc(concat_feature).squeeze()

        # output = F.softmax(output, dim=1)

        z_feature_expanded = cap_emb.unsqueeze(1)  # 变成 [32, 1, 1024]

        # print(pt_region_embs.shape, pt_emb.shape)

        # 使用 F.cosine_similarity 计算余弦相似度，得到 [32, 128] 的相似度矩阵
        cos_sim = F.cosine_similarity(pt_region_embs, z_feature_expanded, dim=-1)  # [32, 128]
        # final_index = torch.argmax(output.max(dim=-1).values, dim=-1)

        #  print(pointcloud_bbox.shape)  # [32, 128, 8, 3] 


        # torch.Size([32, 128, 1024]) torch.Size([32, 500, 1024])
        return pt_emb, cap_emb, cap_emb, cos_sim.cuda()

    def forward_loss(self, img_emb, cap_emb, z_feature):
        """Compute the loss given pairs of image and caption embeddings
        """

        # raw
        # loss = self.criterion(img_emb, cap_emb)

        # RCL
        sim = img_emb.mm(cap_emb.t())
        loss = self.criterion(sim,sim)

        # UCCH
        # loss = self.criterion(img_emb, cap_emb)

        ''' 最大化z和文本模态的互信息 '''
        loss2 = info_nce_loss(z_feature, cap_emb)

        self.logger.update('Le', loss.item())
        return loss # + loss2

    def train_emb(self, pointclouds, pointcloud_lenghts, pointcloud_bbox, captions, caption_lengths, bbox_gt, index):
        """One training step given images and captions.
        """
        self.Eiters += 1
        self.logger.update('Eit', self.Eiters)
        self.logger.update('lr', self.optimizer.param_groups[0]['lr'])

 
        captions = captions.reshape(captions.size(0)*captions.size(1),captions.size(2))
        caption_lens = caption_lengths.reshape(-1)

        # compute the embeddings
        img_emb, cap_emb, z_feature, predict = self.forward_emb(pointclouds, pointcloud_lenghts, pointcloud_bbox, captions, caption_lens)

        # predict_softmax = torch.softmax(predict, dim=-1)

        ''' 分类的 cls 损失 '''

        ious = compute_iou_batch_3d(pointcloud_bbox, bbox_gt, pointcloud_lenghts)  # [batch_size, region_num] 


        # 找到每个样本 IoU 最大的框索引
        best_match_indices = torch.argmax(ious, dim=1)  # [batch_size]
        
        # 找到每个样本对应的最大 IoU
        max_ious = torch.max(ious, dim=1).values  # [batch_size]

        # 根据最大 IoU 索引生成 one-hot 标签
        one_hot_labels = torch.zeros(ious.shape, dtype=torch.float32)  # [batch_size, region_num]
        valid_iou_mask = max_ious > 0.05
        one_hot_labels.scatter_(1, best_match_indices.unsqueeze(1), 1)
        one_hot_labels[~valid_iou_mask] = 0


        loss_classify = self.classify_criterion(predict, one_hot_labels.cuda())

        # measure accuracy and record loss
        self.optimizer.zero_grad()
        loss = self.forward_loss(img_emb, cap_emb, z_feature)

        loss = loss + 2*loss_classify

        # if warmup_alpha is not None:
        #     loss = loss * warmup_alpha #linear lr warmup

        # compute gradient and update
        loss.backward()
        if self.grad_clip > 0:
            clip_grad_norm_(self.params, self.grad_clip)
        self.optimizer.step()

