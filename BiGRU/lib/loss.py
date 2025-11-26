import torch
import torch.nn as nn
from torch.autograd import Variable

class UCCH_ContrastiveLoss(nn.Module):
    """
    Compute contrastive loss
    """

    def __init__(self, margin=0.2, shift=2., measure=False, max_violation=False):
        super(UCCH_ContrastiveLoss, self).__init__()
        self.margin = margin
        self.shift = shift
        
        self.sim = lambda x, y: x.mm(y.t())

        self.max_violation = max_violation
        self.count = 1

    def set_margin(self, margin):
        self.margin = margin

    def loss_func(self, cost, tau):
        cost = (cost - cost.diag().reshape([-1, 1])).exp()
        I = (cost.diag().diag() == 0)
        return cost[I].sum() / (cost.shape[0] * (cost.shape[0] - 1))

    def forward(self, im, s=None, tau=0.2, lab=None):
        if s is None:
            scores = im
            diagonal = im[:, 0].view(im.size(0), 1)
            d1 = diagonal.expand_as(scores)

            # compare every diagonal score to scores in its column
            # caption retrieval
            cost = (self.margin + scores - d1).clamp(min=0)
            # keep the maximum violating negative for each query
            if self.max_violation:
                cost = cost.max(1)[0]

            return cost.sum()

        else:
            # compute image-sentence score matrix
            scores = self.sim(im, s)
            self.count += 1
            
            diagonal = scores.diag().view(im.size(0), 1)
            d1 = diagonal.expand_as(scores)
            d2 = diagonal.t().expand_as(scores)
            mask_s = (scores >= (d1 - self.margin)).float().detach()
            cost_s = scores * mask_s + (1. - mask_s) * (scores - self.shift)
            mask_im = (scores >= (d2 - self.margin)).float().detach()
            cost_im = scores * mask_im + (1. - mask_im) * (scores - self.shift)
            loss = (-cost_s.diag() + tau * (cost_s / tau).exp().sum(1).log() + self.margin).mean() + (-cost_im.diag() + tau * (cost_im / tau).exp().sum(0).log() + self.margin).mean()
            return loss

class CCL(nn.Module):
    """
    Compute contrastive loss
    """
    def __init__(self, opt, tau=0.15, method='log', q=0.8, ratio=0):
        super(CCL, self).__init__()
        self.opt = opt
        self.tau = tau # tau
        self.method = method
        self.q = q
        self.ratio = ratio
        self.mask_2 = [
                        [0., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0.],
                        [0., 0., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1.],
                        [1., 0., 0., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0.],
                        [0., 1., 0., 0., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1.],
                        [1., 0., 1., 0., 0., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0.],
                        [0., 1., 0., 1., 0., 0., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1.],
                        [1., 0., 1., 0., 1., 0., 0., 0., 1., 0., 1., 0., 1., 0., 1., 0.],
                        [0., 1., 0., 1., 0., 1., 0., 0., 0., 1., 0., 1., 0., 1., 0., 1.],
                        [1., 0., 1., 0., 1., 0., 1., 0., 0., 0., 1., 0., 1., 0., 1., 0.],
                        [0., 1., 0., 1., 0., 1., 0., 1., 0., 0., 0., 1., 0., 1., 0., 1.],
                        [1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 0., 0., 1., 0., 1., 0.],
                        [0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 0., 0., 1., 0., 1.],
                        [1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 0., 0., 1., 0.],
                        [0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 0., 0., 1.],
                        [1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 0., 0.],
                        [0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 0.]
                        ]
        self.mask_3 = [
                        [0., 1., 1., 1., 1., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
                        [1., 0., 1., 1., 1., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
                        [1., 1., 0., 1., 1., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
                        [1., 1., 1., 0., 1., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
                        [1., 1., 1., 1., 0., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
                        [1., 1., 1., 1., 1., 0., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
                        [1., 1., 1., 1., 1., 1., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
                        [1., 1., 1., 1., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
                        [1., 1., 1., 1., 1., 1., 1., 1., 0., 0., 1., 0., 1., 0., 1., 0.],
                        [0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 1., 1., 1., 1., 1., 1.],
                        [0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 0., 1., 1., 1., 1., 1.],
                        [0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 0., 1., 1., 1., 1.],
                        [0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 0., 1., 1., 1.],
                        [0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 1., 0., 1., 1.],
                        [0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 1., 1., 0., 1.],
                        [0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 1., 1., 1., 0.]
                        ]
        self.mask_2 = torch.tensor(self.mask_2).cuda()

    def forward(self, scores1, scores2):
        
        eps = 1e-10

        scores1 = (scores1 / self.tau).exp()
        i2t = scores1 / (scores1.sum(1, keepdim=True) + eps)
        t2i = scores1.t() / (scores1.t().sum(1, keepdim=True) + eps)

        scores2 = (scores2 / self.tau).exp()
        i2t_ = scores2 / (scores2.sum(1, keepdim=True) + eps)
        t2i_ = scores2.t() / (scores2.t().sum(1, keepdim=True) + eps)
    
        randn, eye = torch.rand_like(scores2), torch.eye(scores2.shape[0]).cuda()
        randn[eye > 0] = randn.min(dim=1)[0] - 1  # 对角线接近-1
        n = scores2.shape[0]
        num = n - 1 if self.ratio <= 0 or self.ratio >= 1 else int(self.ratio * n)
        V, K = randn.topk(num, dim=1)
        mask = torch.zeros_like(scores2)    # 和raw loss的形状是一样的
        mask[torch.arange(n).reshape([-1, 1]).cuda(), K] = 1.

        # mm_a = (torch.arange(scores.size(0))//self.opt.hardnum +1) * self.opt.hardnum
        # mask_a = torch.arange(n).view(n,1).expand_as(scores)
        # mask1 = (mask_a<mm_a.long())
        # # mask = torch.mul((mask1 * mask1.t()).long().float(), 0.8)
        # mask =(mask1 * mask1.t()).long().float()
        # mask = torch.sub(1,mask).cuda()

        # mask_2 = torch.sub(1.,mask).cuda()
        # mask_2 = mask_2 - torch.eye(mask.shape[0]).cuda()
        
        # if torch.cuda.is_available():
        #     I = mask.cuda()
        if self.method == 'log':
            alpha = 6
            # criterion = lambda x: -((1. - x + eps).log() * mask).sum(1).sum(0) / 12 # - 0.5 * (((x + eps).log() * mask_2).sum(1).sum(0) / 2)  #  - ((x + eps).log() * mask_2).sum(1).mean()
            # criterion = lambda x: (-alpha * torch.mul(torch.sub(1,x)**(1/alpha), torch.log(1-x)) * mask).sum(1).sum(0) / (scores.size(0)-self.opt.hardnum) # - 0.2 * (5 * torch.mul(x**0.2, torch.log(x)) * mask_2).sum(1).sum(0) / (self.opt.hardnum)
            # criterion = lambda x: (-1 * torch.log(1-x) * mask).sum(1).sum(0) / (scores.size(0)-self.opt.hardnum)
            # criterion = lambda x: (-alpha * torch.mul(torch.sub(1,x)**(1/alpha), torch.log(1-x)) * self.mask_2).sum(1).sum(0) # / ((scores.size(0)-self.opt.hardnum)/2) # / (scores.size(0)-self.opt.hardnum)
            criterion = lambda x: (-alpha * torch.mul(torch.sub(1,x)**(1/alpha), torch.log(1-x)) * torch.sub(1,torch.eye(8).cuda())).sum(1).sum(0) / (scores1.size(0)-1)
            # criterion = lambda x: (-torch.mul(torch.sub(1,x)**(1), torch.log(1-x)) * torch.sub(1,torch.eye(8).cuda())).sum(1).sum(0) / (scores1.size(0)-1)
        return  criterion(i2t_) + criterion(t2i_)

class ContrastiveLoss(nn.Module):
    """
    Compute contrastive loss (max-margin based)
    """

    def __init__(self, opt, margin=0.2, max_violation=False):
        super(ContrastiveLoss, self).__init__()
        self.opt = opt
        self.margin = margin
        self.max_violation = max_violation

    def max_violation_on(self):
        self.max_violation = True
        print('Use VSE++ objective.')

    def max_violation_off(self):
        self.max_violation = False
        print('Use VSE0 objective.')

    def forward(self, im, s):
        # compute image-sentence score matrix
        scores = get_sim(im, s)  #bk,b
        # 一共16张，hardnum是连着的
     
        hardnum = self.opt.hardnum
        mm_a = (torch.arange(scores.size(0))//self.opt.hardnum +1) * self.opt.hardnum
        mask_a = torch.arange(im.size(0)).view(im.size(0),1).expand_as(scores)
        mask1 = (mask_a<mm_a.long())
        mask = mask1 * mask1.t()
        if torch.cuda.is_available():
            I = mask.cuda()      # 16x16 

        # caption retrieval 
        scores_inner = torch.masked_select(scores,I).reshape(scores.size(0)//hardnum, hardnum, hardnum)   # 8x2x2
        
        scores_image = scores_inner.min(dim=2)[0].reshape((-1,1))
        cost_s = (self.margin + scores - scores_image.view(im.size(0),1).expand_as(scores)).clamp(min=0)

        #image retrieval
        scores_caption = scores_inner.min(dim=1)[0].reshape((1,-1))
        cost_im = (self.margin + scores - scores_caption.view(1,s.size(0)).expand_as(scores)).clamp(min=0)

        cost_s = cost_s.masked_fill_(I, 0)
        cost_im = cost_im.masked_fill_(I, 0)

        if self.max_violation:
            cost_im = cost_im.max(0)[0]
            cost_s = cost_s.max(1)[0]
            
        cost_im = cost_im.sum()    
        cost_s = cost_s.sum()
        return cost_im + cost_s


def get_sim(images, captions):
    similarities = images.mm(captions.t())
    return similarities

def l2norm(X, dim, eps=1e-8):
    """L2-normalize columns of X
    """
    norm = torch.pow(X, 2).sum(dim=dim, keepdim=True).sqrt() + eps
    X = torch.div(X, norm)
    return X