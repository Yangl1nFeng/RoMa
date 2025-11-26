"""VSE modules"""

import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict

from transformers import BertModel

from lib.modules.resnet import ResnetFeatureExtractor
from lib.modules.mlp import MLP

import logging

logger = logging.getLogger(__name__)

class SharedConv1d(nn.Module):
    def __init__(self, kernel_size):
        super(SharedConv1d, self).__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size)
    
    def forward(self, x):
        batch_size, in_channels, length = x.shape
        x = x.reshape(batch_size * in_channels, 1, length)
        x = self.conv(x)
        _, _, new_length = x.shape
        x = x.reshape(batch_size, in_channels, new_length)
        
        return x
    
def l1norm(X, dim, eps=1e-8):
    """L1-normalize columns of X
    """
    norm = torch.abs(X).sum(dim=dim, keepdim=True) + eps
    X = torch.div(X, norm)
    return X


def l2norm(X, dim, eps=1e-8):
    """L2-normalize columns of X
    """
    norm = torch.pow(X, 2).sum(dim=dim, keepdim=True).sqrt() + eps
    X = torch.div(X, norm)
    return X


def maxk_pool1d_var(x, dim, k, lengths):
    results = list()
    lengths = list(lengths.cpu().numpy())
    lengths = [int(x) for x in lengths]
    for idx, length in enumerate(lengths):
        k = min(k, length)
        max_k_i = maxk(x[idx, :length, :], dim - 1, k).mean(dim - 1)
        results.append(max_k_i)
    results = torch.stack(results, dim=0)
    return results


def maxk_pool1d(x, dim, k):
    max_k = maxk(x, dim, k)
    return max_k.mean(dim)


def maxk(x, dim, k):
    index = x.topk(k, dim=dim)[1]
    return x.gather(dim, index)


def get_text_encoder(embed_size, no_txtnorm=False):
    return EncoderText(embed_size, no_txtnorm=no_txtnorm)


def get_image_encoder(data_name, img_dim, embed_size, precomp_enc_type='basic',
                      backbone_source=None, backbone_path=None, no_imgnorm=False):
    """A wrapper to image encoders. Chooses between an different encoders
    that uses precomputed image features.
    """
    if precomp_enc_type == 'basic':
        img_enc = EncoderImageAggr(
            img_dim, embed_size, precomp_enc_type, no_imgnorm)
    elif precomp_enc_type == 'backbone':
        backbone_cnn = ResnetFeatureExtractor(backbone_source, backbone_path, fixed_blocks=2)
        img_enc = EncoderImageFull(backbone_cnn, img_dim, embed_size, precomp_enc_type, no_imgnorm)
    else:
        raise ValueError("Unknown precomp_enc_type: {}".format(precomp_enc_type))

    return img_enc


def get_positional_embeddings(positions, embed_size,gamma=1024):
    """
    positions: [batch_size, grid_num, 2]
    embed_size: dimension of the embeddings
    """
    batch_size, grid_num, _ = positions.shape
    position_embeddings = torch.zeros((batch_size, grid_num, embed_size), device=positions.device)
    
    div_term = torch.exp(torch.arange(0, embed_size, 2, device=positions.device).float() * 
                         (-np.log(10000.0) / embed_size)).unsqueeze(0).unsqueeze(0)  # Shape [1, 1, embed_size//2]
    
    x_pos = positions[:, :, 0].unsqueeze(-1)*gamma  
    y_pos = positions[:, :, 1].unsqueeze(-1)*gamma 
    
    x_pos = x_pos.repeat(1, 1, embed_size // 2) 
    y_pos = y_pos.repeat(1, 1, embed_size // 2)  

    x_pos_emb = torch.zeros((batch_size, grid_num, embed_size), device=positions.device)
    y_pos_emb = torch.zeros((batch_size, grid_num, embed_size), device=positions.device)
    
    x_pos_emb[:, :, 0::2] = torch.sin(x_pos * div_term)
    x_pos_emb[:, :, 1::2] = torch.cos(x_pos * div_term)
    y_pos_emb[:, :, 0::2] = torch.sin(y_pos * div_term)
    y_pos_emb[:, :, 1::2] = torch.cos(y_pos * div_term) 
    
    position_embeddings = (x_pos_emb + y_pos_emb) / 2
    
    return position_embeddings


class EncoderImageAggr(nn.Module):
    def __init__(self, img_dim, embed_size, precomp_enc_type='basic', no_imgnorm=False):
        super(EncoderImageAggr, self).__init__()
        self.embed_size = embed_size
        self.no_imgnorm = no_imgnorm
        self.img_dim = img_dim
        self.fc = nn.Linear(img_dim, embed_size)
        self.precomp_enc_type = precomp_enc_type
        if precomp_enc_type == 'basic':
            self.mlp = MLP(img_dim, embed_size // 2, embed_size, 2)
        
        self.theta = 0.5
        self.linear1 = SharedConv1d(kernel_size=1024)
        self.linear2 = nn.Linear(embed_size, embed_size)

    
        self.init_weights()

    def init_weights(self):
        """Xavier initialization for the fully connected layer
        """
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, image, image_lengths, pos):
        """Extract image feature vectors."""
        features = self.fc(image)

        if self.precomp_enc_type == 'basic':
            #    abs
            xy_pos = pos[:, :, :2]  # [batchsize, grid_num, 2]
            pos_embeddings = get_positional_embeddings(xy_pos, self.embed_size)  
            #    rela

            features = self.mlp(image) + features
            pos_feat = features + pos_embeddings

        
        if self.training:
            features_external = self.linear1(pos_feat)
            features_external = torch.div(features_external,1024)
            features_external_ = self.linear2(features)

            features_k_softmax1 = nn.Softmax(dim=1)(features_external)
            features_k_softmax1_ = nn.Softmax(dim=1)(features_external_)
            
            feature_img_1 = torch.sum(features_k_softmax1 * features_k_softmax1_ * features,dim=1)
            feature_img_2 = torch.sum(features_k_softmax1 * features_k_softmax1_ * features,dim=1)
            
        else:
            img_emb= features

            features_in = self.linear1(pos_feat)
            features_in = torch.div(features_in,1024)
            attn = nn.Softmax(dim=1)(features_in)

            features_in_ = self.linear2(features)
            attn_ = nn.Softmax(dim=1)(features_in_)

            feature_img_1 = torch.sum( attn  *  attn_ * img_emb,dim=1)
            feature_img_2 = torch.sum( attn  *  attn_ * img_emb,dim=1)


        if not self.no_imgnorm:
            feature_img_1 = l2norm(feature_img_1, dim=-1)
            feature_img_2 = l2norm(feature_img_2, dim=-1)

        return feature_img_1, feature_img_2

class EncoderImageFull(nn.Module):
    def __init__(self, backbone_cnn, img_dim, embed_size, precomp_enc_type='basic', no_imgnorm=False):
        super(EncoderImageFull, self).__init__()
        self.backbone = backbone_cnn
        self.image_encoder = EncoderImageAggr(img_dim, embed_size, precomp_enc_type, no_imgnorm)
        self.backbone_freezed = False

    def forward(self, images):
        """Extract image feature vectors."""
        base_features = self.backbone(images)
        features = self.image_encoder(base_features)

        return features

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        logger.info('Backbone freezed.')

    def unfreeze_backbone(self, fixed_blocks):
        for param in self.backbone.parameters():  # open up all params first, then adjust the base parameters
            param.requires_grad = True
        self.backbone.set_fixed_blocks(fixed_blocks)
        self.backbone.unfreeze_base()
        logger.info('Backbone unfreezed, fixed blocks {}'.format(self.backbone.get_fixed_blocks()))


# Language Model with BERT
class EncoderText(nn.Module):
    def __init__(self, embed_size, no_txtnorm=False):
        super(EncoderText, self).__init__()
        self.embed_size = embed_size
        self.no_txtnorm = no_txtnorm

        self.bert = BertModel.from_pretrained('bert-base-uncased')
        # bert_path = './bert/'
        # self.bert = BertModel.from_pretrained(bert_path)
        self.linear = nn.Linear(768, embed_size)
        self.linear1 = SharedConv1d(kernel_size=1024)
        self.linear2 = nn.Linear(embed_size, embed_size)
        self.dropout = nn.Dropout(0.1)
        self.init_weights()


    def forward(self, x, lengths):
        """Handles variable size captions
        """
        # Embed word ids to vectors
        bert_attention_mask = (x != 0).float()
        with torch.no_grad():
            bert_emb = self.bert(x, bert_attention_mask)[0]  # B x N x D
    
        cap_emb = self.linear(bert_emb)
        # cap_emb = self.dropout(cap_emb)

        max_len = 500
        mask = torch.arange(max_len).expand(lengths.size(0), max_len).to(lengths.device)
        mask = (mask < lengths.long().unsqueeze(1)).unsqueeze(-1)
        
        cap_emb = cap_emb[:, :500, :] 

        if self.training:
            cap_external = self.linear1(cap_emb)
            cap_external = torch.div(cap_external, 1024)
            cap_external_ = self.linear2(cap_emb)
            
            cap_external = cap_external.masked_fill(mask == 0,-10000)
            cap_external_ = cap_external_.masked_fill(mask == 0,-10000)


            #attn
            attn = nn.Softmax(dim=1)(cap_external)
            attn_ = nn.Softmax(dim=1)(cap_external_)

            attn = attn.masked_fill(mask == 0,0)
            attn_ = attn_.masked_fill(mask == 0,0)

            feature_cap = attn * attn_ * cap_emb
            feature_cap = torch.sum(feature_cap,dim=1)

            feature_cap_2 = attn_ * attn * cap_emb
            feature_cap_2 = torch.sum(feature_cap_2,dim=1)
            
        else:
            cap_external = self.linear1(cap_emb)
            cap_external = torch.div(cap_external, 1024)
            cap_external = cap_external.masked_fill(mask == 0,-10000)
            attn = nn.Softmax(dim=1)(cap_external)
            attn = attn.masked_fill(mask == 0,0)
            feature_cap = attn * cap_emb
            feature_cap = torch.sum(feature_cap,dim=1)
            
            cap_external_ = self.linear2(cap_emb)
            cap_external_ = cap_external_.masked_fill(mask == 0,-10000)
            attn_ = nn.Softmax(dim=1)(cap_external_)
            attn_ = attn_.masked_fill(mask == 0,0)
            feature_cap_2 = attn_ * attn * cap_emb
            feature_cap_2 = torch.sum(feature_cap_2,dim=1)
            

            
        if not self.no_txtnorm:
            feature_cap = l2norm(feature_cap, dim=-1) 
            feature_cap_2 = l2norm(feature_cap_2, dim=-1) 

        return feature_cap,feature_cap_2 

    def init_weights(self):
        """Xavier initialization for the fully connected layer
        """
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()