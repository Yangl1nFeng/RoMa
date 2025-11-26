"""VSE modules"""

import torch
import torch.nn as nn
import numpy as np
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from lib.modules.resnet import ResnetFeatureExtractor
from lib.modules.mlp import MLP

import logging

import json
import os

logger = logging.getLogger(__name__)

class SharedConv1d(nn.Module):
    def __init__(self, kernel_size):
        super(SharedConv1d, self).__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size)  # 单通道卷积
    
    def forward(self, x):
        # 输入 x 的形状为 (batch_size, in_channels, length)
        batch_size, in_channels, length = x.shape
        
        # 重新排列输入数据的形状以适应单通道卷积 (batch_size * in_channels, 1, length)
        x = x.reshape(batch_size * in_channels, 1, length)
        
        # 应用卷积操作
        x = self.conv(x)
        
        # 再重新排列输出数据的形状 (batch_size, in_channels, new_length)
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


def get_text_encoder(opt, use_bi_gru=True, no_txtnorm=False):
    return EncoderText(opt, use_bi_gru=use_bi_gru,no_txtnorm=no_txtnorm)


def get_image_encoder(img_dim, embed_size, precomp_enc_type='basic', no_imgnorm=False):
    """A wrapper to image encoders. Chooses between an different encoders
    that uses precomputed image features.
    """
    img_enc = EncoderImageAggr(img_dim, embed_size, precomp_enc_type, no_imgnorm)
    return img_enc

# def get_positional_embeddings(positions, embed_size):
#     """
#     positions: [batch_size, grid_num, 2]
#     embed_size: dimension of the embeddings
#     """
#     batch_size, grid_num, _ = positions.shape
#     position_embeddings = torch.zeros((batch_size, grid_num, embed_size), device=positions.device)
    
#     div_term = torch.exp(torch.arange(0, embed_size, 2, device=positions.device).float() * 
#                          (-np.log(10000.0) / embed_size)).unsqueeze(0).unsqueeze(0)  # Shape [1, 1, embed_size//2]
    
#     # Expand positions to match the shape of div_term
#     positions = positions.unsqueeze(-1)  # Shape [batch_size, grid_num, 2, 1]

#     positions = positions.repeat(1, 1, 1, embed_size // 2)  # Shape [batch_size, grid_num, 2, embed_size//2]
    
#     position_embeddings[:, :, 0::2] = torch.sin(positions[:, :, 0] * embed_size * div_term)  # Shape [batch_size, grid_num, embed_size//2]
#     position_embeddings[:, :, 1::2] = torch.cos(positions[:, :, 1] * embed_size * div_term)  # Shape [batch_size, grid_num, embed_size//2]
    
#     return position_embeddings

def get_positional_embeddings(positions, embed_size,gamma=1024):
    """
    positions: [batch_size, grid_num, 2]
    embed_size: dimension of the embeddings
    """
    batch_size, grid_num, _ = positions.shape
    position_embeddings = torch.zeros((batch_size, grid_num, embed_size), device=positions.device)
    
    div_term = torch.exp(torch.arange(0, embed_size, 2, device=positions.device).float() * 
                         (-np.log(10000.0) / embed_size)).unsqueeze(0).unsqueeze(0)  # Shape [1, 1, embed_size//2]
    
    # Expand positions to match the shape of div_term
    x_pos = positions[:, :, 0].unsqueeze(-1)*gamma  # Shape [batchsize, grid_num, 1]
    y_pos = positions[:, :, 1].unsqueeze(-1)*gamma  # Shape [batchsize, grid_num, 1]
    
    x_pos = x_pos.repeat(1, 1, embed_size // 2)  # Shape [batchsize, grid_num, embed_size//2]
    y_pos = y_pos.repeat(1, 1, embed_size // 2)  # Shape [batchsize, grid_num, embed_size//2]

    x_pos_emb = torch.zeros((batch_size, grid_num, embed_size), device=positions.device)
    y_pos_emb = torch.zeros((batch_size, grid_num, embed_size), device=positions.device)
    
    x_pos_emb[:, :, 0::2] = torch.sin(x_pos * div_term)  # Shape [batchsize, grid_num, embed_size]
    x_pos_emb[:, :, 1::2] = torch.cos(x_pos * div_term)  # Shape [batchsize, grid_num, embed_size]
    y_pos_emb[:, :, 0::2] = torch.sin(y_pos * div_term)  # Shape [batchsize, grid_num, embed_size]
    y_pos_emb[:, :, 1::2] = torch.cos(y_pos * div_term)  # Shape [batchsize, grid_num, embed_size]
    
    position_embeddings = (x_pos_emb + y_pos_emb) / 2   # (x_pos_emb + y_pos_emb) / 2
    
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
        # self.linear1 = nn.Conv1d(200, 200, 1024)
        self.linear1 = SharedConv1d(kernel_size=1024)
        self.linear2 = nn.Linear(embed_size, embed_size)
        # self.linear1 = nn.Linear(embed_size, embed_size)
        # self.pos_embedding = nn.Parameter(torch.randn(200, embed_size))
    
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
            # When using pre-extracted region features, add an extra MLP for embedding transformation
            #    abs
            xy_pos = pos[:, :, :2]  # [batchsize, grid_num, 2]
            pos_embeddings = get_positional_embeddings(xy_pos, self.embed_size)  # [batchsize, grid_num, embed_size]
            #    rela
            # pos_embeddings = self.pos_embedding.unsqueeze(0).expand(image.shape[0], -1, -1)

            features = self.mlp(image) + features
            pos_feat = features + pos_embeddings

            # distances = compute_distance(pos)
            # pos_features = torch.matmul(distances, features)

        
        if self.training:
            features_external = self.linear1(pos_feat)
            features_external = torch.div(features_external,1024)
            # features_external = self.relu(features_external)
            features_external_ = self.linear2(features)

            # features_external_ = self.relu(features_external_)

            # features_external__ = self.linear2(features)
            # # features_external__ = self.relu(features_external__)
            # features_external__ = self.dropout3(features_external__)

            # features_external___ = self.linear2_2(features)
            # features_external___ = self.dropout4(features_external___)

            # cap_external_row_col = self.linear2(features)
            # cap_external_row_col_ = self.linear2_2(features)

            #mask1
            # features_external1 = features_external.masked_fill(self.mask1 == 0,-10000)
            # features_external_ = features_external_.masked_fill(self.mask2 == 0,-10000)
            features_external1 = features_external
            features_k_softmax1 = nn.Softmax(dim=1)(features_external1)
            features_k_softmax1_ = nn.Softmax(dim=1)(features_external_)
            # features_k_softmax1__ = nn.Softmax(dim=1)(features_external__-torch.max(features_external__,dim=1)[0].unsqueeze(1))
            # features_k_softmax1___ = nn.Softmax(dim=1)(features_external___-torch.max(features_external___,dim=1)[0].unsqueeze(1))

            # features_col_row_softmax1 = nn.Softmax(dim=1)(cap_external_row_col-torch.max(cap_external_row_col,dim=1)[0].unsqueeze(1))
            # features_col_row_softmax1_ = nn.Softmax(dim=2)(cap_external_row_col_-torch.max(cap_external_row_col_,dim=2)[0].unsqueeze(2))

            # attn = self.multi_atten(img_emb, img_emb, img_emb)

            # attn1 = features_k_softmax1.masked_fill(mask1 == 0,0)
            feature_img_1 = torch.sum(self.theta * features_k_softmax1 * (1-self.theta) * features_k_softmax1_ * features,dim=1)
            feature_img_2 = torch.sum(self.theta *features_k_softmax1 * (1-self.theta) * features_k_softmax1_ * features,dim=1)
            # feature_img3 = torch.sum(features_k_softmax1__ * img_emb,dim=1) 
            # feature_img4 = torch.sum(features_k_softmax1___ * img_emb,dim=1) 
            # feature_img3 = torch.sum(features_col_row_softmax1 * features_col_row_softmax1_ * img_emb,dim=1) 
            #mask2       
            # features_external2 = features_external.masked_fill(mask2 == 0,-10000)
            # features_external2 = features_external_2
            # features_k_softmax2 = nn.Softmax(dim=1)(features_external2-torch.max(features_external2,dim=1)[0].unsqueeze(1))
            # features_k_softmax2_ = nn.Softmax(dim=2)(features_external_2_-torch.max(features_external_2_,dim=2)[0].unsqueeze(2))
            # # attn2 = features_k_softmax2.masked_fill(mask2 == 0,0)
            # attn2 = features_k_softmax2 * features_k_softmax2_
            # feature_img2 = torch.sum(attn2 * img_emb,dim=1)   
            # feature_img = feature_img1.unsqueeze(1).reshape(-1,img_emb.size(-1))

        else:
            img_emb= features

            features_in = self.linear1(pos_feat)
            features_in = torch.div(features_in,52)
            attn = nn.Softmax(dim=1)(features_in)

            features_in_ = self.linear2(features)
            attn_ = nn.Softmax(dim=1)(features_in_)

            feature_img_1 = torch.sum(self.theta * attn * (1-self.theta) *  attn_ * img_emb,dim=1)
            feature_img_2 = torch.sum(self.theta * attn * (1-self.theta) *  attn_ * img_emb,dim=1)

        if not self.no_imgnorm:
            feature_img_1 = l2norm(feature_img_1, dim=-1)
            feature_img_2 = l2norm(feature_img_2, dim=-1)

        return feature_img_1, feature_img_2



# Language Model with BiGRU
class EncoderText(nn.Module):
    def __init__(self, opt, use_bi_gru=True, no_txtnorm=False):
        super(EncoderText, self).__init__()
        self.embed_size = opt.embed_size
        self.no_txtnorm = no_txtnorm

        self.theta = 0.5

        # word embedding
        self.embed = nn.Embedding(opt.vocab_size, opt.word_dim)

        # caption embedding
        self.rnn = nn.GRU(opt.word_dim, opt.embed_size, opt.num_layers, batch_first=True, bidirectional=use_bi_gru)
        # self.linear1 = nn.Linear(opt.embed_size, opt.embed_size)
        # self.linear1 = nn.Conv1d(500, 500, 1024)
        self.linear1 = SharedConv1d(kernel_size=1024)
        self.linear2 = nn.Linear(opt.embed_size, opt.embed_size)
        # self.linear1 = nn.Linear(opt.embed_size, opt.embed_size)

        self.ts = 500. * torch.ones(8)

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

    def forward(self, x, lengths, pos):
        """Handles variable size captions
        """
        # Embed word ids to vectors
        x_emb = self.embed(x)

        # x_emb = self.dropout(x_emb)

        lengths = lengths.clamp(min=1) #
        # sorted_seq_lengths, indices = torch.sort(lengths, descending=True)
        
        # _, desorted_indices = torch.sort(indices, descending=False) #
        
        self.rnn.flatten_parameters()
        #x_emb_rnn = x_emb[indices]
        packed = pack_padded_sequence(x_emb, self.ts, batch_first=True,enforce_sorted=True)

        # lengths = lengths.clamp(min=1)#
        # sorted_seq_lengths, indices = torch.sort(lengths, descending=True)
        # _, desorted_indices = torch.sort(indices, descending=False)#

        # self.rnn.flatten_parameters()
        # x_emb_rnn=x_emb[indices]
        # packed = pack_padded_sequence(x_emb_rnn, sorted_seq_lengths.cpu(), batch_first=True,enforce_sorted=True)

        # Forward propagate RNN
        out, _ = self.rnn(packed)

        # Reshape *final* output to (batch_size, hidden_size)
        cap_emb_rnn, cap_len = pad_packed_sequence(out, batch_first=True)
        # cap_emb = cap_emb_rnn[desorted_indices]
        cap_emb = cap_emb_rnn
        
        cap_emb = (cap_emb[:, :, :cap_emb.size(2) // 2] + cap_emb[:, :, cap_emb.size(2) // 2:]) / 2
        # cap_emb.shape = [batch_size, word_num, emb_dim]


        max_len = 500
        mask = torch.arange(max_len).expand(lengths.size(0), max_len).to(lengths.device)
        mask = (mask < lengths.long().unsqueeze(1)).unsqueeze(-1)
        
        cap_emb = cap_emb[:, :500, :] 

        if self.training:
            cap_external = self.linear1(cap_emb)
            cap_external = torch.div(cap_external,1024)
            cap_external_ = self.linear2(cap_emb)
            
            cap_external = cap_external.masked_fill(mask == 0,-10000)
            cap_external_ = cap_external_.masked_fill(mask == 0,-10000)

            #attn
            attn = nn.Softmax(dim=1)(cap_external)
            attn_ = nn.Softmax(dim=1)(cap_external_)
            
            attn = attn.masked_fill(mask == 0,0)
            attn_ = attn_.masked_fill(mask == 0,0)

            feature_cap = self.theta*attn *(1-self.theta)* attn_ * cap_emb
            feature_cap = torch.sum(feature_cap,dim=1)
            # feature_cap = torch.sum(attn * cap_emb,dim=1)  # [bs*2, 1024]

            feature_cap_2 = self.theta*attn *(1-self.theta)* attn_ * cap_emb
            feature_cap_2 = torch.sum(feature_cap_2,dim=1)

        else:
            cap_external = self.linear1(cap_emb)
            cap_external = torch.div(cap_external,1024)
            cap_external = cap_external.masked_fill(mask == 0,-10000)
            attn = nn.Softmax(dim=1)(cap_external)
            attn = attn.masked_fill(mask == 0,0)
            
            
            cap_external_ = self.linear2(cap_emb)
            cap_external_ = cap_external_.masked_fill(mask == 0,-10000)
            attn_ = nn.Softmax(dim=1)(cap_external_)
            attn_ = attn_.masked_fill(mask == 0,0)

            feature_cap = self.theta*attn *(1-self.theta)* attn_ * cap_emb
            feature_cap = torch.sum(feature_cap,dim=1)
            feature_cap_2 = self.theta*attn *(1-self.theta)* attn_ * cap_emb
            feature_cap_2 = torch.sum(feature_cap_2,dim=1)
        

        if not self.no_txtnorm:
            feature_cap = l2norm(feature_cap, dim=-1) 
            feature_cap_2 = l2norm(feature_cap_2, dim=-1) 

        return feature_cap,feature_cap_2 
