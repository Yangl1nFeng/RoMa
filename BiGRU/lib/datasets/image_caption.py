"""COCO dataset loader"""
import torch
import torch.utils.data as data
import os
import os.path as osp
import numpy as np
# from imageio import imread
import random
import json

import h5py
import nltk
import csv
import io
import pandas as pd

import logging

logger = logging.getLogger(__name__)
     
class PrecompRegionDataset(data.Dataset):
    """
    Load precomputed captions and image features for COCO or Flickr
    """

    def __init__(self, data_path, data_name, data_split, vocab, opt, train):
        self.vocab = vocab
        self.opt = opt
        self.data_split = data_split
        self.train = train
        self.data_path = data_path
        self.data_name = data_name

        # Captions
        self.captions = []
          
        if 'scanrefer' == opt.data_name:
            self.pos = None
            self.sample_list = []

            # load point clouds
            if data_split == 'train':
                self.pointclouds = np.load('../data/pt2vec_200_random_train.npy')
                pos_temp = np.load('../data/pt2vec_200_random_pos_train.npy')
                jsonl_path = "../data/scanrefer_train.jsonl"
            else:
                self.pointclouds = np.load('../data/pt2vec_200_random_val.npy')
                pos_temp = np.load('../data/pt2vec_200_random_pos_val.npy')
                jsonl_path = "../data/scanrefer_val.jsonl"

            x_coords = pos_temp[:, :, 0]
            y_coords = pos_temp[:, :, 1]

            x_min = x_coords.min(axis=1, keepdims=True)
            x_max = x_coords.max(axis=1, keepdims=True)
            x_normalized = (x_coords - x_min) / (x_max - x_min)

            y_min = y_coords.min(axis=1, keepdims=True)
            y_max = y_coords.max(axis=1, keepdims=True)
            y_normalized = (y_coords - y_min) / (y_max - y_min)

            self.pos = pos_temp.copy()
            self.pos[:, :, 0] = x_normalized
            self.pos[:, :, 1] = y_normalized

            self.captions = []
            self.scene_ids = []

            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line)   
                    self.captions.append(item['description'])
                    self.scene_ids.append(item["scene_id"])     

        if 'nr3d' == opt.data_name:
            self.pos = None
            self.sample_list = []

            # load point clouds
            if data_split == 'train':
                self.pointclouds = np.load('../data/pt2vec_200_random_train.npy')
                pos_temp = np.load('../data/pt2vec_200_random_pos_train.npy')
                jsonl_path = "../data/nr3d_train.jsonl"
            else:
                self.pointclouds = np.load('../data/pt2vec_200_random_val.npy')
                pos_temp = np.load('../data/pt2vec_200_random_pos_val.npy')
                jsonl_path = "../data/nr3d_val.jsonl"

            x_coords = pos_temp[:, :, 0]
            y_coords = pos_temp[:, :, 1]

            x_min = x_coords.min(axis=1, keepdims=True)
            x_max = x_coords.max(axis=1, keepdims=True)
            x_normalized = (x_coords - x_min) / (x_max - x_min)

            y_min = y_coords.min(axis=1, keepdims=True)
            y_max = y_coords.max(axis=1, keepdims=True)
            y_normalized = (y_coords - y_min) / (y_max - y_min)

            self.pos = pos_temp.copy()
            self.pos[:, :, 0] = x_normalized
            self.pos[:, :, 1] = y_normalized

            self.captions = []
            self.scene_ids = []

            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line)   
                    self.captions.append(item['description'])
                    self.scene_ids.append(item["scan_id"])

        elif '3DLLM' == opt.data_name: 
            print('Using 3d-llm dataset!')
            if data_split == 'train':
                self.pointclouds = np.load('../data/3d_llm_grid_train.npy')   # bs * imagedim
                pos_temp = np.load('../data/3d_llm_pos_train.npy')
            else:
                self.pointclouds = np.load('../data/3d_llm_grid_val.npy')
                pos_temp = np.load('../data/3d_llm_pos_val.npy')
            
            x_coords = pos_temp[:, :, 0]
            y_coords = pos_temp[:, :, 1]

            x_min = x_coords.min(axis=1, keepdims=True)
            x_max = x_coords.max(axis=1, keepdims=True)
            x_normalized = (x_coords - x_min) / (x_max - x_min)

            y_min = y_coords.min(axis=1, keepdims=True)
            y_max = y_coords.max(axis=1, keepdims=True)
            y_normalized = (y_coords - y_min) / (y_max - y_min)

            self.pos = pos_temp.copy()
            self.pos[:, :, 0] = x_normalized
            self.pos[:, :, 1] = y_normalized
            
            if data_split == 'train':   
                with open('../data/3d_llm_scene_description_train_sorted.json', "r", encoding="utf-8") as json_file:   
                    json_list = json.load(json_file)
                    for dic in json_list:
                        self.captions.append(dic['answers'][0])
            
            else:
                with open('../data/3d_llm_scene_description_val_sorted.json', "r", encoding="utf-8") as json_file:   
                    json_list = json.load(json_file)
                    for dic in json_list:
                        self.captions.append(dic['answers'][0])

        else:
            print('New 3d-text retv dataset!')
            if data_split == 'train':
                self.pointclouds = np.load('../data/3D_Text_Retrv_grid_train.npy')   # bs * imagedim
                pos_temp = np.load('../data/3D_Text_Retrv_pos_train.npy')
            else:
                self.pointclouds = np.load('../data/3D_Text_Retrv_grid_val.npy')
                pos_temp = np.load('../data/3D_Text_Retrv_pos_val.npy')
                
            x_coords = pos_temp[:, :, 0]
            y_coords = pos_temp[:, :, 1]

            x_min = x_coords.min(axis=1, keepdims=True)
            x_max = x_coords.max(axis=1, keepdims=True)
            x_normalized = (x_coords - x_min) / (x_max - x_min)

            y_min = y_coords.min(axis=1, keepdims=True)
            y_max = y_coords.max(axis=1, keepdims=True)
            y_normalized = (y_coords - y_min) / (y_max - y_min)

            self.pos = pos_temp.copy()
            self.pos[:, :, 0] = x_normalized
            self.pos[:, :, 1] = y_normalized

            if data_split == 'train':   
                with open('../data/3D_Text_Retrv_train_final_sorted.json', "r", encoding="utf-8") as json_file:   
                    json_list = json.load(json_file)
                    for dic in json_list:
                        self.captions.append(dic['description'])
            else:
                with open('../data/3D_Text_Retrv_val_final_sorted.json', "r", encoding="utf-8") as json_file:   
                    json_list = json.load(json_file)
                    for dic in json_list:
                        self.captions.append(dic['description'])

        self.length = len(self.captions)
        print('txt len:' + str(self.length))
        num_pointclouds = len(self.pointclouds)
        print('image len:' + str(num_pointclouds))


        if '3DLLM' == opt.data_name:
            self.pt_div = 2
        else:
            self.pt_div = 10

        

    def __getitem__(self, index):
        
        caption = self.captions[index]
        img_id = index // self.pt_div
        
        if self.data_split == 'train':
            image = self.pointclouds[img_id]
            pos = self.pos[img_id]
            target = []
            target_len = []

            target_i = process_caption(self.vocab, caption, self.train) # self.train
            target.append(target_i)
            target_len.append(len(target_i))

            img_len = len(image)
            pointclouds = torch.Tensor(image)
            pos = torch.Tensor(pos)
            return pointclouds, target, img_len, target_len, index, img_id, pos
        else:
            target = process_caption(self.vocab, caption)
            pointclouds = self.pointclouds[img_id]
            pos = self.pos[img_id]
            pointclouds = torch.Tensor(pointclouds)
            pos = torch.Tensor(pos)
            return pointclouds, target, index, img_id, pos
        
    def __len__(self):
        return self.length

def process_caption(vocab, caption, drop=False, prob_i=0.2):
    if not drop:
        tokens = nltk.tokenize.word_tokenize(caption.lower())
        caption = list()
        caption.append(vocab('<start>'))
        caption.extend([vocab(token) for token in tokens])
        caption.append(vocab('<end>'))
        target = torch.Tensor(caption)
        return target
    else:
        # Convert caption (string) to word ids.
        tokens = ['<start>', ]
        tokens.extend(nltk.tokenize.word_tokenize(caption.lower()))
        tokens.append('<end>')
        deleted_idx = []
        for i, token in enumerate(tokens):
            prob = random.random()
            if prob < prob_i:
                # tokens[i] = vocab(token)
                # deleted_idx.append(i)
                prob /= prob_i
                # 50% randomly change token to mask token
                if prob < 0.5:
                    tokens[i] = vocab.word2idx['<mask>']
                # 10% randomly change token to random token
                elif prob < 0.6:
                    tokens[i] = random.randrange(len(vocab))
                # 40% randomly remove the token
                else:
                    tokens[i] = vocab(token)
                    deleted_idx.append(i)
            else:
                tokens[i] = vocab(token)
        if len(deleted_idx) != 0:
            tokens = [tokens[i] for i in range(len(tokens)) if i not in deleted_idx]
        target = torch.Tensor(tokens)
        return target

def collate_fn_test(data):
    pointclouds, captions,  ids, _, pos = zip(*data)
    if len(pointclouds[0].shape) == 2:  # region feature
        pt_lengths = [len(pointcloud) for pointcloud in pointclouds]
        all_pointclouds = torch.zeros(len(pointclouds), max(pt_lengths), pointclouds[0].size(-1))
        for i, image in enumerate(pointclouds):
            end = pt_lengths[i]
            all_pointclouds[i, :end] = image[:end]
        pt_lengths = torch.Tensor(pt_lengths)
        # Merget captions
        lengths = [len(cap) for cap in captions]
        # targets = torch.zeros(len(captions), max(lengths)).long()
        targets = torch.zeros(len(captions), 500).long()
        for i, cap in enumerate(captions):
            end = lengths[i]
            targets[i, :end] = cap[:end]

        all_pos = torch.zeros(len(pos),len(pos[0]),3)
        for i, p in enumerate(pos):
            all_pos[i] = torch.Tensor(pos[i])
        return all_pointclouds, pt_lengths, targets, lengths, ids, all_pos

def collate_fn(data):
    pointclouds, captions, img_lens, cap_lens, ids, img_ids, pos = zip(*data)
    if len(pointclouds[0].shape) == 2:  # region feature
        pt_lengths = [len(pointcloud) for pointcloud in pointclouds]
        all_pointclouds = torch.zeros(len(pointclouds), max(pt_lengths), pointclouds[0].size(-1))
        for i, image in enumerate(pointclouds):
            end = pt_lengths[i]
            all_pointclouds[i, :end] = image[:end]
        pt_lengths = torch.Tensor(pt_lengths)
        # Merget captions
        cap_len = torch.Tensor(cap_lens).long()
        # all_captions = torch.zeros(len(captions),len(cap_len[0]),cap_len.max()).long()
        all_captions = torch.zeros(len(captions),len(cap_len[0]),500).long()
        for i,cap in enumerate(captions):
            for j,index in enumerate(cap_lens[i]):
                end = index
                all_captions[i,j,:end] = cap[j][:end]
        cap_lens = torch.Tensor(cap_lens)
        
        all_pos = torch.zeros(len(pos),len(pos[0]),3)
        for i, p in enumerate(pos):
            all_pos[i] = torch.Tensor(pos[i])
    
        return all_pointclouds, pt_lengths, all_captions, cap_lens, ids, all_pos


def get_loader(data_path, data_name, data_split, vocab, opt, batch_size=100,
               shuffle=True, num_workers=2, train=True):
    """Returns torch.utils.data.DataLoader for custom coco dataset."""
    if train:
        dset = PrecompRegionDataset(data_path, data_name, data_split, vocab, opt, train)
        data_loader = torch.utils.data.DataLoader(dataset=dset,
                                                batch_size=batch_size,
                                                shuffle=shuffle,
                                                pin_memory=True,
                                                collate_fn=collate_fn,
                                                num_workers=num_workers,
                                                drop_last=True)
    else:
        dset = PrecompRegionDataset(data_path, data_name, data_split, vocab, opt, train)
        data_loader = torch.utils.data.DataLoader(dataset=dset,
                                                batch_size=batch_size,
                                                shuffle=shuffle,
                                                pin_memory=True,
                                                collate_fn=collate_fn_test,
                                                num_workers=num_workers,
                                                drop_last=True)
        
    return data_loader


def get_loaders(data_path, data_name, vocab, batch_size, workers, opt):
    train_loader = get_loader(data_path, data_name, 'train', vocab, opt,
                              batch_size, True, workers)
    val_loader = get_loader(data_path, data_name, 'dev', vocab, opt,
                            batch_size, False, workers, train=False)
    return train_loader, val_loader

def get_test_loader(split_name, data_name, vocab, batch_size, workers, opt):
    test_loader = get_loader(opt.data_path, data_name, split_name, vocab, opt,
                             batch_size, False, workers, train=False)
    return test_loader
