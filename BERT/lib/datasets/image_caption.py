"""COCO dataset loader"""
import torch
import torch.utils.data as data
import numpy as np
import random
import json
import logging
import pandas as pd


logger = logging.getLogger(__name__)

class PrecompRegionDataset(data.Dataset):
    """
    Load precomputed captions and image features for COCO or Flickr
    """
    def __init__(self, data_path, data_name, data_split, tokenizer, opt, train):
        self.opt = opt
        self.data_split = data_split
        self.train = train
        self.tokenizer = tokenizer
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


        # elif 'nr3d' == opt.data_name:
        #     self.pos = None
        #     if data_split == 'train':
        #         self.pointclouds = np.load('/home/fengyanglin/dgcnn.pytorch-master/our_ijcv/pt2vec_200_random_train.npy')   # bs * imagedim
        #         pos_temp = np.load('/home/fengyanglin/dgcnn.pytorch-master/our_ijcv/pt2vec_200_random_pos_train.npy')
        #     else:
        #         self.pointclouds = np.load('/home/fengyanglin/dgcnn.pytorch-master/our_ijcv/pt2vec_200_random_val.npy')
        #         pos_temp = np.load('/home/fengyanglin/dgcnn.pytorch-master/our_ijcv/pt2vec_200_random_pos_val.npy')

        #     self.sample_list = []
        #     print("Dealing Nr3D csv file!")
        #     df = pd.read_csv('../../vsepp-python3/data/ScanNet/nr3d.csv')

        #     if data_split == 'train':
        #         self.txt = open("../../vsepp-python3/data/ScanNet/ScanRefer_filtered_train.txt", "r", encoding="utf-8")
        #     else:
        #         self.txt = open("../../vsepp-python3/data/ScanNet/ScanRefer_filtered_val.txt", "r", encoding="utf-8")

        #     for line in self.txt.readlines():
        #         name = line.replace('\n', '')
        #         self.sample_list.append(name)

        #     x_coords = pos_temp[:, :, 0]
        #     y_coords = pos_temp[:, :, 1]

        #     x_min = x_coords.min(axis=1, keepdims=True)
        #     x_max = x_coords.max(axis=1, keepdims=True)
        #     x_normalized = (x_coords - x_min) / (x_max - x_min)

        #     y_min = y_coords.min(axis=1, keepdims=True)
        #     y_max = y_coords.max(axis=1, keepdims=True)
        #     y_normalized = (y_coords - y_min) / (y_max - y_min)

        #     self.pos = pos_temp.copy()
        #     self.pos[:, :, 0] = x_normalized
        #     self.pos[:, :, 1] = y_normalized

        #     self.pt_div = 10

        #     print("Making Nr3D txt!")
        #     for i in range(len(self.sample_list)):
        #         temp = df.loc[df["scan_id"] == self.sample_list[i],:]
        #         if temp.shape[0] < (1*self.pt_div):
        #             itr = temp.shape[0] // 1
        #             for juzi_count in range(int(itr)):
        #                 txt = ''
        #                 for k in range(1):
        #                     if temp.iloc[juzi_count * 1 + k]['utterance'].strip()[-1] !='.' and k != 0:
        #                         txt = txt + '. ' + temp.iloc[juzi_count * 1 + k]['utterance'].strip()
        #                     else:
        #                         txt = txt + ' ' + temp.iloc[juzi_count * 1 + k]['utterance'].strip()

        #                 self.captions.append(txt)
        #             for juzi_count in range(self.pt_div-int(itr)):
        #                 self.captions.append(self.captions[-1].strip())
        #         else:
        #             for juzi_count in range(self.pt_div):
        #                 txt = ''
        #                 for k in range(1):
        #                     if temp.iloc[juzi_count * 1 + k]['utterance'].strip()[-1] != '.' and k != 0:
        #                         txt = txt + '. ' + temp.iloc[juzi_count * 1 + k]['utterance'].strip()
        #                     else:
        #                         txt = txt + ' ' + temp.iloc[juzi_count * 1 + k]['utterance'].strip()
        #                 self.captions.append(txt)
        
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


        if opt.data_name == '3DLLM':
            self.pt_div = 2
        else:
            self.pt_div = 10

    def __getitem__(self, index):
        # handle the image redundancy
        
        caption = self.captions[index]
        caption_tokens = self.tokenizer.basic_tokenizer.tokenize(caption)
        pt_id = index // self.pt_div
        # target = process_caption(self.vocab, caption, self.train)   # self.train
        # image = process_image(self.data_split,image)
        pos = self.pos[pt_id]
        if self.data_split == 'train':
            pointcloud = self.pointclouds[pt_id]
            target = []
            target_len = []

            target_i = process_caption(self.tokenizer, caption_tokens, False)
            target_len.append(len(target_i))
            target.append(target_i)
            pt_len = len(pointcloud)
            pointclouds = torch.Tensor(pointcloud)
            return pointclouds, target, pt_len, target_len, index, pt_id, pos 
        else:
            target = process_caption(self.tokenizer, caption_tokens, False)
            pointcloud = self.pointclouds[pt_id]
            pointclouds = torch.Tensor(pointcloud)
            return pointclouds, target, index, pt_id, pos
        
    def __len__(self):
        return self.length


def process_caption(tokenizer, tokens, train=True,prob_i=0.2):
    output_tokens = []
    deleted_idx = []

    for i, token in enumerate(tokens):
        sub_tokens = tokenizer.wordpiece_tokenizer.tokenize(token)
        prob = random.random()

        if prob <prob_i and train:  # mask/remove the tokens only during training
            prob /= prob_i
            # 50% randomly change token to mask token
            if prob < 0.5:
                for sub_token in sub_tokens:
                    output_tokens.append("[MASK]")
            # 10% randomly change token to random token
            elif prob < 0.6:
                for sub_token in sub_tokens:
                    output_tokens.append(random.choice(list(tokenizer.vocab.keys())))
                    # -> rest 10% randomly keep current token
            else:
                for sub_token in sub_tokens:
                    output_tokens.append(sub_token)
                    deleted_idx.append(len(output_tokens) - 1)
        else:
            for sub_token in sub_tokens:
                # no masking token (will be ignored by loss function later)
                output_tokens.append(sub_token)

    if len(deleted_idx) != 0:
        output_tokens = [output_tokens[i] for i in range(len(output_tokens)) if i not in deleted_idx]

    output_tokens = ['[CLS]'] + output_tokens + ['[SEP]']
    target = tokenizer.convert_tokens_to_ids(output_tokens)
    target = torch.Tensor(target)
    return target



def collate_fn_test(data):

    images, captions, ids, _,pos = zip(*data)
    
    # Sort a data list by caption length
    # Merge images (convert tuple of 3D tensor to 4D tensor)
    # images = torch.stack(images, 0)
    img_lengths = [len(image) for image in images]
    all_images = torch.zeros(len(images), max(img_lengths), images[0].size(-1))
    for i, image in enumerate(images):
        end = img_lengths[i]
        all_images[i, :end] = image[:end]
    img_lengths = torch.Tensor(img_lengths)

    # Merget captions (convert tuple of 1D tensor to 2D tensor)
    lengths = [len(cap) for cap in captions]
    targets = torch.zeros(len(captions), 500).long()

    for i, cap in enumerate(captions):
        end = lengths[i]
        targets[i, :end] = cap[:end]
    
    all_pos = torch.zeros(len(pos),len(pos[0]),3)
    for i, p in enumerate(pos):
        all_pos[i] = torch.Tensor(pos[i])

    return all_images, img_lengths, targets, lengths, ids, all_pos
    

def collate_fn(data):
    images, captions, img_len, cap_lens, ids, _, pos = zip(*data)

    # Merge images
    img_lengths = [len(image) for image in images]
    all_images = torch.zeros(len(images), max(img_lengths), images[0].size(-1))
    for i, image in enumerate(images):
        end = img_lengths[i]
        all_images[i, :end] = image[:end]
    img_lengths = torch.Tensor(img_lengths)
    # Merget captions
    cap_len = torch.Tensor(cap_lens).long()
    all_captions = torch.zeros(len(captions),len(cap_len[0]),500).long()
    for i,cap in enumerate(captions):
        for j,index in enumerate(cap_lens[i]):
            end = index
            all_captions[i,j,:end] = cap[j][:end]
    cap_lens = torch.Tensor(cap_lens)
    all_pos = torch.zeros(len(pos),len(pos[0]),3)
    for i, p in enumerate(pos):
        all_pos[i] = torch.Tensor(pos[i])
    return all_images, img_lengths, all_captions, cap_lens, ids, all_pos
    


def get_loader(data_path, data_name, data_split, tokenizer, opt, batch_size=100,
               shuffle=True, num_workers=2, train=True):
    """Returns torch.utils.data.DataLoader for custom coco dataset."""
    if train:
        drop_last = True
    else:
        drop_last = False
    if opt.precomp_enc_type == 'basic':
        if train:
            dset = PrecompRegionDataset(data_path, data_name, data_split, tokenizer, opt, train)
            data_loader = torch.utils.data.DataLoader(dataset=dset,
                                                    batch_size=batch_size,
                                                    shuffle=shuffle,
                                                    pin_memory=True,
                                                    collate_fn=collate_fn,
                                                    num_workers=num_workers,
                                                    drop_last=drop_last)
        else:
            dset = PrecompRegionDataset(data_path, data_name, data_split, tokenizer, opt, train)
            data_loader = torch.utils.data.DataLoader(dataset=dset,
                                                    batch_size=batch_size,
                                                    shuffle=shuffle,
                                                    pin_memory=True,
                                                    collate_fn=collate_fn_test,
                                                    num_workers=num_workers,
                                                    drop_last=drop_last)
    else:
        print('Raw data')
        return
    return data_loader


def get_loaders(data_path, data_name, tokenizer, batch_size, workers, opt):
    train_loader = get_loader(data_path, data_name, 'train', tokenizer, opt,
                              batch_size, True, workers)
    val_loader = get_loader(data_path, data_name, 'dev', tokenizer, opt,
                            batch_size, False, workers, train=False)
    return train_loader, val_loader


def get_train_loader(data_path, data_name, tokenizer, batch_size, workers, opt, shuffle):
    train_loader = get_loader(data_path, data_name, 'train', tokenizer, opt,
                              batch_size, shuffle, workers)
    return train_loader


def get_test_loader(split_name, data_name, tokenizer, batch_size, workers, opt):
    test_loader = get_loader(opt.data_path, data_name, split_name, tokenizer, opt,
                             batch_size, False, workers, train=False)
    return test_loader
