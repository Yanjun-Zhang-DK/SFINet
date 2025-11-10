from importlib import import_module
#from dataloader import MSDataLoader
from torch.utils.data import dataloader
from torch.utils.data import ConcatDataset
import scipy.io as scio
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

def load_data(data, data2):

    images = data['image_clear']
    images_dirty = data2['image_dirty']

    images = torch.tensor(images, dtype=torch.float32).unsqueeze(1)
    images_dirty = torch.tensor(images_dirty, dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(images_dirty, images)

    return dataset

class Data:
    def __init__(self, args):
        # train ：有限角：D:/Dr/pycharm/RED-CNN/train/train_data_dirty.mat
        # train ：有限且稀疏：D:/Dr/pycharm/RED-CNN/train/train_data_sparse_dirty.mat
        # valid : 有限角：D:/Dr/pycharm/RED-CNN/valid/val_data_dirty.mat
        # valid : 有限且稀疏：D:/Dr/pycharm/RED-CNN/valid/val_data_sparse_dirty.mat
        # -----加载EPR数据-----
        if not args.test_only:

            train_dataFile = 'D:/Dr/pycharm/RED-CNN/train/train_data_clear.mat'
            train_data = scio.loadmat(train_dataFile)
            train_dataFile2 = 'D:/Dr/pycharm/RED-CNN/train/train_data_dirty.mat'
            train_data2 = scio.loadmat(train_dataFile2)

            train_dataset = load_data(train_data, train_data2)
            self.loader_train = DataLoader(train_dataset, batch_size=16, shuffle=True,drop_last=True)


        test_dataFile = 'D:/Dr/pycharm/RED-CNN/test/test_data_clear.mat'
        test_data = scio.loadmat(test_dataFile)
        test_dataFile2 = 'D:/Dr/pycharm/RED-CNN/test/test_data_dirty.mat'
        test_data2 = scio.loadmat(test_dataFile2)

        test_dataset = load_data(test_data, test_data2)
        self.loader_test = DataLoader(test_dataset, batch_size=16, shuffle=False,drop_last=True)

        valid_dataFile = 'D:/Dr/pycharm/RED-CNN/valid/val_data_clear.mat'
        valid_data = scio.loadmat(valid_dataFile)
        valid_dataFile2 = 'D:/Dr/pycharm/RED-CNN/valid/val_data_dirty.mat'
        valid_data2 = scio.loadmat(valid_dataFile2)

        val_dataset = load_data(valid_data, valid_data2)
        self.loader_val = DataLoader(val_dataset, batch_size=16, shuffle=False,drop_last=True)

        # -----加载CT数据-----
        """train_ps = 256
        train_dir = 'D:\\Dr\\pycharm\\Uformer-main\\dataset\\dataset_CT_5000_256_256\\train'
        batch_size = 16
        train_workers = 0
        val_dir = 'D:\\Dr\\pycharm\\Uformer-main\\dataset\\dataset_CT_5000_256_256\\valid'
        eval_workers = 0


        img_options_train = {'patch_size': train_ps}
        train_dataset = get_training_data(train_dir, img_options_train)
        self.loader_train = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True,
                                  num_workers=train_workers, pin_memory=False, drop_last=False)
        val_dataset = get_validation_data(val_dir)
        self.loader_val = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False,
                                num_workers=eval_workers, pin_memory=False, drop_last=False)"""
