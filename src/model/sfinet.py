from src.model import common
# import common
import torch
import torch.nn as nn
import torch.nn.functional as F
# import scipy.io as sio

from src.model.Multi import Multi

def make_model(args, parent=False):
    return SFINet(args)

class SFINet(nn.Module):
    # def __init__(self, args, conv=common.default_conv):
    def __init__(self, conv=common.default_conv):
        super(SFINet, self).__init__()
        self.scale_idx = 0

        self.SFINet = Multi(upscale=0, img_size=(64, 64), in_chans=1,
                                   window_size=8, img_range=1., depths=[6, 6, 6, 6],
                                   embed_dim=180, num_heads=[6, 6, 6, 6], mlp_ratio=2,
                                   upsampler='')

    def forward(self, x):
        _, _, H, W = x.shape

        x = self.SFINet(x)

        return x