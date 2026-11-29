import argparse
import math
import torch
import torch.nn as nn
from torch.nn import init
from torchvision import models
from torch.autograd import Variable
from torch.nn import functional as F
import timm
from vit_pytorch import vit_small_patch16_224_FSRA
import numpy as np

######################################################################
def weights_init_kaiming(m):
    classname = m.__class__.__name__
    # print(classname)
    if classname.find('Conv') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')  # For old pytorch, you may use kaiming_normal.
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_out')
        init.constant_(m.bias.data, 0.0)
    elif classname.find('BatchNorm1d') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        init.normal_(m.weight.data, std=0.001)
        init.constant_(m.bias.data, 0.0)


def fix_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace = True


# Defines the new fc layer and classification layer
# |--Linear--|--bn--|--relu--|--Linear--|
class ClassBlock(nn.Module):
    def __init__(self, input_dim, class_num, droprate, relu=False, bnorm=True, num_bottleneck=512, linear=True,
                 return_f=False):
        super(ClassBlock, self).__init__()
        self.return_f = return_f
        add_block = []
        if linear:
            add_block += [nn.Linear(input_dim, num_bottleneck)]
        else:
            num_bottleneck = input_dim
        if bnorm:
            add_block += [nn.BatchNorm1d(num_bottleneck)]
        if relu:
            add_block += [nn.LeakyReLU(0.1)]
        if droprate > 0:
            add_block += [nn.Dropout(p=droprate)]
        add_block = nn.Sequential(*add_block)
        add_block.apply(weights_init_kaiming)

        classifier = []
        classifier += [nn.Linear(num_bottleneck, class_num)]
        classifier = nn.Sequential(*classifier)
        classifier.apply(weights_init_classifier)

        self.add_block = add_block
        self.classifier = classifier

    def forward(self, x):
        x = self.add_block(x)
        if self.return_f:
            f = x
            x = self.classifier(x)
            return x, f
        else:
            x = self.classifier(x)
            return x


class GeM(nn.Module):
    # GeM zhedong zheng
    def __init__(self, dim=2048, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = nn.Parameter(torch.ones(dim) * p, requires_grad=True)  # initial p
        self.eps = eps
        self.dim = dim

    def forward(self, x):
        return self.gem(x, p=self.p, eps=self.eps)

    def gem(self, x, x_pre=None, p=3, eps=1e-6):
        x = torch.transpose(x, 1, -1)  # torch.Size([2, 8, 8, 2048])
        x = x.clamp(min=eps).pow(p)
        x = torch.transpose(x, 1, -1)  # torch.Size([2, 2048, 8, 8])
        x = F.avg_pool2d(x, (x.size(-2), x.size(-1)))  # torch.Size([2, 2048, 1, 1])
        x = x.view(x.size(0), x.size(1))  # torch.Size([2, 2048])
        x = x.pow(1. / p)
        return x

    def __repr__(self):
        return self.__class__.__name__ + '(' + 'p=' + '{:.4f}'.format(self.p.data.tolist()[0]) + ', ' + 'eps=' + str(
            self.eps) + ',' + 'dim=' + str(self.dim) + ')'




# Define the ResNet50-based Model
class ft_net(nn.Module):
    def __init__(self, class_num, droprate=0.5, stride=2, init_model=None, pool='avg'):
        super(ft_net, self).__init__()
        model_ft = models.resnet50(pretrained=True)
        # avg pooling to global pooling
        if stride == 1:
            model_ft.layer4[0].downsample[0].stride = (1, 1)
            model_ft.layer4[0].conv2.stride = (1, 1)

        self.pool = pool
        if pool == 'avg+max':
            model_ft.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))
            model_ft.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))
            self.model = model_ft
            # self.classifier = ClassBlock(4096, class_num, droprate)
        elif pool == 'avg':
            model_ft.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))
            self.model = model_ft
            # self.classifier = ClassBlock(2048, class_num, droprate)
        elif pool == 'max':
            model_ft.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))
            self.model = model_ft

        if init_model != None:
            self.model = init_model.model
            self.pool = init_model.pool
            # self.classifier.add_block = init_model.classifier.add_block

    def forward(self, x):
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        # print(x.size())
        if self.pool == 'avg+max':
            x1 = self.model.avgpool2(x)
            x2 = self.model.maxpool2(x)
            x = torch.cat((x1, x2), dim=1)
            x = x.view(x.size(0), x.size(1))
        elif self.pool == 'avg':
            x = self.model.avgpool2(x)
            x = x.view(x.size(0), x.size(1))
        elif self.pool == 'max':
            x = self.model.maxpool2(x)
            x = x.view(x.size(0), x.size(1))
        # x = self.classifier(x)
        return x



# Define the ResNet50-based part Model
class ft_net_LPN(nn.Module):

    def __init__(self, class_num, droprate=0.5, stride=2, init_model=None, pool='avg', block=6):
        super(ft_net_LPN, self).__init__()
        model_ft = models.resnet50(pretrained=True)
        # avg pooling to global pooling
        if stride == 1:
            model_ft.layer4[0].downsample[0].stride = (1, 1)
            model_ft.layer4[0].conv2.stride = (1, 1)

        self.pool = pool
        self.model = model_ft
        self.block = block
        if init_model != None:
            self.model = init_model.model
            self.pool = init_model.pool
            # self.classifier.add_block = init_model.classifier.add_block

    def forward(self, x):
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        # print(x.shape)
        if self.pool == 'avg+max':
            x1 = self.get_part_pool(x, pool='avg')
            x2 = self.get_part_pool(x, pool='max')
            x = torch.cat((x1, x2), dim=1)
            x = x.view(x.size(0), x.size(1), -1)
        elif self.pool == 'avg':
            x = self.get_part_pool(x)
            x = x.view(x.size(0), x.size(1), -1)
        elif self.pool == 'max':
            x = self.get_part_pool(x, pool='max')
            x = x.view(x.size(0), x.size(1), -1)
        # x = self.classifier(x)
        return x

    def get_part_pool(self, x, pool='avg', no_overlap=True):
        result = []
        if pool == 'avg':
            pooling = torch.nn.AdaptiveAvgPool2d((1, 1))
        elif pool == 'max':
            pooling = torch.nn.AdaptiveMaxPool2d((1, 1))
        H, W = x.size(2), x.size(3)
        c_h, c_w = int(H / 2), int(W / 2)
        per_h, per_w = H / (2 * self.block), W / (2 * self.block)
        if per_h < 1 and per_w < 1:
            new_H, new_W = H + (self.block - c_h) * 2, W + (self.block - c_w) * 2
            x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
            H, W = x.size(2), x.size(3)
            c_h, c_w = int(H / 2), int(W / 2)
            per_h, per_w = H / (2 * self.block), W / (2 * self.block)
        per_h, per_w = math.floor(per_h), math.floor(per_w)
        for i in range(self.block):
            i = i + 1
            if i < self.block:
                x_curr = x[:, :, (c_h - i * per_h):(c_h + i * per_h), (c_w - i * per_w):(c_w + i * per_w)]
                if no_overlap and i > 1:
                    x_pre = x[:, :, (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
                            (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w)]
                    x_pad = F.pad(x_pre, (per_h, per_h, per_w, per_w), "constant", 0)
                    x_curr = x_curr - x_pad
                avgpool = pooling(x_curr)
                result.append(avgpool)
            else:
                if no_overlap and i > 1:
                    x_pre = x[:, :, (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
                            (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w)]
                    pad_h = c_h - (i - 1) * per_h
                    pad_w = c_w - (i - 1) * per_w
                    # x_pad = F.pad(x_pre,(pad_h,pad_h,pad_w,pad_w),"constant",0)
                    if x_pre.size(2) + 2 * pad_h == H:
                        x_pad = F.pad(x_pre, (pad_h, pad_h, pad_w, pad_w), "constant", 0)
                    else:
                        ep = H - (x_pre.size(2) + 2 * pad_h)
                        x_pad = F.pad(x_pre, (pad_h + ep, pad_h, pad_w + ep, pad_w), "constant", 0)
                    x = x - x_pad
                avgpool = pooling(x)
                result.append(avgpool)
        return torch.cat(result, dim=2)


"""2023.9.26 我们基于上面的官方模型，进行适当修改，参加比赛。
"""



# Define the ResNet50-based part Model
# class ft_net_vit(nn.Module):
#     def __init__(self, class_num, droprate=0.5, stride=2, init_model=None, pool='avg', return_f=False):
#         super(ft_net_vit, self).__init__()
#         self.return_f = return_f
#
#         # model_path = opt.pretrain_path
#         model_path = r'/home/chenquan/2023ACMworkshop/LPN-FSRA-SY/pretrain_model/vit_small_p16_224-15ec54c9.pth'
#         # model_path = r'pretrain_model/vit_small_p16_224-15ec54c9.pth'
#         # model_path = r'D:\project\LPN-FSRA-SY\pretrain_model\vit_small_p16_224-15ec54c9.pth'
#         transformer_name = "vit_small_patch16_224_FSRA"
#         self.in_planes = 768
#
#         print('using Transformer_type: {} as a backbone'.format(transformer_name))
#
#         self.transformer = vit_small_patch16_224_FSRA(img_size=(512, 512), stride_size=[16, 16], drop_path_rate=0.1,
#                                                       drop_rate=0.0, attn_drop_rate=0.0)
#         self.transformer.load_param(model_path)
#
#         self.class_num = class_num
#
#         # self.classifier1 = ClassBlock(self.in_planes, class_num, droprate=droprate, return_f=return_f)
#         # for i in range(self.block):
#         #     name = 'classifier_heat' + str(i+1)
#         #     setattr(self, name, ClassBlock(self.in_planes, num_classes, 0.5, return_f=self.return_f))
#
#     def forward(self, x):
#         features = self.transformer(x)  # torch.Size([2, 1025, 768])
#         tranformer_feature = features[:, 0]
#         # tranformer_feature = self.classifier1(features[:, 0])  # (features[:,0]).shape = torch.Size([2, 768])
#         # tranformer_feature = self.classifier1(tranformer_feature)
#
#         return tranformer_feature
#
#     def load_param(self, trained_path):
#         param_dict = torch.load(trained_path)
#         for i in param_dict:
#             self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
#         print('Loading pretrained model from {}'.format(trained_path))
#
#     def load_param_finetune(self, model_path):
#         param_dict = torch.load(model_path)
#         for i in param_dict:
#             self.state_dict()[i].copy_(param_dict[i])
#         print('Loading pretrained model for finetuning from {}'.format(model_path))
#
# class ft_net_vit_lpn(nn.Module):
#     def __init__(self, class_num, droprate=0.5, decouple=False, block=4, stride=1, return_f=False):
#         super(ft_net_vit_lpn, self).__init__()
#         self.return_f = return_f
#
#         # model_path = opt.pretrain_path
#         model_path = r'/home/chenquan/2023ACMworkshop/LPN-FSRA-SY/pretrain_model/vit_small_p16_224-15ec54c9.pth'
#         # model_path = r'/opt/data/private/2023ACMworkshop/LPN-FSRA-SY/pretrain_model/vit_small_p16_224-15ec54c9.pth'
#         # model_path = r'D:\project\LPN-FSRA-SY\pretrain_model\vit_small_p16_224-15ec54c9.pth'
#         transformer_name = "vit_small_patch16_224_FSRA"
#         self.in_planes = 768
#
#         print('using Transformer_type: {} as a backbone'.format(transformer_name))
#
#         self.transformer = vit_small_patch16_224_FSRA(img_size=(512,512), stride_size=[16, 16], drop_path_rate=0.1,
#                                                             drop_rate= 0.0, attn_drop_rate=0.0)
#         self.transformer.load_param(model_path)
#
#         self.num_classes = class_num
#         self.lpn_block = block
#
#         # self.classifier1 = ClassBlock(self.in_planes, num_classes, 0.5, return_f=return_f)
#         # for i in range(self.lpn_block):
#         #     name = 'classifier' + str(i)
#         #     setattr(self, name, ClassBlock(self.in_planes, class_num, droprate=droprate, return_f=self.return_f))
#
#
#
#     def forward(self, x, d_scale):
#         features = self.transformer(x) # b n=1024+1 c=768
#         # tranformer_feature = self.classifier1(features[:,0])
#         part_features = features[:, 1:]  # torch.Size([2, 1024, 768]) 需要恢复成32*32*768
#         part_features = part_features.view(part_features.size(0), 32, 32, part_features.size(2)) # torch.Size([2, 32, 32, 768])
#         y = self.get_part_pool_sx_scale_adaptive(part_features, d_scale=d_scale) # torch.Size([2, 768, 4])
#         # y = self.part_classifier(self.lpn_block, y, cls_name='classifier')
#
#         # if self.training:
#         #     # y = y + [tranformer_feature]
#         #     y = y
#         #     if self.return_f:
#         #         cls, features = [], []
#         #         for i in y:
#         #             cls.append(i[0])
#         #             features.append(i[1])
#         #         return cls, features
#         # else:
#         #     # tranformer_feature = tranformer_feature.view(tranformer_feature.size(0),-1,1)
#         #     # y = torch.cat([y,tranformer_feature],dim=2)
#         #     y
#
#         return y #torch.Size([2, 512, 4])
#
#
#     def get_part_pool_sx_scale_adaptive(self, x, d_scale=None):
#         if d_scale == None:  # 说明输入图片是Satellite
#             result = []
#             H, W = x.size(1), x.size(2)
#             c_h, c_w = int(H / 2), int(W / 2)
#             per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
#             if per_h < 1 and per_w < 1:
#                 new_H, new_W = H + (self.lpn_block - c_h) * 2, W + (self.lpn_block - c_w) * 2
#                 x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
#                 H, W = x.size(2), x.size(3)
#                 c_h, c_w = int(H / 2), int(W / 2)
#                 per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
#             per_h, per_w = math.floor(per_h), math.floor(per_w)
#             for i in range(self.lpn_block):
#                 i = i + 1
#                 if i < self.lpn_block:
#                     x_curr = x[:, (c_h - i * per_h):(c_h + i * per_h), (c_w - i * per_w):(c_w + i * per_w), :]
#                     avgpool = self.avg_pool(x_curr)
#                     result.append(avgpool)
#                 else:
#                     avgpool = self.avg_pool(x) # torch.Size([2, 768])
#                     result.append(avgpool)
#             out_part_features = torch.stack(result, dim=2)
#
#         else:
#             result = []
#             H, W = x.size(1), x.size(2)
#             c_h, c_w = int(H / 2), int(W / 2)
#             per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
#             if per_h < 1 and per_w < 1:
#                 new_H, new_W = H + (self.lpn_block - c_h) * 2, W + (self.lpn_block - c_w) * 2
#                 x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
#                 H, W = x.size(2), x.size(3)
#                 c_h, c_w = int(H / 2), int(W / 2)
#                 per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
#             per_h, per_w = math.floor(per_h), math.floor(per_w)
#
#
#             for i in range(self.lpn_block):
#                 i = i + 1
#                 if i < self.lpn_block:
#                     if math.floor((i * per_h + d_scale)) < H/2:
#                         x_curr = x[:, (c_h - i * per_h -d_scale):(c_h + i * per_h +d_scale), (c_w - i * per_w -d_scale):(c_w + i * per_w + d_scale), :]
#                     else:
#                         x_curr = x
#                     avgpool = self.avg_pool(x_curr)
#                     result.append(avgpool)
#                 else:
#                     avgpool = self.avg_pool(x)
#                     result.append(avgpool)
#             out_part_features = torch.stack(result, dim=2)
#
#         return out_part_features
#
#
#     def get_part_pool_kx(self, x, no_overlap=True):
#         result = []
#         H, W = x.size(1), x.size(2)
#         c_h, c_w = int(H / 2), int(W / 2)
#         per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
#         if per_h < 1 and per_w < 1:
#             new_H, new_W = H + (self.lpn_block - c_h) * 2, W + (self.lpn_block - c_w) * 2
#             x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
#             H, W = x.size(2), x.size(3)
#             c_h, c_w = int(H / 2), int(W / 2)
#             per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
#         per_h, per_w = math.floor(per_h), math.floor(per_w)
#         for i in range(self.lpn_block):
#             i = i + 1
#             if i < self.lpn_block:
#                 x_curr = x[:, (c_h - i * per_h):(c_h + i * per_h), (c_w - i * per_w):(c_w + i * per_w), :]
#                 if no_overlap and i > 1:
#                     x_pre = x[:, (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
#                             (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w), :]
#                     x_pre = x_pre.permute(0, 3, 1, 2)
#                     x_pad = F.pad(x_pre, (per_h, per_h, per_w, per_w), "constant", 0)
#                     x_pad = x_pad.permute(0, 2, 3, 1)
#                     x_curr = x_curr - x_pad
#                 avgpool = self.avg_pool(x_curr)
#                 result.append(avgpool)
#             else:
#                 if no_overlap and i > 1:
#                     x_pre = x[:, (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
#                             (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w), :]
#                     x_pre = x_pre.permute(0, 3, 1, 2)
#                     pad_h = c_h - (i - 1) * per_h
#                     pad_w = c_w - (i - 1) * per_w
#                     # x_pad = F.pad(x_pre,(pad_h,pad_h,pad_w,pad_w),"constant",0)
#                     if x_pre.size(2) + 2 * pad_h == H:
#                         x_pad = F.pad(x_pre, (pad_h, pad_h, pad_w, pad_w), "constant", 0)
#                     else:
#                         ep = H - (x_pre.size(2) + 2 * pad_h)
#                         x_pad = F.pad(x_pre, (pad_h + ep, pad_h, pad_w + ep, pad_w), "constant", 0)
#                     x_pad = x_pad.permute(0, 2, 3, 1)
#                     x = x - x_pad # torch.Size([2, 32, 32, 768])
#                 avgpool = self.avg_pool(x) # torch.Size([2, 768])
#                 result.append(avgpool)
#
#         out_part_features = torch.stack(result, dim=2)
#         return out_part_features
#
#
#     def load_param(self, trained_path):
#         param_dict = torch.load(trained_path)
#         for i in param_dict:
#             self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
#         print('Loading pretrained model from {}'.format(trained_path))
#
#
#     def load_param_finetune(self, model_path):
#         param_dict = torch.load(model_path)
#         for i in param_dict:
#             self.state_dict()[i].copy_(param_dict[i])
#         print('Loading pretrained model for finetuning from {}'.format(model_path))
#
#
#     def avg_pool(self, x_curr, x_pre=None):
#         h, w = x_curr.size(1), x_curr.size(2)
#         if x_pre == None:
#             h_pre = w_pre = 0.0
#         else:
#             h_pre, w_pre = x_pre.size(1), x_pre.size(2)
#         pix_num = h * w - h_pre * w_pre
#         avg = x_curr.flatten(start_dim=1,end_dim=2).sum(dim=1).div_(pix_num)
#         return avg
#
#
#     def part_classifier(self, block, x, cls_name='classifier'):
#         part = {}
#         predict = {}
#         for i in range(block):
#             part[i] = x[:, :, i].view(x.size(0), -1)
#             # part[i] = torch.squeeze(x[:,:,i])
#             name = cls_name + str(i)
#             c = getattr(self, name)
#             predict[i] = c(part[i])
#         y = []
#         for i in range(block):
#             y.append(predict[i])
#         if not self.training:
#             # return torch.cat(y,dim=1)
#             return torch.stack(y, dim=2)
#         return y

# Define the ResNet50-based part Model
class ft_net_vit(nn.Module):
    def __init__(self, class_num, droprate=0.5, stride=2, init_model=None, pool='avg', return_f=False):
        super(ft_net_vit, self).__init__()
        self.return_f = return_f

        # model_path = opt.pretrain_path
        model_path = r'/home/chenquan/2023ACMworkshop/LPN-FSRA-SY/pretrain_model/vit_small_p16_224-15ec54c9.pth'
        # model_path = r'pretrain_model/vit_small_p16_224-15ec54c9.pth'
        # model_path = r'D:\project\LPN-FSRA-SY\pretrain_model\vit_small_p16_224-15ec54c9.pth'
        transformer_name = "vit_small_patch16_224_FSRA"
        self.in_planes = 768

        print('using Transformer_type: {} as a backbone'.format(transformer_name))

        self.transformer = vit_small_patch16_224_FSRA(img_size=(512, 512), stride_size=[16, 16], drop_path_rate=0.1,
                                                      drop_rate=0.0, attn_drop_rate=0.0)
        self.transformer.load_param(model_path)

        self.class_num = class_num

        # self.classifier1 = ClassBlock(self.in_planes, class_num, droprate=droprate, return_f=return_f)
        # for i in range(self.block):
        #     name = 'classifier_heat' + str(i+1)
        #     setattr(self, name, ClassBlock(self.in_planes, num_classes, 0.5, return_f=self.return_f))

    def forward(self, x):
        features = self.transformer(x)  # torch.Size([2, 1025, 768])
        tranformer_feature = features[:, 0]
        # tranformer_feature = self.classifier1(features[:, 0])  # (features[:,0]).shape = torch.Size([2, 768])
        # tranformer_feature = self.classifier1(tranformer_feature)

        return tranformer_feature

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))


class ft_net_vit_lpn(nn.Module):
    def __init__(self, class_num, droprate=0.5, decouple=False, block=4, stride=1, return_f=False):
        super(ft_net_vit_lpn, self).__init__()
        self.return_f = return_f

        # model_path = opt.pretrain_path
        # model_path = r'/home/wangtingyu/2023ACMworkshop/LPN-FSRA-SY/pretrain_model/vit_small_p16_224-15ec54c9.pth'
        model_path = r'/home/chenquan/2023ACMworkshop/LPN-FSRA-SY/pretrain_model/vit_small_p16_224-15ec54c9.pth'
        # model_path = r'/opt/data/private/2023ACMworkshop/LPN-FSRA-SY/pretrain_model/vit_small_p16_224-15ec54c9.pth'
        # model_path = r'D:\project\LPN-FSRA-SY\pretrain_model\vit_small_p16_224-15ec54c9.pth'
        transformer_name = "vit_small_patch16_224_FSRA"
        self.in_planes = 768

        print('using Transformer_type: {} as a backbone'.format(transformer_name))

        self.transformer = vit_small_patch16_224_FSRA(img_size=(512,512), stride_size=[16, 16], drop_path_rate=0.1,
                                                            drop_rate= 0.0, attn_drop_rate=0.0)
        self.transformer.load_param(model_path)

        self.num_classes = class_num
        self.lpn_block = block

        # self.classifier1 = ClassBlock(self.in_planes, num_classes, 0.5, return_f=return_f)
        # for i in range(self.lpn_block):
        #     name = 'classifier' + str(i)
        #     setattr(self, name, ClassBlock(self.in_planes, class_num, droprate=droprate, return_f=self.return_f))



    def forward(self, x, d_scale):
        features = self.transformer(x) # b n=1024+1 c=768
        # tranformer_feature = self.classifier1(features[:,0])
        part_features = features[:, 1:]  # torch.Size([2, 1024, 768]) 需要恢复成32*32*768
        part_features = part_features.view(part_features.size(0), 32, 32, part_features.size(2)) # torch.Size([2, 32, 32, 768])

        # !!! 上采样feature map
        part_features = part_features.permute([0, 3, 1, 2]) # torch.Size([2, 768, 32, 32])
        part_features = torch.nn.functional.interpolate(part_features, scale_factor=2)   # torch.Size([2, 768, 64, 64])
        part_features = part_features.permute([0, 2, 3, 1])  # torch.Size([2, 64, 64, 768])

        # !!!
        # y = self.get_part_pool_kx(part_features)  # torch.Size([2, 768, 4])
        y = self.get_part_pool_sx_scale_adaptive(part_features, d_scale=d_scale) # torch.Size([2, 768, 4])
        # y = self.part_classifier(self.lpn_block, y, cls_name='classifier')

        # if self.training:
        #     # y = y + [tranformer_feature]
        #     y = y
        #     if self.return_f:
        #         cls, features = [], []
        #         for i in y:
        #             cls.append(i[0])
        #             features.append(i[1])
        #         return cls, features
        # else:
        #     # tranformer_feature = tranformer_feature.view(tranformer_feature.size(0),-1,1)
        #     # y = torch.cat([y,tranformer_feature],dim=2)
        #     y

        return y #torch.Size([2, 512, 4])


    def get_part_pool_sx_scale_adaptive(self, x, d_scale=None):
        if d_scale == None:  # 说明输入图片是Satellite
            result = []
            H, W = x.size(1), x.size(2)
            c_h, c_w = int(H / 2), int(W / 2)
            per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
            if per_h < 1 and per_w < 1:
                new_H, new_W = H + (self.lpn_block - c_h) * 2, W + (self.lpn_block - c_w) * 2
                x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
                H, W = x.size(2), x.size(3)
                c_h, c_w = int(H / 2), int(W / 2)
                per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
            per_h, per_w = math.floor(per_h), math.floor(per_w)
            for i in range(self.lpn_block):
                i = i + 1
                if i < self.lpn_block:
                    x_curr = x[:, (c_h - i * per_h):(c_h + i * per_h), (c_w - i * per_w):(c_w + i * per_w), :]
                    avgpool = self.avg_pool(x_curr)
                    result.append(avgpool)
                else:
                    avgpool = self.avg_pool(x) # torch.Size([2, 768])
                    result.append(avgpool)
            out_part_features = torch.stack(result, dim=2)

        else:
            result = []
            H, W = x.size(1), x.size(2)
            c_h, c_w = int(H / 2), int(W / 2)
            per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
            if per_h < 1 and per_w < 1:
                new_H, new_W = H + (self.lpn_block - c_h) * 2, W + (self.lpn_block - c_w) * 2
                x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
                H, W = x.size(2), x.size(3)
                c_h, c_w = int(H / 2), int(W / 2)
                per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
            per_h, per_w = math.floor(per_h), math.floor(per_w)


            for i in range(self.lpn_block):
                i = i + 1
                if i < self.lpn_block:
                    if math.floor((i * per_h + d_scale)) < H/2:
                        x_curr = x[:, (c_h - i * per_h -d_scale):(c_h + i * per_h +d_scale), (c_w - i * per_w -d_scale):(c_w + i * per_w + d_scale), :]
                    else:
                        x_curr = x
                    avgpool = self.avg_pool(x_curr)
                    result.append(avgpool)
                else:
                    avgpool = self.avg_pool(x)
                    result.append(avgpool)
            out_part_features = torch.stack(result, dim=2)

        return out_part_features


    def get_part_pool_kx(self, x, no_overlap=True):
        result = []
        H, W = x.size(1), x.size(2)
        c_h, c_w = int(H / 2), int(W / 2)
        per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
        if per_h < 1 and per_w < 1:
            new_H, new_W = H + (self.lpn_block - c_h) * 2, W + (self.lpn_block - c_w) * 2
            x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
            H, W = x.size(2), x.size(3)
            c_h, c_w = int(H / 2), int(W / 2)
            per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
        per_h, per_w = math.floor(per_h), math.floor(per_w)
        for i in range(self.lpn_block):
            i = i + 1
            if i < self.lpn_block:
                x_curr = x[:, (c_h - i * per_h):(c_h + i * per_h), (c_w - i * per_w):(c_w + i * per_w), :]
                if no_overlap and i > 1:
                    x_pre = x[:, (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
                            (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w), :]
                    x_pre = x_pre.permute(0, 3, 1, 2)
                    x_pad = F.pad(x_pre, (per_h, per_h, per_w, per_w), "constant", 0)
                    x_pad = x_pad.permute(0, 2, 3, 1)
                    x_curr = x_curr - x_pad
                avgpool = self.avg_pool(x_curr)
                result.append(avgpool)
            else:
                if no_overlap and i > 1:
                    x_pre = x[:, (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
                            (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w), :]
                    x_pre = x_pre.permute(0, 3, 1, 2)
                    pad_h = c_h - (i - 1) * per_h
                    pad_w = c_w - (i - 1) * per_w
                    # x_pad = F.pad(x_pre,(pad_h,pad_h,pad_w,pad_w),"constant",0)
                    if x_pre.size(2) + 2 * pad_h == H:
                        x_pad = F.pad(x_pre, (pad_h, pad_h, pad_w, pad_w), "constant", 0)
                    else:
                        ep = H - (x_pre.size(2) + 2 * pad_h)
                        x_pad = F.pad(x_pre, (pad_h + ep, pad_h, pad_w + ep, pad_w), "constant", 0)
                    x_pad = x_pad.permute(0, 2, 3, 1)
                    x = x - x_pad # torch.Size([2, 32, 32, 768])
                avgpool = self.avg_pool(x) # torch.Size([2, 768])
                result.append(avgpool)

        out_part_features = torch.stack(result, dim=2)
        return out_part_features


    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))


    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))


    def avg_pool(self, x_curr, x_pre=None):
        h, w = x_curr.size(1), x_curr.size(2)
        if x_pre == None:
            h_pre = w_pre = 0.0
        else:
            h_pre, w_pre = x_pre.size(1), x_pre.size(2)
        pix_num = h * w - h_pre * w_pre
        avg = x_curr.flatten(start_dim=1,end_dim=2).sum(dim=1).div_(pix_num)
        return avg


    def part_classifier(self, block, x, cls_name='classifier'):
        part = {}
        predict = {}
        for i in range(block):
            part[i] = x[:, :, i].view(x.size(0), -1)
            # part[i] = torch.squeeze(x[:,:,i])
            name = cls_name + str(i)
            c = getattr(self, name)
            predict[i] = c(part[i])
        y = []
        for i in range(block):
            y.append(predict[i])
        if not self.training:
            # return torch.cat(y,dim=1)
            return torch.stack(y, dim=2)
        return y


def normalization_np(data):
    _range = np.max(data) - np.min(data)
    return (data - np.min(data)) / _range

def coordinate_map_for_heatmap(size):
    coordinate_map = np.zeros((size,size))
    for i in range(size):
        for j in range(size):
            coordinate_map[i,j] = np.sqrt((i-size//2)**2 + (j-size//2)**2)
    coordinate_map = np.abs(coordinate_map - np.sqrt((size//2)**2*2))
    coordinate_map = normalization_np(coordinate_map)
    coordinate_map = Variable(torch.from_numpy(coordinate_map), requires_grad=False)
    return coordinate_map


def coordinate_map_for_heatmap_manhanttan(size):
    coordinate_map = np.zeros((size,size))
    for i in range(size):
        for j in range(size):
            coordinate_map[i,j] = np.abs(i-size//2) + np.abs(j-size//2)
    coordinate_map = np.abs(coordinate_map -size)
    coordinate_map = normalization_np(coordinate_map)
    coordinate_map = Variable(torch.from_numpy(coordinate_map), requires_grad=False)
    return coordinate_map

def coordinate_map_for_heatmap_chebyshev(size):
    coordinate_map = np.zeros((size,size))
    for i in range(size):
        for j in range(size):
            if np.abs(i - size // 2) >= np.abs(j - size // 2):
                coordinate_map[i, j] = np.abs(i - size // 2)
            else:
                coordinate_map[i, j] = np.abs(j - size // 2)
    coordinate_map = np.abs(coordinate_map - size//2)
    coordinate_map = normalization_np(coordinate_map)
    coordinate_map = Variable(torch.from_numpy(coordinate_map), requires_grad=False)
    return coordinate_map


def CM_size_select(input_size=512,lpn_block=4):
    if input_size==512:
        if lpn_block==4:
            CM = [8, 16, 24, 32]
        elif lpn_block==3:
            CM = [10, 20, 32]
        elif lpn_block==2:
            CM = [16, 32]
        else:
            CM=[32]
    return CM




class ft_net_vit_lpn_wheatmap(nn.Module):
    def __init__(self, class_num, droprate=0.5, decouple=False, block=4, h_block=2, stride=1, return_f=False):
        super(ft_net_vit_lpn_wheatmap, self).__init__()
        self.return_f = return_f

        # model_path = opt.pretrain_path
        # model_path = r'/home/wangtingyu/2023ACMworkshop/LPN-FSRA-SY/pretrain_model/vit_small_p16_224-15ec54c9.pth'
        model_path = r'/home/chenquan/2023ACMworkshop/LPN-FSRA-SY/pretrain_model/vit_small_p16_224-15ec54c9.pth'
        # model_path = r'/opt/data/private/2023ACMworkshop/LPN-FSRA-SY/pretrain_model/vit_small_p16_224-15ec54c9.pth'
        # model_path = r'D:\project\LPN-FSRA-SY\pretrain_model\vit_small_p16_224-15ec54c9.pth'
        transformer_name = "vit_small_patch16_224_FSRA"
        self.in_planes = 768

        print('using Transformer_type: {} as a backbone'.format(transformer_name))

        self.transformer = vit_small_patch16_224_FSRA(img_size=(512,512), stride_size=[16, 16], drop_path_rate=0.1,
                                                            drop_rate= 0.0, attn_drop_rate=0.0)
        self.transformer.load_param(model_path)

        self.num_classes = class_num
        self.lpn_block = block
        self.h_block = h_block

        # CM_size = CM_size_select(input_size=512, lpn_block=block)
        # for i in range(block):
        #     size = CM_size[i]
        #     name = 'CM' + str(i)
        #     setattr(self, name, coordinate_map_for_heatmap(size))

        # self.classifier1 = ClassBlock(self.in_planes, num_classes, 0.5, return_f=return_f)

        # for i in range(self.lpn_block):
        #     name = 'classifier' + str(i)
        #     setattr(self, name, ClassBlock(self.in_planes, class_num, droprate=droprate, return_f=self.return_f))


    def forward(self, x, d_scale):
        self.d_scale = d_scale
        features = self.transformer(x) # b n=1024+1 c=768
        # tranformer_feature = self.classifier1(features[:,0])
        part_features = features[:, 1:]  # torch.Size([2, 1024, 768]) 需要恢复成32*32*768
        part_features = part_features.view(part_features.size(0), 32, 32, part_features.size(2)) # torch.Size([2, 32, 32, 768])

        # !!! 上采样feature map
        part_features = part_features.permute([0, 3, 1, 2]) # torch.Size([2, 768, 32, 32])
        part_features = torch.nn.functional.interpolate(part_features, scale_factor=4)   # torch.Size([2, 768, 64, 64])
        part_features = part_features.permute([0, 2, 3, 1])  # torch.Size([2, 64, 64, 768])


        # !!!
        # y = self.get_part_pool_sx(part_features)  # torch.Size([2, 768, 4])
        y = self.get_part_pool_sx_scale_adaptive(part_features, d_scale=d_scale) # torch.Size([2, 768, 4])
        y = self.lpn_meets_heatmap(y)  # torch.Size([2, 768, lpn_block*(heat_block)])

        # y = self.part_classifier(self.lpn_block, y, cls_name='classifier')

        # if self.training:
        #     # y = y + [tranformer_feature]
        #     y = y
        #     if self.return_f:
        #         cls, features = [], []
        #         for i in y:
        #             cls.append(i[0])
        #             features.append(i[1])
        #         return cls, features
        # else:
        #     # tranformer_feature = tranformer_feature.view(tranformer_feature.size(0),-1,1)
        #     # y = torch.cat([y,tranformer_feature],dim=2)
        #     y

        return y #torch.Size([2, 512, 4])


    def get_part_pool_sx(self, x):
        x_copy = x
        result = []
        H, W = x.size(1), x.size(2)
        c_h, c_w = int(H / 2), int(W / 2)
        per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
        if per_h < 1 and per_w < 1:
            new_H, new_W = H + (self.lpn_block - c_h) * 2, W + (self.lpn_block - c_w) * 2
            x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
            H, W = x.size(2), x.size(3)
            c_h, c_w = int(H / 2), int(W / 2)
            per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
        per_h, per_w = math.floor(per_h), math.floor(per_w)
        for i in range(self.lpn_block):
            i = i + 1
            if i < self.lpn_block:
                x_curr = x[:, (c_h - i * per_h):(c_h + i * per_h), (c_w - i * per_w):(c_w + i * per_w), :]
                part_featuers_ = x_curr.reshape(x_copy.size(0), -1, x_copy.size(-1))  # torch.Size([2, 64, 768])\torch.Size([2, 256, 768])\torch.Size([2, 576, 768])
                # avgpool = self.avg_pool(x_curr)
                result.append(part_featuers_)
            else:
                # avgpool = self.avg_pool(x) # torch.Size([2, 768])
                part_featuers_ = x.reshape(x_copy.size(0), -1, x_copy.size(-1)) #
                result.append(part_featuers_)
        # out_part_features = torch.stack(result, dim=2)
        return result


    def get_part_pool_sx_scale_adaptive(self, x, d_scale=None):
        x_copy = x
        if d_scale == None:  # 说明输入图片是Satellite
            result = []
            H, W = x.size(1), x.size(2)
            c_h, c_w = int(H / 2), int(W / 2)
            per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
            if per_h < 1 and per_w < 1:
                new_H, new_W = H + (self.lpn_block - c_h) * 2, W + (self.lpn_block - c_w) * 2
                x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
                H, W = x.size(2), x.size(3)
                c_h, c_w = int(H / 2), int(W / 2)
                per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
            per_h, per_w = math.floor(per_h), math.floor(per_w)
            for i in range(self.lpn_block):
                i = i + 1
                if i < self.lpn_block:
                    x_curr = x[:, (c_h - i * per_h):(c_h + i * per_h), (c_w - i * per_w):(c_w + i * per_w), :]
                    # avgpool = self.avg_pool(x_curr)
                    part_featuers_ = x_curr.reshape(x_copy.size(0), -1, x_copy.size(-1))  #
                    result.append(part_featuers_)
                else:
                    # avgpool = self.avg_pool(x) # torch.Size([2, 768])
                    part_featuers_ = x.reshape(x_copy.size(0), -1, x_copy.size(-1))  #
                    result.append(part_featuers_)
            # out_part_features = torch.stack(result, dim=2)

        else:
            result = []
            H, W = x.size(1), x.size(2)
            c_h, c_w = int(H / 2), int(W / 2)
            per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
            if per_h < 1 and per_w < 1:
                new_H, new_W = H + (self.lpn_block - c_h) * 2, W + (self.lpn_block - c_w) * 2
                x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
                H, W = x.size(2), x.size(3)
                c_h, c_w = int(H / 2), int(W / 2)
                per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
            per_h, per_w = math.floor(per_h), math.floor(per_w)

            d_scale = int(d_scale * 4)

            for i in range(self.lpn_block):
                i = i + 1
                if i < self.lpn_block:
                    if math.floor((i * per_h + d_scale)) < H/2:
                        x_curr = x[:, (c_h - i * per_h -d_scale):(c_h + i * per_h +d_scale), (c_w - i * per_w -d_scale):(c_w + i * per_w + d_scale), :]
                    else:
                        x_curr = x
                    # avgpool = self.avg_pool(x_curr)
                    part_featuers_ = x_curr.reshape(x_copy.size(0), -1, x_copy.size(-1))  #
                    result.append(part_featuers_)
                else:
                    # avgpool = self.avg_pool(x)
                    part_featuers_ = x.reshape(x_copy.size(0), -1, x_copy.size(-1))  #
                    result.append(part_featuers_)
            # out_part_features = torch.stack(result, dim=2)
        return result


    def get_part_pool_kx(self, x, no_overlap=True):
        result = []
        H, W = x.size(1), x.size(2)
        c_h, c_w = int(H / 2), int(W / 2)
        per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
        if per_h < 1 and per_w < 1:
            new_H, new_W = H + (self.lpn_block - c_h) * 2, W + (self.lpn_block - c_w) * 2
            x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
            H, W = x.size(2), x.size(3)
            c_h, c_w = int(H / 2), int(W / 2)
            per_h, per_w = H / (2 * self.lpn_block), W / (2 * self.lpn_block)
        per_h, per_w = math.floor(per_h), math.floor(per_w)
        for i in range(self.lpn_block):
            i = i + 1
            if i < self.lpn_block:
                x_curr = x[:, (c_h - i * per_h):(c_h + i * per_h), (c_w - i * per_w):(c_w + i * per_w), :]
                if no_overlap and i > 1:
                    x_pre = x[:, (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
                            (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w), :]
                    x_pre = x_pre.permute(0, 3, 1, 2)
                    x_pad = F.pad(x_pre, (per_h, per_h, per_w, per_w), "constant", 0)
                    x_pad = x_pad.permute(0, 2, 3, 1)
                    x_curr = x_curr - x_pad
                avgpool = self.avg_pool(x_curr)
                result.append(avgpool)
            else:
                if no_overlap and i > 1:
                    x_pre = x[:, (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
                            (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w), :]
                    x_pre = x_pre.permute(0, 3, 1, 2)
                    pad_h = c_h - (i - 1) * per_h
                    pad_w = c_w - (i - 1) * per_w
                    # x_pad = F.pad(x_pre,(pad_h,pad_h,pad_w,pad_w),"constant",0)
                    if x_pre.size(2) + 2 * pad_h == H:
                        x_pad = F.pad(x_pre, (pad_h, pad_h, pad_w, pad_w), "constant", 0)
                    else:
                        ep = H - (x_pre.size(2) + 2 * pad_h)
                        x_pad = F.pad(x_pre, (pad_h + ep, pad_h, pad_w + ep, pad_w), "constant", 0)
                    x_pad = x_pad.permute(0, 2, 3, 1)
                    x = x - x_pad # torch.Size([2, 32, 32, 768])
                avgpool = self.avg_pool(x) # torch.Size([2, 768])
                result.append(avgpool)

        out_part_features = torch.stack(result, dim=2)
        return out_part_features


    # sx分区保持不变，只修改heatmap的方法
    def lpn_meets_heatmap(self, parts_list):
        final_out = []
        for i in range(self.lpn_block):
            part = parts_list[i]

            # 加载coordinate_map
            # name = 'CM' + str(i)
            # coordinate_map = getattr(self, name)

            # 在forward中创建CM，速度会慢
            # CM_size_square = part.size(1) #
            CM_size = math.sqrt(part.size(1))
            coordinate_map = coordinate_map_for_heatmap(int(CM_size)).cuda()
            # coordinate_map = coordinate_map_for_heatmap_manhanttan(int(CM_size)).cuda()
            # coordinate_map = coordinate_map_for_heatmap_chebyshev(int(CM_size)).cuda()

            # 替换不同的heatmap算法
            # out_part = self.get_heartmap_pool(part_features=part,coordinate_map=coordinate_map)
            out_part = self.get_heartmap_pool_method2_b2(part_features=part, coordinate_map=coordinate_map)
            # out_part = self.get_heartmap_pool_method2_b2_all(part_features=part, coordinate_map=coordinate_map)
            final_out.append(out_part)

        results = torch.cat(final_out, dim=2) # torch.Size([4, 768, 4*2])
        return results

    # 传统的FSRA热力图
    def get_heartmap_pool(self, part_features, coordinate_map):
        heatmap = torch.mean(part_features,dim=-1)#计算在最后一个维度上的平均值，生成热图
        size = part_features.size(1)
        arg = torch.argsort(heatmap, dim=1, descending=True)#对热图进行降序排序，获取每个批次中特征值的索引
        x_sort = [part_features[i, arg[i], :] for i in range(part_features.size(0))]#根据索引arg对每个批次的特征进行排序
        x_sort = torch.stack(x_sort, dim=0)# 将排序后的特征堆叠成一个新张量

        split_each = size / self.h_block#计算每个块应该包含的特征数量
        split_list = [int(split_each) for i in range(self.h_block - 1)]# 根据 split_each 生成一个分割列表，确保所有特征都被分配到不同的块中
        split_list.append(size - sum(split_list))
        split_x = x_sort.split(split_list, dim=1)#根据 split_list 将排序后的特征张量 x_sort 分割成多个部分

        split_list = [torch.mean(split, dim=1) for split in split_x]#对每个分割的特征部分计算平均值，实现池化
        part_featuers_ = torch.stack(split_list, dim=2)#将池化后的特征堆叠成最终的输出张量 torch.Size([2, 768, 2])
        # if add_global:
        #     global_feat = torch.mean(part_features, dim=1).view(part_features.size(0), -1, 1).expand(-1, -1, self.block)
        #     part_featuers_ = part_featuers_ + global_feat
        # if otherbranch:
        #     otherbranch_ = torch.mean(torch.stack(split_list[1:], dim=2), dim=-1)
        #     return part_featuers_, otherbranch_
        return part_featuers_

    # heatmap-v2 加入固定的空间坐标信息
    def get_heartmap_pool_method2_b2(self,part_features,coordinate_map): # torch.Size([2, 64, 768]), torch.Size([6, 6])
        coordinate_map_1D = (coordinate_map).reshape(part_features.size(1)) # 输入：torch.Size([2, 1024, 768])
        heatmap = torch.mean(part_features, dim=-1)  # 计算在最后一个维度上的平均值，生成热图 heatmap:[2,1024]
        min_vals, _ = heatmap.min(dim=1, keepdim=True)
        max_vals, _ = heatmap.max(dim=1, keepdim=True)
        heatmap = (heatmap - min_vals) / (max_vals - min_vals) # 热力图归一化
        heatmap = (heatmap + coordinate_map_1D)/2.0

        arg = torch.argsort(heatmap, dim=1, descending=True)  # 对热图进行降序排序，获取每个批次中特征值的索引
        part_features_sort = [part_features[i, arg[i], :] for i in range(part_features.size(0))]  # 根据索引arg对每个批次的特征进行排序
        part_features_sort = torch.stack(part_features_sort, dim=0)  # 将排序后的特征堆叠成一个新张量x_sort[2, 256, 768]

        x_sort_1 = torch.where(heatmap > 0.5, heatmap, torch.zeros_like(heatmap))  # [2,256]小于等于0.5赋值为0
        x_sort = torch.where(x_sort_1 <= 0.5, x_sort_1, torch.ones_like(x_sort_1))  # [2,256]大于0.5赋值为1， 也就是要做0-1mask。
        list1 = []
        list2 = []
        for i in range(part_features.size(0)):
            list1.append(torch.mean(part_features_sort[i:i + 1, :int(torch.sum(x_sort[i].eq(1))), :], dim=1))  # 把每一个batchsize按照自身1的数量切片并沿着patch（256）的维度求均值
            list2.append(torch.mean(part_features_sort[i:i + 1, int(torch.sum(x_sort[i].eq(1))):, :], dim=1))

        part_features1 = torch.cat(list1, dim=0)
        part_features2 = torch.cat(list2, dim=0)

        part_featuers_ = [part_features1, part_features2]
        part_featuers_ = torch.stack(part_featuers_, dim=2) # torch.Size([2, 768, 2])

        return part_featuers_


    def get_heartmap_pool_method2_b2_all(self,part_features,coordinate_map): # torch.Size([2, 64, 768]), torch.Size([6, 6])
        coordinate_map_1D = (coordinate_map).reshape(part_features.size(1)) # 输入：torch.Size([2, 1024, 768])

        heatmap = torch.mean(part_features, dim=-1)  # 计算在最后一个维度上的平均值，生成热图 heatmap:[2,1024]
        min_vals, _ = heatmap.min(dim=1, keepdim=True)
        max_vals, _ = heatmap.max(dim=1, keepdim=True)
        heatmap = (heatmap - min_vals) / (max_vals - min_vals) # 热力图归一化
        heatmap = (heatmap + coordinate_map_1D)/2.0

        arg = torch.argsort(heatmap, dim=1, descending=True)  # 对热图进行降序排序，获取每个批次中特征值的索引
        part_features_sort = [part_features[i, arg[i], :] for i in range(part_features.size(0))]  # 根据索引arg对每个批次的特征进行排序
        part_features_sort = torch.stack(part_features_sort, dim=0)  # 将排序后的特征堆叠成一个新张量x_sort[2, 256, 768]

        x_sort_1 = torch.where(heatmap > 0.5, heatmap, torch.zeros_like(heatmap))  # [2,256]小于等于0.5赋值为0
        x_sort = torch.where(x_sort_1 <= 0.5, x_sort_1, torch.ones_like(x_sort_1))  # [2,256]大于0.5赋值为1， 也就是要做0-1mask。
        list1 = []
        list2 = []
        for i in range(part_features.size(0)):
            list1.append(torch.mean(part_features_sort[i:i + 1, :int(torch.sum(x_sort[i].eq(1))), :], dim=1))  # 把每一个batchsize按照自身1的数量切片并沿着patch（256）的维度求均值
            list2.append(torch.mean(part_features_sort[i:i + 1, int(torch.sum(x_sort[i].eq(1))):, :], dim=1))

        # 保留原始特征
        part_features0 = torch.mean(part_features, dim=1)  # torch.Size([2, 768])

        part_features1 = torch.cat(list1, dim=0)
        part_features2 = torch.cat(list2, dim=0)

        part_featuers_ = [part_features0, part_features1, part_features2]
        part_featuers_ = torch.stack(part_featuers_, dim=2) # torch.Size([2, 768, 2])

        return part_featuers_


    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))


    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))


    def avg_pool(self, x_curr, x_pre=None):
        h, w = x_curr.size(1), x_curr.size(2)
        if x_pre == None:
            h_pre = w_pre = 0.0
        else:
            h_pre, w_pre = x_pre.size(1), x_pre.size(2)
        pix_num = h * w - h_pre * w_pre
        avg = x_curr.flatten(start_dim=1,end_dim=2).sum(dim=1).div_(pix_num)
        return avg


    def part_classifier(self, block, x, cls_name='classifier'):
        part = {}
        predict = {}
        for i in range(block):
            part[i] = x[:, :, i].view(x.size(0), -1)
            # part[i] = torch.squeeze(x[:,:,i])
            name = cls_name + str(i)
            c = getattr(self, name)
            predict[i] = c(part[i])
        y = []
        for i in range(block):
            y.append(predict[i])
        if not self.training:
            # return torch.cat(y,dim=1)
            return torch.stack(y, dim=2)
        return y



'''原始two view net'''
class two_view_net(nn.Module):
    def __init__(self, class_num, droprate, stride=1, pool='avg', share_weight=False, LPN=False,
                 block=4, h_block=2, decouple=False, swin=False, resnet=False):
        super(two_view_net, self).__init__()
        self.resnet = resnet
        self.LPN = LPN
        self.block = block*h_block
        self.decouple = decouple
        self.pool = pool
        self.sqr = True  # if the satellite image is square ring partition and the ground image is row partition, self.sqr is True. Otherwise it is False.
        if swin:
            # swin_v2-based_model
            print('error')
            # if LPN:
            #     self.model_1 = ft_net_swin_v2_lpn(class_num, droprate, decouple=decouple, block=block)
            # else:
            #     self.model_1 = ft_net_swin_v2(class_num, droprate, decouple=decouple)
        elif resnet:
            # resnet50-based_model
            if LPN:
                print('vit+LPN+heatmap')
                self.model_1 = ft_net_vit_lpn_wheatmap(class_num, droprate, decouple=decouple, block=block, h_block=h_block)
            else:
                print('vit+Orig')
                self.model_1 = ft_net_vit(class_num, droprate)

        # 一定使用共享权重
        self.model_2 = self.model_1

        if LPN or self.pool == 'lpn':
            if resnet:
                for i in range(self.block):
                    name = 'classifier' + str(i)
                    setattr(self, name, ClassBlock(768, class_num, droprate))

        else:
            self.classifier = ClassBlock(768, class_num, droprate)
            if swin:
                self.classifier = ClassBlock(1024, class_num, droprate)

    def forward(self, x1, x2, d_scale=0):
        if self.LPN or self.pool == 'lpn':
            if x1 is None:
                y1 = None
            else:
                x1 = self.model_1(x1, d_scale=None)  # torch.Size([2, 2048, 4])
                if self.decouple:
                    y1 = self.part_classifier(x1[0])
                else:
                    y1 = self.part_classifier(x1) # torch.Size([2, 701, 4])

            if x2 is None:
                y2 = None
            else:
                x2 = self.model_2(x2, d_scale=d_scale)
                if self.decouple:
                    y2 = self.part_classifier(x2[0])
                else:
                    y2 = self.part_classifier(x2)

        else:
            if x1 is None:
                y1 = None
            else:
                x1 = self.model_1(x1)
                if self.decouple:
                    y1 = self.classifier(x1[0])
                else:
                    y1 = self.classifier(x1)

            if x2 is None:
                y2 = None
            else:
                x2 = self.model_2(x2)
                if self.decouple:
                    y2 = self.classifier(x2[0])
                else:
                    y2 = self.classifier(x2)
        if self.decouple:
            return [y1, x1[1]], [y2, x2[1]]
        return y1, y2


    def part_classifier(self, x):
        part = {}
        predict = {}
        for i in range(self.block):
            # part[i] = torch.squeeze(x[:,:,i])
            part[i] = x[:, :, i].view(x.size(0), -1)
            name = 'classifier' + str(i)
            c = getattr(self, name)
            predict[i] = c(part[i])
        y = []
        for i in range(self.block):
            y.append(predict[i])
        if not self.training:
            return torch.stack(y, dim=2)
        return y





'''
# debug model structure
# Run this code with:
python model.py
'''
if __name__ == '__main__':
    # Here I left a simple forward function.
    # Test the model, before you train it.
    #     net = ft_net_swin_v2_lpn(701, decouple=False,block=4)

    net = two_view_net(class_num=701, droprate=0.5, stride=1, share_weight=True, LPN=True, block=4, h_block=3,
                       swin=False, resnet=True)
    # net.eval()

    # net = ft_net_VGG16_LPN_R(701)
    # net = ft_net_cvusa_LPN(701, stride=1)
    # net = ft_net(701)

    print(net)

    input = Variable(torch.FloatTensor(2, 3, 512, 512))
    output1, output2 = net(input, input, d_scale=3)
    # output1,output2,output3 = net(input,input,input)
    # output1 = net(input)
    # print('net output size:')
    # print(output1[0].shape)
    # print(output.shape)

    for i in range(len(output1)):
        print(output1[i].shape)

    # x = torch.randn(2,512,8,8)
    # x_shape = x.shape
    # pool = AzimuthPool2d(x_shape, 8)
    # out = pool(x)
    # print(out.shape)
