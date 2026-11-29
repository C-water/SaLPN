import argparse
import math
import torch
import torch.nn as nn
from torch.nn import init
from torchvision import models
from torch.autograd import Variable
from torch.nn import functional as F
import timm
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


class GeM_1D(nn.Module):
    # GeM zhedong zheng
    def __init__(self, dim=2048, p=3, eps=1e-6):
        super(GeM_1D, self).__init__()
        self.p = nn.Parameter(torch.ones(dim) * p, requires_grad=True)  # initial p
        self.eps = eps
        self.dim = dim

    def forward(self, x):
        return self.gem(x, p=self.p, eps=self.eps)

    def gem(self, x, x_pre=None, p=3, eps=1e-6):
        # x = torch.transpose(x, 1, -1)  # torch.Size([2, 8, 8, 2048])
        # x.shape = 1, HW, C
        x = x.clamp(min=eps).pow(p)
        # x = torch.transpose(x, 1, -1)  # torch.Size([2, 2048, 8, 8])
        x = torch.mean(x, dim=1)  # torch.Size([1, 2048])
        # x = F.avg_pool2d(x, (x.size(-2), x.size(-1)))  # torch.Size([2, 2048, 1, 1])
        # x = x.view(x.size(0), x.size(1))  # torch.Size([2, 2048])
        x = x.pow(1. / p)
        return x

    def __repr__(self):
        return self.__class__.__name__ + '(' + 'p=' + '{:.4f}'.format(self.p.data.tolist()[0]) + ', ' + 'eps=' + str(
            self.eps) + ',' + 'dim=' + str(self.dim) + ')'


class GeM_new1(nn.Module):
    # GeM zhedong zheng
    def __init__(self, dim=2048, p=3, eps=1e-6):
        super(GeM_new1, self).__init__()
        self.p = nn.Parameter(torch.ones(dim) * p, requires_grad=True)  # initial p
        self.eps = eps
        self.dim = dim

    def forward(self, x, x_pre=None):
        return self.gem(x, x_pre, p=self.p, eps=self.eps)

    def gem(self, x_curr, x_pre, p=3, eps=1e-6):
        x = torch.transpose(x_curr, 1, -1)  # torch.Size([2, 8, 8, 2048])
        x = x.clamp(min=eps).pow(p)
        x = torch.transpose(x, 1, -1)  # torch.Size([2, 2048, 8, 8])

        h, w = x.size(2), x.size(3)
        if x_pre == None:
            h_pre = w_pre = 0.0
        else:
            h_pre, w_pre = x_pre.size(2), x_pre.size(3)
        pix_num = h * w - h_pre * w_pre
        x = x.flatten(start_dim=2).sum(dim=2).div_(pix_num)
        x = x.pow(1. / p)
        return x

    def __repr__(self):
        return self.__class__.__name__ + '(' + 'p=' + '{:.4f}'.format(self.p.data.tolist()[0]) + ', ' + 'eps=' + str(
            self.eps) + ',' + 'dim=' + str(self.dim) + ')'


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, stride=1):
        super(ResidualBlock, self).__init__()
        out_channels = in_channels
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.stride = stride

        # If the input and output dimensions are not the same, adjust them using a 1x1 convolution
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(residual)
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    def __init__(self, in_channels=32):
        super(ResNet, self).__init__()
        self.in_channels = 32
        self.layer1 = ResidualBlock(in_channels=in_channels)
        self.layer2 = ResidualBlock(in_channels=in_channels)
        self.layer3 = ResidualBlock(in_channels=in_channels)
        self.layer4 = ResidualBlock(in_channels=in_channels)
        self.layer5 = ResidualBlock(in_channels=in_channels)

    def forward(self, x):
        out = x
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        return out


class ft_net_VGG16(nn.Module):

    def __init__(self, class_num, droprate=0.5, stride=2, init_model=None, pool='avg'):
        super(ft_net_VGG16, self).__init__()
        model_ft = models.vgg16_bn(pretrained=True)
        # avg pooling to global pooling
        # if stride == 1:
        #    model_ft.layer4[0].downsample[0].stride = (1,1)
        #    model_ft.layer4[0].conv2.stride = (1,1)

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
        x = self.model.features(x)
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


# Define the VGG16-based part Model
class ft_net_VGG16_LPN(nn.Module):

    def __init__(self, class_num, droprate=0.5, stride=2, init_model=None, pool='avg', block=8, row=False):
        super(ft_net_VGG16_LPN, self).__init__()
        model_ft = models.vgg16_bn(pretrained=True)
        # avg pooling to global pooling
        # if stride == 1:
        #    model_ft.layer4[0].downsample[0].stride = (1,1)
        #    model_ft.layer4[0].conv2.stride = (1,1)

        self.pool = pool
        self.model = model_ft
        self.block = block
        self.avgpool = nn.AdaptiveAvgPool2d((1, block))
        self.maxpool = nn.AdaptiveMaxPool2d((1, block))
        if row:  # row partition the ground view image
            self.avgpool = nn.AdaptiveAvgPool2d((block, 1))
            self.maxpool = nn.AdaptiveMaxPool2d((block, 1))
        if init_model != None:
            self.model = init_model.model
            self.pool = init_model.pool
            # self.classifier.add_block = init_model.classifier.add_block

    def forward(self, x):
        x = self.model.features(x)
        # print(x.size())
        if self.pool == 'avg+max':
            x1 = self.avgpool(x)
            x2 = self.maxpool(x)
            x = torch.cat((x1, x2), dim=1)
            x = x.view(x.size(0), x.size(1), -1)
        elif self.pool == 'avg':
            x = self.avgpool(x)
            # print(x.size())
            x = x.view(x.size(0), x.size(1), -1)
            # print(x)
        elif self.pool == 'max':
            x = self.maxpool(x, pool='max')
            x = x.view(x.size(0), x.size(1), -1)
        # x = self.classifier(x)
        return x


# Define vgg16 based square ring partition for satellite images of cvusa/cvact
class ft_net_VGG16_LPN_R(nn.Module):

    def __init__(self, class_num, droprate=0.5, stride=2, init_model=None, pool='avg', block=4):
        super(ft_net_VGG16_LPN_R, self).__init__()
        model_ft = models.vgg16_bn(pretrained=True)
        # avg pooling to global pooling
        # if stride == 1:
        #    model_ft.layer4[0].downsample[0].stride = (1,1)
        #    model_ft.layer4[0].conv2.stride = (1,1)

        self.pool = pool
        self.model = model_ft
        self.block = block
        if init_model != None:
            self.model = init_model.model
            self.pool = init_model.pool
            # self.classifier.add_block = init_model.classifier.add_block

    def forward(self, x):
        x = self.model.features(x)
        # print(x.size())
        if self.pool == 'avg+max':
            x1 = self.get_part_pool(x, pool='avg')
            x2 = self.get_part_pool(x, pool='max')
            x = torch.cat((x1, x2), dim=1)
            x = x.view(x.size(0), x.size(1), -1)
        elif self.pool == 'avg':
            x = self.get_part_pool(x)
            # print(x.size())
            x = x.view(x.size(0), x.size(1), -1)
            # print(x)
        elif self.pool == 'max':
            x = self.get_part_pool(x, pool='max')
            x = x.view(x.size(0), x.size(1), -1)
        # x = self.classifier(x)
        return x

    # VGGNet's output: 8*8 part:4*4, 6*6, 8*8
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
            x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear')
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
                result.insert(0, avgpool)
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
                result.insert(0, avgpool)
        return torch.cat(result, dim=2)


# resnet50 backbone
class ft_net_cvusa_LPN(nn.Module):

    def __init__(self, class_num, droprate=0.5, stride=2, init_model=None, pool='avg', block=6, row=False):
        super(ft_net_cvusa_LPN, self).__init__()
        model_ft = models.resnet50(pretrained=True)
        # avg pooling to global pooling
        if stride == 1:
            model_ft.layer4[0].downsample[0].stride = (1, 1)
            model_ft.layer4[0].conv2.stride = (1, 1)

        self.pool = pool
        self.model = model_ft
        self.block = block
        self.avgpool = nn.AdaptiveAvgPool2d((1, block))
        self.maxpool = nn.AdaptiveMaxPool2d((1, block))
        if row:
            self.avgpool = nn.AdaptiveAvgPool2d((block, 1))
            self.maxpool = nn.AdaptiveMaxPool2d((block, 1))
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
            x1 = self.avgpool(x)
            x2 = self.maxpool(x)
            x = torch.cat((x1, x2), dim=1)
            x = x.view(x.size(0), x.size(1), -1)
        elif self.pool == 'avg':
            x = self.avgpool(x)
            # print(x.size())
            x = x.view(x.size(0), x.size(1), -1)
            # print(x)
        elif self.pool == 'max':
            x = self.maxpool(x, pool='max')
            x = x.view(x.size(0), x.size(1), -1)
        # x = self.classifier(x)
        return x


class ft_net_cvusa_LPN_R(nn.Module):

    def __init__(self, class_num, droprate=0.5, stride=2, init_model=None, pool='avg', block=6):
        super(ft_net_cvusa_LPN_R, self).__init__()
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
        # print(x.size())
        if self.pool == 'avg+max':
            x1 = self.get_part_pool(x, pool='avg')
            x2 = self.get_part_pool(x, pool='max')
            x = torch.cat((x1, x2), dim=1)
            x = x.view(x.size(0), x.size(1), -1)
        elif self.pool == 'avg':
            x = self.get_part_pool(x)
            # print(x.size())
            x = x.view(x.size(0), x.size(1), -1)
            # print(x)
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
            x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear')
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
                result.insert(0, avgpool)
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
                result.insert(0, avgpool)
        return torch.cat(result, dim=2)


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


# For cvusa/cvact
class two_view_net_orig(nn.Module):
    def __init__(self, class_num, droprate, stride=1, pool='avg', share_weight=False, VGG16=False, LPN=False, block=2):
        super(two_view_net_orig, self).__init__()
        self.LPN = LPN
        self.block = block
        self.sqr = True  # if the satellite image is square ring partition and the ground image is row partition, self.sqr is True. Otherwise it is False.
        if VGG16:
            if LPN:
                # satelite
                self.model_1 = ft_net_VGG16_LPN(class_num, stride=stride, pool=pool, block=block)
                if self.sqr:
                    self.model_1 = ft_net_VGG16_LPN_R(class_num, stride=stride, pool=pool, block=block)
            else:
                self.model_1 = ft_net_VGG16(class_num, stride=stride, pool=pool)
                # self.vgg1 = models.vgg16_bn(pretrained=True)
                # self.model_1 = SAFA()
                # self.model_1 = SAFA_FC(64, 32, 8)
        else:
            # resnet50 LPN cvusa/cvact
            self.model_1 = ft_net_cvusa_LPN(class_num, stride=stride, pool=pool, block=block)
            if self.sqr:
                self.model_1 = ft_net_cvusa_LPN_R(class_num, stride=stride, pool=pool, block=block)
            self.block = self.model_1.block
        if share_weight:
            self.model_2 = self.model_1
        else:
            if VGG16:
                if LPN:
                    # street
                    self.model_2 = ft_net_VGG16_LPN(class_num, stride=stride, pool=pool, block=block, row=self.sqr)
                else:
                    self.model_2 = ft_net_VGG16(class_num, stride=stride, pool=pool)
                    # self.vgg2 = models.vgg16_bn(pretrained=True)
                    # self.model_2 = SAFA()
                    # self.model_2 = SAFA_FC(64, 32, 8)
            else:
                self.model_2 = ft_net_cvusa_LPN(class_num, stride=stride, pool=pool, block=block, row=self.sqr)
        if LPN:
            if VGG16:
                if pool == 'avg+max':
                    for i in range(self.block):
                        name = 'classifier' + str(i)
                        setattr(self, name, ClassBlock(1024, class_num, droprate))
                else:
                    for i in range(self.block):
                        name = 'classifier' + str(i)
                        setattr(self, name, ClassBlock(512, class_num, droprate))
            else:
                if pool == 'avg+max':
                    for i in range(self.block):
                        name = 'classifier' + str(i)
                        setattr(self, name, ClassBlock(4096, class_num, droprate))
                else:
                    for i in range(self.block):
                        name = 'classifier' + str(i)
                        setattr(self, name, ClassBlock(2048, class_num, droprate))
        else:
            self.classifier = ClassBlock(2048, class_num, droprate)
            if pool == 'avg+max':
                self.classifier = ClassBlock(4096, class_num, droprate)
            if VGG16:
                self.classifier = ClassBlock(512, class_num, droprate)
                # self.classifier = ClassBlock(4096, class_num, droprate, num_bottleneck=512) #safa 情况下
                if pool == 'avg+max':
                    self.classifier = ClassBlock(1024, class_num, droprate)

    def forward(self, x1, x2):
        if self.LPN:
            if x1 is None:
                y1 = None
            else:
                x1 = self.model_1(x1)
                y1 = self.part_classifier(x1)

            if x2 is None:
                y2 = None
            else:
                x2 = self.model_2(x2)
                y2 = self.part_classifier(x2)
        else:
            if x1 is None:
                y1 = None
            else:
                # x1 = self.vgg1.features(x1)
                x1 = self.model_1(x1)
                y1 = self.classifier(x1)

            if x2 is None:
                y2 = None
            else:
                # x2 = self.vgg2.features(x2)
                x2 = self.model_2(x2)
                y2 = self.classifier(x2)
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


class three_view_net_orig(nn.Module):
    def __init__(self, class_num, droprate, stride=2, pool='avg', share_weight=False, VGG16=False, LPN=False, block=6):
        super(three_view_net_orig, self).__init__()
        self.LPN = LPN
        self.block = block
        if VGG16:
            self.model_1 = ft_net_VGG16(class_num, stride=stride, pool=pool)
            self.model_2 = ft_net_VGG16(class_num, stride=stride, pool=pool)
        elif LPN:
            self.model_1 = ft_net_LPN(class_num, stride=stride, pool=pool, block=block)
            self.model_2 = ft_net_LPN(class_num, stride=stride, pool=pool, block=block)
            # self.block = self.model_1.block
        else:
            self.model_1 = ft_net(class_num, stride=stride, pool=pool)
            self.model_2 = ft_net(class_num, stride=stride, pool=pool)

        if share_weight:
            self.model_3 = self.model_1
        else:
            if VGG16:
                self.model_3 = ft_net_VGG16(class_num, stride=stride, pool=pool)
            elif LPN:
                self.model_3 = ft_net_LPN(class_num, stride=stride, pool=pool, block=block)
            else:
                self.model_3 = ft_net(class_num, stride=stride, pool=pool)
        if LPN:
            if pool == 'avg+max':
                for i in range(self.block):
                    name = 'classifier' + str(i)
                    setattr(self, name, ClassBlock(4096, class_num, droprate))
            else:
                for i in range(self.block):
                    name = 'classifier' + str(i)
                    setattr(self, name, ClassBlock(2048, class_num, droprate))
        else:
            self.classifier = ClassBlock(2048, class_num, droprate)
            if pool == 'avg+max':
                self.classifier = ClassBlock(4096, class_num, droprate)

    def forward(self, x1, x2, x3, x4=None):
        # x4 is extra data
        if self.LPN:
            if x1 is None:
                y1 = None
            else:
                x1 = self.model_1(x1)
                y1 = self.part_classifier(x1)

            if x2 is None:
                y2 = None
            else:
                x2 = self.model_2(x2)
                y2 = self.part_classifier(x2)

            if x3 is None:
                y3 = None
            else:
                x3 = self.model_3(x3)
                y3 = self.part_classifier(x3)

            if x4 is None:
                return y1, y2, y3
            else:
                x4 = self.model_2(x4)
                y4 = self.part_classifier(x4)
                return y1, y2, y3, y4
        else:
            if x1 is None:
                y1 = None
            else:
                x1 = self.model_1(x1)
                y1 = self.classifier(x1)

            if x2 is None:
                y2 = None
            else:
                x2 = self.model_2(x2)
                y2 = self.classifier(x2)

            if x3 is None:
                y3 = None
            else:
                x3 = self.model_3(x3)
                y3 = self.classifier(x3)

            if x4 is None:
                return y1, y2, y3
            else:
                x4 = self.model_2(x4)
                y4 = self.classifier(x4)
                return y1, y2, y3, y4

    def part_classifier(self, x):
        part = {}
        predict = {}
        for i in range(self.block):
            part[i] = x[:, :, i].view(x.size(0), -1)
            # part[i] = torch.squeeze(x[:,:,i])
            name = 'classifier' + str(i)
            c = getattr(self, name)
            predict[i] = c(part[i])
        y = []
        for i in range(self.block):
            y.append(predict[i])
        if not self.training:
            return torch.stack(y, dim=2)
        return y


"""2023.9.26 我们基于上面的官方模型，进行适当修改，参加比赛。
"""


# Define the swin_v2-based part Model
class ft_net_swin_v2(nn.Module):
    def __init__(self, class_num, droprate=0.5, decouple=False):
        super(ft_net_swin_v2, self).__init__()
        model_ft = timm.create_model('swinv2_base_window12to16_192to256_22kft1k', pretrained=True)
        model_ft.head = nn.Sequential()
        self.model = model_ft
        self.decouple = decouple
        self.bn = nn.BatchNorm1d(1024, affine=False)
        self.classifier = ClassBlock(1024, class_num, droprate)

    def forward(self, x):
        # version 1
        # x = self.model.forward_features(x)
        # version 2
        x = self.model.patch_embed(x)
        x = self.model.layers[0](x)
        x = self.model.layers[1](x)
        x = self.model.layers[2](x)
        x = self.model.layers[3](x)
        x = self.model.norm(x)
        if len(x.shape) != 2:
            x = x.mean(dim=1)
        if self.decouple:
            xf = self.bn(x)
        # x = self.classifier(x)
        if self.decouple:
            return [x, xf]
        else:
            return x


class ft_net_swin_v2_lpn(nn.Module):
    def __init__(self, class_num, droprate=0.5, decouple=False, block=4):
        super(ft_net_swin_v2_lpn, self).__init__()
        model_ft = timm.create_model('swinv2_base_window12to16_192to256_22kft1k', pretrained=True)
        model_ft.head = nn.Sequential()
        self.model = model_ft
        self.decouple = decouple
        self.block = block
        self.bn = nn.BatchNorm1d(1024, affine=False)
        for i in range(self.block):
            clas = 'classifier' + str(i)
            setattr(self, clas, ClassBlock(1024, class_num, droprate=droprate))

    def forward(self, x):
        # version 1
        # x = self.model.forward_features(x)
        # version 2
        x = self.model.patch_embed(x)
        x = self.model.layers[0](x)
        x = self.model.layers[1](x)
        x = self.model.layers[2](x)
        x = self.model.layers[3](x)
        x = self.model.norm(x)
        x_hw = x.transpose(2, 1)
        x_hw = x_hw.view(x_hw.size(0), x_hw.size(1), 8, 8)  # torch.Size([2, 1024, 8, 8])
        x_p = self.get_part_pool(x_hw)  # torch.Size([2, 1024, 4])
        x_p = x_p.view(x_p.size(0), x_p.size(1), -1)  # torch.Size([2, 1024, 4])
        # x_p = self.part_classifier(x_p)
        if len(x.shape) != 2:
            x = x.mean(dim=1)
        if self.decouple:
            xf = self.bn(x)
        if self.decouple:
            return [x_p, xf]
        else:
            return x_p

    def get_part_pool(self, x, no_overlap=True):
        result = []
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
                x_pre = None
                if no_overlap and i > 1:
                    x_pre = x[:, :, (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
                            (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w)]
                    x_pad = F.pad(x_pre, (per_h, per_h, per_w, per_w), "constant", 0)
                    x_curr = x_curr - x_pad
                avgpool = self.avg_pool(x_curr, x_pre)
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
                avgpool = self.avg_pool(x, x_pre)
                result.append(avgpool)
        return torch.stack(result, dim=2)

    def avg_pool(self, x_curr, x_pre=None):
        h, w = x_curr.size(2), x_curr.size(3)
        if x_pre == None:
            h_pre = w_pre = 0.0
        else:
            h_pre, w_pre = x_pre.size(2), x_pre.size(3)
        pix_num = h * w - h_pre * w_pre
        avg = x_curr.flatten(start_dim=2).sum(dim=2).div_(pix_num)
        return avg

    def part_classifier(self, x):
        out_p = []
        for i in range(self.block):
            o_tmp = x[:, :, i].view(x.size(0), -1)
            name = 'classifier' + str(i)
            c = getattr(self, name)
            out_p.append(c(o_tmp))

        if not self.training:
            return torch.stack(out_p, dim=2)
        else:
            return out_p


# 分成6 blocks的lpn_six


# Define the ResNet50-based part Model
class ft_net_resnet(nn.Module):
    def __init__(self, class_num, droprate=0.5, stride=2, init_model=None, pool='avg'):
        super(ft_net_resnet, self).__init__()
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
        x = self.model.layer4(x)  # torch.Size([2, 2048, 32, 32])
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


class ft_net_resnet_lpn(nn.Module):
    def __init__(self, class_num, droprate=0.5, decouple=False, block=4, stride=1):
        super(ft_net_resnet_lpn, self).__init__()
        model_ft = models.resnet50(pretrained=True)
        # avg pooling to global pooling
        if stride == 1:
            model_ft.layer4[0].downsample[0].stride = (1, 1)
            model_ft.layer4[0].conv2.stride = (1, 1)
        self.pool = 'avg'
        self.model = model_ft
        self.decouple = decouple
        self.block = block
        self.bn = nn.BatchNorm1d(2048, affine=False)

        # Create a GeM layer for each block
        # 常规的初始化 Gem 或 Gem_new1
        for i in range(self.block):
            gem = 'gem' + str(i)
            setattr(self, gem, GeM(2048))

        for i in range(self.block):
            clas = 'classifier' + str(i)
            setattr(self, clas, ClassBlock(2048, class_num, droprate=droprate))

    def forward(self, x):
        # version 1
        # x = self.model.forward_features(x)
        # version 2
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)  # torch.Size([2, 1024, 32, 32])
        x = self.model.layer4(x)  # torch.Size([2, 2048, 32, 32])
        if self.pool == 'avg+max':
            x1 = self.get_part_pool_kx(x, pool='avg')
            x2 = self.get_part_pool_kx(x, pool='max')
            x = torch.cat((x1, x2), dim=1)
            x = x.view(x.size(0), x.size(1), -1)
        elif self.pool == 'avg':
            x = self.get_part_pool_kx(x, pool1_gem=False)  # ！！！需要替换这里
            x = x.view(x.size(0), x.size(1), -1)
        elif self.pool == 'max':
            x = self.get_part_pool_kx(x)
            x = x.view(x.size(0), x.size(1), -1)
        return x # torch.Size([2, 2048, 4])

    def get_part_pool_kx(self, x, pool='avg', pool1_gem=False, no_overlap=True):
        result = []
        H, W = x.size(2), x.size(3)
        c_h, c_w = int(H / 2), int(W / 2)
        per_h, per_w = H / (2 * self.block), W / (2 * self.block)  # 4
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
                x_pre = None
                if no_overlap and i > 1:
                    x_pre = x[:, :, (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
                            (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w)]
                    x_pad = F.pad(x_pre, (per_h, per_h, per_w, per_w), "constant", 0)
                    x_curr = x_curr - x_pad
                if pool1_gem == True:
                    # res = self.gem_layers[i-1](x_curr, x_pre)
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x_curr, x_pre)
                else:
                    res = self.avg_pool(x_curr, x_pre)
                result.append(res)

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
                if pool1_gem == True:
                    # res = self.gem_layers[i-1](x, x_pre)
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x, x_pre)
                else:
                    res = self.avg_pool(x, x_pre)
                result.append(res)
        return torch.stack(result, dim=2)

    def get_part_pool_sx(self, x, pool='avg', pool1_gem=False, no_overlap=True):
        result = []
        H, W = x.size(2), x.size(3)
        c_h, c_w = int(H / 2), int(W / 2)
        per_h, per_w = H / (2 * self.block), W / (2 * self.block)  # 4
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
                if pool1_gem == True:
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x_curr)
                else:
                    res = self.avg_pool(x_curr)
                result.append(res)

            else:
                if pool1_gem == True:
                    # res = self.gem_layers[i-1](x, x_pre)
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x)
                else:
                    res = self.avg_pool(x)
                result.append(res)
        return torch.stack(result, dim=2)

    def avg_pool(self, x_curr, x_pre=None):
        h, w = x_curr.size(2), x_curr.size(3)
        if x_pre == None:
            h_pre = w_pre = 0.0
        else:
            h_pre, w_pre = x_pre.size(2), x_pre.size(3)
        pix_num = h * w - h_pre * w_pre
        avg = x_curr.flatten(start_dim=2).sum(dim=2).div_(pix_num)
        return avg


    def part_classifier(self, x):
        out_p = []
        for i in range(self.block):
            o_tmp = x[:, :, i].view(x.size(0), -1)
            name = 'classifier' + str(i)
            c = getattr(self, name)
            out_p.append(c(o_tmp))

        if not self.training:
            return torch.stack(out_p, dim=2)
        else:
            return out_p


    def max_pool(self, x_curr, x_pre=None):
        max = F.adaptive_max_pool2d(x_curr, (1, 1)).squeeze(-1).squeeze(-1)
        return max


# 引入高度比的概念
class ft_net_resnet_lpn_height_adaptive(nn.Module):
    def __init__(self, class_num, droprate=0.5, decouple=False, block=4, stride=1):
        super(ft_net_resnet_lpn_height_adaptive, self).__init__()
        model_ft = models.resnet50(pretrained=True)
        # avg pooling to global pooling
        if stride == 1:
            model_ft.layer4[0].downsample[0].stride = (1, 1)
            model_ft.layer4[0].conv2.stride = (1, 1)
        self.pool = 'avg'
        self.model = model_ft
        self.decouple = decouple
        self.block = block
        self.bn = nn.BatchNorm1d(2048, affine=False)

        # Create a GeM layer for each block
        # 常规的初始化 Gem 或 Gem_new1
        for i in range(self.block):
            gem = 'gem' + str(i)
            setattr(self, gem, GeM(2048))

        for i in range(self.block):
            clas = 'classifier' + str(i)
            setattr(self, clas, ClassBlock(2048, class_num, droprate=droprate))

    def forward(self, x, s_height, d_height):
        # version 1
        # x = self.model.forward_features(x)
        # version 2
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)  # torch.Size([2, 1024, 32, 32])
        x = self.model.layer4(x)  # torch.Size([2, 2048, 32, 32])

        x = self.get_part_pool_sx_adaptive(x=x, pool1_gem=False, s_height=s_height, d_height=d_height, lamda_scale=0.75)  # ！！！需要替换这里
        x = x.view(x.size(0), x.size(1), -1)
        return x

    def get_part_pool_kx(self, x, pool='avg', pool1_gem=False, no_overlap=True):
        result = []
        H, W = x.size(2), x.size(3)
        c_h, c_w = int(H / 2), int(W / 2)
        per_h, per_w = H / (2 * self.block), W / (2 * self.block)  # 4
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
                x_pre = None
                if no_overlap and i > 1:
                    x_pre = x[:, :, (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
                            (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w)]
                    x_pad = F.pad(x_pre, (per_h, per_h, per_w, per_w), "constant", 0)
                    x_curr = x_curr - x_pad
                if pool1_gem == True:
                    # res = self.gem_layers[i-1](x_curr, x_pre)
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x_curr, x_pre)
                else:
                    res = self.avg_pool(x_curr, x_pre)
                result.append(res)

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
                if pool1_gem == True:
                    # res = self.gem_layers[i-1](x, x_pre)
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x, x_pre)
                else:
                    res = self.avg_pool(x, x_pre)
                result.append(res)
        return torch.stack(result, dim=2)


    def get_part_pool_sx(self, x, pool='avg', pool1_gem=False, no_overlap=True):
        result = []
        H, W = x.size(2), x.size(3)
        c_h, c_w = int(H / 2), int(W / 2)
        per_h, per_w = H / (2 * self.block), W / (2 * self.block)  # 4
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
                if pool1_gem == True:
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x_curr)
                else:
                    res = self.avg_pool(x_curr)
                result.append(res)

            else:
                if pool1_gem == True:
                    # res = self.gem_layers[i-1](x, x_pre)
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x)
                else:
                    res = self.avg_pool(x)
                result.append(res)
        return torch.stack(result, dim=2)


    def get_part_pool_sx_adaptive(self, x, pool1_gem=False, s_height=None, d_height=None, lamda_scale=1.0):
        if d_height == None:
            result = []
            H, W = x.size(2), x.size(3)
            c_h, c_w = int(H / 2), int(W / 2)
            per_h, per_w = H / (2 * self.block), W / (2 * self.block)  # 4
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
                    if pool1_gem == True:
                        name = 'gem' + str(i - 1)
                        gem = getattr(self, name)
                        res = gem.gem(x_curr)
                    else:
                        res = self.avg_pool(x_curr)
                    result.append(res)

                else:
                    if pool1_gem == True:
                        name = 'gem' + str(i - 1)
                        gem = getattr(self, name)
                        res = gem.gem(x)
                    else:
                        res = self.avg_pool(x)
                    result.append(res)
            out_part_features = torch.stack(result, dim=2)
        else:
            result = []
            H, W = x.size(2), x.size(3)
            c_h, c_w = int(H / 2), int(W / 2)
            per_h, per_w = H / (2 * self.block), W / (2 * self.block)  # 4
            if per_h < 1 and per_w < 1:
                new_H, new_W = H + (self.block - c_h) * 2, W + (self.block - c_w) * 2
                x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
                H, W = x.size(2), x.size(3)
                c_h, c_w = int(H / 2), int(W / 2)
                per_h, per_w = H / (2 * self.block), W / (2 * self.block)
            per_h, per_w = math.floor(per_h), math.floor(per_w)


            # lamda_height = (s_height-d_height)/s_height # 默认卫星图高度>无人机高度，所以没有加绝对值。负数则表示无人机高度>卫星图高度
            # lamda_scale, 尺度因子，用于调节分区块的扩张速率
            # lamda_height = lamda_height*lamda_scale + 1 # 1.5
            lamda_height = 0.75  # 为了方便直接固定死，小于1表示无人机高度大于卫星高度

            for i in range(self.block):
                i = i + 1
                if i < self.block:
                    if math.floor((i * per_h * lamda_height)) < H / 2:
                        # x_curr = x[:, :, (c_h - i * per_h):(c_h + i * per_h), (c_w - i * per_w):(c_w + i * per_w)]
                        x_curr = x[:,:, (c_h - math.floor(i * per_h * lamda_height)):(c_h + math.floor(i * per_h * lamda_height)),
                                 (c_w - math.floor(i * per_w * lamda_height)):(c_w + math.floor(i * per_w * lamda_height))]
                    else:
                        x_curr = x
                    if pool1_gem == True:
                        name = 'gem' + str(i - 1)
                        gem = getattr(self, name)
                        res = gem.gem(x_curr)
                    else:
                        res = self.avg_pool(x_curr)
                    result.append(res)

                else:
                    if pool1_gem == True:
                        name = 'gem' + str(i - 1)
                        gem = getattr(self, name)
                        res = gem.gem(x)
                    else:
                        res = self.avg_pool(x)
                    result.append(res)
            out_part_features = torch.stack(result, dim=2)

        return out_part_features


    def avg_pool(self, x_curr, x_pre=None):
        h, w = x_curr.size(2), x_curr.size(3)
        if x_pre == None:
            h_pre = w_pre = 0.0
        else:
            h_pre, w_pre = x_pre.size(2), x_pre.size(3)
        pix_num = h * w - h_pre * w_pre
        avg = x_curr.flatten(start_dim=2).sum(dim=2).div_(pix_num)
        return avg


    def part_classifier(self, x):
        out_p = []
        for i in range(self.block):
            o_tmp = x[:, :, i].view(x.size(0), -1)
            name = 'classifier' + str(i)
            c = getattr(self, name)
            out_p.append(c(o_tmp))

        if not self.training:
            return torch.stack(out_p, dim=2)
        else:
            return out_p


    def max_pool(self, x_curr, x_pre=None):
        max = F.adaptive_max_pool2d(x_curr, (1, 1)).squeeze(-1).squeeze(-1)
        return max


# 固定的偏移量，用于测试单个高度场景
class ft_net_resnet_lpn_scale_adaptive(nn.Module):
    def __init__(self, class_num, droprate=0.5, decouple=False, block=4, stride=1):
        super(ft_net_resnet_lpn_scale_adaptive, self).__init__()
        model_ft = models.resnet50(pretrained=True)
        # avg pooling to global pooling
        if stride == 1:
            model_ft.layer4[0].downsample[0].stride = (1, 1)
            model_ft.layer4[0].conv2.stride = (1, 1)
        self.pool = 'avg'
        self.model = model_ft
        self.decouple = decouple
        self.block = block
        self.bn = nn.BatchNorm1d(2048, affine=False)

        # Create a GeM layer for each block
        # 常规的初始化 Gem 或 Gem_new1
        for i in range(self.block):
            gem = 'gem' + str(i)
            setattr(self, gem, GeM(2048))

        for i in range(self.block):
            clas = 'classifier' + str(i)
            setattr(self, clas, ClassBlock(2048, class_num, droprate=droprate))

    def forward(self, x, d_scale):
        # version 1
        # x = self.model.forward_features(x)
        # version 2
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)  # torch.Size([2, 1024, 32, 32])
        x = self.model.layer4(x)  # torch.Size([2, 2048, 32, 32])

        # 将feature map 上采样至32n*32n
        x = torch.nn.functional.interpolate(x, scale_factor=4)   # torch.Size([2, 2048, 512, 512])
        x = self.get_part_pool_sx_adaptive(x=x, pool1_gem=False, d_scale=d_scale)  # ！！！需要替换这里
        # x = self.get_part_pool_kx(x=x)
        x = x.view(x.size(0), x.size(1), -1)
        return x

    def get_part_pool_kx(self, x, pool='avg', pool1_gem=False, no_overlap=True):
        result = []
        H, W = x.size(2), x.size(3)
        c_h, c_w = int(H / 2), int(W / 2)
        per_h, per_w = H / (2 * self.block), W / (2 * self.block)  # 4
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
                x_pre = None
                if no_overlap and i > 1:
                    x_pre = x[:, :, (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
                            (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w)]
                    x_pad = F.pad(x_pre, (per_h, per_h, per_w, per_w), "constant", 0)
                    x_curr = x_curr - x_pad
                if pool1_gem == True:
                    # res = self.gem_layers[i-1](x_curr, x_pre)
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x_curr, x_pre)
                else:
                    res = self.avg_pool(x_curr, x_pre)
                result.append(res)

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
                if pool1_gem == True:
                    # res = self.gem_layers[i-1](x, x_pre)
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x, x_pre)
                else:
                    res = self.avg_pool(x, x_pre)
                result.append(res)
        return torch.stack(result, dim=2)


    def get_part_pool_sx(self, x, pool='avg', pool1_gem=False, no_overlap=True):
        result = []
        H, W = x.size(2), x.size(3)
        c_h, c_w = int(H / 2), int(W / 2)
        per_h, per_w = H / (2 * self.block), W / (2 * self.block)  # 4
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
                if pool1_gem == True:
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x_curr)
                else:
                    res = self.avg_pool(x_curr)
                result.append(res)

            else:
                if pool1_gem == True:
                    # res = self.gem_layers[i-1](x, x_pre)
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x)
                else:
                    res = self.avg_pool(x)
                result.append(res)
        return torch.stack(result, dim=2)


    def get_part_pool_sx_adaptive(self, x, pool1_gem=False, d_scale=None):
        if d_scale == None: # 说明输入图片是Satellite
            result = []
            H, W = x.size(2), x.size(3)
            c_h, c_w = int(H / 2), int(W / 2)
            per_h, per_w = H / (2 * self.block), W / (2 * self.block)  # 4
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
                    if pool1_gem == True:
                        name = 'gem' + str(i - 1)
                        gem = getattr(self, name)
                        res = gem.gem(x_curr)
                    else:
                        res = self.avg_pool(x_curr)
                    result.append(res)

                else:
                    if pool1_gem == True:
                        name = 'gem' + str(i - 1)
                        gem = getattr(self, name)
                        res = gem.gem(x)
                    else:
                        res = self.avg_pool(x)
                    result.append(res)
            out_part_features = torch.stack(result, dim=2)
        else:
            result = []
            H, W = x.size(2), x.size(3)
            c_h, c_w = int(H / 2), int(W / 2)
            per_h, per_w = H / (2 * self.block), W / (2 * self.block)  # 4
            if per_h < 1 and per_w < 1:
                new_H, new_W = H + (self.block - c_h) * 2, W + (self.block - c_w) * 2
                x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
                H, W = x.size(2), x.size(3)
                c_h, c_w = int(H / 2), int(W / 2)
                per_h, per_w = H / (2 * self.block), W / (2 * self.block)
            per_h, per_w = math.floor(per_h), math.floor(per_w)


            # lamda_height = (s_height-d_height)/s_height # 默认卫星图高度>无人机高度，所以没有加绝对值。负数则表示无人机高度>卫星图高度
            # lamda_scale, 尺度因子，用于调节分区块的扩张速率
            # lamda_height = lamda_height*lamda_scale + 1 # 1.5
            # d_scale = 0.75  # 为了方便直接固定死，小于1表示无人机高度大于卫星高度

            # 特征图放大n倍，偏移量也同步放大n倍。
            d_scale = int(d_scale*10)
            for i in range(self.block):
                i = i + 1
                if i < self.block:
                    if math.floor((i * per_h + d_scale)) < H / 2:
                        # x_curr = x[:, :, (c_h - i * per_h):(c_h + i * per_h), (c_w - i * per_w):(c_w + i * per_w)]
                        x_curr = x[:, :, (c_h - i * per_h-d_scale):(c_h + i * per_h+d_scale), (c_w - i * per_w-d_scale):(c_w + i * per_w+d_scale)]
                    else:
                        x_curr = x
                    # print(x_curr.shape)
                    if pool1_gem == True:
                        name = 'gem' + str(i - 1)
                        gem = getattr(self, name)
                        res = gem.gem(x_curr)
                    else:
                        res = self.avg_pool(x_curr)
                    result.append(res)

                else:
                    if pool1_gem == True:
                        name = 'gem' + str(i - 1)
                        gem = getattr(self, name)
                        res = gem.gem(x)
                    else:
                        res = self.avg_pool(x)
                    result.append(res)
            out_part_features = torch.stack(result, dim=2)

        return out_part_features


    def avg_pool(self, x_curr, x_pre=None):
        h, w = x_curr.size(2), x_curr.size(3)
        if x_pre == None:
            h_pre = w_pre = 0.0
        else:
            h_pre, w_pre = x_pre.size(2), x_pre.size(3)
        pix_num = h * w - h_pre * w_pre
        avg = x_curr.flatten(start_dim=2).sum(dim=2).div_(pix_num)
        return avg


    def part_classifier(self, x):
        out_p = []
        for i in range(self.block):
            o_tmp = x[:, :, i].view(x.size(0), -1)
            name = 'classifier' + str(i)
            c = getattr(self, name)
            out_p.append(c(o_tmp))

        if not self.training:
            return torch.stack(out_p, dim=2)
        else:
            return out_p


    def max_pool(self, x_curr, x_pre=None):
        max = F.adaptive_max_pool2d(x_curr, (1, 1)).squeeze(-1).squeeze(-1)
        return max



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


class ft_net_resnet_lpn_scale_adaptive_wheatmap(nn.Module):
    def __init__(self, class_num, droprate=0.5, decouple=False, block=4, h_block=3, stride=1):
        super(ft_net_resnet_lpn_scale_adaptive_wheatmap, self).__init__()
        model_ft = models.resnet50(pretrained=True)
        # avg pooling to global pooling
        if stride == 1:
            model_ft.layer4[0].downsample[0].stride = (1, 1)
            model_ft.layer4[0].conv2.stride = (1, 1)
        self.pool = 'avg'
        self.model = model_ft
        self.decouple = decouple
        self.block = block
        self.h_block = h_block
        self.bn = nn.BatchNorm1d(2048, affine=False)


    def forward(self, x, d_scale, alpha):
        # version 1
        # x = self.model.forward_features(x)
        # version 2
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)  # torch.Size([2, 1024, 32, 32])
        x = self.model.layer4(x)  # torch.Size([2, 2048, 32, 32])

        # 将feature map 上采样至32n*32n
        x = torch.nn.functional.interpolate(x, scale_factor=4)   # torch.Size([4, 2048, 128, 128])
        x = self.get_part_pool_sx_adaptive_dyLPN(x=x, pool1_gem=False, d_scale=d_scale, alpha=alpha)  # 输出二维list-[batch,block],非tensor
        x = self.lpn_meets_heatmap_dyLPN(x) # torch.Size([4, 768, 4*2])

        # x = x.view(x.size(0), x.size(1), -1)
        return x

    def get_part_pool_kx(self, x, pool='avg', pool1_gem=False, no_overlap=True):
        result = []
        H, W = x.size(2), x.size(3)
        c_h, c_w = int(H / 2), int(W / 2)
        per_h, per_w = H / (2 * self.block), W / (2 * self.block)  # 4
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
                x_pre = None
                if no_overlap and i > 1:
                    x_pre = x[:, :, (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
                            (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w)]
                    x_pad = F.pad(x_pre, (per_h, per_h, per_w, per_w), "constant", 0)
                    x_curr = x_curr - x_pad
                if pool1_gem == True:
                    # res = self.gem_layers[i-1](x_curr, x_pre)
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x_curr, x_pre)
                else:
                    res = self.avg_pool(x_curr, x_pre)
                result.append(res)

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
                if pool1_gem == True:
                    # res = self.gem_layers[i-1](x, x_pre)
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x, x_pre)
                else:
                    res = self.avg_pool(x, x_pre)
                result.append(res)
        return torch.stack(result, dim=2)


    def get_part_pool_sx(self, x, pool='avg', pool1_gem=False, no_overlap=True):
        result = []
        H, W = x.size(2), x.size(3)
        c_h, c_w = int(H / 2), int(W / 2)
        per_h, per_w = H / (2 * self.block), W / (2 * self.block)  # 4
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
                if pool1_gem == True:
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x_curr)
                else:
                    res = self.avg_pool(x_curr)
                result.append(res)

            else:
                if pool1_gem == True:
                    # res = self.gem_layers[i-1](x, x_pre)
                    name = 'gem' + str(i - 1)
                    gem = getattr(self, name)
                    res = gem.gem(x)
                else:
                    res = self.avg_pool(x)
                result.append(res)
        return torch.stack(result, dim=2)


    def get_part_pool_sx_adaptive_dyLPN(self, x, pool1_gem=False, d_scale=None, alpha=0.0):
        x_copy = x
        if d_scale == None: # 说明输入图片是Satellite
            result_outbatch = []
            H, W = x.size(2), x.size(3)
            c_h, c_w = int(H / 2), int(W / 2)
            per_h, per_w = H / (2 * self.block), W / (2 * self.block)  # 4
            if per_h < 1 and per_w < 1:
                new_H, new_W = H + (self.block - c_h) * 2, W + (self.block - c_w) * 2
                x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
                H, W = x.size(2), x.size(3)
                c_h, c_w = int(H / 2), int(W / 2)
                per_h, per_w = H / (2 * self.block), W / (2 * self.block)
            per_h, per_w = math.floor(per_h), math.floor(per_w)

            for b in range(x.size(0)):
                result = []
                for i in range(self.block):
                    i = i + 1
                    if i < self.block:
                        x_curr = x[b:b+1, :, (c_h - i * per_h):(c_h + i * per_h), (c_w - i * per_w):(c_w + i * per_w)]
                        res = x_curr.reshape(1, x_copy.size(1), -1)  #
                        # res = self.avg_pool(x_curr)
                        result.append(res)

                    else:
                        res = x[b:b+1,:,:,:].reshape(1, x_copy.size(1), -1)  #
                        # res = self.avg_pool(res)
                        result.append(res)
                result_outbatch.append(result)

        else:
            result_outbatch =[]
            H, W = x.size(2), x.size(3)
            c_h, c_w = int(H / 2), int(W / 2)
            per_h, per_w = H / (2 * self.block), W / (2 * self.block)  # 4
            if per_h < 1 and per_w < 1:
                new_H, new_W = H + (self.block - c_h) * 2, W + (self.block - c_w) * 2
                x = nn.functional.interpolate(x, size=[new_H, new_W], mode='bilinear', align_corners=True)
                H, W = x.size(2), x.size(3)
                c_h, c_w = int(H / 2), int(W / 2)
                per_h, per_w = H / (2 * self.block), W / (2 * self.block)
            per_h, per_w = math.floor(per_h), math.floor(per_w)

            # 特征图放大n倍，偏移量也同步放大n倍。
            # 相对离散 [-3,-2,-1,0,1,2,3]*4
            # d_scale = int(d_scale * 4)

            # 相对连续[-12,+12]
            # print(x.shape) torch.Size([4, 2048, 128, 128])

            # alpha = 3.3 * 4 # max=3.3, 可以调整， 3/max_d 来确定的, 4为特征图上采样倍数
            # d_scale = int(d_scale * alpha)  # 注意：每张特征图的d_scale都不一样。

            for b in range(x.size(0)): # 一个个batch进行处理
                # max=3.3, 可以调整， 3/max_d 来确定的, 4为特征图上采样倍数
                # scale_ = (d_scale[b]) * alpha * 4  # 注意：每张特征图的d_scale都不一样。
                scale_ = (d_scale[b:b+1]) * alpha * 4  # 注意：每张特征图的d_scale都不一样。

                scale = int(scale_ * -1)
                # print('x.size:', x.size(2))
                result = []
                for i in range(self.block):
                    i = i + 1
                    if i < self.block:
                        if math.floor((i * per_h + scale)) < H / 2:
                            # x_curr = x[:, :, (c_h - i * per_h):(c_h + i * per_h), (c_w - i * per_w):(c_w + i * per_w)]
                            x_curr = x[b:b+1, :, (c_h - i * per_h - scale):(c_h + i * per_h + scale), (c_w - i * per_w - scale):(c_w + i * per_w + scale)]
                        else:
                            x_curr = x[b:b+1, :, :, :]

                        res = x_curr.reshape(1, x_copy.size(1), -1)  # e.g. torch.size([4,2048,32*32])\([4,2048,64*64])
                        # res = self.avg_pool(x_curr)
                        result.append(res)

                    else:
                        res = x[b:b+1, :, :, :].reshape(1, x_copy.size(1), -1)  #
                        # res = self.avg_pool(x)
                        result.append(res)
                result_outbatch.append(result)
        return result_outbatch


    # sx分区保持不变，只修改heatmap的方法
    def lpn_meets_heatmap(self, parts_list):
        final_out = []
        for i in range(self.block):
            part = parts_list[i] # eg. torch.Size([2, 2048, 64])
            # 修改part的维度：N, C, HW--> N ,HW, C (和vit保持一致)
            part = part.permute(0,2,1)

            # 加载coordinate_map
            # name = 'CM' + str(i)
            # coordinate_map = getattr(self, name)

            # 在forward中创建CM，速度会慢
            # scale = (i+1)/(self.block)
            CM_size = math.sqrt(part.size(1))
            coordinate_map = coordinate_map_for_heatmap(int(CM_size)).cuda()
            # coordinate_map = coordinate_map_for_heatmap_manhanttan(int(CM_size)).cuda()
            # coordinate_map = coordinate_map_for_heatmap_chebyshev(int(CM_size)).cuda()

            # 替换不同的heatmap算法
            # out_part = self.get_heartmap_pool(part_features=part)
            out_part = self.get_heartmap_pool_method2_b2_all(part_features=part, coordinate_map=coordinate_map)
            final_out.append(out_part)

        results = torch.cat(final_out, dim=2) # torch.Size([4, 768, 4*3])
        return results


    def lpn_meets_heatmap_dyLPN(self, parts_list): # 输入是二维list-batch-block
        final_out_batch = []
        for b in range(len(parts_list)): # 每张特征图依次处理
            final_out = []
            # each_batch_part = []
            for i in range(self.block):
                part = parts_list[b][i] # 第b个特征图的第i个part
                # 修改part的维度：N, C, HW--> N ,HW, C (和vit保持一致)
                part = part.permute(0,2,1)

                # 在forward中创建CM，速度会慢
                # scale = (i+1)/(self.block)
                CM_size = math.sqrt(part.size(1))
                # coordinate_map = coordinate_map_for_heatmap(int(CM_size)).cuda()
                # coordinate_map = coordinate_map_for_heatmap_manhanttan(int(CM_size)).cuda()
                coordinate_map = coordinate_map_for_heatmap_chebyshev(int(CM_size)).cuda()

                # 替换不同的heatmap算法
                # out_part = self.get_heartmap_pool(part_features=part)
                out_part = self.get_heartmap_pool_method2_b2_all(part_features=part, coordinate_map=coordinate_map, part_number=i) # torch.Size([1, 2048, 2])
                final_out.append(out_part)

            results_inbatch = torch.cat(final_out, dim=2) # torch.Size([1, 768, 4*2])
            final_out_batch.append(results_inbatch)
        results = torch.cat(final_out_batch, dim=0)  # torch.Size([4, 768, 4*2])
        return results


    def lpn_meets_heatmap_dynamicCM_v0(self, parts_list):
        final_out = []
        for i in range(self.block):
            part = parts_list[i] # eg. torch.Size([2, 2048, 64])
            # 修改part的维度：N, C, HW--> N ,HW, C (和vit保持一致)
            part = part.permute(0,2,1)

            # 加载coordinate_map
            # name = 'CM' + str(i)
            # coordinate_map = getattr(self, name)

            # 在forward中创建CM，速度会慢
            scale = (i+1)/(self.block)
            CM_size = math.sqrt(part.size(1))
            coordinate_map = coordinate_map_for_heatmap(int(CM_size)*scale)

            # 替换不同的heatmap算法
            # out_part = self.get_heartmap_pool(part_features=part)
            out_part = self.get_heartmap_pool_method2_b2_all(part_features=part, coordinate_map=coordinate_map)
            final_out.append(out_part)

        results = torch.cat(final_out, dim=2) # torch.Size([4, 768, 4*2])
        return results


    def lpn_meets_heatmap_dynamicCM_v1(self, parts_list, d_scale):
        final_out = []
        for i in range(self.block):
            part = parts_list[i] # eg. torch.Size([2, 2048, 64])
            # 修改part的维度：N, C, HW--> N ,HW, C (和vit保持一致)
            part = part.permute(0,2,1)
            # 在forward中创建CM，速度会慢
            CM_size = math.sqrt(part.size(1)) # 根据特征图计算的，但是想要卫星的CM与无人机保持一致。
            # print('orig CM_size', CM_size)
            if i+1<self.block:
                if d_scale!=None:
                    d_scale_x = int(d_scale*4) # 这个和feature map上采样的倍数有关
                    CM_size = CM_size-d_scale_x*2 # CM与Drone一致
                    # print('target CM_size', CM_size)
                    coordinate_map = coordinate_map_for_heatmap(int(CM_size)).cuda()
                    if d_scale>=0:
                        coordinate_map = torch.nn.functional.pad(coordinate_map, (d_scale_x,d_scale_x,d_scale_x,d_scale_x))
                        # print('d>=0', coordinate_map.shape)
                    else:
                        coordinate_map = coordinate_map[int(abs(d_scale_x)):int(CM_size-abs(d_scale_x)),int(abs(d_scale_x)):int(CM_size-abs(d_scale_x))]
                        # print('d<0', coordinate_map.shape)
                else:
                    coordinate_map = coordinate_map_for_heatmap(int(CM_size)).cuda()
                    # print('d==None', coordinate_map.shape)
            else:
                coordinate_map = coordinate_map_for_heatmap(int(CM_size)).cuda()
                # print('max part keep size', coordinate_map.shape)

            # 替换不同的heatmap算法
            # out_part = self.get_heartmap_pool(part_features=part)
            out_part = self.get_heartmap_pool_method2_b2_all(part_features=part, coordinate_map=coordinate_map)
            final_out.append(out_part)

        results = torch.cat(final_out, dim=2) # torch.Size([4, 768, 4*2])
        return results


    def lpn_meets_heatmap_dynamicCMC_v1(self, parts_list, d_scale):
        final_out = []
        for i in range(self.block):
            part = parts_list[i] # eg. torch.Size([2, 2048, 64])
            # 修改part的维度：N, C, HW--> N ,HW, C (和vit保持一致)
            part = part.permute(0,2,1)
            # 在forward中创建CM，速度会慢
            CM_size = math.sqrt(part.size(1)) # 根据特征图计算的，但是想要卫星的CM与无人机保持一致。
            # print('orig CM_size', CM_size)
            if i+1<self.block:
                if d_scale!=None:
                    d_scale_x = int(d_scale*4) # 这个和feature map上采样的倍数有关
                    CM_size = CM_size-d_scale_x*2 # CM与Drone一致
                    # print('target CM_size', CM_size)
                    coordinate_map = coordinate_map_for_heatmap_chebyshev(int(CM_size)).cuda()
                    if d_scale>=0:
                        coordinate_map = torch.nn.functional.pad(coordinate_map, (d_scale_x,d_scale_x,d_scale_x,d_scale_x))
                        # print('d>=0', coordinate_map.shape)
                    else:
                        coordinate_map = coordinate_map[int(abs(d_scale_x)):int(CM_size-abs(d_scale_x)),int(abs(d_scale_x)):int(CM_size-abs(d_scale_x))]
                        # print('d<0', coordinate_map.shape)
                else:
                    coordinate_map = coordinate_map_for_heatmap_chebyshev(int(CM_size)).cuda()
                    # print('d==None', coordinate_map.shape)
            else:
                coordinate_map = coordinate_map_for_heatmap_chebyshev(int(CM_size)).cuda()
                # print('max part keep size', coordinate_map.shape)

            # 替换不同的heatmap算法
            # out_part = self.get_heartmap_pool(part_features=part)
            out_part = self.get_heartmap_pool_method2_b2_all(part_features=part, coordinate_map=coordinate_map)
            final_out.append(out_part)

        results = torch.cat(final_out, dim=2) # torch.Size([4, 768, 4*2])
        return results


    def lpn_meets_heatmap_dynamicCM_v2(self, parts_list, d_scale):
        final_out = []
        for i in range(self.block):
            part = parts_list[i] # eg. torch.Size([2, 2048, 64])
            # 修改part的维度：N, C, HW--> N ,HW, C (和vit保持一致)
            part = part.permute(0,2,1)
            # 在forward中创建CM，速度会慢
            CM_size = math.sqrt(part.size(1)) # 根据特征图计算的，但是想要卫星的CM与无人机保持一致。
            # print('orig CM_size', CM_size)
            if i+1<self.block:
                if d_scale!=None:
                    d_scale_x = int(d_scale*4) # 这个和feature map上采样的倍数有关
                    CM_size = CM_size-d_scale_x*2 # CM与Drone一致
                    # print('target CM_size', CM_size)
                    coordinate_map = coordinate_map_for_heatmap(int(CM_size)).cuda()
                    if d_scale>=0:
                        coordinate_map = torch.nn.functional.pad(coordinate_map, (d_scale_x,d_scale_x,d_scale_x,d_scale_x))
                        # print('d>=0', coordinate_map.shape)
                    else:
                        coordinate_map = coordinate_map[int(abs(d_scale_x)):int(CM_size-abs(d_scale_x)),int(abs(d_scale_x)):int(CM_size-abs(d_scale_x))]
                        # print('d<0', coordinate_map.shape)
                else:
                    coordinate_map = coordinate_map_for_heatmap(int(CM_size)).cuda()
                    # print('d==None', coordinate_map.shape)
            else:
                coordinate_map = coordinate_map_for_heatmap(int(CM_size)).cuda()
                # print('max part keep size', coordinate_map.shape)

            # 替换不同的heatmap算法
            # out_part = self.get_heartmap_pool(part_features=part)
            out_part = self.get_heartmap_pool_method2_b2_all(part_features=part, coordinate_map=coordinate_map)
            final_out.append(out_part)

        results = torch.cat(final_out, dim=2) # torch.Size([4, 768, 4*2])
        return results

    # 传统的FSRA热力图
    def get_heartmap_pool(self, part_features):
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

        part_features1 = torch.cat(list1, dim=0)  # Salient
        part_features2 = torch.cat(list2, dim=0)  # background

        part_featuers_ = [part_features1, part_features2]
        part_featuers_ = torch.stack(part_featuers_, dim=2) # torch.Size([2, 768, 2])

        return part_featuers_

    # 按照像素值大小进行二分类、加入固定的空间坐标信息，引入了global信息，也就是1个block分成3部分
    def get_heartmap_pool_method2_b2_all(self,part_features,coordinate_map, part_number=0):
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

        # 保留原始特征,用GeM处理全局特征
        # print(part_features.shape) # 1, HW, C
        part_features0 = torch.mean(part_features, dim=1)  # torch.Size([2, 768])


        #
        # H = int(math.sqrt(part_features.size(1)))
        # part_features = part_features.reshape(part_features.size(0), H, H, part_features.size(-1)).permute(0,3,1,2)
        # name = 'gem' + str(part_number)
        # gem = getattr(self, name)
        # part_features0 = gem.gem(part_features) # torch.Size([1, 2048])
        # print('part_features:', part_features0.shape)
        # exit(0)

        # heatmap 特征
        part_features1 = torch.cat(list1, dim=0) # torch.Size([2, 768])
        part_features2 = torch.cat(list2, dim=0) # torch.Size([2, 768])

        part_featuers_ = [part_features0, part_features1, part_features2]
        part_featuers_ = torch.stack(part_featuers_, dim=2)  # torch.Size([1, 768,3])
        return part_featuers_


    def get_heartmap_pool_method2_b2_allwS(self,part_features,coordinate_map):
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

        # heatmap 特征
        part_features1 = torch.cat(list1, dim=0) # torch.Size([2, 768]) Salient
        part_features2 = torch.cat(list2, dim=0) # torch.Size([2, 768]) Background

        part_featuers_ = [part_features0, part_features1]
        part_featuers_ = torch.stack(part_featuers_, dim=2)
        return part_featuers_


    def get_heartmap_pool_method2_b2_allwB(self,part_features,coordinate_map):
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

        # heatmap 特征
        part_features1 = torch.cat(list1, dim=0) # torch.Size([2, 768]) Salient
        part_features2 = torch.cat(list2, dim=0) # torch.Size([2, 768]) Background

        part_featuers_ = [part_features0, part_features2]
        part_featuers_ = torch.stack(part_featuers_, dim=2)
        return part_featuers_


    def avg_pool(self, x_curr, x_pre=None):
        h, w = x_curr.size(2), x_curr.size(3)
        if x_pre == None:
            h_pre = w_pre = 0.0
        else:
            h_pre, w_pre = x_pre.size(2), x_pre.size(3)
        pix_num = h * w - h_pre * w_pre
        avg = x_curr.flatten(start_dim=2).sum(dim=2).div_(pix_num)
        return avg


'''原始two view net'''
# class two_view_net(nn.Module):
#     def __init__(self, class_num, droprate, stride=1, pool='avg', share_weight=False, LPN=False,
#                  block=4, decouple=False, swin=False, resnet=False):
#         super(two_view_net, self).__init__()
#         self.resnet = resnet
#         self.LPN = LPN
#         self.block = block
#         self.decouple = decouple
#         self.pool = pool
#         self.sqr = True  # if the satellite image is square ring partition and the ground image is row partition, self.sqr is True. Otherwise it is False.
#         if swin:
#             # swin_v2-based_model
#             if LPN:
#                 self.model_1 = ft_net_swin_v2_lpn(class_num, droprate, decouple=decouple, block=block)
#             else:
#                 self.model_1 = ft_net_swin_v2(class_num, droprate, decouple=decouple)
#         elif resnet:
#             # resnet50-based_model
#             if LPN:
#                 print('LPN')
#                 self.model_1 = ft_net_resnet_lpn(class_num, droprate, decouple=decouple, block=block)
#             else:
#                 print('Orig')
#                 self.model_1 = ft_net_resnet(class_num, droprate)
#         else:
#             # resnet50 LPN cvusa/cvact
#             if LPN:
#                 self.model_1 = ft_net_cvusa_LPN_R(class_num, stride=stride, pool=pool, block=block)
#                 self.block = self.model_1.block
#             else:
#                 self.model_1 = ft_net(class_num, stride=stride, pool=pool)
#                 self.model_1.classifier = nn.Sequential()
#         # 判断是否使用共享权重
#         if share_weight:
#             print('share weight')
#             self.model_2 = self.model_1
#         else:
#             if swin:
#                 if LPN:
#                     self.model_2 = ft_net_swin_v2_lpn(class_num, droprate, decouple=decouple, block=block)
#                 else:
#                     self.model_2 = ft_net_swin_v2(class_num, droprate)
#             elif resnet:
#                 # resnet50-based_model
#                 if LPN:
#                     print('LPN-2')
#                     self.model_2 = ft_net_resnet_lpn(class_num, droprate, decouple=decouple, block=block)
#                 else:
#                     print('Orig-2')
#                     self.model_2 = ft_net_resnet(class_num, droprate)
#             else:
#                 if LPN:
#                     self.model_2 = ft_net_cvusa_LPN(class_num, stride=stride, pool=pool, block=block, row=self.sqr)
#                 else:
#                     self.model_2 = ft_net(class_num, stride=stride, pool=pool)
#                     self.model_2.classifier = nn.Sequential()
#
#         if LPN or self.pool == 'lpn':
#             if swin or resnet:
#                 for i in range(self.block):
#                     name = 'classifier' + str(i)
#                     setattr(self, name, ClassBlock(2048, class_num, droprate))
#             else:
#                 if pool == 'avg+max':
#                     for i in range(self.block):
#                         name = 'classifier' + str(i)
#                         setattr(self, name, ClassBlock(4096, class_num, droprate))
#                 else:
#                     for i in range(self.block):
#                         name = 'classifier' + str(i)
#                         setattr(self, name, ClassBlock(2048, class_num, droprate))
#         else:
#             self.classifier = ClassBlock(2048, class_num, droprate)
#             if pool == 'avg+max':
#                 self.classifier = ClassBlock(4096, class_num, droprate)
#             if swin:
#                 self.classifier = ClassBlock(1024, class_num, droprate)
#
#     def forward(self, x1, x2):
#         if self.LPN or self.pool == 'lpn':
#             if x1 is None:
#                 y1 = None
#             else:
#                 x1 = self.model_1(x1)  # torch.Size([2, 2048, 4])
#                 if self.decouple:
#                     y1 = self.part_classifier(x1[0])
#                 else:
#                     y1 = self.part_classifier(x1) # torch.Size([2, 701, 4])
#
#             if x2 is None:
#                 y2 = None
#             else:
#                 x2 = self.model_2(x2)
#                 if self.decouple:
#                     y2 = self.part_classifier(x2[0])
#                 else:
#                     y2 = self.part_classifier(x2)
#
#         else:
#             if x1 is None:
#                 y1 = None
#             else:
#                 x1 = self.model_1(x1)
#                 if self.decouple:
#                     y1 = self.classifier(x1[0])
#                 else:
#                     y1 = self.classifier(x1)
#
#             if x2 is None:
#                 y2 = None
#             else:
#                 x2 = self.model_2(x2)
#                 if self.decouple:
#                     y2 = self.classifier(x2[0])
#                 else:
#                     y2 = self.classifier(x2)
#         if self.decouple:
#             return [y1, x1[1]], [y2, x2[1]]
#         return y1, y2
#
#     def part_classifier(self, x):
#         part = {}
#         predict = {}
#         for i in range(self.block):
#             # part[i] = torch.squeeze(x[:,:,i])
#             part[i] = x[:, :, i].view(x.size(0), -1)
#             name = 'classifier' + str(i)
#             c = getattr(self, name)
#             predict[i] = c(part[i])
#         y = []
#         for i in range(self.block):
#             y.append(predict[i])
#         if not self.training:
#             return torch.stack(y, dim=2)
#         return y


'''在训练阶段引入scale'''
# class two_view_net(nn.Module):
#     def __init__(self, class_num, droprate, stride=1, pool='avg', share_weight=False, LPN=False,
#                  block=4, decouple=False, swin=False, resnet=False):
#         super(two_view_net, self).__init__()
#         self.resnet = resnet
#         self.LPN = LPN
#         self.block = block
#         self.decouple = decouple
#         self.pool = pool
#         self.sqr = True  # if the satellite image is square ring partition and the ground image is row partition, self.sqr is True. Otherwise it is False.
#         if swin:
#             # swin_v2-based_model
#             if LPN:
#                 self.model_1 = ft_net_swin_v2_lpn(class_num, droprate, decouple=decouple, block=block)
#             else:
#                 self.model_1 = ft_net_swin_v2(class_num, droprate, decouple=decouple)
#         elif resnet:
#             # resnet50-based_model
#             if LPN:
#                 print('LPN')
#                 self.model_1 = ft_net_resnet_lpn(class_num, droprate, decouple=decouple, block=block)
#             else:
#                 print('Orig')
#                 self.model_1 = ft_net_resnet(class_num, droprate)
#         else:
#             # resnet50 LPN cvusa/cvact
#             if LPN:
#                 self.model_1 = ft_net_cvusa_LPN_R(class_num, stride=stride, pool=pool, block=block)
#                 self.block = self.model_1.block
#             else:
#                 self.model_1 = ft_net(class_num, stride=stride, pool=pool)
#                 self.model_1.classifier = nn.Sequential()
#         # 判断是否使用共享权重
#         if share_weight:
#             print('share weight')
#             self.model_2 = self.model_1
#         else:
#             if swin:
#                 if LPN:
#                     self.model_2 = ft_net_swin_v2_lpn(class_num, droprate, decouple=decouple, block=block)
#                 else:
#                     self.model_2 = ft_net_swin_v2(class_num, droprate)
#             elif resnet:
#                 # resnet50-based_model
#                 if LPN:
#                     print('LPN-2')
#                     self.model_2 = ft_net_resnet_lpn(class_num, droprate, decouple=decouple, block=block)
#                 else:
#                     print('Orig-2')
#                     self.model_2 = ft_net_resnet(class_num, droprate)
#             else:
#                 if LPN:
#                     self.model_2 = ft_net_cvusa_LPN(class_num, stride=stride, pool=pool, block=block, row=self.sqr)
#                 else:
#                     self.model_2 = ft_net(class_num, stride=stride, pool=pool)
#                     self.model_2.classifier = nn.Sequential()
#
#         if LPN or self.pool == 'lpn':
#             if swin or resnet:
#                 for i in range(self.block):
#                     name = 'classifier' + str(i)
#                     setattr(self, name, ClassBlock(2048, class_num, droprate))
#             else:
#                 if pool == 'avg+max':
#                     for i in range(self.block):
#                         name = 'classifier' + str(i)
#                         setattr(self, name, ClassBlock(4096, class_num, droprate))
#                 else:
#                     for i in range(self.block):
#                         name = 'classifier' + str(i)
#                         setattr(self, name, ClassBlock(2048, class_num, droprate))
#         else:
#             self.classifier = ClassBlock(2048, class_num, droprate)
#             if pool == 'avg+max':
#                 self.classifier = ClassBlock(4096, class_num, droprate)
#             if swin:
#                 self.classifier = ClassBlock(1024, class_num, droprate)
#
#     def forward(self, x1, x2):
#         if self.LPN or self.pool == 'lpn':
#             if x1 is None:
#                 y1 = None
#             else:
#                 x1 = self.model_1(x1, s_height=300, d_height=None)  # torch.Size([2, 2048, 4])
#                 if self.decouple:
#                     y1 = self.part_classifier(x1[0])
#                 else:
#                     y1 = self.part_classifier(x1)
#
#             if x2 is None:
#                 y2 = None
#             else:
#                 x2 = self.model_2(x2, s_height=300, d_height=400)
#                 if self.decouple:
#                     y2 = self.part_classifier(x2[0])
#                 else:
#                     y2 = self.part_classifier(x2)
#
#         else:
#             if x1 is None:
#                 y1 = None
#             else:
#                 x1 = self.model_1(x1)
#                 if self.decouple:
#                     y1 = self.classifier(x1[0])
#                 else:
#                     y1 = self.classifier(x1)
#
#             if x2 is None:
#                 y2 = None
#             else:
#                 x2 = self.model_2(x2)
#                 if self.decouple:
#                     y2 = self.classifier(x2[0])
#                 else:
#                     y2 = self.classifier(x2)
#         if self.decouple:
#             return [y1, x1[1]], [y2, x2[1]]
#         return y1, y2
#
#     def part_classifier(self, x):
#         part = {}
#         predict = {}
#         for i in range(self.block):
#             # part[i] = torch.squeeze(x[:,:,i])
#             part[i] = x[:, :, i].view(x.size(0), -1)
#             name = 'classifier' + str(i)
#             c = getattr(self, name)
#             predict[i] = c(part[i])
#         y = []
#         for i in range(self.block):
#             y.append(predict[i])
#         if not self.training:
#             return torch.stack(y, dim=2)
#         return y


'''在测试阶段引入scale'''
class two_view_net(nn.Module):
    def __init__(self, class_num, droprate, stride=1, pool='avg', share_weight=False, LPN=False,
                 block=4,h_block=3, decouple=False, swin=False, resnet=False):
        super(two_view_net, self).__init__()
        self.resnet = resnet
        self.LPN = LPN
        self.block = block
        self.h_block = h_block
        self.decouple = decouple
        self.pool = pool
        self.sqr = True  # if the satellite image is square ring partition and the ground image is row partition, self.sqr is True. Otherwise it is False.
        if swin:
            # swin_v2-based_model
            if LPN:
                self.model_1 = ft_net_swin_v2_lpn(class_num, droprate, decouple=decouple, block=block)
            else:
                self.model_1 = ft_net_swin_v2(class_num, droprate, decouple=decouple)
        elif resnet:
            # resnet50-based_model
            if LPN:
                print('LPN')
                self.model_1 = ft_net_resnet_lpn_scale_adaptive_wheatmap(class_num, droprate, decouple=decouple, block=block)
            else:
                print('Orig')
                self.model_1 = ft_net_resnet(class_num, droprate)
        else:
            # resnet50 LPN cvusa/cvact
            if LPN:
                self.model_1 = ft_net_cvusa_LPN_R(class_num, stride=stride, pool=pool, block=block)
                self.block = self.model_1.block
            else:
                self.model_1 = ft_net(class_num, stride=stride, pool=pool)
                self.model_1.classifier = nn.Sequential()
        # 判断是否使用共享权重
        if share_weight:
            print('share weight')
            self.model_2 = self.model_1
        else:
            if swin:
                if LPN:
                    self.model_2 = ft_net_swin_v2_lpn(class_num, droprate, decouple=decouple, block=block)
                else:
                    self.model_2 = ft_net_swin_v2(class_num, droprate)
            elif resnet:
                # resnet50-based_model
                if LPN:
                    print('LPN-2')
                    self.model_2 = ft_net_resnet_lpn_scale_adaptive(class_num, droprate, decouple=decouple, block=block)
                else:
                    print('Orig-2')
                    self.model_2 = ft_net_resnet(class_num, droprate)
            else:
                if LPN:
                    self.model_2 = ft_net_cvusa_LPN(class_num, stride=stride, pool=pool, block=block, row=self.sqr)
                else:
                    self.model_2 = ft_net(class_num, stride=stride, pool=pool)
                    self.model_2.classifier = nn.Sequential()

        if LPN or self.pool == 'lpn':
            if swin or resnet:
                for i in range(self.block*self.h_block):
                    name = 'classifier' + str(i)
                    setattr(self, name, ClassBlock(2048, class_num, droprate))
            else:
                if pool == 'avg+max':
                    for i in range(self.block*self.h_block):
                        name = 'classifier' + str(i)
                        setattr(self, name, ClassBlock(4096, class_num, droprate))
                else:
                    for i in range(self.block*self.h_block):
                        name = 'classifier' + str(i)
                        setattr(self, name, ClassBlock(2048, class_num, droprate))
        else:
            self.classifier = ClassBlock(2048, class_num, droprate)
            if pool == 'avg+max':
                self.classifier = ClassBlock(4096, class_num, droprate)
            if swin:
                self.classifier = ClassBlock(1024, class_num, droprate)

    def forward(self, x1, x2, d_scale=0.0, alpha=0.0):
        if self.LPN or self.pool == 'lpn':
            if x1 is None:
                y1 = None
            else:
                x1 = self.model_1(x1, d_scale=None, alpha=alpha)  # torch.Size([2, 2048, 4]) # 卫星分支不需要d_scale
                if self.decouple:
                    y1 = self.part_classifier(x1[0])
                else:
                    y1 = self.part_classifier(x1)

            if x2 is None:
                y2 = None
            else:
                x2 = self.model_2(x2, d_scale=d_scale, alpha=alpha) # 无人机分支需要调整， 也就是在做D-S时候，要确保 x2输入的是无人机图片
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
        for i in range(self.block*self.h_block):
            # part[i] = torch.squeeze(x[:,:,i])  # torch.Size([4, 768, 4*2])
            part[i] = x[:, :, i].view(x.size(0), -1)
            name = 'classifier' + str(i)
            c = getattr(self, name)
            predict[i] = c(part[i])
        y = []
        for i in range(self.block*self.h_block):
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

    # print(net)

    input = Variable(torch.FloatTensor(4, 3, 512, 512))
    output1, output2 = net(input, input, d_scale=[0.1,-0.1,0.2,-0.2], alpha=3.0)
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
