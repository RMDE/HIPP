import random

from tqdm import tqdm
import numpy as np
from PIL import Image
from math import log, sqrt, pi
from torch.nn import functional as F
import os
import argparse
import shutil
import cv2
import torch
import math
from torch import nn, optim
from torch.autograd import Variable, grad
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils
import pytorch_ssim
import time
from model import Glow
from Encode import Encode
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
parser = argparse.ArgumentParser(description="Glow trainer")
parser.add_argument("--batch", default=9, type=int, help="batch size")
parser.add_argument("--iter", default=2000000, type=int, help="maximum iterations")
parser.add_argument(
    "--n_flow", default=32, type=int, help="number of flows in each block"
)
parser.add_argument("--n_block", default=4, type=int, help="number of blocks")
parser.add_argument(
    "--no_lu",
    action="store_true",
    help="use plain convolution instead of LU decomposed version",
)
parser.add_argument(
    "--affine", action="store_true", help="use affine coupling instead of additive"
)
parser.add_argument("--n_bits", default=8, type=int, help="number of bits")
parser.add_argument("--lr", default=1e-6, type=float, help="learning rate")
parser.add_argument("--img_size", default=128, type=int, help="image size")
parser.add_argument("--temp", default=0.7, type=float, help="temperature of sampling")
parser.add_argument("--n_sample", default=4, type=int, help="number of samples")
parser.add_argument("--block", default=8, type=int, help="width of the thumbnail block")
parser.add_argument("--path", metavar="PATH",default="../../../../dataset/celeba/128", type=str, help="Path to image directory") # 参数path/PATH
ssim_loss = pytorch_ssim.SSIM()
def sample_data(path, batch_size, image_size): # 采样
    transform = transforms.Compose( # 遍历进行多步图像变换
        [
            transforms.Resize(image_size), # 将短边缩放成size大小，长边按比例缩放
            # transforms.Resize((image_size, image_size)),
            transforms.CenterCrop(image_size), # 从图片中心开始沿两边裁剪，裁剪后的图片大小为（size*size）
            transforms.RandomHorizontalFlip(), # 随机水平翻转
            transforms.ToTensor(), # 将原始的PILImage格式或者numpy.array格式的数据格式化为可被pytorch快速处理的张量类型(C*H*W)在[0.0, 1.0]
        ]
    )
    dataset = datasets.ImageFolder(path, transform=transform)  # 获取路径下的PIL图像
    loader = DataLoader(dataset, shuffle=False, batch_size=batch_size,
                        num_workers=4)  # 所有的训练样本统称epoch，shuffle记录epoch是否为乱序，
    # batch_size即批大小，有多少次迭代，new_work数据读取进程个数
    loader = iter(loader)  # 生成迭代器
    while True:
        try:
            yield next(loader) # 第一次调用该函数时会执行上面部分，之后的每次调用只会直接返回迭代器中下一张图像样本

        except StopIteration:
            loader = DataLoader(
                dataset, shuffle=True, batch_size=batch_size, num_workers=4
            ) # 当迭代结束后再次重新开始
            loader = iter(loader)
            yield next(loader)

def calc_z_shapes(n_channel, input_size, n_flow, n_block): # reshape后的图像具体size
    z_shapes = []

    for i in range(n_block - 1):
        input_size //= 2
        n_channel *= 2

        z_shapes.append((n_channel, input_size, input_size))

    input_size //= 2
    z_shapes.append((n_channel * 4, input_size, input_size))

    return z_shapes
def Thumbnail(img,block=8):
    if block==1:
        return img
    n,c,w,h= img.shape
    Trans = transforms.Resize([int(w/block),int(h/block)])
    img = Trans(img)
    # print(img.shape)
    img = img.unsqueeze(-1).unsqueeze(-1).expand( n, c, int(w/block), int(h/block), block, block)
    img = img.transpose(4, 3).reshape(n,c,w,h)
    return img
def Generator(args,n,Gmodel,Encoder,sum):
    dataset = iter(sample_data(args.path, n, args.img_size))
    ToTensor = transforms.ToTensor()
    with tqdm(range(int(sum/n)),ncols=150) as pbar:
        for i in pbar:
            img,_ = next(dataset)
            n_bins = 2.0 ** 8
            img = img.to(device)
            img = img * 255
            _, c, w, h = img.shape
            if args.n_bits < 8:
                img = torch.floor(img / 2 ** (8 - args.n_bits))

            img = img / n_bins - 0.5
            if n == 1:
                utils.save_image(
                    img.cpu().data,
                    f"experiment/ext/n=1/x1_{str(i + 1).zfill(3)}.png",
                    normalize=True,
                    nrow=10,
                    value_range=(-0.5, 0.5),
                )
                utils.save_image(
                    Thumbnail(img, args.block).cpu().data,
                    f"experiment/ext/n=1/x1_th_{str(i + 1).zfill(3)}.png",
                    normalize=True,
                    nrow=10,
                    value_range=(-0.5, 0.5),
                )
                _, _, z_1 = Gmodel(img)
                # del img
                z_cot, z_th = Encoder(z_1)  # z_th,z_cot = th_encoder(z_sample)
                r = []
                r_shapes = calc_z_shapes(3, args.img_size, args.n_flow, args.n_block)
                for x in r_shapes:
                    x_new = torch.randn(n, *x) * args.temp
                    x_new = x_new.to(device)
                    r.append(x_new.to(device))
                r_cot, r_th = Encoder(r)  # x_th,x_cot = th_encoder(x_sample)
                z1 = []
                z2 = []
                for j in range(len(z_th)):
                    z1.append(z_th[j] + r_cot[j])
                    z2.append(r_th[j] + z_cot[j])
                res1 = model_single.reverse(z1)
                res2 = model_single.reverse(z2)

                utils.save_image(
                    res1.cpu().data,
                    f"experiment/ext/n=1/y1_{str(i + 1).zfill(3)}.png",
                    normalize=True,
                    nrow=10,
                    value_range=(-0.5, 0.5),
                )
                utils.save_image(
                    res2.cpu().data,
                    f"experiment/ext/n=1/y2_{str(i + 1).zfill(3)}.png",
                    normalize=True,
                    nrow=10,
                    value_range=(-0.5, 0.5),
                )
                utils.save_image(
                    Thumbnail(res1, args.block).cpu().data,
                    f"experiment/ext/n=1/y1_th_{str(i + 1).zfill(3)}.png",
                    normalize=True,
                    nrow=10,
                    value_range=(-0.5, 0.5),
                )
                _, z1_th = Encoder(z1)
                z1_cot, _ = Encoder(z2)  # x_th,x_cot = th_encoder(x_sample)
                z1 = []
                for j in range(len(z_th)):
                    z1.append(z1_th[j] + z1_cot[j])
                ori = model_single.reverse(z1)
                utils.save_image(
                    ori.cpu().data,
                    f"experiment/ext/n=1/o1_{str(i + 1).zfill(3)}.png",
                    normalize=True,
                    nrow=10,
                    value_range=(-0.5, 0.5),
                )
                print(ssim_loss(img,ori).item())

                z1 = []
                for j in range(len(z_th)):
                    z1.append(z1_th[j] + z_cot[j])
                ori = model_single.reverse(z1)
                utils.save_image(
                    ori.cpu().data,
                    f"experiment/ext/n=1/e1_{str(i + 1).zfill(3)}.png",
                    normalize=True,
                    nrow=10,
                    value_range=(-0.5, 0.5),
                )
                print(ssim_loss(img, ori).item())

            else:
                for k in range(n):
                    utils.save_image(
                        (img[k].unsqueeze(0).expand(1,c,w,h)).cpu().data,
                        f"experiment/ext/n={str(n)}/x{i+1}_{str(i*n+k + 1).zfill(3)}.png",
                        normalize=True,
                        nrow=10,
                        value_range=(-0.5, 0.5),
                    )
                    utils.save_image(
                        Thumbnail(img[k].unsqueeze(0).expand(1,c,w,h), args.block).cpu().data,
                        f"experiment/ext/n={str(n)}/x{i+1}_th_{str(i*n+k + 1).zfill(3)}.png",
                        normalize=True,
                        nrow=10,
                        value_range=(-0.5, 0.5),
                    )
                _,_,z = Gmodel(img)
                _, c, w, h = img.shape
                _, _, z1 = Gmodel(img)

                del img
                z_cot, z_th = Encoder(z1)
                l = list(range(1, n))
                l.append(0)
                # print(l)
                # l = random.sample(l, len(l))
                z1 = []
                for j in range(len(z_th)):
                    temp = z_cot[j]
                    z1_cot = temp.clone()
                    for k in range(len(l)):
                        z1_cot[k] = temp[l[k]]
                        # print(torch.sum(torch.abs(z1_cot[k]-temp[k])))
                        # print(z1_cot[k].shape,z1_cot.shape)
                    z1.append(z_th[j] + z1_cot)
                del z_cot,z_th,z1_cot,temp
                res1 = model_single.reverse(z1)
                for k in range(n):
                    utils.save_image(
                        (res1[k].unsqueeze(0).expand(1, c, w, h)).cpu().data,
                        f"experiment/ext/n={str(n)}/y{i+1}_{str(i * n + k + 1).zfill(3)}.png",
                        normalize=True,
                        nrow=10,
                        value_range=(-0.5, 0.5),
                    )
                    utils.save_image(
                        Thumbnail(res1[k].unsqueeze(0).expand(1, c, w, h), args.block).cpu().data,
                        f"experiment/ext/n={str(n)}/y{i+1}_th_{str(i * n + k + 1).zfill(3)}.png",
                        normalize=True,
                        nrow=10,
                        value_range=(-0.5, 0.5),
                    )
                del res1
                z_cot, z_th = Encoder(z1)
                z1 = []
                for j in range(len(z_th)):
                    temp = z_cot[j]
                    z1_cot = temp.clone()
                    for k in range(len(l)):
                        z1_cot[l[k]] = temp[k]
                        # print(torch.sum(torch.abs(z1_cot[k]-temp[k])))
                        # print(z1_cot[k].shape,z1_cot.shape)
                    z1.append(z_th[j] + z1_cot)
                del z_cot, z_th, z1_cot, temp
                res1 = model_single.reverse(z1)
                for k in range(n):
                    utils.save_image(
                        (res1[k].unsqueeze(0).expand(1, c, w, h)).cpu().data,
                        f"experiment/ext/n={str(n)}/o{i + 1}_{str(i * n + k + 1).zfill(3)}.png",
                        normalize=True,
                        nrow=10,
                        value_range=(-0.5, 0.5),
                    )
                del res1,z1



if __name__ == "__main__":
    args = parser.parse_args()
    print(args)
    time1 = time.time()
    model_single = Glow(
        3, args.n_flow, args.n_block, affine=args.affine, conv_lu=not args.no_lu
    )
    model = nn.DataParallel(model_single)
    model.load_state_dict(torch.load("model1_1990001.pt"))  #model_1990001.pt"))
    model.eval()
    model = model.to(device)

    encode = Encode(args.n_block, 128, 'F')
    encode.load_state_dict(torch.load("checkpoint-en/model-1.pt"))  # model_1990001.pt"))
    encode.eval()
    encode = encode.to(device)
    n = 1
    sum = 120
    if not os.path.exists("experiment/ext"):
        os.makedirs("experiment/ext")
    if os.path.exists(f"experiment/ext/n={n}"):
        shutil.rmtree(f"experiment/ext/n={n}")
    os.makedirs(f"experiment/ext/n={n}")

    Generator(args,n,model,encode,sum)
    time2 = time.time()
    print(time2-time1)
