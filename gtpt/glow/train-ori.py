from tqdm import tqdm
import numpy as np
from PIL import Image
from math import log, sqrt, pi

import argparse

import torch
from torch import nn, optim
from torch.autograd import Variable, grad
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils

from model import Glow
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser(description="Glow trainer")
parser.add_argument("--batch", default=45, type=int, help="batch size")
parser.add_argument("--iter", default=2000000, type=int, help="maximum iterations")
parser.add_argument(
    "--n_flow", default=48, type=int, help="number of flows in each block"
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
parser.add_argument("--lr", default=0.0001, type=float, help="learning rate")
parser.add_argument("--img_size", default=64, type=int, help="image size")
parser.add_argument("--temp", default=0.7, type=float, help="temperature of sampling")
parser.add_argument("--n_sample", default=20, type=int, help="number of samples")
parser.add_argument("--path", metavar="PATH",default="../../../../dataset/google-car/64", type=str, help="Path to image directory") # 参数path/PATH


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

    dataset = datasets.ImageFolder(path, transform=transform) # 获取路径下的PIL图像
    loader = DataLoader(dataset, shuffle=True, batch_size=batch_size, num_workers=4) # 所有的训练样本统称epoch，shuffle记录epoch是否为乱序，
                                                                                     # batch_size即批大小，有多少次迭代，new_work数据读取进程个数
    loader = iter(loader) # 生成迭代器

    while True:
        try:
            yield next(loader) # 第一次调用该函数时会执行上面部分，之后的每次调用只会直接返回迭代器中下一张图像样本

        except StopIteration:
            loader = DataLoader(
                dataset, shuffle=True, batch_size=batch_size, num_workers=4
            ) # 当迭代结束后再次重新开始
            loader = iter(loader)
            yield next(loader)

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

def calc_z_shapes(n_channel, input_size, n_flow, n_block): # reshape后的图像具体size
    z_shapes = []

    for i in range(n_block - 1):
        input_size //= 2
        n_channel *= 2

        z_shapes.append((n_channel, input_size, input_size))

    input_size //= 2
    z_shapes.append((n_channel * 4, input_size, input_size))

    return z_shapes


def calc_loss(log_p, logdet, image_size, n_bins): # 损失函数
    # log_p = calc_log_p([z_list])
    n_pixel = image_size * image_size * 3

    loss = -log(n_bins) * n_pixel
    loss = loss + logdet + log_p
    #print("loss"+str(loss))
    return (
        (-loss / (log(2) * n_pixel)).mean(),
        (log_p / (log(2) * n_pixel)).mean(),
        (logdet / (log(2) * n_pixel)).mean(),
    )


def train(args, model, optimizer,diedai):
    dataset = iter(sample_data(args.path, args.batch, args.img_size))
    n_bins = 2.0 ** args.n_bits
    Loss = nn.MSELoss()
    z_sample = []
    z_shapes = calc_z_shapes(3, args.img_size, args.n_flow, args.n_block)
    for z in z_shapes:
        z_new = torch.randn(args.n_sample, *z) * args.temp
        z_sample.append(z_new.to(device))
        #print("z_shape"+str(z_new.shape))

    with tqdm(range(args.iter),initial=diedai,ncols=150) as pbar: # 迭代优化
        for i in pbar:
            i = i + diedai
            image, _ = next(dataset)
            image = image.to(device)

            image = image * 255

            if args.n_bits < 8:
                image = torch.floor(image / 2 ** (8 - args.n_bits))

            image = image / n_bins - 0.5
            if i == 0:
                with torch.no_grad():
                    log_p, logdet, _ = model.module(
                        image + torch.rand_like(image) / n_bins
                    )

                    continue

            else:
                image = image + torch.rand_like(image) / n_bins
                log_p, logdet, z = model(image)
            logdet = logdet.mean()

            loss, log_p, log_det = calc_loss(log_p, logdet, args.img_size, n_bins)

            # loss_th = 0
            # _,_,z_th = model(Thumbnail(image))
            # for n in range(len(z)):
            #     loss_th += Loss(z[n],z_th[n])#.item()
            # del z_th
            # loss+=loss_th

            model.zero_grad()
            loss.backward() # 更新模型的梯度
            #print(loss)
            # warmup_lr = args.lr * min(1, i * args.batch / (50000 * 10))
            # #warmup_lr = args.lr
            # optimizer.param_groups[0]["lr"] = warmup_lr
            
            optimizer.step()

            pbar.set_description(
                f"Loss: {loss.item():.5f}; logP: {log_p.item():.5f}; logdet: {log_det.item():.5f}"
            )

            if i % 2500 == 0:
                with torch.no_grad():
                    utils.save_image(
                        model_single.reverse(z_sample).cpu().data,
                        f"sample1/{str(i + 1).zfill(6)}.png",
                        normalize=True,
                        nrow=10,
                        value_range=(-0.5, 0.5),
                    )
                    for param_group in optimizer.param_groups:
                        print(param_group["lr"])
                    # print()
                    #print(model_single.reverse(z_sample).cpu().data[0].shape,z_sample[0].shape)

            if i % 2500 == 0:
                torch.save( 
                    model.state_dict(), f"checkpoint/model.pt"
                ) # 保存参数
                torch.save(
                    optimizer.state_dict(), f"checkpoint/optim.pt"
                )
                if os.path.exists(f"checkpoint/model_{str(i + 1-25000).zfill(6)}.pt"):
                    os.remove(f"checkpoint/model_{str(i + 1-25000).zfill(6)}.pt")
                if os.path.exists(f"checkpoint/optim_{str(i + 1-25000).zfill(6)}.pt"):
                    os.remove(f"checkpoint/optim_{str(i + 1-25000).zfill(6)}.pt")
                torch.save( 
                    model.state_dict(), f"checkpoint/model_{str(i + 1).zfill(6)}.pt"
                ) # 保存参数
                torch.save(
                    optimizer.state_dict(), f"checkpoint/optim_{str(i + 1).zfill(6)}.pt"
                )


if __name__ == "__main__":
    args = parser.parse_args()
    print(args)
    diedai = 2155001
    model_single = Glow(
        3, args.n_flow, args.n_block, affine=args.affine, conv_lu=not args.no_lu
    )
    model = nn.DataParallel(model_single)
    if diedai>0:
        model.load_state_dict(torch.load(f"checkpoint/model_{diedai}.pt"))
    # model = model_single
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    if diedai>0:
        optimizer.load_state_dict(torch.load(f"checkpoint/optim_{diedai}.pt"))

    train(args, model, optimizer,diedai)
