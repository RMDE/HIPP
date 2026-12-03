from tqdm import tqdm
import numpy as np
from PIL import Image
from math import log, sqrt, pi

import argparse
import cv2
import torch
from torch import nn, optim
from torch.autograd import Variable, grad
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils
import pytorch_ssim
from model import Glow

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser(description="Glow trainer")
parser.add_argument("--batch", default=1, type=int, help="batch size")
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
parser.add_argument("--lr", default=1e-4, type=float, help="learning rate")
parser.add_argument("--img_size", default=128, type=int, help="image size")
parser.add_argument("--temp", default=0.7, type=float, help="temperature of sampling")
parser.add_argument("--n_sample", default=1, type=int, help="number of samples")
parser.add_argument("--block", default=8, type=int, help="width of the thumbnail block")
parser.add_argument("--path", metavar="PATH",default="../../../../dataset/common_images/128", type=str, help="Path to image directory") # 参数path/PATH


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

def Thumbnail(img,block=8):
    n,c,w,h= img.shape
    #print(img.shape)
    th = torch.zeros((int(w/block),int(h/block),n,c))
    temps = torch.split(img,block,dim=2)
    for i,temp in enumerate(temps):
        bs = torch.split(temp,block,dim=3)
        for j,b in enumerate(bs):
            th[i][j][:][:] = b.float().mean(dim=3).mean(dim=2)
    #print(th.shape)
    return th

def Visual(image,z_outs,block):
    ssim_loss = pytorch_ssim.SSIM()
    outs = torch.randn(0).to(device)
    for z in z_outs:
        z = z.contiguous().view((image.shape[0],image.shape[1],-1,image.shape[3]))
        outs = torch.cat((outs,z),2)
    # outs = outs.view(image.shape)
    #outs = outs.to(device)
    image = Variable(image,requires_grad=True)
    outs = Variable(outs,requires_grad=False)
    loss1 = ssim_loss(image,outs)
    criterion = nn.L1Loss(reduction='mean')
    loss2 = criterion(Thumbnail(image,block),Thumbnail(outs,block))
    #test2 = criterion(Thumbnail(image,block)[0],Thumbnail(outs,block)[0])
    #print(Thumbnail(image,block)[0])
    #loss2 = 1-ssim_loss(Thumbnail(image,block),Thumbnail(outs,block))
    return loss1,loss2


def train(args, model, optimizer):
    dataset = iter(sample_data(args.path, args.batch, args.img_size))
    n_bins = 2.0 ** args.n_bits
    z_sample = []
    ToTensor = transforms.ToTensor()
    origin = torch.from_numpy(np.rollaxis(cv2.imread("../../../../dataset/common_images/128/128/0001_left.jpeg"),2)).float().unsqueeze(0) /n_bins
    sample = ToTensor(Image.open("../../../../dataset/common_images/128/128/0001_left.jpeg"))
    z_shapes = calc_z_shapes(3, args.img_size, args.n_flow, args.n_block)
    for i,z in enumerate(z_shapes):
        if i == len(z_shapes)-1:
            sample = sample.contiguous().view((args.n_sample,*z))
            z_sample.append(sample.to(device))
        else:
            a1,a2 = sample.chunk(2,1)
            a1 = a1.contiguous().view((args.n_sample,*z))
            sample = a2
            z_sample.append(a1.to(device))
        #res = Visual(sample,z_sample)
        #print(z_sample[i].shape)
        #z_new = torch.randn(args.n_sample, *z) * args.temp
        #z_sample.append(z_new.to(device))
        #print("z_shape"+str(z_new.shape))
    with tqdm(range(args.iter)) as pbar: # 迭代优化
        for i in pbar:
            image, _ = next(dataset)
            image = image.to(device)
            image = image * 255
            
            if args.n_bits < 8:
                image = torch.floor(image / 2 ** (8 - args.n_bits))

            image = image / n_bins - 0.5
            #print(image)
            if i == 0:
                with torch.no_grad():
                    image = image+torch.rand_like(image) / n_bins
                    log_p, logdet, z_outs = model.module(
                        image
                    )
                    print("in")

                    continue

            else:
                image = image + torch.rand_like(image) / n_bins
                log_p, logdet, z_outs = model(image)
            #print(torch.rand_like(image))
            logdet = logdet.mean()
            loss, log_p, log_det = calc_loss(log_p, logdet, args.img_size, n_bins)
            loss1,loss2 = Visual(image,z_outs,args.block)
            loss = loss + loss1 + loss2
            model.zero_grad()
            loss.backward() # 更新模型的梯度
            #print(loss)
            # warmup_lr = args.lr * min(1, i * batch_size / (50000 * 10))
            warmup_lr = args.lr
            optimizer.param_groups[0]["lr"] = warmup_lr
            optimizer.step()

            pbar.set_description(
                    f"Loss: {loss.item():.5f}; loss1: {loss1.item():.5f}; loss2: {loss2.item():.5f}; logP: {log_p.item():.5f}; logdet: {log_det.item():.5f}; lr: {warmup_lr:.7f}"
            )

            if i % 500 == 0:
                with torch.no_grad():
                    utils.save_image(
                        model_single.reverse(z_sample).cpu().data,
                        f"sample1/{str(i + 1).zfill(6)}.png",
                        normalize=True,
                        nrow=10,
                        range=(-0.5, 0.5),
                    )
                    #print(model_single.reverse(z_sample).cpu().data[0].shape,z_sample[0].shape)

            if i % 1000 == 0:
                torch.save( 
                    model.state_dict(), f"checkpoint/model_{str(i + 1).zfill(6)}.pt"
                ) # 保存参数
                torch.save(
                    optimizer.state_dict(), f"checkpoint/optim_{str(i + 1).zfill(6)}.pt"
                )


if __name__ == "__main__":
    args = parser.parse_args()
    print(args)

    model_single = Glow(
        3, args.n_flow, args.n_block, affine=args.affine, conv_lu=not args.no_lu
    )
    model = nn.DataParallel(model_single)
    # model = model_single
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    train(args, model, optimizer)
