from tqdm import tqdm
import numpy as np
from PIL import Image
from math import log, sqrt, pi
import os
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
parser.add_argument("--batch", default=4, type=int, help="batch size")
parser.add_argument("--iter", default=200, type=int, help="maximum iterations")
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
parser.add_argument("--path", metavar="PATH",default="dataset/128", type=str, help="Path to image directory") # 参数path/PATH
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
def evaluation(args,path,model):
    dataset = iter(sample_data(path,args.batch,args.img_size))
    blocks = [1,2,4,8,16,32,64]
    ToTensor = transforms.ToTensor()
    for b in blocks:
        if os.path.isfile('Dif_'+str(b)+'.txt'):
            os.remove('Dif_'+str(b)+'.txt')
        if os.path.isfile("Dif_"+str(b)+".pth"):
            os.remove("Dif_"+str(b)+".pth")
    for i in range(500):
        for n,b in enumerate(blocks):
            dataset1 = iter(sample_data(path+"/"+str(b),args.batch,args.img_size))
            img1,_ = next(dataset1)
            n_bins = 2.0 ** 8
            img1 = img1.to(device)
            _,_,res1 = model.module(img1)
            img1 = img1 * 255
            if args.n_bits < 8:
                img1 = torch.floor(img1 / 2 ** (8 - args.n_bits))
            img1 = img1 / n_bins - 0.5
            for no in range(len(res1)):
                f = open('Dif_' + str(b) + '.txt', 'a')
                f.write(str(res1[no]*255))
                f.close()
    # for n,b in enumerate(blocks):
    #     torch.save(result[n],"Dif_"+str(b)+".pth")


if __name__ == "__main__":
    args = parser.parse_args()
    model_single = Glow(
        3, args.n_flow, args.n_block, affine=args.affine, conv_lu=not args.no_lu
    )
    model = nn.DataParallel(model_single)
    model.load_state_dict(torch.load("model_1990001.pt"))
    model.eval()
    # model = model_single
    model = model.to(device)
    evaluation(args,"/home/yx/GTPT-main/GTPT/MTFL/128",model)

