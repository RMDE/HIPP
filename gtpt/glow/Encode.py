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
from model import Glow
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
parser = argparse.ArgumentParser(description="Glow trainer")
parser.add_argument("--batch", default=22, type=int, help="batch size")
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
parser.add_argument("--lr", default=1e-5, type=float, help="learning rate")
parser.add_argument("--img_size", default=64, type=int, help="image size")
parser.add_argument("--temp", default=0.7, type=float, help="temperature of sampling")
parser.add_argument("--n_sample", default=4, type=int, help="number of samples")
parser.add_argument("--block", default=16, type=int, help="width of the thumbnail block")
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
def calc_z_shapes(n_channel, input_size, n_flow, n_block): # reshape后的图像具体size
    z_shapes = []

    for i in range(n_block - 1):
        input_size //= 2
        n_channel *= 2

        z_shapes.append((n_channel, input_size, input_size))

    input_size //= 2
    z_shapes.append((n_channel * 4, input_size, input_size))

    return z_shapes
class Flinear(nn.Module):
    def __init__(self, input_size):
        super(Flinear, self).__init__()
        self.size = int(input_size)
        self.flat = int(self.size ** 2)
        self.Linear = nn.Linear(self.flat, self.flat) # 输入输出一致

    def forward(self, z):
        b = z.size(0)
        z_flat = z.reshape((b, -1, self.flat))
        z_face = self.Linear(z_flat)
        z_face = z_face.reshape((b, -1, self.size, self.size))

        return z_face

    def reverse(self,z):
        b = z.size(0)
        z_flat = z.reshape((b,-1,self.flat))
        weight = torch.eye(self.Linear.weight.size(0))
        weight = weight.to(device)
        bias = torch.zeros_like(self.Linear.bias)
        bias = bias.to(device)
        z_face = F.linear(z_flat,weight,-self.Linear.bias)
        z_face = F.linear(z_face,torch.inverse(self.Linear.weight),bias)
        z_face = z_face.reshape((b,-1,self.size,self.size))
        del weight,bias
        return z_face


class Ltransform(nn.Module):
    def __init__(self, input_size):
        super(Ltransform, self).__init__()
        self.size = int(input_size)
        self.flat = int(self.size ** 2)
        self.transform = nn.Sequential(
                        nn.Linear(self.flat, self.flat),
                        nn.ReLU(),
                        nn.Linear(self.flat, self.flat)
                        )

    def forward(self, z):
        b = z.size(0)
        z_flat = z.reshape((b, -1, self.flat))
        z_lips = self.transform(z_flat)
        z_lips = z_lips.reshape((b, -1, self.size, self.size))

        return z_lips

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

class Encode(nn.Module):
    def __init__(self, n_block=4, img_size=128, mode='F'):
        super(Encode, self).__init__()
        self.n_block = n_block
        self.Fencoders = nn.ModuleList()

        for i in range(n_block):
            input_size = img_size / 2**(i+1)
            if mode == 'F':
                self.Fencoders.append(Flinear(input_size))
            else:
                self.Fencoders.append(Ltransform(input_size))

    def forward(self, z_input):
        z_faces = []
        z_lips = []
        #z_mean = []
        for i, encoder in enumerate(self.Fencoders):
            z_f = encoder(z_input[i]) # z^r
            z_lips.append(z_f)
            z_faces.append(z_input[i] - z_f) # z^i
            #z_mean.append(z_input[i].mean(dim=0)) #z^~
        return z_lips,z_faces

    def reverse(self,z_input):
        z_ori = []
        #z_mean = []
        for i, encoder in enumerate(self.Fencoders):
            z_f = encoder.reverse(z_input[i]) # z^r
            z_ori.append(z_f)
        return z_ori


def evaluation(args,Gmodel):
    dataset = iter(sample_data(args.path,args.batch,args.img_size))
    ToTensor = transforms.ToTensor()
    th_encoder = Encode(n_block=args.n_block,img_size=args.img_size,mode='F')
    # th_encoder.load_state_dict(torch.load("checkpoint-en/model_130001.pt"))  # model_1990001.pt"))
    # th_encoder.eval()
    th_encoder = th_encoder.to(device)
    th_optimizer = optim.Adam(th_encoder.parameters(), lr=args.lr)
    Loss = nn.MSELoss()
    ssim_loss = pytorch_ssim.SSIM()
    with tqdm(range(args.iter),ncols=150) as pbar:
        for i in pbar:
            img,_ = next(dataset)
            n_bins = 2.0 ** 8
            img = img.to(device)
            img = img * 255

            if args.n_bits < 8:
                img = torch.floor(img / 2 ** (8 - args.n_bits))

            img = img / n_bins - 0.5

            if i == 0:
                with torch.no_grad():
                    _, _, z = Gmodel(img)
                    z_th, _ = th_encoder(z)
                continue
            '''calculate the loss'''
            loss_th = 0
            _, _, th_z = Gmodel(Thumbnail(img, args.block))
            _, z_th = th_encoder(th_z) # z_th, _ = th_encoder(th_z)
            del th_z
            # for j in range(int(np.log2(args.block))):
            #     _,_,tmp = Gmodel(Thumbnail(img,2**(j)))
            #     _, th_th = th_encoder(tmp) #th_th,_ = th_encoder(tmp)
            #     for n in range(len(th_z)):
            #         loss_th += Loss(z_th[n],th_th[n])
            _, _, z = Gmodel(img)
            _,th_th = th_encoder(z)
            del img
            for n in range(len(z_th)):
                loss_th += Loss(z_th[n],th_th[n])
            del th_th
            z_cot, z_th = th_encoder(z) #z_th, z_cot = th_encoder(z)



            x_sample = []
            for n in range(len(z_th)):
                x_new = torch.randn(tuple(z_th[n].shape)) * args.temp
                x_new = x_new.to(device)
                x_sample.append(x_new.to(device))
            x_cot, x_th = th_encoder(x_sample) #x_th, x_cot = th_encoder(x_sample)
            # del x_sample, x_new
            z1 = []
            z2 = []
            for n in range(len(z_th)):
                z1.append(z_th[n] + x_cot[n])
                z2.append(x_th[n] + z_cot[n])
            del x_cot,z_cot
            loss_rec = 0
            loss_dis = 0
            _, z1_th = th_encoder(z1) #z1_th, _ = th_encoder(z1)
            _, z2_th = th_encoder(z2) #z2_th, _ = th_encoder(z2)
            for n in range(len(z_th)):
                loss_rec += Loss(z_th[n], z1_th[n]) + Loss(x_th[n], z2_th[n])
                loss_dis += Loss(z1[n],z[n]) # loss_dis += Loss(z1[n], z[n])
            del z1, z2, z1_th, z_th, z2_th, z

            loss = loss_th + 15*loss_dis + 100*loss_rec###loss_th + 10*loss_dis + 200*loss_rec##
            # loss_dis.backward()#retain_graph=True)
            th_optimizer.zero_grad()
            loss.backward()
            th_optimizer.step()
            pbar.set_description(
                f'Loss: {loss.item():.5f}; '
                f'Loss_th: {loss_th.item():.5f}; '
                f'Loss_rec: {loss_rec.item():.5f}; '
                f'Loss_dis: {loss_dis.item():.5f};'
            )

            if i%1000 == 0:
                with torch.no_grad():
                    sample = ToTensor(Image.open("../../../../dataset/google-car/64/64/000005.jpeg"))
                    sample = sample.to(device)
                    sample = sample * 255
                    if args.n_bits < 8:
                        sample = torch.floor(sample / 2 ** (8 - args.n_bits))

                    sample = sample / n_bins - 0.5
                    c,w,h = sample.shape
                    _, _, z_sample = model_single(sample.unsqueeze(0).expand(args.batch,c,w,h))
                    z_cot,z_th = th_encoder(z_sample) #z_th,z_cot = th_encoder(z_sample)
                    x_sample = []
                    x_shapes = calc_z_shapes(3, args.img_size, args.n_flow, args.n_block)
                    for x in x_shapes:
                        x_new = torch.randn(args.batch, *x) * args.temp
                        x_new = x_new.to(device)
                        x_sample.append(x_new.to(device))
                    x_cot,x_th = th_encoder(x_sample) #x_th,x_cot = th_encoder(x_sample)
                    z1 = []
                    z2 = []
                    for n in range(len(z_th)):
                        z1.append(z_th[n] + x_cot[n])
                        z2.append(x_th[n] + z_cot[n])
                    res1 = model_single.reverse(z1)
                    res2 = model_single.reverse(z2)
                    _, z_th = th_encoder(z1) #z_th, _ = th_encoder(z1)
                    z_cot,_ = th_encoder(z2) #_,z_cot = th_encoder(z2)
                    # z_sample = th_encoder.reverse(z_th)
                    # ori1 = model_single.reverse(z_sample)
                    for n in range(len(z_th)):
                        z_th[n] += z_cot[n]
                    ori2 = model_single.reverse(z_th)
                    utils.save_image(
                        res1.cpu().data,
                        f"result/res1_{str(i + 1).zfill(6)}.png",
                        normalize=True,
                        nrow=10,
                        value_range=(-0.5, 0.5),
                    )
                    utils.save_image(
                        res2.cpu().data,
                        f"result/res2_{str(i + 1).zfill(6)}.png",
                        normalize=True,
                        nrow=10,
                        value_range=(-0.5, 0.5),
                    )
                    utils.save_image(
                        Thumbnail(res1, args.block).cpu().data,
                        f"result/th_{str(i + 1).zfill(6)}.png",
                        normalize=True,
                        nrow=10,
                        value_range=(-0.5, 0.5),
                    )
                    # utils.save_image(
                    #     ori1.cpu().data,
                    #     f"result/ori1_{str(i + 1).zfill(6)}.png",
                    #     normalize=True,
                    #     nrow=10,
                    #     range=(-0.5, 0.5),
                    # )
                    utils.save_image(
                        ori2.cpu().data,
                        f"result/ori2_{str(i + 1).zfill(6)}.png",
                        normalize=True,
                        nrow=10,
                        value_range=(-0.5, 0.5),
                    )
                    print(ssim_loss(Thumbnail(sample.unsqueeze(0).expand(args.batch,c,w,h),args.block),Thumbnail(res1, args.block)).item(),
                          ssim_loss(sample.unsqueeze(0).expand(args.batch,c,w,h),res1).item(),
                          ssim_loss(sample.unsqueeze(0).expand(args.batch,c,w,h),ori2).item(),
                          # 20 * math.log10(255 / math.sqrt(Loss(sample.unsqueeze(0).expand(args.batch,c,w,h),ori2).item()))
                          )
            if i % 2000 == 0:
                torch.save(
                    th_encoder.state_dict(), f"checkpoint-en/model_{str(i + 1).zfill(6)}.pt"
                ) # 保存参数
                torch.save(
                    th_optimizer.state_dict(), f"checkpoint-en/optim_{str(i + 1).zfill(6)}.pt"
                )


if __name__ == "__main__":
    if os.path.exists("result"):
        shutil.rmtree("result")
        os.makedirs("result")
    args = parser.parse_args()
    print(args)
    model_single = Glow(
        3, args.n_flow, args.n_block, affine=args.affine, conv_lu=not args.no_lu
    )
    model = nn.DataParallel(model_single)
    model.load_state_dict(torch.load("model_1990001.pt"))  #model_1990001.pt"))
    model.eval()
    # model = model_single
    model = model.to(device)
    evaluation(args,model)#"/home/yx/GTPT-main/GTPT/MTFL/128/1",model,8)

