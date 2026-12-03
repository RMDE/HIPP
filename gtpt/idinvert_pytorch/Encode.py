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
# from ddpm import Diffusion
from models.stylegan_generator import StyleGANGenerator
from models.stylegan_encoder import StyleGANEncoder
from models.perceptual_model import PerceptualModel
# from modules import UNet
from util import *
import logging
logging.basicConfig(format='[%(asctime)s][%(levelname)s] %(message)s', level=logging.INFO, datefmt="%I:%M:%S")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
parser = argparse.ArgumentParser(description="Glow trainer")
parser.add_argument("--batch", default=25, type=int, help="batch size")
parser.add_argument("--iter", default=2000000, type=int, help="maximum iterations")
parser.add_argument(
    "--n_flow", default=32, type=int, help="number of flows in each block"
)
parser.add_argument("--n_block", default=1, type=int, help="number of blocks")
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
parser.add_argument("--path", metavar="PATH",default="../../../../dataset/LSUN/lsun/tower", type=str, help="Path to image directory") # 参数path/PATH
Gmodel = StyleGANGenerator('styleganinv_tower256', None).net.synthesis
Emodel = StyleGANEncoder('styleganinv_tower256', None).net
Fmodel = PerceptualModel(min_val=-1.0, max_val=1.0)
# Gmodel = nn.DataParallel(Gmodel)
# Emodel = nn.DataParallel(Emodel)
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

class Flinear(nn.Module):
    def __init__(self, input_size):
        super(Flinear, self).__init__()
        self.size = input_size
        self.flat = int(self.size[0]*self.size[1])
        self.Linear = nn.Linear(self.flat, self.flat) # 输入输出一致

    def forward(self, z):
        b = z.size(0)
        z_flat = z.reshape((b, -1, self.flat))
        z_face = self.Linear(z_flat)
        z_face = z_face.reshape((b, self.size[0], self.size[1]))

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

        if mode == 'F':
            self.Fencoders.append(Flinear(img_size))
        else:
            self.Fencoders.append(Ltransform(img_size))

    def forward(self, z_input):
        for i, encoder in enumerate(self.Fencoders):
            z_f = encoder(z_input) # z^r
            z_lips=z_f
            z_faces=z_input - z_f # z^i
            #z_mean.append(z_input[i].mean(dim=0)) #z^~
            # print(z_input.shape,z_f.shape)
        return z_lips,z_faces

def get_vector(images,flag):
    def Loss(x1,x2):
        return torch.mean((x1-x2)**2)
    # images = torch.Tensor(images).to(device)
    images.requires_grad = False
    z = Emodel(images).view(images.shape[0],14,512)
    if flag == True:
        z = torch.Tensor(z.cpu().detach().numpy().astype(np.float32)).to(device)
        z.requires_grad = True
        z_optimizer = optim.Adam([z],lr=1e-2)
        # print(z.requires_grad,z.type)
        for step in range(0,100):
            loss = 0.0
            x_rec = Gmodel(z)
            loss += Loss(Fmodel.net(images),Fmodel.net(x_rec))*5e-5 + Loss(images,x_rec) 
            z_rec = Emodel(x_rec).view(images.shape[0],14,512)
            loss += Loss(z,z_rec)*2.0
            loss.requires_grad_(True)
            z_optimizer.zero_grad()
            loss.backward()
            z_optimizer.step()
    return z


def evaluation(args,iteration,flag):
    dataloader = get_data(args)
    # dataset = iter(sample_data(args.path,args.batch,args.img_size))
    
    #Dmodel = nn.DataParallel(diffusion_single)
    ToTensor = transforms.ToTensor()
    th_encoder = Encode(n_block=args.n_block,img_size=[14,512],mode='F')#Gmodel.num_layers,Gmodel.w_space_dim],mode='F')
    # th_encoder = nn.DataParallel(th_encoder)
    th_encoder = th_encoder.to(device)
    th_optimizer = optim.Adam(th_encoder.parameters(), lr=args.lr)    
    if iteration != 0:
        th_encoder.load_state_dict(torch.load(f"checkpoint/model.pt"))  # model_1990001.pt"))
        th_optimizer.load_state_dict(torch.load(f"checkpoint/optim.pt"))
        logging.info(f"Loading state dict {str(iteration)}.pt...")
    Loss = nn.MSELoss()
    ssim_loss = pytorch_ssim.SSIM()
    origin = ToTensor(Image.open("../../../../dataset/LSUN/lsun/tower/tower/00000003.png"))
    origin = origin*2.0-1.0
    origin = origin.to(device)
    print(origin.shape)
    origin = origin.contiguous().view([1,*origin.shape])

    for epoch in range(iteration,args.epochs):
        logging.info(f"Starting epoch {epoch}:")
        pbar = tqdm(dataloader)
        for i, (images, _) in enumerate(pbar):
            images = images.to(device)
            if i == 0:
                with torch.no_grad():
                    z = get_vector(images,flag)
                    z_th, _ = th_encoder(z)
                continue

            '''calculate the loss'''
            loss_th = 0
            th_z = get_vector(Thumbnail(images, args.block),flag)
            _, z_th = th_encoder(th_z) # z_th, _ = th_encoder(th_z)
            # print(images.shape,th_z.shape,z_th.shape)
            del th_z
            z = get_vector(images,flag)
            # print(z.shape)
            _,th_th = th_encoder(z)
            del images
            loss_th += Loss(z_th,th_th)
            del th_th
            z_cot, z_th = th_encoder(z) #z_th, z_cot = th_encoder(z)

            x_sample = torch.randn(tuple(z_th.shape)) * args.temp
            x_sample = x_sample.to(device)
            x_cot, x_th = th_encoder(x_sample) #x_th, x_cot = th_encoder(x_sample)
            # del x_sample, x_new
            z1 = z_th + x_cot
            z2 = x_th + z_cot
            del x_cot,z_cot
            loss_rec = 0
            loss_dis = 0
            _, z1_th = th_encoder(z1) #z1_th, _ = th_encoder(z1)
            _, z2_th = th_encoder(z2) #z2_th, _ = th_encoder(z2)
            loss_rec += Loss(z_th, z1_th) + Loss(x_th, z2_th)
            loss_dis += Loss(z1,z) # loss_dis += Loss(z1[n], z[n])
            del z1, z2, z1_th, z_th, z2_th, z

            loss = loss_th + 10*loss_dis + 1000*loss_rec##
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
        if epoch%10==1:
            with torch.no_grad():
                th_encoder.eval()
                z_sample = get_vector(origin,flag)
                z_cot,z_th = th_encoder(z_sample)
                x_sample = torch.randn(tuple(z_th.shape)) * args.temp
                x_sample = x_sample.to(device)
                x_cot,x_th = th_encoder(x_sample) #x_th,x_cot = th_encoder(x_sample)
                z1 = (z_th + x_cot)
                z2 = (x_th + z_cot)
                res1 = Gmodel(z1).detach()
                res2 = Gmodel(z2).detach()
                _, z_th = th_encoder(z1) #z_th, _ = th_encoder(z1)
                z_cot,_ = th_encoder(z2) #_,z_cot = th_encoder(z2)
                # z_sample = th_encoder.reverse(z_th)
                # ori1 = model_single.reverse(z_sample)
                z_th += z_cot
                ori2 = Gmodel(z_th).detach()
                ori1 = Gmodel(z_sample).detach()
                save_images(res1,f"result/res1_{str(epoch + 1).zfill(6)}.png")
                save_images(res2,f"result/res2_{str(epoch + 1).zfill(6)}.png")
                save_images(Thumbnail(res1, args.block),f"result/th_{str(epoch + 1).zfill(6)}.png")
                save_images(ori2,f"result/ori2_{str(epoch + 1).zfill(6)}.png")
                save_images(ori1,f"result/ori1_{str(epoch + 1).zfill(6)}.png")
                print(ssim_loss(origin,ori1).item(),       # x - x*
                    ssim_loss(Thumbnail(origin,args.block),Thumbnail(res1, args.block)).item(),  #TH(x) - TH(y)
                    ssim_loss(origin,res1).item(),   # x - y
                    ssim_loss(origin,ori2).item(),   # x - x'
                    ssim_loss(Thumbnail(ori1,args.block),Thumbnail(res1, args.block)).item(),  # TH(x*) - TH(y)
                    ssim_loss(ori2,res1).item(),  # x* - y
                    ssim_loss(ori1,ori2).item()   # x* - x'
                    # 20 * math.log10(255 / math.sqrt(Loss(sample.unsqueeze(0).expand(args.batch,c,w,h),ori2).item()))
                )
                del z_sample,z_cot,z_th,x_sample,x_cot,x_th,z1,z2,ori1,ori2,res1,res2
                th_encoder.train()
        if epoch % 10 == 0:
            torch.save(
                th_encoder.state_dict(), f"checkpoint-en/model.pt"
            ) # 保存参数
            torch.save(
                th_optimizer.state_dict(), f"checkpoint-en/optim.pt"
            )
            #if os.path.exists("checkpoint-en"):
            #    shutil.rmtree("checkpoint-en")
            #os.mkdir("checkpoint-en")
            torch.save(
                th_encoder.state_dict(), f"checkpoint-en/model_{str(epoch + 1).zfill(6)}.pt"
            ) # 保存参数
            torch.save(
                th_optimizer.state_dict(), f"checkpoint-en/optim_{str(epoch + 1).zfill(6)}.pt"
            )
   
if __name__ == "__main__":
    if os.path.exists("result"):
        shutil.rmtree("result")
    os.makedirs("result")
    args = parser.parse_args()
    args.epochs = 500000
    args.batch_size = 50
    args.image_size = 256
    args.dataset_path = r"../../../../dataset/LSUN/lsun/tower"
    print(args)
    # model = UNet(size=args.img_size)
    # model = nn.DataParallel(model)
    # model = model.to(device)
    # model.load_state_dict(torch.load("models/DDPM_Uncondtional/model64.pt"))  #model_1990001.pt"))
    # model.eval()
    # model = model_single
    evaluation(args,iteration=0,flag=False)#"/home/yx/GTPT-main/GTPT/MTFL/128/1",model8)


