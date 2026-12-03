# from tqdm import tqdm
# import numpy as np
# from PIL import Image
# from math import log, sqrt, pi
# from torch.nn import functional as F
# import os
# import argparse
# import shutil
# import cv2
# import torch
# import math
# from torch import nn, optim
# from torch.autograd import Variable, grad
# from torch.utils.data import DataLoader
# from torchvision import datasets, transforms, utils
# import pytorch_ssim
# # from ddpm import Diffusion
# from models.stylegan_generator import StyleGANGenerator
# from models.stylegan_encoder import StyleGANEncoder
# from models.perceptual_model import PerceptualModel
# from Encode import Encode
# # from modules import UNet
# from util import *
# import time
# import logging
# logging.basicConfig(format='[%(asctime)s][%(levelname)s] %(message)s', level=logging.INFO, datefmt="%I:%M:%S")
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# parser = argparse.ArgumentParser(description="Glow trainer")
# parser.add_argument("--batch", default=32, type=int, help="batch size")
# parser.add_argument("--iter", default=2000000, type=int, help="maximum iterations")
# parser.add_argument(
#     "--n_flow", default=32, type=int, help="number of flows in each block"
# )
# parser.add_argument("--n_block", default=1, type=int, help="number of blocks")
# parser.add_argument(
#     "--no_lu",
#     action="store_true",
#     help="use plain convolution instead of LU decomposed version",
# )
# parser.add_argument(
#     "--affine", action="store_true", help="use affine coupling instead of additive"
# )
# parser.add_argument("--n_bits", default=8, type=int, help="number of bits")
# parser.add_argument("--lr", default=1e-5, type=float, help="learning rate")
# parser.add_argument("--img_size", default=64, type=int, help="image size")
# parser.add_argument("--temp", default=0.7, type=float, help="temperature of sampling")
# parser.add_argument("--n_sample", default=4, type=int, help="number of samples")
# parser.add_argument("--block", default=16, type=int, help="width of the thumbnail block")
# parser.add_argument("--path", metavar="PATH",default="/root/yx/GTPT/GTPT/dataset/64/", type=str, help="Path to image directory") # 参数path/PATH
# Gmodel = StyleGANGenerator('styleganinv_ffhq256', None).net.synthesis
# Emodel = StyleGANEncoder('styleganinv_ffhq256', None).net
# Fmodel = PerceptualModel(min_val=-1.0, max_val=1.0)
# # Gmodel = nn.DataParallel(Gmodel)
# # Emodel = nn.DataParallel(Emodel)
# def sample_data(path, batch_size, image_size): # 采样
#     transform = transforms.Compose( # 遍历进行多步图像变换
#         [
#             transforms.Resize(image_size), # 将短边缩放成size大小，长边按比例缩放
#             # transforms.Resize((image_size, image_size)),
#             transforms.CenterCrop(image_size), # 从图片中心开始沿两边裁剪，裁剪后的图片大小为（size*size）
#             transforms.RandomHorizontalFlip(), # 随机水平翻转
#             transforms.ToTensor(), # 将原始的PILImage格式或者numpy.array格式的数据格式化为可被pytorch快速处理的张量类型(C*H*W)在[0.0, 1.0]
#         ]
#     )

#     dataset = datasets.ImageFolder(path, transform=transform) # 获取路径下的PIL图像
#     loader = DataLoader(dataset, shuffle=True, batch_size=batch_size, num_workers=4) # 所有的训练样本统称epoch，shuffle记录epoch是否为乱序，
#                                                                                      # batch_size即批大小，有多少次迭代，new_work数据读取进程个数
#     loader = iter(loader) # 生成迭代器

#     while True:
#         try:
#             yield next(loader) # 第一次调用该函数时会执行上面部分，之后的每次调用只会直接返回迭代器中下一张图像样本

#         except StopIteration:
#             loader = DataLoader(
#                 dataset, shuffle=True, batch_size=batch_size, num_workers=4
#             ) # 当迭代结束后再次重新开始
#             loader = iter(loader)
#             yield next(loader)

# def Thumbnail(img,block=8):
#     if block==1:
#         return img
#     n,c,w,h= img.shape
#     Trans = transforms.Resize([int(w/block),int(h/block)])
#     img = Trans(img)
#     # print(img.shape)
#     img = img.unsqueeze(-1).unsqueeze(-1).expand( n, c, int(w/block), int(h/block), block, block)
#     img = img.transpose(4, 3).reshape(n,c,w,h)
#     return img

# def get_vector(images,flag):
#     def Loss(x1,x2):
#         return torch.mean((x1-x2)**2)
#     # images = torch.Tensor(images).to(device)
#     images.requires_grad = False
#     z = Emodel(images).view(images.shape[0],14,512)
#     if flag == True:
#         z = torch.Tensor(z.cpu().detach().numpy().astype(np.float32)).to(device)
#         z.requires_grad = True
#         z_optimizer = optim.Adam([z],lr=1e-2)
#         # print(z.requires_grad,z.type)
#         for step in range(0,100):
#             loss = 0.0
#             x_rec = Gmodel(z)
#             loss += Loss(Fmodel.net(images),Fmodel.net(x_rec))*5e-5 + Loss(images,x_rec) 
#             z_rec = Emodel(x_rec).view(images.shape[0],14,512)
#             loss += Loss(z,z_rec)*2.0
#             loss.requires_grad_(True)
#             z_optimizer.zero_grad()
#             loss.backward()
#             z_optimizer.step()
#     return z


# def generation(args,n,th_encoder,sum1):
#     args.batch_size = n
#     dataset = iter(get_data(args))
#     ToTensor = transforms.ToTensor()
#     flag=True
#     ssim_loss = pytorch_ssim.SSIM()
#     with tqdm(range(int(sum1/n)),ncols=100) as pbar:
#         for i in pbar:
#             images,_=next(dataset)
#             images = images.to(device)
#             if n==1:
#                 save_images(images,f"experiment/n=1/x1_{str(i + 1).zfill(4)}.png")
#                 save_images(Thumbnail(images,8),f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_8.png")
#                 save_images(Thumbnail(images,16),f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_16.png")
#                 save_images(Thumbnail(images,32),f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_32.png")
#                 save_images(Thumbnail(images,64),f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_64.png")
#                 z_sample = get_vector(images,flag)
#                 z_cot,z_th = th_encoder(z_sample)
#                 x_sample = torch.randn(tuple(z_th.shape)) * args.temp
#                 x_sample = x_sample.to(device)
#                 x_cot,x_th = th_encoder(x_sample) #x_th,x_cot = th_encoder(x_sample)
#                 z1 = (z_th + x_cot)
#                 z2 = (x_th + z_cot)
#                 res1 = Gmodel(z1).detach()
#                 res2 = Gmodel(z2).detach()
#                 _, z_th = th_encoder(z1)
#                 z_cot,_ = th_encoder(z2) 
#                 z_th += z_cot
#                 ori2 = Gmodel(z_th).detach()
#                 ori1 = Gmodel(z_sample).detach()
#                 save_images(res1,f"experiment/n=1/y1_{str(i + 1).zfill(4)}.png")
#                 save_images(res2,f"experiment/n=1/y2_{str(i + 1).zfill(4)}.png")
#                 save_images(Thumbnail(res1,8),f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_8.png")
#                 save_images(Thumbnail(res1,16),f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_16.png")
#                 save_images(Thumbnail(res1,32),f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_32.png")
#                 save_images(Thumbnail(res1,64),f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_64.png")
#                 save_images(ori2,f"experiment/n=1/o1_{str(i + 1).zfill(4)}.png")
#                 save_images(ori1,f"experiment/n=1/r1_{str(i + 1).zfill(4)}.png")
#             else:
#                 _, c, w, h = images.shape
#                 for k in range(n):
#                     save_images(images[k].unsqueeze(0).expand(1,c,w,h),f"experiment/n={str(n)}/x{i+1}_{str(i*n+k + 1).zfill(4)}.png")
#                     save_images(Thumbnail(images[k].unsqueeze(0).expand(1,c,w,h),8),f"experiment/n={str(n)}/x{i+1}_th_{str(i*n+k + 1).zfill(4)}_8.png")
#                     save_images(Thumbnail(images[k].unsqueeze(0).expand(1,c,w,h),16),f"experiment/n={str(n)}/x{i+1}_th_{str(i*n+k + 1).zfill(4)}_16.png")
#                     save_images(Thumbnail(images[k].unsqueeze(0).expand(1,c,w,h),32),f"experiment/n={str(n)}/x{i+1}_th_{str(i*n+k + 1).zfill(4)}_32.png")
#                     save_images(Thumbnail(images[k].unsqueeze(0).expand(1,c,w,h),64),f"experiment/n={str(n)}/x{i+1}_th_{str(i*n+k + 1).zfill(4)}_64.png")
#                 z = get_vector(images,flag)
#                 z_cot,z_th = th_encoder(z)
#                 l = list(range(1, n))
#                 l.append(0)
#                 for k in range(len(l)):
#                     temp = z_cot.clone()
#                     z_cot[k] = temp[l[k]]
#                 z1 = z_th + z_cot
#                 res1 = Gmodel(z1).detach()
#                 for k in range(n):
#                     save_images(res1[k].unsqueeze(0).expand(1,c,w,h),f"experiment/n={str(n)}/y{i+1}_{str(i*n+k + 1).zfill(4)}.png")
#                     save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),8),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_8.png")
#                     save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),16),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_16.png")
#                     save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),32),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_32.png")
#                     save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),64),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_64.png")
#                 z_cot,z_th = th_encoder(z1)
#                 for k in range(len(l)):
#                     temp = z_cot.clone()
#                     z_cot[l[k]] = temp[k]
#                 z1 = z_th + z_cot
#                 ori1 = Gmodel(z1).detach()
#                 ori2 = Gmodel(z).detach()
#                 for k in range(n):
#                     save_images(ori1[k].unsqueeze(0).expand(1,c,w,h),f"experiment/n={str(n)}/o{i+1}_{str(i*n+k + 1).zfill(4)}.png")
#                     save_images(ori2[k].unsqueeze(0).expand(1,c,w,h),f"experiment/n={str(n)}/r{i+1}_{str(i*n+k + 1).zfill(4)}.png")

   
# if __name__ == "__main__":
#     args = parser.parse_args()
#     args.epochs = 500000
#     args.batch_size = 70
#     args.image_size = 256
#     args.dataset_path = r"~/yx/dataset/celeba/256"
#     time1 = time.time()
#     print(args)
#     # model = UNet(size=args.img_size)
#     # model = nn.DataParallel(model)
#     # model = model.to(device)
#     # model.load_state_dict(torch.load("models/DDPM_Uncondtional/model64.pt"))  #model_1990001.pt"))
#     # model.eval()
#     # model = model_single
#     th_encoder = Encode(n_block=args.n_block,img_size=[14,512],mode='F')
#     th_encoder = th_encoder.to(device)
#     th_encoder.load_state_dict(torch.load(f"model_006981.pt"))
#     for n in range(1,9):
#         sum1=1000
#         if not os.path.exists("experiment"):
#             os.makedirs("experiment")
#         if os.path.exists(f"experiment/n={n}"):
#             shutil.rmtree(f"experiment/n={n}")
#         os.makedirs(f"experiment/n={n}")
#         generation(args,n,th_encoder,sum1)
#     time2 = time.time()
#     print(time2-time1,(time2-time1)/8000)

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
from Encode import Encode
# from modules import UNet
from util import *
import time
import logging
logging.basicConfig(format='[%(asctime)s][%(levelname)s] %(message)s', level=logging.INFO, datefmt="%I:%M:%S")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
parser = argparse.ArgumentParser(description="Glow trainer")
parser.add_argument("--batch", default=32, type=int, help="batch size")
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


# def generation(args,n,th_encoder,sum1):
#     args.batch_size = n
#     dataset = iter(get_data(args))
#     ToTensor = transforms.ToTensor()
#     flag=True
#     ssim_loss = pytorch_ssim.SSIM()
#     with tqdm(range(int(sum1/n)),ncols=100) as pbar:
#         for i in pbar:
#             images,_=next(dataset)
#             images = images.to(device)
#             if n==1:
#                 z_sample = get_vector(images,flag)
#                 z_cot,z_th = th_encoder(z_sample)
#                 x_sample = torch.randn(tuple(z_th.shape)) * args.temp
#                 x_sample = x_sample.to(device)
#                 x_cot,x_th = th_encoder(x_sample) #x_th,x_cot = th_encoder(x_sample)
#                 z1 = (z_th + x_cot)
#                 z2 = (x_th + z_cot)
#                 res1 = Gmodel(z1).detach()
#                 save_images(res1,f"experiment/n=1/k_{str(i + 1).zfill(4)}.png")
#             else:
#                 _, c, w, h = images.shape
#                 z = get_vector(images,flag)
#                 z_cot,z_th = th_encoder(z)
#                 l = list(range(2, n))
#                 l.append(0)
#                 l.append(1)
#                 for k in range(len(l)):
#                     temp = z_cot.clone()
#                     z_cot[k] = temp[l[k]]
#                 z1 = z_th + z_cot
#                 res1 = Gmodel(z1).detach()
#                 l = list(range(3, n))
#                 l.append(0)
#                 l.append(1)
#                 l.append(2)
#                 for k in range(len(l)):
#                     temp = z_cot.clone()
#                     z_cot[k] = temp[l[k]]
#                 z1 = z_th + z_cot
#                 res2 = Gmodel(z1).detach()
#                 l = list(range(4, n))
#                 l.append(0)
#                 l.append(1)
#                 l.append(2)
#                 l.append(3)
#                 for k in range(len(l)):
#                     temp = z_cot.clone()
#                     z_cot[k] = temp[l[k]]
#                 z1 = z_th + z_cot
#                 res3 = Gmodel(z1).detach()
#                 for k in range(n):
#                     save_images(res1[k].unsqueeze(0).expand(1,c,w,h),f"experiment/n={str(n)}/k1_{i+1}_{str(i*n+k + 1).zfill(4)}.png")
#                     save_images(res2[k].unsqueeze(0).expand(1,c,w,h),f"experiment/n={str(n)}/k2_{i+1}_{str(i*n+k + 1).zfill(4)}.png")
#                     save_images(res3[k].unsqueeze(0).expand(1,c,w,h),f"experiment/n={str(n)}/k3_{i+1}_{str(i*n+k + 1).zfill(4)}.png")
 
def generation(args,n,th_encoder,sum1):
    args.batch_size = n
    dataset = iter(get_data(args))
    ToTensor = transforms.ToTensor()
    flag=True
    ssim_loss = pytorch_ssim.SSIM()
    with tqdm(range(int(sum1/n)),ncols=100) as pbar:
        for i in pbar:
            images,_=next(dataset)
            images = images.to(device)
            if n==1:
                save_images(images,f"experiment/n=1/x1_{str(i + 1).zfill(4)}.png")
                save_images(Thumbnail(images,8),f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_8.png")
                save_images(Thumbnail(images,16),f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_16.png")
                save_images(Thumbnail(images,32),f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_32.png")
                save_images(Thumbnail(images,64),f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_64.png")
                z_sample = get_vector(images,flag)
                z_cot,z_th = th_encoder(z_sample)
                x_sample = torch.randn(tuple(z_th.shape)) * args.temp
                x_sample = x_sample.to(device)
                x_cot,x_th = th_encoder(x_sample) #x_th,x_cot = th_encoder(x_sample)
                z1 = (z_th + x_cot)
                z2 = (x_th + z_cot)
                res1 = Gmodel(z1).detach()
                res2 = Gmodel(z2).detach()
                _, z_th = th_encoder(z1)
                z_cot,_ = th_encoder(z2) 
                z_th += z_cot
                ori2 = Gmodel(z_th).detach()
                ori1 = Gmodel(z_sample).detach()
                save_images(res1,f"experiment/n=1/y1_{str(i + 1).zfill(4)}.png")
                save_images(res2,f"experiment/n=1/y2_{str(i + 1).zfill(4)}.png")
                save_images(Thumbnail(res1,8),f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_8.png")
                save_images(Thumbnail(res1,16),f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_16.png")
                save_images(Thumbnail(res1,32),f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_32.png")
                save_images(Thumbnail(res1,64),f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_64.png")
                save_images(ori2,f"experiment/n=1/o1_{str(i + 1).zfill(4)}.png")
                save_images(ori1,f"experiment/n=1/r1_{str(i + 1).zfill(4)}.png")
            else:
                _, c, w, h = images.shape
                # for k in range(n):
                #     save_images(images[k].unsqueeze(0).expand(1,c,w,h),f"experiment/n={str(n+1)}/{i+1}_{str(i*n+k + 1).zfill(4)}_x.png")
                #     save_images(Thumbnail(images[k].unsqueeze(0).expand(1,c,w,h),8),f"experiment/n={str(n)}/x{i+1}_th_{str(i*n+k + 1).zfill(4)}_8.png")
                #     save_images(Thumbnail(images[k].unsqueeze(0).expand(1,c,w,h),16),f"experiment/n={str(n)}/x{i+1}_th_{str(i*n+k + 1).zfill(4)}_16.png")
                #     save_images(Thumbnail(images[k].unsqueeze(0).expand(1,c,w,h),32),f"experiment/n={str(n)}/x{i+1}_th_{str(i*n+k + 1).zfill(4)}_32.png")
                #     save_images(Thumbnail(images[k].unsqueeze(0).expand(1,c,w,h),64),f"experiment/n={str(n)}/x{i+1}_th_{str(i*n+k + 1).zfill(4)}_64.png")
                z = get_vector(images,flag)
                ori = Gmodel(z).detach()
                for k in range(n):
                    save_images(ori[k].unsqueeze(0).expand(1,c,w,h),f"experiment/n={str(n+1)}/{i+1}_{str(i*n+k + 1).zfill(4)}_o.png")
                z_cot,z_th = th_encoder(z)
                l = list(range(1, n))
                l.append(0)
                # l.append(1)
                # l.append(2)
                for k in range(len(l)):
                    temp = z_cot.clone()
                    z_cot[k] = temp[l[k]]
                z1 = z_th + z_cot
                res1 = Gmodel(z1).detach()
                for k in range(n):
                    save_images(res1[k].unsqueeze(0).expand(1,c,w,h),f"experiment/n={str(n+1)}/{i+1}_{str(i*n+k + 1).zfill(4)}_k1.png")
                    # save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),8),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_8.png")
                    # save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),16),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_16.png")
                    # save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),32),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_32.png")
                    # save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),64),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_64.png")
                z_cot,z_th = th_encoder(z1)
                for k in range(len(l)):
                    temp = z_cot.clone()
                    z_cot[l[k]] = temp[k]
                z1 = z_th + z_cot
                ori1 = Gmodel(z1).detach()
                for k in range(n):
                    save_images(ori1[k].unsqueeze(0).expand(1,c,w,h),f"experiment/n={str(n+1)}/{i+1}_{str(i*n+k + 1).zfill(4)}_r1.png")
                    # save_images(ori1[k].unsqueeze(0).expand(1, c, w, h),f"experiment/n={str(n + 1)}/{i + 1}_{str(i * n + k + 1).zfill(4)}_k00.png")
                    # save_images(ori2[k].unsqueeze(0).expand(1,c,w,h),f"experiment/n={str(n)}/r{i+1}_{str(i*n+k + 1).zfill(4)}.png")

                l = list(range(2, n))
                l.append(0)
                l.append(1)
                # l.append(2)
                for k in range(len(l)):
                    temp = z_cot.clone()
                    z_cot[k] = temp[l[k]]
                z1 = z_th + z_cot
                res1 = Gmodel(z1).detach()
                for k in range(n):
                    save_images(res1[k].unsqueeze(0).expand(1, c, w, h),
                                f"experiment/n={str(n + 1)}/{i + 1}_{str(i * n + k + 1).zfill(4)}_k2.png")
                    # save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),8),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_8.png")
                    # save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),16),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_16.png")
                    # save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),32),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_32.png")
                    # save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),64),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_64.png")
                z_cot, z_th = th_encoder(z1)
                for k in range(len(l)):
                    temp = z_cot.clone()
                    z_cot[l[k]] = temp[k]
                z1 = z_th + z_cot
                ori1 = Gmodel(z1).detach()
                for k in range(n):
                    save_images(ori1[k].unsqueeze(0).expand(1, c, w, h),
                                f"experiment/n={str(n + 1)}/{i + 1}_{str(i * n + k + 1).zfill(4)}_r2.png")

                l = list(range(3, n))
                l.append(0)
                l.append(1)
                l.append(2)
                for k in range(len(l)):
                    temp = z_cot.clone()
                    z_cot[k] = temp[l[k]]
                z1 = z_th + z_cot
                res1 = Gmodel(z1).detach()
                for k in range(n):
                    save_images(res1[k].unsqueeze(0).expand(1, c, w, h),
                                f"experiment/n={str(n + 1)}/{i + 1}_{str(i * n + k + 1).zfill(4)}_k3.png")
                    # save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),8),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_8.png")
                    # save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),16),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_16.png")
                    # save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),32),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_32.png")
                    # save_images(Thumbnail(res1[k].unsqueeze(0).expand(1,c,w,h),64),f"experiment/n={str(n)}/y{i+1}_th_{str(i*n+k + 1).zfill(4)}_64.png")
                z_cot, z_th = th_encoder(z1)
                for k in range(len(l)):
                    temp = z_cot.clone()
                    z_cot[l[k]] = temp[k]
                z1 = z_th + z_cot
                ori1 = Gmodel(z1).detach()
                for k in range(n):
                    save_images(ori1[k].unsqueeze(0).expand(1, c, w, h),
                                f"experiment/n={str(n + 1)}/{i + 1}_{str(i * n + k + 1).zfill(4)}_r3.png")


if __name__ == "__main__":
    args = parser.parse_args()
    args.epochs = 500000
    args.batch_size = 24
    args.image_size = 256
    args.dataset_path = r"../../../../dataset/LSUN/lsun/tower"
    time1 = time.time()
    print(args)
    # model = UNet(size=args.img_size)
    # model = nn.DataParallel(model)
    # model = model.to(device)
    # model.load_state_dict(torch.load("models/DDPM_Uncondtional/model64.pt"))  #model_1990001.pt"))
    # model.eval()
    # model = model_single
    th_encoder = Encode(n_block=args.n_block,img_size=[14,512],mode='F')
    th_encoder = th_encoder.to(device)
    th_encoder.load_state_dict(torch.load(f"./checkpoint-en/model_003421.pt"))
    for n in range(8,9):
        sum1=1000
        # if not os.path.exists("experiment"):
        #     os.makedirs("experiment")
        # if os.path.exists(f"experiment/n={n}"):
        #     shutil.rmtree(f"experiment/n={n}")
        # os.makedirs(f"experiment/n={n}")
        generation(args,n,th_encoder,sum1)
    time2 = time.time()
    print(time2-time1,(time2-time1)/8000)
# def generation(args,n,th_encoder,sum1):
#     args.batch_size = n
#     dataset = iter(get_data(args))
#     ToTensor = transforms.ToTensor()
#     flag=True
#     ssim_loss = pytorch_ssim.SSIM()
#     for kkk in range(16):
#         with tqdm(range(int(sum1/n)),ncols=100) as pbar:
#             for i in pbar:
#                 images,_=next(dataset)
#                 images = images.to(device)
#                 if n==1:
#                     z_sample = get_vector(images,flag)
#                     z_cot,z_th = th_encoder(z_sample)
#                     x_sample = torch.randn(tuple(z_th.shape)) * args.temp
#                     x_sample = x_sample.to(device)
#                     x_cot,x_th = th_encoder(x_sample) #x_th,x_cot = th_encoder(x_sample)
#                     z1 = (z_th + x_cot)
#                     z2 = (x_th + z_cot)
#                     res1 = Gmodel(z1).detach()
#                     save_images(res1,f"experiment/n=1/k_{str(i + 1).zfill(4)}.png")
#                 else:
#                     _, c, w, h = images.shape
#                     z = get_vector(images,flag)
#                     z_cot,z_th = th_encoder(z)
#                     l=list([1,0])
#                     for k in range(len(l)):
#                         temp = z_cot.clone()
#                         z_cot[k] = temp[l[k]]
#                     z1 = z_th + z_cot
#                     res1 = Gmodel(z1).detach()
#                     for k in range(n):
#                         save_images(res1[k].unsqueeze(0).expand(1,c,w,h),f"experiment/rec+N/n{kkk+1}_{i+1}_{str(i*n+k + 1).zfill(4)}.png")
   
# if __name__ == "__main__":
#     args = parser.parse_args()
#     args.epochs = 500000
#     args.batch_size = 70
#     args.image_size = 256
#     args.dataset_path = "experiment/pro+N"
#     time1 = time.time()
#     print(args)
#     # model = UNet(size=args.img_size)
#     # model = nn.DataParallel(model)
#     # model = model.to(device)
#     # model.load_state_dict(torch.load("models/DDPM_Uncondtional/model64.pt"))  #model_1990001.pt"))
#     # model.eval()
#     # model = model_single
#     th_encoder = Encode(n_block=args.n_block,img_size=[14,512],mode='F')
#     th_encoder = th_encoder.to(device)
#     th_encoder.load_state_dict(torch.load(f"model_006981.pt"))
#     for n in range(2,3):
#         sum1=1000
#         # if not os.path.exists("experiment"):
#         #     os.makedirs("experiment")
#         # if os.path.exists(f"experiment/n={n}"):
#         #     shutil.rmtree(f"experiment/n={n}")
#         # os.makedirs(f"experiment/n={n}")
#         generation(args,n,th_encoder,sum1)
#     time2 = time.time()
#     print(time2-time1,(time2-time1)/8000)
