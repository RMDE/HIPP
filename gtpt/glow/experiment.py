# import random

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
# import time
# from model import Glow
# from Encode import Encode
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# parser = argparse.ArgumentParser(description="Glow trainer")
# parser.add_argument("--batch", default=9, type=int, help="batch size")
# parser.add_argument("--iter", default=2000000, type=int, help="maximum iterations")
# parser.add_argument(
#     "--n_flow", default=32, type=int, help="number of flows in each block"
# )
# parser.add_argument("--n_block", default=4, type=int, help="number of blocks")
# parser.add_argument(
#     "--no_lu",
#     action="store_true",
#     help="use plain convolution instead of LU decomposed version",
# )
# parser.add_argument(
#     "--affine", action="store_true", help="use affine coupling instead of additive"
# )
# parser.add_argument("--n_bits", default=8, type=int, help="number of bits")
# parser.add_argument("--lr", default=1e-6, type=float, help="learning rate")
# parser.add_argument("--img_size", default=128, type=int, help="image size")
# parser.add_argument("--temp", default=0.7, type=float, help="temperature of sampling")
# parser.add_argument("--n_sample", default=4, type=int, help="number of samples")
# parser.add_argument("--block", default=8, type=int, help="width of the thumbnail block")
# parser.add_argument("--path", metavar="PATH",default="/home/yexi/yx/dataset/celeba/128", type=str, help="Path to image directory") # 参数path/PATH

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
#     dataset = datasets.ImageFolder(path, transform=transform)  # 获取路径下的PIL图像
#     loader = DataLoader(dataset, shuffle=False, batch_size=batch_size,
#                         num_workers=4)  # 所有的训练样本统称epoch，shuffle记录epoch是否为乱序，
#     # batch_size即批大小，有多少次迭代，new_work数据读取进程个数
#     loader = iter(loader)  # 生成迭代器
#     while True:
#         try:
#             yield next(loader) # 第一次调用该函数时会执行上面部分，之后的每次调用只会直接返回迭代器中下一张图像样本

#         except StopIteration:
#             loader = DataLoader(
#                 dataset, shuffle=True, batch_size=batch_size, num_workers=4
#             ) # 当迭代结束后再次重新开始
#             loader = iter(loader)
#             yield next(loader)

# def calc_z_shapes(n_channel, input_size, n_flow, n_block): # reshape后的图像具体size
#     z_shapes = []

#     for i in range(n_block - 1):
#         input_size //= 2
#         n_channel *= 2

#         z_shapes.append((n_channel, input_size, input_size))

#     input_size //= 2
#     z_shapes.append((n_channel * 4, input_size, input_size))

#     return z_shapes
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
# def Generator(args,n,Gmodel,Encoder,sum1):
#     dataset = iter(sample_data(args.path, n, args.img_size))
#     ToTensor = transforms.ToTensor()
#     with tqdm(range(int(sum1/n)),ncols=100) as pbar:
#         for i in pbar:
#             img,_ = next(dataset)
#             n_bins = 2.0 ** 8
#             img = img.to(device)
#             img = img * 255
#             _, c, w, h = img.shape
#             if args.n_bits < 8:
#                 img = torch.floor(img / 2 ** (8 - args.n_bits))

#             img = img / n_bins - 0.5
#             if n == 1:
#                 utils.save_image(
#                     img.cpu().data,
#                     f"experiment/n=1/x1_{str(i + 1).zfill(4)}.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#                 utils.save_image(
#                     Thumbnail(img, 8).cpu().data,
#                     f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_8.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#                 utils.save_image(
#                     Thumbnail(img, 16).cpu().data,
#                     f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_16.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#                 utils.save_image(
#                     Thumbnail(img, 32).cpu().data,
#                     f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_32.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#                 utils.save_image(
#                     Thumbnail(img, 64).cpu().data,
#                     f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_64.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#                 _, _, z_1 = Gmodel(img)
#                 del img
#                 z_cot, z_th = Encoder(z_1)  # z_th,z_cot = th_encoder(z_sample)
#                 r = []
#                 r_shapes = calc_z_shapes(3, args.img_size, args.n_flow, args.n_block)
#                 for x in r_shapes:
#                     x_new = torch.randn(n, *x) * args.temp
#                     x_new = x_new.to(device)
#                     r.append(x_new.to(device))
#                 r_cot, r_th = Encoder(r)  # x_th,x_cot = th_encoder(x_sample)
#                 z1 = []
#                 z2 = []
#                 for j in range(len(z_th)):
#                     z1.append(z_th[j] + r_cot[j])
#                     z2.append(r_th[j] + z_cot[j])
#                 res1 = model_single.reverse(z1)
#                 res2 = model_single.reverse(z2)

#                 utils.save_image(
#                     res1.cpu().data,
#                     f"experiment/n=1/y1_{str(i + 1).zfill(4)}.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#                 utils.save_image(
#                     res2.cpu().data,
#                     f"experiment/n=1/y2_{str(i + 1).zfill(4)}.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#                 utils.save_image(
#                     Thumbnail(res1, 8).cpu().data,
#                     f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_8.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#                 utils.save_image(
#                     Thumbnail(res1, 16).cpu().data,
#                     f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_16.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#                 utils.save_image(
#                     Thumbnail(res1, 32).cpu().data,
#                     f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_32.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#                 utils.save_image(
#                     Thumbnail(res1, 64).cpu().data,
#                     f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_64.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#                 _, z1_th = Encoder(z1)
#                 z1_cot, _ = Encoder(z2)  # x_th,x_cot = th_encoder(x_sample)
#                 z1 = []
#                 for j in range(len(z_th)):
#                     z1.append(z1_th[j] + z1_cot[j])
#                 ori = model_single.reverse(z1)
#                 utils.save_image(
#                     ori.cpu().data,
#                     f"experiment/n=1/o1_{str(i + 1).zfill(4)}.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )

#             else:
#                 _, c, w, h = img.shape
#                 for k in range(n):
#                     utils.save_image(
#                         (img[k].unsqueeze(0).expand(1,c,w,h)).cpu().data,
#                         f"experiment/n={str(n)}/x{i+1}_{str(i*n+k + 1).zfill(4)}.png",
#                         normalize=True,
#                         nrow=10,
#                         value_range=(-0.5, 0.5),
#                     )
#                     utils.save_image(
#                         Thumbnail(img[k].unsqueeze(0).expand(1,c,w,h), 8).cpu().data,
#                         f"experiment/n={str(n)}/x{i+1}_th_{str(i*n+k+1).zfill(4)}_8.png",
#                         normalize=True,
#                         nrow=10,
#                         value_range=(-0.5, 0.5),
#                     )
#                     utils.save_image(
#                         Thumbnail(img[k].unsqueeze(0).expand(1,c,w,h), 16).cpu().data,
#                         f"experiment/n={str(n)}/x{i+1}_th_{str(i*n+k + 1).zfill(4)}_16.png",
#                         normalize=True,
#                         nrow=10,
#                         value_range=(-0.5, 0.5),
#                     )
#                     utils.save_image(
#                         Thumbnail(img[k].unsqueeze(0).expand(1,c,w,h), 32).cpu().data,
#                         f"experiment/n={str(n)}/x{i+1}_th_{str(i*n+k + 1).zfill(4)}_32.png",
#                         normalize=True,
#                         nrow=10,
#                         value_range=(-0.5, 0.5),
#                     )
#                     utils.save_image(
#                         Thumbnail(img[k].unsqueeze(0).expand(1,c,w,h), 64).cpu().data,
#                         f"experiment/n={str(n)}/x{i+1}_th_{str(i*n+k + 1).zfill(4)}_64.png",
#                         normalize=True,
#                         nrow=10,
#                         value_range=(-0.5, 0.5),
#                     )
#                 _, _, z1 = Gmodel(img)
#                 del img
#                 z_cot, z_th = Encoder(z1)
#                 l = list(range(1, n))
#                 l.append(0)
#                 # print(l)
#                 # l = random.sample(l, len(l))
#                 z1 = []
#                 for j in range(len(z_th)):
#                     temp = z_cot[j]
#                     z1_cot = temp.clone()
#                     for k in range(len(l)):
#                         z1_cot[k] = temp[l[k]]
#                         # print(torch.sum(torch.abs(z1_cot[k]-temp[k])))
#                         # print(z1_cot[k].shape,z1_cot.shape)
#                     z1.append(z_th[j] + z1_cot)
#                 del z_cot,z_th,z1_cot,temp
#                 res1 = model_single.reverse(z1)
#                 for k in range(n):
#                     utils.save_image(
#                         (res1[k].unsqueeze(0).expand(1, c, w, h)).cpu().data,
#                         f"experiment/n={str(n)}/y{i+1}_{str(i * n + k + 1).zfill(4)}.png",
#                         normalize=True,
#                         nrow=10,
#                         value_range=(-0.5, 0.5),
#                     )
#                     utils.save_image(
#                         Thumbnail(res1[k].unsqueeze(0).expand(1, c, w, h), 8).cpu().data,
#                         f"experiment/n={str(n)}/y{i+1}_th_{str(i * n + k + 1).zfill(4)}_8.png",
#                         normalize=True,
#                         nrow=10,
#                         value_range=(-0.5, 0.5),
#                     )
#                     utils.save_image(
#                         Thumbnail(res1[k].unsqueeze(0).expand(1, c, w, h), 16).cpu().data,
#                         f"experiment/n={str(n)}/y{i+1}_th_{str(i * n + k + 1).zfill(4)}_16.png",
#                         normalize=True,
#                         nrow=10,
#                         value_range=(-0.5, 0.5),
#                     )
#                     utils.save_image(
#                         Thumbnail(res1[k].unsqueeze(0).expand(1, c, w, h), 32).cpu().data,
#                         f"experiment/n={str(n)}/y{i+1}_th_{str(i * n + k + 1).zfill(4)}_32.png",
#                         normalize=True,
#                         nrow=10,
#                         value_range=(-0.5, 0.5),
#                     )
#                     utils.save_image(
#                         Thumbnail(res1[k].unsqueeze(0).expand(1, c, w, h), 64).cpu().data,
#                         f"experiment/n={str(n)}/y{i+1}_th_{str(i * n + k + 1).zfill(4)}_64.png",
#                         normalize=True,
#                         nrow=10,
#                         value_range=(-0.5, 0.5),
#                     )
#                 del res1
#                 z_cot, z_th = Encoder(z1)
#                 z1 = []
#                 for j in range(len(z_th)):
#                     temp = z_cot[j]
#                     z1_cot = temp.clone()
#                     for k in range(len(l)):
#                         z1_cot[l[k]] = temp[k]
#                         # print(torch.sum(torch.abs(z1_cot[k]-temp[k])))
#                         # print(z1_cot[k].shape,z1_cot.shape)
#                     z1.append(z_th[j] + z1_cot)
#                 del z_cot, z_th, z1_cot, temp
#                 res1 = model_single.reverse(z1)
#                 for k in range(n):
#                     utils.save_image(
#                         (res1[k].unsqueeze(0).expand(1, c, w, h)).cpu().data,
#                         f"experiment/n={str(n)}/o{i + 1}_{str(i * n + k + 1).zfill(4)}.png",
#                         normalize=True,
#                         nrow=10,
#                         value_range=(-0.5, 0.5),
#                     )
#                 del res1,z1



# if __name__ == "__main__":
#     args = parser.parse_args()
#     print(args)
#     time1 = time.time()
#     model_single = Glow(
#         3, args.n_flow, args.n_block, affine=args.affine, conv_lu=not args.no_lu
#     )
#     model = nn.DataParallel(model_single)
#     model.load_state_dict(torch.load("model1_1990001.pt"))  #model_1990001.pt"))
#     model.eval()
#     model = model.to(device)

#     encode = Encode(args.n_block, 128, 'F')
#     encode.load_state_dict(torch.load("checkpoint-en/model_002001.pt"))  # model_1990001.pt"))
#     encode.eval()
#     encode = encode.to(device)
#     n_list = [1,2,3,4,5,6,7,8]
#     sum1 = 1000
#     for n in n_list:
        
#         if not os.path.exists("experiment"):
#             os.makedirs("experiment")
#         if os.path.exists(f"experiment/n={n}"):
#             shutil.rmtree(f"experiment/n={n}")
#         os.makedirs(f"experiment/n={n}")
#         Generator(args,n,model,encode,sum1)
#     time2 = time.time()
#     print(time2-time1,(time2-time1)/8000)
#
# import random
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
# import time
# from model import Glow
# from Encode import Encode
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# parser = argparse.ArgumentParser(description="Glow trainer")
# parser.add_argument("--batch", default=9, type=int, help="batch size")
# parser.add_argument("--iter", default=2000000, type=int, help="maximum iterations")
# parser.add_argument(
#     "--n_flow", default=32, type=int, help="number of flows in each block"
# )
# parser.add_argument("--n_block", default=4, type=int, help="number of blocks")
# parser.add_argument(
#     "--no_lu",
#     action="store_true",
#     help="use plain convolution instead of LU decomposed version",
# )
# parser.add_argument(
#     "--affine", action="store_true", help="use affine coupling instead of additive"
# )
# parser.add_argument("--n_bits", default=8, type=int, help="number of bits")
# parser.add_argument("--lr", default=1e-6, type=float, help="learning rate")
# parser.add_argument("--img_size", default=128, type=int, help="image size")
# parser.add_argument("--temp", default=0.7, type=float, help="temperature of sampling")
# parser.add_argument("--n_sample", default=4, type=int, help="number of samples")
# parser.add_argument("--block", default=8, type=int, help="width of the thumbnail block")
# parser.add_argument("--path", metavar="PATH",default="../../../../dataset/celeba/128", type=str, help="Path to image directory") # 参数path/PATH
#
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
#     dataset = datasets.ImageFolder(path, transform=transform)  # 获取路径下的PIL图像
#     loader = DataLoader(dataset, shuffle=False, batch_size=batch_size,
#                         num_workers=4)  # 所有的训练样本统称epoch，shuffle记录epoch是否为乱序，
#     # batch_size即批大小，有多少次迭代，new_work数据读取进程个数
#     loader = iter(loader)  # 生成迭代器
#     while True:
#         try:
#             yield next(loader) # 第一次调用该函数时会执行上面部分，之后的每次调用只会直接返回迭代器中下一张图像样本
#
#         except StopIteration:
#             loader = DataLoader(
#                 dataset, shuffle=True, batch_size=batch_size, num_workers=4
#             ) # 当迭代结束后再次重新开始
#             loader = iter(loader)
#             yield next(loader)
#
# def calc_z_shapes(n_channel, input_size, n_flow, n_block): # reshape后的图像具体size
#     z_shapes = []
#
#     for i in range(n_block - 1):
#         input_size //= 2
#         n_channel *= 2
#
#         z_shapes.append((n_channel, input_size, input_size))
#
#     input_size //= 2
#     z_shapes.append((n_channel * 4, input_size, input_size))
#
#     return z_shapes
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
# def Generator(args,n,Gmodel,Encoder,sum1):
#     dataset = iter(sample_data(args.path, n, args.img_size))
#     ToTensor = transforms.ToTensor()
#     with tqdm(range(int(sum1/n)),ncols=100) as pbar:
#         for i in pbar:
#             img,_ = next(dataset)
#             n_bins = 2.0 ** 8
#             img = img.to(device)
#             img = img * 255
#             _, c, w, h = img.shape
#             if args.n_bits < 8:
#                 img = torch.floor(img / 2 ** (8 - args.n_bits))
#
#             img = img / n_bins - 0.5
#             if n == 1:
#                 _, _, z_1 = Gmodel(img)
#                 del img
#                 z_cot, z_th = Encoder(z_1)  # z_th,z_cot = th_encoder(z_sample)
#                 r = []
#                 r_shapes = calc_z_shapes(3, args.img_size, args.n_flow, args.n_block)
#                 for x in r_shapes:
#                     x_new = torch.randn(n, *x) * args.temp
#                     x_new = x_new.to(device)
#                     r.append(x_new.to(device))
#                 r_cot, r_th = Encoder(r)  # x_th,x_cot = th_encoder(x_sample)
#                 z1 = []
#                 z2 = []
#                 for j in range(len(z_th)):
#                     z1.append(z_th[j] + r_cot[j])
#                     z2.append(r_th[j] + z_cot[j])
#                 res1 = model_single.reverse(z1)
#                 res2 = model_single.reverse(z2)
#
#                 utils.save_image(
#                     res1.cpu().data,
#                     f"experiment/n=1/k1_{str(i + 1).zfill(4)}.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#
#             else:
#                 _, c, w, h = img.shape
#                 _, _, z1 = Gmodel(img)
#                 del img
#                 z_cot, z_th = Encoder(z1)
#                 l = list(range(5, n))
#                 l.append(0)
#                 l.append(1)
#                 l.append(2)
#                 l.append(3)
#                 l.append(4)
#                 # print(l)
#                 # l = random.sample(l, len(l))
#                 z1 = []
#                 for j in range(len(z_th)):
#                     temp = z_cot[j]
#                     z1_cot = temp.clone()
#                     for k in range(len(l)):
#                         z1_cot[k] = temp[l[k]]
#                         # print(torch.sum(torch.abs(z1_cot[k]-temp[k])))
#                         # print(z1_cot[k].shape,z1_cot.shape)
#                     z1.append(z_th[j] + z1_cot)
#                 del z_cot,z_th,z1_cot,temp
#                 res1 = model_single.reverse(z1)
#                 del z1
#                 for k in range(n):
#                     utils.save_image(
#                         (res1[k].unsqueeze(0).expand(1, c, w, h)).cpu().data,
#                         f"experiment/n={str(n)}/k3_{i+1}_{str(i * n + k + 1).zfill(4)}.png",
#                         normalize=True,
#                         nrow=10,
#                         value_range=(-0.5, 0.5),
#                     )
#                 del res1
#
#
#
# if __name__ == "__main__":
#     args = parser.parse_args()
#     print(args)
#     time1 = time.time()
#     model_single = Glow(
#         3, args.n_flow, args.n_block, affine=args.affine, conv_lu=not args.no_lu
#     )
#     model = nn.DataParallel(model_single)
#     model.load_state_dict(torch.load("model1_1990001.pt"))  #model_1990001.pt"))
#     model.eval()
#     model = model.to(device)
#
#     encode = Encode(args.n_block, 128, 'F')
#     encode.load_state_dict(torch.load("checkpoint-en/model-1.pt"))  # model_1990001.pt"))
#     encode.eval()
#     encode = encode.to(device)
#     n_list = [8]
#     sum1 = 1000
#     for n in n_list:
#
#         # if not os.path.exists("experiment"):
#         #     os.makedirs("experiment")
#         # if os.path.exists(f"experiment/n={n}"):
#         #     shutil.rmtree(f"experiment/n={n}")
#         # os.makedirs(f"experiment/n={n}")
#         Generator(args,n,model,encode,sum1)
#     time2 = time.time()
#     print(time2-time1,(time2-time1)/8000)

# import random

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
# import time
# from model import Glow
# from Encode import Encode
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# parser = argparse.ArgumentParser(description="Glow trainer")
# parser.add_argument("--batch", default=9, type=int, help="batch size")
# parser.add_argument("--iter", default=2000000, type=int, help="maximum iterations")
# parser.add_argument(
#     "--n_flow", default=32, type=int, help="number of flows in each block"
# )
# parser.add_argument("--n_block", default=4, type=int, help="number of blocks")
# parser.add_argument(
#     "--no_lu",
#     action="store_true",
#     help="use plain convolution instead of LU decomposed version",
# )
# parser.add_argument(
#     "--affine", action="store_true", help="use affine coupling instead of additive"
# )
# parser.add_argument("--n_bits", default=8, type=int, help="number of bits")
# parser.add_argument("--lr", default=1e-6, type=float, help="learning rate")
# parser.add_argument("--img_size", default=128, type=int, help="image size")
# parser.add_argument("--temp", default=0.7, type=float, help="temperature of sampling")
# parser.add_argument("--n_sample", default=4, type=int, help="number of samples")
# parser.add_argument("--block", default=8, type=int, help="width of the thumbnail block")
# parser.add_argument("--path", metavar="PATH",default="../../../../dataset/celeba/128", type=str, help="Path to image directory") # 参数path/PATH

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
#     dataset = datasets.ImageFolder(path, transform=transform)  # 获取路径下的PIL图像
#     loader = DataLoader(dataset, shuffle=False, batch_size=batch_size,
#                         num_workers=4)  # 所有的训练样本统称epoch，shuffle记录epoch是否为乱序，
#     # batch_size即批大小，有多少次迭代，new_work数据读取进程个数
#     loader = iter(loader)  # 生成迭代器
#     while True:
#         try:
#             yield next(loader) # 第一次调用该函数时会执行上面部分，之后的每次调用只会直接返回迭代器中下一张图像样本

#         except StopIteration:
#             loader = DataLoader(
#                 dataset, shuffle=True, batch_size=batch_size, num_workers=4
#             ) # 当迭代结束后再次重新开始
#             loader = iter(loader)
#             yield next(loader)

# def calc_z_shapes(n_channel, input_size, n_flow, n_block): # reshape后的图像具体size
#     z_shapes = []

#     for i in range(n_block - 1):
#         input_size //= 2
#         n_channel *= 2

#         z_shapes.append((n_channel, input_size, input_size))

#     input_size //= 2
#     z_shapes.append((n_channel * 4, input_size, input_size))

#     return z_shapes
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
# def Generator(args,n,Gmodel,Encoder,sum1):
#     dataset = iter(sample_data(args.path, n, args.img_size))
#     ToTensor = transforms.ToTensor()
#     mse = nn.MSELoss()
#     l_list=list([[0,0,0,0,0,0,0,0],[1,1,1,1,1,1,1,1],[2,2,2,2,2,2,2,2],[3,3,3,3,3,3,3,3],[4,4,4,4,4,4,4,4],[5,5,5,5,5,5,5,5],[6,6,6,6,6,6,6,6],[7,7,7,7,7,7,7,7]])
#     loss = [0.0]*64
#     # loss = loss.to(device)
#     with tqdm(range(int(sum1/n)),ncols=100) as pbar:
#         for i in pbar:
#             img,_ = next(dataset)
#             n_bins = 2.0 ** 8
#             img = img.to(device)
#             img = img * 255
#             _, c, w, h = img.shape
#             if args.n_bits < 8:
#                 img = torch.floor(img / 2 ** (8 - args.n_bits))

#             img = img / n_bins - 0.5

#             _, c, w, h = img.shape
#             _, _, z1 = Gmodel(img)
#             # del img
#             # z_cot, z_th = Encoder(z1)
#             for index in range(8):
#                 _, _, z1 = Gmodel(img)
#                 z_cot, z_th = Encoder(z1)
#                 del z1
#                 l = list(l_list[index])
#                 z2 = []
#                 for j in range(len(z_th)):
#                     temp = z_cot[j]
#                     z1_cot = temp.clone()
#                     for k in range(len(l)):
#                         loss[index*8+k] += mse(z1_cot[k],temp[l[k]]).item()
#                         z1_cot[k] = temp[l[k]]
#                         # print(torch.sum(torch.abs(z1_cot[k]-temp[k])))
#                         # print(z1_cot[k].shape,z1_cot.shape)
#                     z2.append(z_th[j] + z1_cot)
#                     # print(z_th[j]+z1_cot-z1[j])2001.pt
#                 del z_cot,z_th
#                 del z1_cot,temp
#                 # for j in range(len(z1)):
#                 #     loss[index] += mse(z1[j],z2[j])
#                     # print(mse(z1[j][0],z2[j][0]))
#                 # del z1
#                 res1 = model_single.reverse(z2)
#                 del z2
#                 for k in range(n):
#                     utils.save_image(
#                         (res1[k].unsqueeze(0).expand(1, c, w, h)).cpu().data,
#                         f"experiment/n={str(n)}/cot{index}_{i+1}_{str(i * n + k + 1).zfill(4)}.png",
#                         normalize=True,
#                         nrow=10,
#                         value_range=(-0.5, 0.5),
#                     )
#                 del res1
#                 # res1 = model_single.reverse(z_cot)
#                 # res2 = model_single.reverse(z_th)
#                 # # del z2
#                 # for k in range(n):
#                 #     utils.save_image(
#                 #         (res1[k].unsqueeze(0).expand(1, c, w, h)).cpu().data,
#                 #         f"experiment/n={str(n)}/cot_{i+1}_{str(i * n + k + 1).zfill(4)}.png",
#                 #         normalize=True,
#                 #         nrow=10,
#                 #         value_range=(-0.5, 0.5),
#                 #     )
#                 #     utils.save_image(
#                 #         (res2[k].unsqueeze(0).expand(1, c, w, h)).cpu().data,
#                 #         f"experiment/n={str(n)}/th_{i+1}_{str(i * n + k + 1).zfill(4)}.png",
#                 #         normalize=True,
#                 #         nrow=10,
#                 #         value_range=(-0.5, 0.5),
#                 #     )
#                 #     utils.save_image(
#                 #         (res1[k]+res2[k].unsqueeze(0).expand(1, c, w, h)).cpu().data,
#                 #         f"experiment/n={str(n)}/x+_{i+1}_{str(i * n + k + 1).zfill(4)}.png",
#                 #         normalize=True,
#                 #         nrow=10,
#                 #         value_range=(-0.5, 0.5),
#                 #     )
#                 del res1
#         print(loss)



# if __name__ == "__main__":
#     args = parser.parse_args()
#     print(args)
#     time1 = time.time()
#     model_single = Glow(
#         3, args.n_flow, args.n_block, affine=args.affine, conv_lu=not args.no_lu
#     )
#     model = nn.DataParallel(model_single)
#     model.load_state_dict(torch.load("model1_1990001.pt"))  #model_1990001.pt"))
#     model.eval()
#     model = model.to(device)

#     encode = Encode(args.n_block, 128, 'F')
#     encode.load_state_dict(torch.load("checkpoint-en/model-1.pt"))  # model_1990001.pt"))
#     encode.eval()
#     encode = encode.to(device)
#     n_list = [1]
#     sum1 = 1000
#     for n in n_list:
        
#         # if not os.path.exists("experiment"):
#         #     os.makedirs("experiment")
#         # if os.path.exists(f"experiment/n={n}"):
#         #     shutil.rmtree(f"experiment/n={n}")
#         # os.makedirs(f"experiment/n={n}")
#         Generator(args,n,model,encode,sum1)
#     time2 = time.time()
#     print(time2-time1,(time2-time1)/8000)

# import random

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
# import time
# from model import Glow
# from Encode import Encode
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# parser = argparse.ArgumentParser(description="Glow trainer")
# parser.add_argument("--batch", default=9, type=int, help="batch size")
# parser.add_argument("--iter", default=2000000, type=int, help="maximum iterations")
# parser.add_argument(
#     "--n_flow", default=32, type=int, help="number of flows in each block"
# )
# parser.add_argument("--n_block", default=4, type=int, help="number of blocks")
# parser.add_argument(
#     "--no_lu",
#     action="store_true",
#     help="use plain convolution instead of LU decomposed version",
# )
# parser.add_argument(
#     "--affine", action="store_true", help="use affine coupling instead of additive"
# )
# parser.add_argument("--n_bits", default=8, type=int, help="number of bits")
# parser.add_argument("--lr", default=1e-6, type=float, help="learning rate")
# parser.add_argument("--img_size", default=128, type=int, help="image size")
# parser.add_argument("--temp", default=0.7, type=float, help="temperature of sampling")
# parser.add_argument("--n_sample", default=4, type=int, help="number of samples")
# parser.add_argument("--block", default=8, type=int, help="width of the thumbnail block")
# parser.add_argument("--path", metavar="PATH",default="experiment/pro+N", type=str, help="Path to image directory") # 参数path/PATH

# def sample_data(path, batch_size, image_size): # 采样
#     transform = transforms.Compose( # 遍历进行多步图像变换
#         [
#             transforms.Resize(image_size), # 将短边缩放成size大小，长边按比例缩放
#             # transforms.Resize((image_size, image_size)),
#             transforms.CenterCrop(image_size), # 从图片中心开始沿两边裁剪，裁剪后的图片大小为（size*size）
#             # transforms.RandomHorizontalFlip(), # 随机水平翻转
#             transforms.ToTensor(), # 将原始的PILImage格式或者numpy.array格式的数据格式化为可被pytorch快速处理的张量类型(C*H*W)在[0.0, 1.0]
#         ]
#     )
#     dataset = datasets.ImageFolder(path, transform=transform)  # 获取路径下的PIL图像
#     loader = DataLoader(dataset, shuffle=False, batch_size=batch_size,
#                         num_workers=4)  # 所有的训练样本统称epoch，shuffle记录epoch是否为乱序，
#     # batch_size即批大小，有多少次迭代，new_work数据读取进程个数
#     loader = iter(loader)  # 生成迭代器
#     while True:
#         try:
#             yield next(loader) # 第一次调用该函数时会执行上面部分，之后的每次调用只会直接返回迭代器中下一张图像样本

#         except StopIteration:
#             loader = DataLoader(
#                 dataset, shuffle=True, batch_size=batch_size, num_workers=4
#             ) # 当迭代结束后再次重新开始
#             loader = iter(loader)
#             yield next(loader)

# def calc_z_shapes(n_channel, input_size, n_flow, n_block): # reshape后的图像具体size
#     z_shapes = []

#     for i in range(n_block - 1):
#         input_size //= 2
#         n_channel *= 2

#         z_shapes.append((n_channel, input_size, input_size))

#     input_size //= 2
#     z_shapes.append((n_channel * 4, input_size, input_size))

#     return z_shapes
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
# def Generator(args,n,Gmodel,Encoder,sum1):
#     dataset = iter(sample_data(args.path, n, args.img_size))
#     ToTensor = transforms.ToTensor()
#     for kkk in range(16):
#         with tqdm(range(int(1000/n)),ncols=100) as pbar:
#             for i in pbar:
#                 img,_ = next(dataset)
#                 n_bins = 2.0 ** 8
#                 img = img.to(device)
#                 img = img * 255
#                 _, c, w, h = img.shape
#                 if args.n_bits < 8:
#                     img = torch.floor(img / 2 ** (8 - args.n_bits))

#                 img = img / n_bins - 0.5
#                 if n == 1:
#                     pass

#                 else:
#                     _, c, w, h = img.shape
#                     _, _, z1 = Gmodel(img)
#                     # res1 = model_single.reverse(z1)
#                     # for k in range(n):
#                     #     utils.save_image(
#                     #         (img[k].unsqueeze(0).expand(1, c, w, h)).cpu().data,
#                     #         f"experiment/rec+N/y1_{i+1}_{str(i * n + k + 1).zfill(4)}.png",
#                     #         normalize=True,
#                     #         nrow=10,
#                     #         value_range=(-0.5, 0.5),
#                     #     )
#                     del img
#                     z_cot, z_th = Encoder(z1)
#                     l = list([1,0])
#                     # print(l)
#                     # l = random.sample(l, len(l))
#                     z1 = []
#                     for j in range(len(z_th)):
#                         temp = z_cot[j]
#                         z1_cot = temp.clone()
#                         for k in range(len(l)):
#                             z1_cot[k] = temp[l[k]]
#                             # print(torch.sum(torch.abs(z1_cot[k]-temp[k])))
#                             # print(z1_cot[k].shape,z1_cot.shape)
#                         z1.append(z_th[j] + z1_cot)
#                     del z_cot,z_th,z1_cot,temp
#                     res1 = model_single.reverse(z1)
#                     del z1
#                     for k in range(n):
#                         utils.save_image(
#                             (res1[k].unsqueeze(0).expand(1, c, w, h)).cpu().data,
#                             f"experiment/rec+N/n{kkk+1}_{str(i+1).zfill(3)}_{str(i * n + k + 1).zfill(4)}.png",
#                             normalize=True,
#                             nrow=10,
#                             value_range=(-0.5, 0.5),
#                         )
#                     del res1



# if __name__ == "__main__":
#     args = parser.parse_args()
#     print(args)
#     time1 = time.time()
#     model_single = Glow(
#         3, args.n_flow, args.n_block, affine=args.affine, conv_lu=not args.no_lu
#     )
#     model = nn.DataParallel(model_single)
#     model.load_state_dict(torch.load("model1_1990001.pt"))  #model_1990001.pt"))
#     model.eval()
#     model = model.to(device)

#     encode = Encode(args.n_block, 128, 'F')
#     encode.load_state_dict(torch.load("checkpoint-en/model_002001.pt"))  # model_1990001.pt"))
#     encode.eval()
#     encode = encode.to(device)
#     n_list = [2]
#     sum1 = 16000
#     for n in n_list:
        
#         # if not os.path.exists("experiment"):
#         #     os.makedirs("experiment")
#         # if os.path.exists(f"experiment/n={n}"):
#         #     shutil.rmtree(f"experiment/n={n}")
#         # os.makedirs(f"experiment/n={n}")
#         Generator(args,n,model,encode,sum1)
#     time2 = time.time()
#     print(time2-time1,(time2-time1)/8000)


# # 生成cot
# import random
#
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
# import time
# from model import Glow
# from Encode import Encode
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# parser = argparse.ArgumentParser(description="Glow trainer")
# parser.add_argument("--batch", default=9, type=int, help="batch size")
# parser.add_argument("--iter", default=2000000, type=int, help="maximum iterations")
# parser.add_argument(
#     "--n_flow", default=32, type=int, help="number of flows in each block"
# )
# parser.add_argument("--n_block", default=4, type=int, help="number of blocks")
# parser.add_argument(
#     "--no_lu",
#     action="store_true",
#     help="use plain convolution instead of LU decomposed version",
# )
# parser.add_argument(
#     "--affine", action="store_true", help="use affine coupling instead of additive"
# )
# parser.add_argument("--n_bits", default=8, type=int, help="number of bits")
# parser.add_argument("--lr", default=1e-6, type=float, help="learning rate")
# parser.add_argument("--img_size", default=128, type=int, help="image size")
# parser.add_argument("--temp", default=0.7, type=float, help="temperature of sampling")
# parser.add_argument("--n_sample", default=4, type=int, help="number of samples")
# parser.add_argument("--block", default=8, type=int, help="width of the thumbnail block")
# parser.add_argument("--path", metavar="PATH",default="../../../../dataset/celeba/128", type=str, help="Path to image directory") # 参数path/PATH
#
# def sample_data(path, batch_size, image_size): # 采样
#     transform = transforms.Compose( # 遍历进行多步图像变换
#         [
#             transforms.Resize(image_size), # 将短边缩放成size大小，长边按比例缩放
#             # transforms.Resize((image_size, image_size)),
#             transforms.CenterCrop(image_size), # 从图片中心开始沿两边裁剪，裁剪后的图片大小为（size*size）
#             # transforms.RandomHorizontalFlip(), # 随机水平翻转
#             transforms.ToTensor(), # 将原始的PILImage格式或者numpy.array格式的数据格式化为可被pytorch快速处理的张量类型(C*H*W)在[0.0, 1.0]
#         ]
#     )
#     dataset = datasets.ImageFolder(path, transform=transform)  # 获取路径下的PIL图像
#     loader = DataLoader(dataset, shuffle=False, batch_size=batch_size,
#                         num_workers=4)  # 所有的训练样本统称epoch，shuffle记录epoch是否为乱序，
#     # batch_size即批大小，有多少次迭代，new_work数据读取进程个数
#     loader = iter(loader)  # 生成迭代器
#     while True:
#         try:
#             yield next(loader) # 第一次调用该函数时会执行上面部分，之后的每次调用只会直接返回迭代器中下一张图像样本
#
#         except StopIteration:
#             loader = DataLoader(
#                 dataset, shuffle=True, batch_size=batch_size, num_workers=4
#             ) # 当迭代结束后再次重新开始
#             loader = iter(loader)
#             yield next(loader)
#
# def calc_z_shapes(n_channel, input_size, n_flow, n_block): # reshape后的图像具体size
#     z_shapes = []
#
#     for i in range(n_block - 1):
#         input_size //= 2
#         n_channel *= 2
#
#         z_shapes.append((n_channel, input_size, input_size))
#
#     input_size //= 2
#     z_shapes.append((n_channel * 4, input_size, input_size))
#
#     return z_shapes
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
# def Generator(args,n,Gmodel,Encoder,sum1):
#     dataset = iter(sample_data(args.path, n, args.img_size))
#     ToTensor = transforms.ToTensor()
#     mse = nn.MSELoss()
#     l_list=list([[0,0,0,0,0,0,0,0],[1,1,1,1,1,1,1,1],[2,2,2,2,2,2,2,2],[3,3,3,3,3,3,3,3],[4,4,4,4,4,4,4,4],[5,5,5,5,5,5,5,5],[6,6,6,6,6,6,6,6],[7,7,7,7,7,7,7,7]])
#     loss = [0.0]*64
#     # loss = loss.to(device)
#     with tqdm(range(int(sum1/n)),ncols=100) as pbar:
#         for i in pbar:
#             img,_ = next(dataset)
#             n_bins = 2.0 ** 8
#             img = img.to(device)
#             img = img * 255
#             _, c, w, h = img.shape
#             if args.n_bits < 8:
#                 img = torch.floor(img / 2 ** (8 - args.n_bits))
#
#             img = img / n_bins - 0.5
#             if n == 1:
#                 _, _, z_1 = Gmodel(img)
#                 utils.save_image(
#                     img.cpu().data,
#                     f"../stego/HiNet/image/ori/ori/{str(i + 1).zfill(5)}.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#                 del img
#                 z_cot, z_th = Encoder(z_1)  # z_th,z_cot = th_encoder(z_sample)
#                 r = []
#                 r_shapes = calc_z_shapes(3, args.img_size, args.n_flow, args.n_block)
#                 for x in r_shapes:
#                     x_new = torch.randn(n, *x) * args.temp
#                     x_new = x_new.to(device)
#                     r.append(x_new.to(device))
#                 r_cot, r_th = Encoder(r)  # x_th,x_cot = th_encoder(x_sample)
#                 z1 = []
#                 z2 = []
#                 for j in range(len(z_th)):
#                     z1.append(z_th[j] + r_cot[j])
#                     z2.append(r_th[j] + z_cot[j])
#                 res1 = model_single.reverse(z1)
#                 res2 = model_single.reverse(z_cot)
#
#                 utils.save_image(
#                     res1.cpu().data,
#                     f"../stego/HiNet/image/dataset/{str(i + 1).zfill(5)}0.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#                 utils.save_image(
#                     res2.cpu().data,
#                     f"../stego/HiNet/image/dataset/{str(i + 1).zfill(5)}1.png",
#                     normalize=True,
#                     nrow=10,
#                     value_range=(-0.5, 0.5),
#                 )
#
#
# if __name__ == "__main__":
#     args = parser.parse_args()
#     print(args)
#     time1 = time.time()
#     model_single = Glow(
#         3, args.n_flow, args.n_block, affine=args.affine, conv_lu=not args.no_lu
#     )
#     model = nn.DataParallel(model_single)
#     model.load_state_dict(torch.load("model1_1990001.pt"))  #model_1990001.pt"))
#     model.eval()
#     model = model.to(device)
#
#     encode = Encode(args.n_block, 128, 'F')
#     encode.load_state_dict(torch.load("checkpoint-en/model-1.pt"))  # model_1990001.pt"))
#     encode.eval()
#     encode = encode.to(device)
#     n_list = [1]
#     sum1 = 1000
#     for n in n_list:
#
#         # if not os.path.exists("experiment"):
#         #     os.makedirs("experiment")
#         # if os.path.exists(f"experiment/n={n}"):
#         #     shutil.rmtree(f"experiment/n={n}")
#         # os.makedirs(f"experiment/n={n}")
#         Generator(args,n,model,encode,sum1)
#     time2 = time.time()
#     print(time2-time1,(time2-time1)/8000)

# 测试隐写恢复效果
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

def sample_data(path, batch_size, image_size): # 采样
    transform = transforms.Compose( # 遍历进行多步图像变换
        [
            transforms.Resize(image_size), # 将短边缩放成size大小，长边按比例缩放
            # transforms.Resize((image_size, image_size)),
            transforms.CenterCrop(image_size), # 从图片中心开始沿两边裁剪，裁剪后的图片大小为（size*size）
            # transforms.RandomHorizontalFlip(), # 随机水平翻转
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
def Generator(args,n,Gmodel,Encoder,sum1):
    ssim_loss = pytorch_ssim.SSIM()
    stegs = iter(sample_data("../stego/HiNet/image/ori", n, args.img_size))
    cotent = iter(sample_data("../stego/HiNet/image/secret-rev", n, args.img_size))
    oris = iter(sample_data("../stego/HiNet/image/secret", n, args.img_size))
    ToTensor = transforms.ToTensor()
    mse = nn.MSELoss()
    ssim = 0
    # loss = loss.to(device)
    with tqdm(range(int(sum1/n)),ncols=100) as pbar:
        for i in pbar:
            img,_ = next(stegs)
            n_bins = 2.0 ** 8
            img = img.to(device)
            img = img * 255
            _, c, w, h = img.shape
            if args.n_bits < 8:
                img = torch.floor(img / 2 ** (8 - args.n_bits))
            img = img / n_bins - 0.5
            cot, _ = next(cotent)
            n_bins = 2.0 ** 8
            cot = cot.to(device)
            cot = cot * 255
            _, c, w, h = cot.shape
            if args.n_bits < 8:
                cot = torch.floor(cot / 2 ** (8 - args.n_bits))
            cot = cot / n_bins - 0.5
            ori, _ = next(oris)
            n_bins = 2.0 ** 8
            ori = ori.to(device)
            ori = ori * 255
            _, c, w, h = ori.shape
            if args.n_bits < 8:
                ori = torch.floor(ori / 2 ** (8 - args.n_bits))
            ori = ori / n_bins - 0.5
            _, _, z_1 = Gmodel(img)
            _, _, z_cot = Gmodel(cot)
            _, _, cot_ori = Gmodel(ori)
            z1_cot,z1_th = Encoder(z_1)
            z1 = []
            z2 = []
            for j in range(len(z1_cot)):
                z2.append(z_cot[j] + z1_th[j])
                z1.append(z1_th[j] + cot_ori[j])
            res1 = model_single.reverse(z2)
            res2 = model_single.reverse(z1)
            ssim += ssim_loss(img, res2).item()
            # _,_, z_cot = Gmodel(cot)
            # _, z_th = Encoder(z_1)  # z_th,z_cot = th_encoder(z_sample)
            # z1 = []
            # for j in range(len(z_th)):
            #     z1.append(z_th[j] + z_cot[j])
            # res1 = model_single.reverse(z1)
            # ssim += ssim_loss(img,res1).item()
            utils.save_image(
                res2.cpu().data,
                f"../stego/HiNet/image/{str(i + 1).zfill(5)}0.png",
                normalize=True,
                nrow=10,
                value_range=(-0.5, 0.5),
            )
            utils.save_image(
                res1.cpu().data,
                f"../stego/HiNet/image/{str(i + 1).zfill(5)}1.png",
                normalize=True,
                nrow=10,
                value_range=(-0.5, 0.5),
            )
    print(ssim / sum1)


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
    n_list = [1]
    sum1 = 1
    for n in n_list:

        # if not os.path.exists("experiment"):
        #     os.makedirs("experiment")
        # if os.path.exists(f"experiment/n={n}"):
        #     shutil.rmtree(f"experiment/n={n}")
        # os.makedirs(f"experiment/n={n}")
        Generator(args,n,model,encode,sum1)
    time2 = time.time()
    print(time2-time1,(time2-time1)/8000)