from generator import *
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
from collections import deque
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
parser = argparse.ArgumentParser(description="Glow trainer")
parser.add_argument("--batch", default=26, type=int, help="batch size")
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
parser.add_argument("--img_size", default=128, type=int, help="image size")
parser.add_argument("--tmp_size", default=512, type=int, help="temp size")
parser.add_argument("--temp", default=0.7, type=float, help="temperature of sampling")
parser.add_argument("--n_sample", default=4, type=int, help="number of samples")
parser.add_argument("--block", default=16, type=int, help="width of the thumbnail block")
parser.add_argument("--path", metavar="PATH",default="../../../../dataset/celeba/128", type=str, help="Path to image directory") # 参数path/PATH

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
        z_input = z_input.float()
        # print(z_input.dtype)
        for i, encoder in enumerate(self.Fencoders):
            z_f = encoder(z_input) # z^r
            z_lips=z_f
            z_faces=z_input - z_f # z^i
            #z_mean.append(z_input[i].mean(dim=0)) #z^~
        return z_lips,z_faces


def generation(args,n,th_encoder,sum1):
    flag = False
    args.batch_size = n
    dataset = iter(sample_data(args.path,args.batch_size,args.img_size))
    ToTensor = transforms.ToTensor()
    cover = ToTensor(Image.open("../../../../dataset/celeba/128/celeba-128/000009.jpg.jpg"))
    cover = cover.contiguous().view([1, *cover.shape])
    ssim_loss = pytorch_ssim.SSIM()
    with tqdm(range(int(sum1/n)),ncols=150) as pbar:
        for i in pbar:
            images,_ = next(dataset)
            # n_bins = 2.0 ** 8
            images = images.to(device)
            # img = img * 255
            #
            # if args.n_bits < 8:
            #     img = torch.floor(img / 2 ** (8 - args.n_bits))
            #
            # img = img / n_bins - 0.5
            if n==1:
                save_images(images, f"experiment/n=1/x1_{str(i + 1).zfill(4)}.png")
                save_images(Thumbnail(images, 8), f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_8.png")
                save_images(Thumbnail(images, 16), f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_16.png")
                save_images(Thumbnail(images, 32), f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_32.png")
                save_images(Thumbnail(images, 64), f"experiment/n=1/x1_th_{str(i + 1).zfill(4)}_64.png")
                z_sample = get_vectors(images)
                z_cot, z_th = th_encoder(z_sample)
                x_sample = get_vectors(cover)
                x_sample = x_sample.to(device)
                x_cot, x_th = th_encoder(x_sample)  # x_th,x_cot = th_encoder(x_sample)
                z1 = (z_th + x_cot)
                z2 = (x_th + z_cot)
                if flag:
                    z1 = Denoise(z1)
                    z2 = Denoise(z2)
                res1 = get_images(z1).detach()
                res2 = get_images(z2).detach()
                _, z_th = th_encoder(z1)
                z_cot, _ = th_encoder(z2)
                z_th += z_cot
                # if flag:
                #     z_th = Denoise(z_th)
                #     z_sample = Denoise(z_sample)
                ori2 = get_images(z_th).detach()
                ori1 = get_images(z_sample).detach()
                save_images(res1, f"experiment/n=1/y1_{str(i + 1).zfill(4)}.png")
                save_images(res2, f"experiment/n=1/y2_{str(i + 1).zfill(4)}.png")
                save_images(Thumbnail(res1, 8), f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_8.png")
                save_images(Thumbnail(res1, 16), f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_16.png")
                save_images(Thumbnail(res1, 32), f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_32.png")
                save_images(Thumbnail(res1, 64), f"experiment/n=1/y1_th_{str(i + 1).zfill(4)}_64.png")
                save_images(ori2, f"experiment/n=1/o1_{str(i + 1).zfill(4)}.png")
                save_images(ori1, f"experiment/n=1/r1_{str(i + 1).zfill(4)}.png")
            else:
                _, c, w, h = images.shape
                for k in range(n):
                    save_images(images[k].unsqueeze(0).expand(1, c, w, h),
                                f"experiment/n={str(n)}/x{i + 1}_{str(i * n + k + 1).zfill(4)}.png")
                    # save_images(Thumbnail(images[k].unsqueeze(0).expand(1, c, w, h), 8),
                    #             f"experiment/n={str(n)}/x{i + 1}_th_{str(i * n + k + 1).zfill(4)}_8.png")
                    # save_images(Thumbnail(images[k].unsqueeze(0).expand(1, c, w, h), 16),
                    #             f"experiment/n={str(n)}/x{i + 1}_th_{str(i * n + k + 1).zfill(4)}_16.png")
                    # save_images(Thumbnail(images[k].unsqueeze(0).expand(1, c, w, h), 32),
                    #             f"experiment/n={str(n)}/x{i + 1}_th_{str(i * n + k + 1).zfill(4)}_32.png")
                    # save_images(Thumbnail(images[k].unsqueeze(0).expand(1, c, w, h), 64),
                    #             f"experiment/n={str(n)}/x{i + 1}_th_{str(i * n + k + 1).zfill(4)}_64.png")
                z = get_vectors(images)
                x = get_vectors(cover)
                z_cot, z_th = th_encoder(z)
                x_cot, x_th = th_encoder(x)
                res1 = get_images(z_th+x_cot).detach()
                res2 = get_images(z_cot+x_th).detach()
                z1 = (z_th + z_cot)
                res3 = get_images(z1).detach()
                for k in range(n):
                    save_images(res1[k].unsqueeze(0).expand(1, c, w, h),
                                f"experiment/n={str(n)}/y1{i + 1}_{str(i * n + k + 1).zfill(4)}.png")
                    save_images(res2[k].unsqueeze(0).expand(1, c, w, h),
                                f"experiment/n={str(n)}/y2{i + 1}_{str(i * n + k + 1).zfill(4)}.png")
                    save_images(res3[k].unsqueeze(0).expand(1, c, w, h),
                                f"experiment/n={str(n)}/y3{i + 1}_{str(i * n + k + 1).zfill(4)}.png")

                # l = list(range(1, n))
                # l.append(0)
                # for k in range(len(l)):
                #     temp = z_cot.clone()
                #     z_cot[k] = temp[l[k]]
                # z1 = z_th + z_cot
                # if flag:
                #     z1 = Denoise(z1)
                # res1 = get_images(z1).detach()
                # for k in range(n):
                #     save_images(res1[k].unsqueeze(0).expand(1, c, w, h),
                #                 f"experiment/n={str(n)}/y{i + 1}_{str(i * n + k + 1).zfill(4)}.png")
                #     save_images(Thumbnail(res1[k].unsqueeze(0).expand(1, c, w, h), 8),
                #                 f"experiment/n={str(n)}/y{i + 1}_th_{str(i * n + k + 1).zfill(4)}_8.png")
                #     save_images(Thumbnail(res1[k].unsqueeze(0).expand(1, c, w, h), 16),
                #                 f"experiment/n={str(n)}/y{i + 1}_th_{str(i * n + k + 1).zfill(4)}_16.png")
                #     save_images(Thumbnail(res1[k].unsqueeze(0).expand(1, c, w, h), 32),
                #                 f"experiment/n={str(n)}/y{i + 1}_th_{str(i * n + k + 1).zfill(4)}_32.png")
                #     save_images(Thumbnail(res1[k].unsqueeze(0).expand(1, c, w, h), 64),
                #                 f"experiment/n={str(n)}/y{i + 1}_th_{str(i * n + k + 1).zfill(4)}_64.png")
                # z_cot, z_th = th_encoder(z1)
                # for k in range(len(l)):
                #     temp = z_cot.clone()
                #     z_cot[l[k]] = temp[k]
                # z1 = z_th + z_cot
                # # if flag:
                # #     z1 = Denoise(z1)
                # #     z = Denoise(z)
                # ori1 = get_images(z1).detach()
                # ori2 = get_images(z).detach()
                # for k in range(n):
                #     save_images(ori1[k].unsqueeze(0).expand(1, c, w, h),
                #                 f"experiment/n={str(n)}/o{i + 1}_{str(i * n + k + 1).zfill(4)}.png")
                #     save_images(ori2[k].unsqueeze(0).expand(1, c, w, h),
                #                 f"experiment/n={str(n)}/r{i + 1}_{str(i * n + k + 1).zfill(4)}.png")


def save_images(tensor, save_dir):
    # os.makedirs(save_dir, exist_ok=True)
    to_pil = transforms.ToPILImage()
    for idx, ts in enumerate(tensor):
        img = to_pil(ts.cpu())
        img.save(f'{save_dir}_{idx:03d}.png')
def get_vectors(imgs): # 范围[0,1]，tensor
    # print(imgs)
    imgs_resized = torch.nn.functional.interpolate(imgs, size=(args.tmp_size, args.tmp_size), mode='bilinear', align_corners=False)
    latent = pipe.img2vector(imgs_resized)
    latent_1 = latent.view(imgs.shape[0],4,-1)
    latent_1 = latent_1.float()
    # print(imgs.shape,imgs_resized.shape,latent.shape,latent_1.shape)
    return latent_1
def get_images(vectors,flag=False): #输入输出形式与get_vector刚好相反
    vectors = vectors.view(vectors.shape[0],4,int(vectors.shape[2]**0.5), int(vectors.shape[2]**0.5))
    vectors = vectors.to(dtype=pipe.vae.dtype)
    images = pipe.vector2img(vectors,flag=flag)
    # recon_imgs_resized = [img.resize((args.img_size, args.img_size), Image.LANCZOS) for img in images]
    tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size),
                          interpolation=transforms.InterpolationMode.LANCZOS),
        transforms.ToTensor()  # PIL → Tensor，并归一化到 0~1
    ])
    recon_tensor = torch.stack([tf(img) for img in images])
    recon_tensor = recon_tensor.float()
    # print(recon_tensor)
    return recon_tensor
def Denoise(vectors,steps = 20, strength = 0.15):
    vectors = vectors.view(vectors.shape[0], 4, int(vectors.shape[2] ** 0.5), int(vectors.shape[2] ** 0.5))
    # import pandas as pd
    # import os
    # vec_2d = vectors.reshape(vectors.size(0), -1)
    # df = pd.DataFrame(vec_2d.cpu().detach().numpy())
    # df.to_csv('denoised_vectors.csv', index=False, header=False)
    latents = pipe.denoise_latents(vectors, num_inference_steps=steps, strength=strength)
    latents = latents.view(latents.shape[0], 4, latents.shape[2]*latents.shape[3])
    return latents
if __name__ == "__main__":
    args = parser.parse_args()
    args.epochs = 500000
    # args.batch_size = 24
    # args.image_size = 256
    # args.dataset_path = r"../../../../dataset/LSUN/lsun/tower"
    time1 = time.time()
    print(args)
    # model = UNet(size=args.img_size)
    # model = nn.DataParallel(model)
    # model = model.to(device)
    # model.load_state_dict(torch.load("models/DDPM_Uncondtional/model64.pt"))  #model_1990001.pt"))
    # model.eval()
    # model = model_single
    th_encoder = Encode(n_block=args.n_block, img_size=[4, int((args.tmp_size / 8) ** 2)], mode='F')
    th_encoder = th_encoder.to(device)
    th_encoder.load_state_dict(torch.load(f"./checkpoint/model_909001-1-9.5-800.pt"))
    for n in range(8,9):
        sum1 = 8
        # if not os.path.exists("experiment"):
        #     os.makedirs("experiment")
        # if os.path.exists(f"experiment/n={n}"):
        #     shutil.rmtree(f"experiment/n={n}")
        # os.makedirs(f"experiment/n={n}")
        generation(args, n, th_encoder, sum1)
    time2 = time.time()
    print(time2 - time1, (time2 - time1) / 8000)
