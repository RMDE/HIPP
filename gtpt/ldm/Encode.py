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


def evaluation(args,LDMpipe):
    dataset = iter(sample_data(args.path,args.batch,args.img_size))
    ToTensor = transforms.ToTensor()
    th_encoder = Encode(n_block=args.n_block,img_size=[4,int((args.tmp_size/8)**2)],mode='F')
    th_encoder = th_encoder.to(device)
    # th_encoder.load_state_dict(torch.load("checkpoint-en/model_130001.pt"))  # model_1990001.pt"))
    # th_encoder.eval()
    th_encoder = th_encoder.to(device)
    th_optimizer = optim.Adam(th_encoder.parameters(), lr=args.lr)
    Loss = nn.MSELoss()
    ssim_loss = pytorch_ssim.SSIM()

    origin = ToTensor(Image.open("../../../../dataset/celeba/128/celeba-128/000004.jpg.jpg"))
    cover = ToTensor(Image.open("../../../../dataset/celeba/128/celeba-128/000009.jpg.jpg"))
    # origin = origin.to(device)
    # print(origin.shape)
    origin = origin.contiguous().view([1, *origin.shape])
    cover = cover.contiguous().view([1, *cover.shape])
    ckpt_queue = deque(maxlen=10)
    with tqdm(range(args.iter),ncols=150) as pbar:
        for i in pbar:
            img,_ = next(dataset)
            # n_bins = 2.0 ** 8
            img = img.to(device)
            # img = img * 255
            #
            # if args.n_bits < 8:
            #     img = torch.floor(img / 2 ** (8 - args.n_bits))
            #
            # img = img / n_bins - 0.5
            if i == 0:
                with torch.no_grad():
                    z = get_vectors(img)
                    z_th, _ = th_encoder(z)
                continue
            '''calculate the loss'''
            loss_th = 0
            th_z = get_vectors(Thumbnail(img, args.block*int(args.tmp_size/args.img_size)))
            _, z_th = th_encoder(th_z) # z_th, _ = th_encoder(th_z)
            del th_z
            # for j in range(int(np.log2(args.block))):
            #     _,_,tmp = Gmodel(Thumbnail(img,2**(j)))
            #     _, th_th = th_encoder(tmp) #th_th,_ = th_encoder(tmp)
            #     for n in range(len(th_z)):
            #         loss_th += Loss(z_th[n],th_th[n])
            z = get_vectors(img)
            _,th_th = th_encoder(z)
            del img
            for n in range(len(z_th)):
                loss_th += Loss(z_th[n],th_th[n])
            del th_th
            z_cot, z_th = th_encoder(z) #z_th, z_cot = th_encoder(z)
            # x_sample = torch.randn(tuple(z_th.shape)) * args.temp
            # x_sample = x_sample.to(device)
            indices = torch.randperm(z.shape[0])
            x_sample = z[indices]
            x_cot, x_th = th_encoder(x_sample)  # x_th, x_cot = th_encoder(x_sample)
            # del x_sample, x_new
            z1 = z_th + x_cot
            z2 = x_th + z_cot
            del x_cot, z_cot
            loss_rec = 0
            loss_dis = 0
            _, z1_th = th_encoder(z1)  # z1_th, _ = th_encoder(z1)
            _, z2_th = th_encoder(z2)  # z2_th, _ = th_encoder(z2)
            loss_rec += Loss(z_th, z1_th) + Loss(x_th, z2_th)
            loss_dis += Loss(z1, z)  # loss_dis += Loss(z1[n], z[n])
            del z1, z2, z1_th, z_th, z2_th, z

            loss = loss_th + 9.5 * loss_dis + 800 * loss_rec  ##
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
            if i % 1000 == 1:
                with torch.no_grad():
                    th_encoder.eval()
                    z_sample = get_vectors(origin)
                    x_sample = get_vectors(cover)
                    z_cot, z_th = th_encoder(z_sample)
                    # x_sample = torch.randn(tuple(z_th.shape)) * args.temp
                    # x_sample = x_sample.to(device)
                    x_cot, x_th = th_encoder(x_sample)  # x_th,x_cot = th_encoder(x_sample)
                    z1 = (z_th + x_cot)
                    z2 = (x_th + z_cot)
                    res1 = get_images(z1).detach()
                    res2 = get_images(z2).detach()
                    _, z_th = th_encoder(z1)  # z_th, _ = th_encoder(z1)
                    z_cot, _ = th_encoder(z2)  # _,z_cot = th_encoder(z2)
                    # z_sample = th_encoder.reverse(z_th)
                    # ori1 = model_single.reverse(z_sample)
                    z_th += z_cot
                    ori2 = get_images(z_th).detach()
                    ori1 = get_images(z_sample).detach()
                    save_images(res1, f"result/res1_{str(i + 1).zfill(6)}")
                    save_images(res2, f"result/res2_{str(i + 1).zfill(6)}")
                    save_images(Thumbnail(res1, args.block), f"result/th_{str(i + 1).zfill(6)}")
                    save_images(ori2, f"result/ori2_{str(i + 1).zfill(6)}")
                    save_images(ori1, f"result/ori1_{str(i + 1).zfill(6)}")

                    # # 加上去噪
                    # z1 = Denoise(z1)
                    # z2 = Denoise(z2)
                    res1 = get_images(z1).detach()
                    res2 = get_images(z2).detach()
                    _, z_th = th_encoder(z1)  # z_th, _ = th_encoder(z1)
                    z_cot, _ = th_encoder(z2)  # _,z_cot = th_encoder(z2)
                    # z_sample = th_encoder.reverse(z_th)
                    # ori1 = model_single.reverse(z_sample)
                    z_th += z_cot
                    ori2 = get_images(z_th).detach()
                    ori1 = get_images(z_sample).detach()
                    save_images(res1, f"result/res11_{str(i + 1).zfill(6)}")
                    save_images(res2, f"result/res21_{str(i + 1).zfill(6)}")
                    save_images(Thumbnail(res1, args.block), f"result/th_{str(i + 1).zfill(6)}")
                    save_images(ori2, f"result/ori21_{str(i + 1).zfill(6)}")
                    save_images(ori1, f"result/ori11_{str(i + 1).zfill(6)}")

                    print(ssim_loss(origin, ori1).item(),  # x - x* +
                          ssim_loss(Thumbnail(origin, args.block), Thumbnail(res1, args.block)).item(),  # TH(x) - TH(y) +
                          ssim_loss(origin, res1).item(),  # x - y -
                          ssim_loss(origin, ori2).item(),  # x - x' +
                          ssim_loss(Thumbnail(ori1, args.block), Thumbnail(res1, args.block)).item(),  # TH(x*) - TH(y) +
                          ssim_loss(ori2, res1).item(),  # x* - y -
                          ssim_loss(ori1, ori2).item()  # x* - x' +
                          # 20 * math.log10(255 / math.sqrt(Loss(sample.unsqueeze(0).expand(args.batch,c,w,h),ori2).item()))
                          )
                    del z_sample, z_cot, z_th, x_sample, x_cot, x_th, z1, z2, ori1, ori2, res1, res2
                    th_encoder.train()
            if i % 1000 == 0:
                torch.save(
                    th_encoder.state_dict(), f"checkpoint/model.pt"
                )  # 保存参数
                torch.save(
                    th_optimizer.state_dict(), f"checkpoint/optim.pt"
                )
                # if os.path.exists("checkpoint-en"):
                #    shutil.rmtree("checkpoint-en")
                # os.mkdir("checkpoint-en")
                model_path = f'checkpoint/model_{i + 1:06d}.pt'
                optim_path = f'checkpoint/optim_{i + 1:06d}.pt'

                torch.save(th_encoder.state_dict(), model_path)
                torch.save(th_optimizer.state_dict(), optim_path)
                ckpt_queue.append((model_path, optim_path))  # 新文件入队
                # 队列满后自动弹出最老的并删除
                if len(ckpt_queue) == ckpt_queue.maxlen:
                    old_model, old_optim = ckpt_queue.popleft()
                    for f in (old_model, old_optim):
                        if os.path.exists(f):
                            os.remove(f)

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
def Denoise(vectors,steps = 10, strength = 0.15):
    vectors = vectors.view(vectors.shape[0], 4, int(vectors.shape[2] ** 0.5), int(vectors.shape[2] ** 0.5))
    latents = pipe.denoise_latents(vectors, num_inference_steps=steps, strength=strength)
    latents = latents.view(latents.shape[0], 4, latents.shape[2]*latents.shape[3])
    return latents
if __name__ == "__main__":
    if os.path.exists("result"):
        shutil.rmtree("result")
        os.makedirs("result")
    args = parser.parse_args()
    print(args)
    evaluation(args,pipe)#"/home/yx/GTPT-main/GTPT/MTFL/128/1",model,8)

