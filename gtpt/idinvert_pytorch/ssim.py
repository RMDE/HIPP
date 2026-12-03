import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from PIL import Image
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from torchvision import datasets, transforms, utils
import torch
import lpips

lpips_model = lpips.LPIPS(net="alex")
from math import floor

ToTensor = transforms.ToTensor()
from torch import nn, optim


def SSIM(img1, img2):
    # 计算 SSIM
    # img1 = np.array(Image.open(image1))
    # img2 = np.array(Image.open(image2))
    ssim_index = ssim(img1, img2, channel_axis=2, data_range=255)
    return ssim_index


def PSNR(img1, img2):
    # img1 = np.array(Image.open(image1))
    # img2 = np.array(Image.open(image2))
    psnr = compare_psnr(img1, img2)
    return psnr

def MSE(img1, img2):
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    return np.mean((img1 - img2) ** 2)

def LPIPS(image1, image2):
    # image1 = np.array(Image.open(image1))
    # image2 = np.array(Image.open(image2))

    # 加载预训练的LPIPS模型

    # 将图像转换为PyTorch的Tensor格式
    image1_tensor = torch.tensor(image1).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    image2_tensor = torch.tensor(image2).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    # 使用LPIPS模型计算距离
    distance = lpips_model(image1_tensor, image2_tensor).item()
    return distance


def Thumbnail(img, block=8):
    if block == 1:
        return img
    w, h, c = img.shape  # 原函数的n维度去掉，因为是单张图片

    # 2. 将numpy数组转为torch张量，并调整维度顺序（适配transforms.Resize）
    # 原逻辑：四维是(n,w,h,c) -> transpose(1,3) 变成 (n,c,w,h)
    # 三维调整：(w,h,c) -> (c,w,h)，适配torch的通道在前格式
    img_tensor = torch.from_numpy(img).float()  # numpy转tensor
    img_tensor = img_tensor.permute(2, 0, 1)  # (w,h,c) -> (c,w,h)

    # 3. 下采样（缩小block倍）
    resize_transform = transforms.Resize([int(w / block), int(h / block)])
    img_tensor = resize_transform(img_tensor)  # 输出维度：(c, w/block, h/block)

    # 4. 维度扩展+重塑，还原原始尺寸（核心逻辑适配三维）
    # 扩展维度：(c, w/block, h/block) -> (c, w/block, h/block, block, block)
    img_tensor = img_tensor.unsqueeze(-1).unsqueeze(-1)
    img_tensor = img_tensor.expand(c, int(w / block), int(h / block), block, block)

    # 维度交换+重塑：还原为 (c, w, h)
    img_tensor = img_tensor.permute(0, 1, 4, 2, 3).reshape(c, w, h)

    # 5. 恢复原始维度顺序 (c,w,h) -> (w,h,c)，并转回numpy数组
    img_tensor = img_tensor.permute(1, 2, 0)  # 维度还原
    img_out = img_tensor.numpy().astype(img.dtype)
    return img_out


def calculate(n, num, path,ite):
    ssim_xr = float(0)
    ssim_ro = float(0)
    ssim_xo = float(0)
    ssim_xy = float(0)
    ssim_thxy = float(0)
    ssim_thry = float(0)
    ssim_ry = float(0)
    lpips_xr = float(0)
    lpips_ro = float(0)
    lpips_xo = float(0)
    lpips_xy = float(0)
    psnr_xr = float(0)
    psnr_ro = float(0)
    psnr_xo = float(0)
    psnr_xy = float(0)
    mse_xr = float(0)
    mse_ro = float(0)
    mse_xo = float(0)
    mse_xy = float(0)
    for i in range(floor(num / n)):
        for j in range(n):
            image1 = f"{path}ite={ite}/x1_{str(i * n + j + 1).zfill(4)}.png"
            image2 = f"{path}ite={ite}/r1_{str(i * n + j + 1).zfill(4)}.png"
            image3 = f"{path}ite={ite}/o1_{str(i * n + j + 1).zfill(4)}.png"
            image4 = f"{path}ite={ite}/y1_{str(i * n + j + 1).zfill(4)}.png"
            image1 = np.array(Image.open(image1))#.resize((128, 128), Image.BILINEAR))
            image2 = np.array(Image.open(image2))#.resize((128, 128), Image.BILINEAR))
            image3 = np.array(Image.open(image3))#.resize((128, 128), Image.BILINEAR))
            image4 = np.array(Image.open(image4))#.resize((128, 128), Image.BILINEAR))
            ssim_xr += SSIM(image1, image2)
            ssim_xo += SSIM(image1, image3)
            ssim_ro += SSIM(image2, image3)
            ssim_xy += SSIM(image1, image4)
            ssim_thxy += SSIM(Thumbnail(image1), Thumbnail(image4))
            ssim_thry += SSIM(Thumbnail(image2), Thumbnail(image4))
            ssim_ry += SSIM(image2,image4)
            lpips_xr += LPIPS(image1, image2)
            lpips_xo += LPIPS(image1, image3)
            lpips_ro += LPIPS(image2, image3)
            lpips_xy += LPIPS(image1, image4)
            psnr_xr += PSNR(image1, image2)
            psnr_xo += PSNR(image1, image3)
            psnr_ro += PSNR(image2, image3)
            psnr_xy += PSNR(image1, image4)
            mse_xr += MSE(image1, image2)
            mse_xo += MSE(image1, image3)
            mse_ro += MSE(image2, image3)
            mse_xy += MSE(image1, image4)

    fmt = "{:.5g}"  # 5 位有效数字
    print(f"ssim_xr: {fmt.format(ssim_xr / num)}  ssim_xo: {fmt.format(ssim_xo / num)}  "
          f"ssim_ro: {fmt.format(ssim_ro / num)}  ssim_xy: {fmt.format(ssim_xy / num)}  "
          f"ssim_thxy: {fmt.format(ssim_thxy / num)}  ssim_thry: {fmt.format(ssim_thry / num)}  ssim_ry: {fmt.format(ssim_ry / num)}  ")
    print(f"lpips_xr: {fmt.format(lpips_xr / num)}  lpips_xo: {fmt.format(lpips_xo / num)}  "
          f"lpips_ro: {fmt.format(lpips_ro / num)}  lpips_xy: {fmt.format(lpips_xy / num)}")
    print(f"psnr_xr: {fmt.format(psnr_xr / num)}  psnr_xo: {fmt.format(psnr_xo / num)}  "
          f"psnr_ro: {fmt.format(psnr_ro / num)}  psnr_xy: {fmt.format(psnr_xy / num)}")
    fmt = "{:.2f}"
    print(f"mse_xr: {fmt.format(mse_xr / num)}  mse_xo: {fmt.format(mse_xo / num)}  "
          f"mse_ro: {fmt.format(mse_ro / num)}  mse_xy: {fmt.format(mse_xy / num)}")


if __name__ == "__main__":

    path = "./experiment/idv/"
    ites = [0, 20, 50, 100, 200, 300, 500]
    for i in ites:
        print("------------iter =", i, "------------")
        calculate(1, 1000, path,i)
