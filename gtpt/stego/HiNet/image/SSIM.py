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
def SSIM(img1,img2):

	# 计算 SSIM
	# img1 = np.array(Image.open(image1))
	# img2 = np.array(Image.open(image2))
	ssim_index = ssim(img1, img2, channel_axis = 2,data_range=255)
	return ssim_index

def PSNR(img1, img2):
	# img1 = np.array(Image.open(image1))
	# img2 = np.array(Image.open(image2))
	psnr = compare_psnr(img1,img2)
	return psnr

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


if __name__ == "__main__":
	num=1000
	path = "./"
	ssim1 = float(0)
	ssim2 = float(0)
	ssim3 = float(0)
	lpips1 = float(0)
	lpips2 = float(0)
	lpips3 = float(0)
	psnr1 = float(0)
	psnr2 = float(0)
	psnr3 = float(0)
	for i in range(num):
		#计算x1和y1的SSIM & x1_th和y1_th
		image1 = f"{path}cover/{str(i).zfill(5)}.png"
		image2 = f"{path}cover-rev/{str(i).zfill(5)}.png"
		image3 = f"{path}secret/{str(i).zfill(5)}.png"
		image4 = f"{path}secret-rev/{str(i).zfill(5)}.png"
		image5 = f"{path}steg/{str(i).zfill(5)}.png"
		image1 = np.array(Image.open(image1))
		image2 = np.array(Image.open(image2))
		image3 = np.array(Image.open(image3))
		image4 = np.array(Image.open(image4))
		image5 = np.array(Image.open(image5))
		ssim1 += SSIM(image1,image2)
		ssim2 += SSIM(image4,image3)
		ssim3 += SSIM(image1,image5)
		lpips1 += LPIPS(image1,image2)
		lpips2 += LPIPS(image4,image3)
		lpips3 += LPIPS(image1,image5)
		psnr1 += PSNR(image1,image2)
		psnr2 += PSNR(image4,image3)
		psnr3 += PSNR(image1,image5)

	print(f"ssim:  cover-rev:{str(ssim1/1000)}  secret-rev:{str(ssim2/1000)} cover-steg:{str(ssim3/1000)} ")
	print(f"lpips:  cover-rev:{str(lpips1/1000)}  secret-rev:{str(lpips2/1000)} cover-steg:{str(lpips3/1000)}")
	print(f"psnr:  cover-rev:{str(psnr1/1000)}  secret-rev:{str(psnr2/1000)} cover-steg:{str(psnr3/1000)} ")


