import torch
from diffusers import StableDiffusionPipeline, EulerDiscreteScheduler
from PIL import Image
import pytorch_ssim
from torchvision import transforms, datasets
import time
from torch.utils.data import DataLoader
import os

ssim_loss = pytorch_ssim.SSIM()
to_tensor = transforms.ToTensor()
to_pil = transforms.ToPILImage()
# 加载完整管道
device = torch.device("cuda:0" if torch.cuda.is_available() else 'cpu')
model_id = "stabilityai/stable-diffusion-2-1"
scheduler = EulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler")
pipe = StableDiffusionPipeline.from_pretrained(model_id, scheduler=scheduler, torch_dtype=torch.float16)
pipe = pipe.to(device)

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

def img2vector(self, images: torch.Tensor):
    """
    输入: torch.Tensor, [B, 3, H, W], 值在 [0,1]
    输出: 潜在向量 latent, [B, 4, H/8, W/8]
    """
    images = images.to(self.device, dtype=torch.float16)
    images = images * 2 - 1  # 归一化 [-1,1]

    with torch.no_grad():
        latent_dist = self.vae.encode(images)
        latent = latent_dist.latent_dist.sample() * self.vae.config.scaling_factor
    return latent


def vector2img(self, latents: torch.Tensor):
    """
    输入: 潜在向量 latents, [B, 4, H/8, W/8]
    输出: list[PIL.Image], 每张图大小 H, W
    """
    with torch.no_grad():
        latents = latents / self.vae.config.scaling_factor
        images = self.vae.decode(latents).sample

    images = (images / 2 + 0.5).clamp(0, 1)  # [-1,1] -> [0,1]
    images = images.cpu().permute(0, 2, 3, 1).float().numpy()  # [B,H,W,C]

    pil_images = []
    for img in images:
        img = (img * 255).astype("uint8")
        pil_images.append(Image.fromarray(img))
    return pil_images


# 绑定到 pipe
StableDiffusionPipeline.img2vector = img2vector
StableDiffusionPipeline.vector2img = vector2img

# ========== 示例 ==========
# 读取图片
# 创建 batch 迭代器
# dataset_iter = sample_data("../../../../dataset/celeba/128", batch_size=2, image_size=128)
#
# # 取一个 batch
# imgs, _ = next(dataset_iter)  # imgs: [B,3,H,W], labels: [B]
if __name__ == "__main__":
    save_dir = "res/"
    # 测试不同潜在空间大小
    for size in [2048, 1024, 512, 256, 128]:
        ssim_vals = []
        start = time.time()
        dataset_iter = sample_data("../../../../dataset/celeba/128", batch_size=2, image_size=128)
        for kkk in range(1000):
            imgs, _ = next(dataset_iter)
            print(imgs.type)
            # resize batch 到指定大小
            imgs_resized = torch.nn.functional.interpolate(imgs, size=(size, size), mode='bilinear', align_corners=False)
            print(imgs_resized.type)

            latent = pipe.img2vector(imgs_resized)
            print(f"latent shape ({size}):", latent.shape)
            print(latent.type)
            # decode
            recon_imgs = pipe.vector2img(latent)

            # resize回原始batch大小
            recon_imgs_resized = [img.resize((imgs.shape[3], imgs.shape[2]), Image.LANCZOS) for img in recon_imgs]



            # 计算平均SSIM
            for i in range(len(recon_imgs_resized)):
                ssim_val = ssim_loss(
                    imgs[i].unsqueeze(0).to(device),
                    to_tensor(recon_imgs_resized[i]).unsqueeze(0).to(device)
                ).item()
                ssim_vals.append(ssim_val)
                orig_pil = to_pil(imgs[i].cpu())
                orig_save_path = os.path.join(save_dir, f"original_{size}_{kkk}_{i}.jpg")
                orig_pil.save(orig_save_path)

                # 重构图已经是 PIL.Image
                recon_save_path = os.path.join(save_dir, f"reconstructed_{size}_{kkk}_{i}.jpg")
                recon_imgs_resized[i].save(recon_save_path)
        end = time.time()
        print(f"size={size}, avg SSIM: {sum(ssim_vals)/len(ssim_vals):.4f}, time: {end-start:.2f}s")
