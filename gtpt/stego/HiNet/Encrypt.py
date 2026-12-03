import os
import torch
from PIL import Image
import numpy as np
from tqdm import tqdm
from image.SSIM import *


def encrypt_folder_permutation_block(input_dir, output_dir, key_seed=42, block_size=8):
    """
    微调点：引入 block_size 进行分块置乱，提高嵌入提取的鲁棒性
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    img_names = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)])[:1000]

    for i, name in enumerate(tqdm(img_names)):
        img_path = os.path.join(input_dir, name)
        with Image.open(img_path) as img:
            img = img.convert('RGB')
            # 转换为 float32 进行残差处理后再转 uint8
            img_np = np.array(img).astype(np.float32)

        # 1. 线性映射（针对残差范围优化）：假设输入残差为 -255~255
        # 如果已经是 0-255 的图像，可跳过此步
        img_np = (img_np + 255.0) / 2.0
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).to(torch.uint8)

        C, H, W = img_tensor.shape
        # 2. 分块处理逻辑
        # 将图像切分为 [C, H/B, B, W/B, B] -> [C, N_blocks, B, B]
        blocks = img_tensor.view(C, H // block_size, block_size, W // block_size, block_size)
        blocks = blocks.permute(0, 1, 3, 2, 4).contiguous()
        num_blocks = (H // block_size) * (W // block_size)
        flat_blocks = blocks.view(C, num_blocks, block_size, block_size)

        # 3. 基于种子的块索引打乱
        g = torch.Generator()
        g.manual_seed(key_seed)
        perm = torch.randperm(num_blocks, generator=g)
        shuffled_blocks = flat_blocks[:, perm, :, :]

        # 4. 还原形状并保存
        encrypted_tensor = shuffled_blocks.view(C, H // block_size, W // block_size, block_size, block_size)
        encrypted_tensor = encrypted_tensor.permute(0, 1, 3, 2, 4).reshape(C, H, W)

        encrypted_img = Image.fromarray(encrypted_tensor.permute(1, 2, 0).numpy())
        encrypted_img.save(os.path.join(output_dir, f"{str(i + 1).zfill(5)}1.png"))


def decrypt_folder_permutation_block(input_dir, output_dir, key_seed=42, block_size=8):
    """
    微调点：修正了原代码中未应用 rev_perm 的 bug，并对应分块逻辑
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    img_names = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg'))])

    for name in tqdm(img_names):
        img_path = os.path.join(input_dir, name)
        with Image.open(img_path) as img:
            img_tensor = torch.from_numpy(np.array(img.convert('RGB'))).permute(2, 0, 1)

        C, H, W = img_tensor.shape
        num_blocks = (H // block_size) * (W // block_size)

        # 1. 同样的切块逻辑
        blocks = img_tensor.view(C, H // block_size, block_size, W // block_size, block_size)
        blocks = blocks.permute(0, 1, 3, 2, 4).contiguous()
        flat_blocks = blocks.view(C, num_blocks, block_size, block_size)

        # 2. 生成逆索引
        g = torch.Generator()
        g.manual_seed(key_seed)
        perm = torch.randperm(num_blocks, generator=g)
        rev_perm = torch.empty_like(perm)
        rev_perm[perm] = torch.arange(num_blocks)

        # 3. 【修正】还原块位置
        original_blocks = flat_blocks[:, rev_perm, :, :]

        # 4. 拼回图像并逆向映射
        decrypted_tensor = original_blocks.view(C, H // block_size, W // block_size, block_size, block_size)
        decrypted_tensor = decrypted_tensor.permute(0, 1, 3, 2, 4).reshape(C, H, W)

        # 还原残差数值: y * 2 - 255
        dec_np = decrypted_tensor.permute(1, 2, 0).numpy().astype(np.float32)
        dec_np = dec_np * 2.0 - 255.0

        # 转换为可视化或存储格式
        # 注意：此处根据你的后续需求决定是否转回 uint8
        decrypted_img = Image.fromarray(np.clip(dec_np, 0, 255).astype(np.uint8))
        decrypted_img.save(os.path.join(output_dir, name))

def encrypt_folder_permutation(input_dir, output_dir, key_seed=42):
    """
    顺序加载图像，利用像素位置置乱（不改变数值）进行加密
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建文件夹: {output_dir}")

    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    img_names = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)])
    img_names = img_names[:1000]

    print(f"开始进行置乱处理 (Seed: {key_seed})...")

    for i, name in enumerate(tqdm(img_names)):
        img_path = os.path.join(input_dir, name)

        with Image.open(img_path) as img:
            img = img.convert('RGB')
            # 保持 uint8 格式: [C, H, W]
            img_tensor = torch.ByteTensor(torch.ByteStorage.from_buffer(img.tobytes()))
            img_tensor = img_tensor.view(img.size[1], img.size[0], 3).permute(2, 0, 1)

        C, H, W = img_tensor.shape
        # 1. 将图像展平为 [C, H*W]
        flat_img = img_tensor.reshape(C, -1)

        # 2. 生成基于种子的随机排列索引
        g = torch.Generator()
        g.manual_seed(key_seed)
        perm = torch.randperm(H * W, generator=g)

        # 3. 执行置乱 (只打乱位置)
        encrypted_flat = flat_img[:, perm]

        # 4. 还原回 [C, H, W] 形状
        encrypted_tensor = encrypted_flat.reshape(C, H, W)

        # 5. 转回 PIL 并保存
        encrypted_img = Image.fromarray(encrypted_tensor.permute(1, 2, 0).numpy())
        encrypted_img.save(os.path.join(output_dir, f"{str(i + 1).zfill(5)}1.png"))

    print(f"置乱图像已保存至: {output_dir}")

def decrypt_folder_permutation(input_dir, output_dir, key_seed=42):
    """
    加载置乱后的图像，利用逆索引还原像素位置
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    img_names = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg'))])

    print(f"开始进行逆置乱还原...")

    for name in tqdm(img_names):
        img_path = os.path.join(input_dir, name)
        with Image.open(img_path) as img:
            img_tensor = torch.from_numpy(np.array(img.convert('RGB'))).permute(2, 0, 1)

        C, H, W = img_tensor.shape
        flat_enc = img_tensor.reshape(C, -1)

        # 1. 生成相同的随机排列索引
        g = torch.Generator()
        g.manual_seed(key_seed)
        perm = torch.randperm(H * W, generator=g)

        # 2. 计算逆索引 (Reverse Permutation)
        rev_perm = torch.empty_like(perm)
        rev_perm[perm] = torch.arange(H * W)

        # 3. 还原位置
        decrypted_flat = flat_enc[:, rev_perm]
        decrypted_tensor = decrypted_flat.reshape(C, H, W)

        # 4. 保存
        decrypted_img = Image.fromarray(decrypted_tensor.permute(1, 2, 0).numpy())
        decrypted_img.save(os.path.join(output_dir, name))

    print(f"还原完成，保存在: {output_dir}")

def encrypt_folder_permutation_stream(input_dir, output_dir, key_seed=42):
    """
    流加密：生成伪随机序列并与图像像素进行按位异或 (XOR)
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    img_names = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)])
    img_names = img_names[:1000]

    print(f"开始流加密处理 (Seed: {key_seed})...")

    for i, name in enumerate(tqdm(img_names)):
        img_path = os.path.join(input_dir, name)

        with Image.open(img_path) as img:
            img = img.convert('RGB')
            # 转换为 tensor: [C, H, W], uint8 格式
            img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1)

        C, H, W = img_tensor.shape

        # 1. 生成与图像大小完全一致的伪随机密钥流 (Key Stream)
        # 使用 ByteTensor (uint8) 确保 XOR 运算在 0-255 范围内
        g = torch.Generator()
        g.manual_seed(key_seed)
        # 生成随机字节序列
        key_stream = torch.randint(0, 256, (C, H, W), generator=g, dtype=torch.uint8)

        # 2. 执行流加密：明文 XOR 密钥流 = 密文
        # torch.bitwise_xor 要求输入为整数类型
        encrypted_tensor = torch.bitwise_xor(img_tensor, key_stream)

        # 3. 保存密文图像
        encrypted_img = Image.fromarray(encrypted_tensor.permute(1, 2, 0).numpy())
        encrypted_img.save(os.path.join(output_dir, f"{str(i + 1).zfill(5)}1.png"))

    print(f"流加密图像已保存至: {output_dir}")

def decrypt_folder_permutation_stream(input_dir, output_dir, key_seed=42):
    """
    流解密：利用 XOR 运算的可逆性（A XOR B XOR B = A）还原图像
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    img_names = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg'))])

    print(f"开始流解密还原...")

    for name in tqdm(img_names):
        img_path = os.path.join(input_dir, name)
        with Image.open(img_path) as img:
            # 读取密文图像
            enc_tensor = torch.from_numpy(np.array(img.convert('RGB'))).permute(2, 0, 1)

        C, H, W = enc_tensor.shape

        # 1. 使用相同的种子生成相同的密钥流 (Key Stream)
        g = torch.Generator()
        g.manual_seed(key_seed)
        key_stream = torch.randint(0, 256, (C, H, W), generator=g, dtype=torch.uint8)

        # 2. 执行流解密：密文 XOR 密钥流 = 明文
        decrypted_tensor = torch.bitwise_xor(enc_tensor, key_stream)

        # 3. 保存还原后的图像
        decrypted_img = Image.fromarray(decrypted_tensor.permute(1, 2, 0).numpy())
        decrypted_img.save(os.path.join(output_dir, name))

    print(f"流解密还原完成，保存在: {output_dir}")
#
def resi2img(resi: np.ndarray,n=0) -> np.ndarray:
    """
    resi : int32 ndarray, 值域 -255~255
    return: uint8 ndarray, 0~255
    编码: bit7=符号(0正/零,1负), bit0~6=|resi|//2
    """
    # resi = resi & (~((1 << n) - 1))  # 低位 n 个 bit 全部清 0
    resi = np.clip(resi, -255, 255).astype(np.float32)

    # 2. 线性变换：y = (x + 255) / 2
    # 加上 0.5 是为了四舍五入，减少量化误差
    encoded = (resi + 255.0) / 2.0

    return encoded.astype(np.uint8)

def img2resi(img: np.ndarray,n=0) -> np.ndarray:
    """
    img : uint8 ndarray
    return: int32 ndarray, 近似原始残差（误差 0 或 ±1）
    """
    encoded = img.astype(np.int32)

    # 逆变换：x = y * 2 - 255
    resi = encoded * 2 - 255
    # resi = resi & (~((1 << n) - 1))  # 低位 n 个 bit 全部清 0

    return resi.astype(np.int32)

# # 给出最开始的resi
# input_folder1 = "./image/restore/restore/"
# input_folder2 = "./image/ori/ori/"
# output_folder = "./image/resi/resi/"
# num=1000
# for i in range(num):
#     cover_path = f"{input_folder1}{str(i+1).zfill(5)}.png"
#     ori_path   = f"{input_folder2}{str(i+1).zfill(5)}.png"
#     resi_path  = f"{output_folder}{str(i + 1).zfill(5)}.png"
#
#     # 读取
#     ori   = np.array(Image.open(ori_path)).astype(np.int32)
#     cover = np.array(Image.open(cover_path)).astype(np.int32)
#     # Image.fromarray(cover.astype(np.uint8)).save(f"./image/dataset/dataset/{str(i + 1).zfill(5)}0.png")
#
#     # 计算残差并保存
#     resi = ori - cover
#     print(resi.max(),resi.min())
#     resi_img = resi2img(resi)
#     Image.fromarray(resi_img).save(resi_path)
#
#     # resi_img = np.array(Image.open(resi_path)).astype(np.int32)
#     # resi_rev = img2resi(resi_img)
#     # print(sum(sum(resi_rev-resi)))
#     # print(SSIM(resi_rev, resi))


# # #
# # --- 加密执行 ---
# input_folder = "./image/resi/resi/"
# output_folder = "./image/dataset/dataset"
# encrypt_folder_permutation_stream(input_folder, output_folder, key_seed=1)
# from image.SSIM import *
# num=1000
# path = "./image/"
# ssim1 = float(0)
# for i in range(num):
#     #计算x1和y1的SSIM & x1_th和y1_th
#     ori = f"{path}ori/ori/{str(i+1).zfill(5)}.png"
#     # cover = f"{path}cover/cover/{str(i).zfill(5)}.png"
#     restore = f"{path}restore/restore/{str(i + 1).zfill(5)}.png"
#     resi = f"{path}resi/resi/{str(i+1).zfill(5)}.png"
#     ori = np.array(Image.open(ori))
#     restore = np.array(Image.open(restore))
#     resi = np.array(Image.open(resi))
#     resi = img2resi(resi)
#     ssim1 += SSIM(ori,restore+resi)
# print(f"ssim:  ori-restore:{str(ssim1/1000)} ")
# #
# --- 解密执行 ---
decrypt_folder_permutation("./image/secret-rev/secret-rev", "./image/resi-rev/resi-rev", key_seed=1)

from image.SSIM import *
num=1000
path = "./image/"
ssim1 = float(0)
ssim2 = float(0)
ssim3 = float(0)
ssim4 = float(0)
lpips1 = float(0)
lpips2 = float(0)
lpips3 = float(0)
lpips4 = float(0)
psnr1 = float(0)
psnr2 = float(0)
psnr3 = float(0)
psnr4 = float(0)
ssimre = float(0)
for i in range(num):
    #计算x1和y1的SSIM & x1_th和y1_th
    ori = f"{path}ori/ori/{str(i+1).zfill(5)}.png"
    steg = f"{path}cover/cover/{str(i).zfill(5)}.png"
    resi = f"{path}resi/resi/{str(i+1).zfill(5)}.png"
    resi_rev = f"{path}resi-rev/resi-rev/{str(i).zfill(5)}.png"
    # recon = f"{path}recon/recon/{str(i+1).zfill(5)}.png"
    restore = f"{path}restore/restore/{str(i+1).zfill(5)}.png"
    ori = np.array(Image.open(ori))
    steg = np.array(Image.open(steg))
    resi = np.array(Image.open(resi))
    resi_rev = np.array(Image.open(resi_rev))
    # recon = np.array(Image.open(recon))
    restore = np.array(Image.open(restore))
    resix = img2resi(resi)
    resix_rev = img2resi(resi_rev)
    ssim1 += SSIM(ori,restore+resix)
    ssim2 += SSIM(ori,restore+resix_rev)
    ssim3 += SSIM(resi,resi_rev)
    ssim4 += SSIM(ori,steg)
    # ssimre += SSIM(restore+resix_rev,recon)
    lpips1 += LPIPS(ori,restore+resix)
    lpips2 += LPIPS(ori,restore+resix_rev)
    lpips3 += LPIPS(resi,resi_rev)
    lpips4 += LPIPS(ori,steg)
    psnr1 += PSNR(ori,restore+resix)
    psnr2 += PSNR(ori,restore+resix_rev)
    psnr3 += PSNR(resi,resi_rev)
    psnr4 += PSNR(ori,steg)
    resi_path = f"./image/x_hat/{str(i + 1).zfill(5)}.png"
    out = (restore + resix_rev).squeeze()  # 去掉 (1,1,3) → (3,)
    out = np.clip(out, 0, 255).astype(np.uint8)
    Image.fromarray(out).save(resi_path)

print(f"ssim:  ori-steg:{str(ssim4/num)}  ori-rev1:{str(ssim1/num)} ori-rev2:{str(ssim2/num)} resi-rev:{str(ssim3/num)}")   #recon:{str(ssimre/num)}")
print(f"lpips:  ori-steg:{str(lpips4/num)}  ori-rev1:{str(lpips1/num)} ori-rev2:{str(lpips2/num)} resi-rev:{str(lpips3/num)}")
print(f"psnr:  ori-steg:{str(psnr4/num)}  ori-rev1:{str(psnr1/num)} ori-rev2:{str(psnr2/num)} resi-rev:{str(psnr3/num)}")