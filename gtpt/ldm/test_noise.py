import torch
from diffusers import StableDiffusionPipeline, EulerDiscreteScheduler
from PIL import Image
import numpy as np
import os


class LDMGenerator:
    def __init__(self, model_id="stabilityai/stable-diffusion-2-1", device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if device == "cuda" else torch.float32

        print(f"正在加载模型: {model_id}...")
        # 加载调度器和管道
        self.scheduler = EulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler")
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            scheduler=self.scheduler,
            torch_dtype=self.dtype
        ).to(self.device)

        # 提取核心组件方便直接调用
        self.vae = self.pipe.vae
        self.unet = self.pipe.unet
        self.tokenizer = self.pipe.tokenizer
        self.text_encoder = self.pipe.text_encoder

    @torch.no_grad()
    def img2vector(self, images: torch.Tensor):
        """
        将像素空间的张量 [B, 3, H, W] 转换为潜空间向量 [B, 4, H/8, W/8]
        """
        images = images.to(self.device, dtype=self.dtype)
        # 归一化到 [-1, 1]
        images = images * 2.0 - 1.0

        latent_dist = self.vae.encode(images).latent_dist
        latents = latent_dist.sample() * self.vae.config.scaling_factor
        return latents

    @torch.no_grad()
    def vector2img(self, latents: torch.Tensor):
        """
        将潜空间向量转换回 PIL 图像列表
        """
        latents = latents / self.vae.config.scaling_factor
        image_tensors = self.vae.decode(latents).sample

        # 反归一化到 [0, 1]
        image_tensors = (image_tensors / 2.0 + 0.5).clamp(0, 1)
        image_tensors = image_tensors.cpu().permute(0, 2, 3, 1).float().numpy()

        pil_images = []
        for img in image_tensors:
            img = (img * 255).astype("uint8")
            pil_images.append(Image.fromarray(img))
        return pil_images

    @torch.no_grad()
    def generate_from_noise(
            self,
            batch_size=1,
            height=512,
            width=512,
            num_inference_steps=30,
            guidance_scale=1.0,
            prompt=""
    ):
        """
        从纯随机噪声采样并去噪生成图像
        """
        # 1. 准备随机噪声 (Latent Space: 512x512 -> 64x64)
        latents = torch.randn(
            (batch_size, self.unet.config.in_channels, height // 8, width // 8),
            device=self.device,
            dtype=self.dtype
        )
        # import pandas as pd
        # csv_path = 'denoised_vectors.csv'  # 你之前存好的文件
        # latents = pd.read_csv(csv_path, header=None).values[:batch_size]
        # print(latents.shape)

        # 2. 初始化调度器
        self.scheduler.set_timesteps(num_inference_steps)
        latents = latents * self.scheduler.init_noise_sigma

        # 3. 准备文本编码 (即使是空提示也需要 embedding)
        # 如果不需要复杂的引导，我们直接使用空字符串的特征
        text_inputs = self.tokenizer(
            [prompt] * batch_size,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        )
        text_embeddings = self.text_encoder(text_inputs.input_ids.to(self.device))[0]

        # 4. 去噪循环
        for t in self.scheduler.timesteps:
            # 缩放 latent 输入
            latent_model_input = self.scheduler.scale_model_input(latents, t)

            # 预测噪声残差
            noise_pred = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=text_embeddings
            ).sample

            # 计算上一步的 latent (去噪)
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

        # 5. 解码
        return self.vector2img(latents)


# ========== 运行示例 ==========
if __name__ == "__main__":
    # 创建保存目录
    output_dir = "generated_res"
    os.makedirs(output_dir, exist_ok=True)

    # 1. 初始化生成器
    gen = LDMGenerator()

    # 2. 模式 A: 从纯噪声生成图像
    print("正在从纯噪声生成图像...")
    images = gen.generate_from_noise(batch_size=2, num_inference_steps=50)

    for i, img in enumerate(images):
        img.save(os.path.join(output_dir, f"random_sample_{i}.png"))

    # 3. 模式 B: 模拟重建过程 (Image -> Latent -> Image)
    # 这里用刚才生成的图做演示
    print("正在测试重建流程...")
    from torchvision import transforms

    preprocess = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
    ])

    test_img = images[0]
    img_tensor = preprocess(test_img).unsqueeze(0)  # [1, 3, 512, 512]

    # 编码到潜空间
    latent_vec = gen.img2vector(img_tensor)
    print(f"潜向量形状: {latent_vec.shape}")

    # 从潜空间解码
    recon_img = gen.vector2img(latent_vec)[0]
    recon_img.save(os.path.join(output_dir, "reconstruction_test.png"))

    print(f"所有操作完成，结果已保存至 {output_dir} 文件夹。")