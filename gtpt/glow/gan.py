from tqdm import tqdm
import numpy as np
from PIL import Image
from math import log, sqrt, pi
import os
import argparse

import torch
from torch import nn, optim
from torch.autograd import Variable, grad
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("images", exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--n_epochs", type=int, default=20000, help="number of epochs of training")
parser.add_argument("--batch_size", type=int, default=1024, help="size of the batches")
parser.add_argument("--lr", type=float, default=0.0002, help="adam: learning rate")
parser.add_argument("--b1", type=float, default=0.5, help="adam: decay of first order momentum of gradient")
parser.add_argument("--b2", type=float, default=0.999, help="adam: decay of first order momentum of gradient")
parser.add_argument("--n_cpu", type=int, default=8, help="number of cpu threads to use during batch generation")
parser.add_argument("--latent_dim", type=int, default=100, help="dimensionality of the latent space")
parser.add_argument("--img_size", type=int, default=128, help="size of each image dimension")
parser.add_argument("--channels", type=int, default=3, help="number of image channels")
parser.add_argument("--sample_interval", type=int, default=400, help="interval betwen image samples")
parser.add_argument("--path", metavar="PATH",default="dataset/128", type=str, help="Path to image directory") # 参数path/PATH
cuda = True if torch.cuda.is_available() else False
opt = parser.parse_args()
print(opt)
img_shape = (opt.channels, opt.img_size, opt.img_size)
class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()

        def block(in_feat, out_feat, normalize=True):
            layers = [nn.Linear(in_feat, out_feat)]
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(opt.latent_dim, 128, normalize=False),
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            nn.Linear(1024, int(np.prod(img_shape))),
            nn.Tanh()
        )

    def forward(self, z):
        img = self.model(z)
        img = img.view(img.size(0), *img_shape)
        return img


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(int(np.prod(img_shape)), 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, img):
        img_flat = img.view(img.size(0), -1)
        validity = self.model(img_flat)

        return validity
# Loss function
adversarial_loss = torch.nn.BCELoss()

# Initialize generator and discriminator
generator = Generator()
discriminator = Discriminator()

if cuda:
    generator = generator.to(device)
    discriminator = discriminator.to(device)
    adversarial_loss = adversarial_loss.to(device)

# Optimizers
optimizer_G = torch.optim.Adam(generator.parameters(), lr=opt.lr, betas=(opt.b1, opt.b2))
optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=opt.lr, betas=(opt.b1, opt.b2))

Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor

 # 采样
transform = transforms.Compose( # 遍历进行多步图像变换
    [
        transforms.Resize(opt.img_size), # 将短边缩放成size大小，长边按比例缩放
        # transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(opt.img_size), # 从图片中心开始沿两边裁剪，裁剪后的图片大小为（size*size）
        transforms.RandomHorizontalFlip(), # 随机水平翻转
        transforms.ToTensor(), # 将原始的PILImage格式或者numpy.array格式的数据格式化为可被pytorch快速处理的张量类型(C*H*W)在[0.0, 1.0] 
        transforms.Normalize([0.5],[0.5])
    ]
)

dataset = datasets.ImageFolder(opt.path, transform=transform) # 获取路径下的PIL图像
loader = DataLoader(dataset, shuffle=True, batch_size=opt.batch_size, num_workers=4) # 所有的训练样本统称epoch，shuffle记录epoch是否为乱序，
                                                                                     # batch_size即批大小，有多少次迭代，new_work数据读取进程个数

def train(args, diedai):

    with tqdm(range(opt.n_epochs),initial=diedai,ncols=150) as pbar: # 迭代优化
        for epoch in pbar:
            for i, (imgs, _) in enumerate(loader):
                imgs = imgs.to(device)

                # Adversarial ground truths
                valid = Variable(Tensor(imgs.size(0), 1).fill_(1.0), requires_grad=False)
                fake = Variable(Tensor(imgs.size(0), 1).fill_(0.0), requires_grad=False)

                # Configure input
                real_imgs = Variable(imgs.type(Tensor))

                # -----------------
                #  Train Generator
                # -----------------

                optimizer_G.zero_grad()

                # Sample noise as generator input
                z = Variable(Tensor(np.random.normal(0, 1, (imgs.shape[0], opt.latent_dim))))

                # Generate a batch of images
                gen_imgs = generator(z)

                # Loss measures generator's ability to fool the discriminator
                g_loss = adversarial_loss(discriminator(gen_imgs), valid)

                g_loss.backward()
                optimizer_G.step()

                # ---------------------
                #  Train Discriminator
                # ---------------------

                optimizer_D.zero_grad()

                # Measure discriminator's ability to classify real from generated samples
                real_loss = adversarial_loss(discriminator(real_imgs), valid)
                fake_loss = adversarial_loss(discriminator(gen_imgs.detach()), fake)
                d_loss = (real_loss + fake_loss) / 2

                d_loss.backward()
                optimizer_D.step()

            pbar.set_description(
                f"[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f]"
            % (epoch, opt.n_epochs, i, len(loader), d_loss.item(), g_loss.item())
            )

            if epoch % 50 == 0:
                with torch.no_grad():
                    utils.save_image(
                        gen_imgs.cpu().data,
                        f"sample1/{str(epoch + 1).zfill(6)}.png",
                        normalize=True,
                        nrow=10
                        # range=(-0.5, 0.5),
                    )
                    # print()
                    #print(model_single.reverse(z_sample).cpu().data[0].shape,z_sample[0].shape)

            if epoch % 100 == 0:
                torch.save( 
                    generator.state_dict(), f"checkpoint/generator_{str(epoch + 1).zfill(6)}.pt"
                ) # 保存参数
                torch.save(
                    discriminator.state_dict(), f"checkpoint/discriminator_{str(epoch + 1).zfill(6)}.pt"
                )
                torch.save(
                    optimizer_G.state_dict(), f"checkpoint/doptimizer_G_{str(epoch + 1).zfill(6)}.pt"
                )
                torch.save(
                    optimizer_D.state_dict(), f"checkpoint/doptimizer_D_{str(epoch + 1).zfill(6)}.pt"
                )



if __name__ == "__main__":
    # optimizer.load_state_dict(torch.load("checkpoint/optim_005001"
                                         # ".pt"))

    train(opt,diedai=1)
