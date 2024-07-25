import torch
from torch import nn
from torch.nn import functional as F
from math import log, pi, exp
import numpy as np
from scipy import linalg as la

logabs = lambda x: torch.log(torch.abs(x)) # =log(|x|)

# 在机器学习中，为使损失函数下降最快，我们需要让模型参数沿着梯度的负方向更新，即梯度下降。
class ActNorm(nn.Module):
    def __init__(self, in_channel, logdet=True):
        super().__init__() # 调用父类构造函数

        self.loc = nn.Parameter(torch.zeros(1, in_channel, 1, 1)) # 输入tensor（张量）类型，将其变成可以训练的类型，并绑定到模型上，相当于创造一个可优化的训练参数
        self.scale = nn.Parameter(torch.ones(1, in_channel, 1, 1)) # 成员变量在cpu中，不会随着model.cuda()加载到gpu上 scale即论文中参数s

        self.register_buffer("initialized", torch.tensor(0, dtype=torch.uint8)) # 新张量及其名称登记，该张量会保存到model.state_dict()中，可随model.cuda()加载到gpu上
        self.logdet = logdet

    def initialize(self, input):
        # with 语句适用于对资源进行访问的场合，确保不管使用过程中是否发生异常都会执行必要的“清理”操作，释放资源，比如文件使用后自动关闭／线程中锁的自动获取和释放等（自动）。
        # 在pytorch中，tensor有一个requires_grad参数，如果设置为True，则反向传播时，该tensor就会自动求导。
        with torch.no_grad(): # 在该模块下，所有计算得出的tensor的requires_grad都自动设置为False，节约计算成本
            # 在pytorch中，narrow(), view(), expand(), transpose(), permute()几个函数返回的tensor与输入tensor共用同一片内存，只是修改了部分属性从而达到想要的效果
            flatten = input.permute(1, 0, 2, 3).contiguous().view(input.shape[1], -1) # permute(): 将数据按照特定顺序重排; contiguous(): 强制拷贝一份tensor; 
                                                                                      # view(): 重构tensor分为shape[1]行，-1表自动计算维度
            mean = (
                flatten.mean(1) # 计算每一行的平均值
                .unsqueeze(1) # 在对应位置增加维度，如原始维度为[1,2,3]，则新维度为[1,1,2,3]
                .unsqueeze(2)
                .unsqueeze(3)
                .permute(1, 0, 2, 3)
            )
            std = (
                flatten.std(1) # 按行进行标准差计算：根号[(差平方和)/样本数]
                .unsqueeze(1)
                .unsqueeze(2)
                .unsqueeze(3)
                .permute(1, 0, 2, 3)
            )

            self.loc.data.copy_(-mean) # 复制tensor，不共享存储空间独立存在，但是新tensor的梯度会累加到源tensor上
            self.scale.data.copy_(1 / (std + 1e-6))

    def forward(self, input):
        _, _, height, width = input.shape

        if self.initialized.item() == 0: # 构造时初始赋值为0，即第一次调用时增加initialization
            self.initialize(input)
            self.initialized.fill_(1) # 将tensor中所有值指定为1

        log_abs = logabs(self.scale) 

        logdet = height * width * torch.sum(log_abs) # 计算对数行列式

        if self.logdet:
            return self.scale * (input + self.loc), logdet # input：x，scale：s，loc：b/s

        else:
            return self.scale * (input + self.loc)

    def reverse(self, output):
        return output / self.scale - self.loc


class InvConv2d(nn.Module):
    def __init__(self, in_channel):
        super().__init__()

        weight = torch.randn(in_channel, in_channel) # 随机生成权重，weight： W
        q, _ = torch.qr(weight) # 计算矩阵的QR分解
        weight = q.unsqueeze(2).unsqueeze(3)
        self.weight = nn.Parameter(weight)

    def forward(self, input):
        _, _, height, width = input.shape

        out = F.conv2d(input, self.weight) #2D卷积操作，input为输入样本
        logdet = (
            height * width * torch.slogdet(self.weight.squeeze().double())[1].float() # slogdet：计算行列式的符号与对数
        ) # 计算可逆卷积层的对数行列式，Glow论文式(9)

        return out, logdet

    def reverse(self, output):
        return F.conv2d(
            output, self.weight.squeeze().inverse().unsqueeze(2).unsqueeze(3)
        )


class InvConv2dLU(nn.Module):
    def __init__(self, in_channel):
        super().__init__()

        weight = np.random.randn(in_channel, in_channel)
        q, _ = la.qr(weight)
        w_p, w_l, w_u = la.lu(q.astype(np.float32))# astype：转换数据类型；
                                                   # lu：LU分解；w_p: 置换矩阵，w_l: 具有单位对角线的下三角矩阵(M,K)或梯形矩阵K=min(M,N)，w_u: 上三角矩阵(K,N)或梯形矩阵
        w_s = np.diag(w_u) # 以一维矩阵形式输出对角元素
        w_u = np.triu(w_u, 1) # 只保留矩阵的上三角
        u_mask = np.triu(np.ones_like(w_u), 1) # ones_like：返回一个与输入矩阵大小一致，元素全为1的矩阵
        l_mask = u_mask.T # 转置

        w_p = torch.from_numpy(w_p)
        w_l = torch.from_numpy(w_l)
        w_s = torch.from_numpy(w_s)
        w_u = torch.from_numpy(w_u)

        self.register_buffer("w_p", w_p)
        self.register_buffer("u_mask", torch.from_numpy(u_mask))
        self.register_buffer("l_mask", torch.from_numpy(l_mask))
        self.register_buffer("s_sign", torch.sign(w_s))
        self.register_buffer("l_eye", torch.eye(l_mask.shape[0]))
        self.w_l = nn.Parameter(w_l)
        self.w_s = nn.Parameter(logabs(w_s))
        self.w_u = nn.Parameter(w_u)

    def forward(self, input):
        _, _, height, width = input.shape

        weight = self.calc_weight()

        out = F.conv2d(input, weight)
        logdet = height * width * torch.sum(self.w_s) # 计算可逆卷积层的对数行列式，Glow论文式(11)

        return out, logdet

    def calc_weight(self): # 计算W，Glow论文式(10)
        weight = (
            self.w_p
            @ (self.w_l * self.l_mask + self.l_eye)
            @ ((self.w_u * self.u_mask) + torch.diag(self.s_sign * torch.exp(self.w_s)))
        )

        return weight.unsqueeze(2).unsqueeze(3)

    def reverse(self, output):
        weight = self.calc_weight()

        return F.conv2d(output, weight.squeeze().inverse().unsqueeze(2).unsqueeze(3))


class ZeroConv2d(nn.Module): # 仿射耦合层的预备，促进训练效率
    def __init__(self, in_channel, out_channel, padding=1):
        super().__init__()

        self.conv = nn.Conv2d(in_channel, out_channel, 3, padding=0)
        self.conv.weight.data.zero_()
        self.conv.bias.data.zero_()
        self.scale = nn.Parameter(torch.zeros(1, out_channel, 1, 1))

    def forward(self, input):
        out = F.pad(input, [1, 1, 1, 1], value=1)
        out = self.conv(out)
        out = out * torch.exp(self.scale * 3)

        return out


class AffineCoupling(nn.Module): #仿射耦合层
    def __init__(self, in_channel, filter_size=512, affine=True):
        super().__init__()

        self.affine = affine

        self.net = nn.Sequential( # 类似容器，需要保证前一个模块的输出大小与下一个模块的输入大小是一致的
            nn.Conv2d(in_channel // 2, filter_size, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(filter_size, filter_size, 1),
            nn.ReLU(inplace=True),
            ZeroConv2d(filter_size, in_channel if self.affine else in_channel // 2),
        )

        self.net[0].weight.data.normal_(0, 0.05) # 初始化
        self.net[0].bias.data.zero_()

        self.net[2].weight.data.normal_(0, 0.05)
        self.net[2].bias.data.zero_()

    def forward(self, input):
        in_a, in_b = input.chunk(2, 1) # 进行维度拆分，在一维上拆分成两部分，对应于x_a, x_b

        if self.affine:
            log_s, t = self.net(in_a).chunk(2, 1) # chunk：在第一维度将tensor切成两份
            # s = torch.exp(log_s)
            s = F.sigmoid(log_s + 2)
            # out_a = s * in_a + t
            out_b = (in_b + t) * s # 是论文里的y_a

            logdet = torch.sum(torch.log(s).view(input.shape[0], -1), 1) # 计算对数行列式

        else:
            net_out = self.net(in_a)
            out_b = in_b + net_out
            logdet = None

        return torch.cat([in_a, out_b], 1), logdet # cat：concat

    def reverse(self, output):
        out_a, out_b = output.chunk(2, 1)

        if self.affine:
            log_s, t = self.net(out_a).chunk(2, 1)
            # s = torch.exp(log_s)
            s = F.sigmoid(log_s + 2)
            # in_a = (out_a - t) / s
            in_b = out_b / s - t

        else:
            net_out = self.net(out_a)
            in_b = out_b - net_out

        return torch.cat([out_a, in_b], 1)


class Flow(nn.Module): # 单个flow包含了actnorm->InvConv->AffineCoupling
    def __init__(self, in_channel, affine=True, conv_lu=True):
        super().__init__()

        self.actnorm = ActNorm(in_channel)

        if conv_lu:
            self.invconv = InvConv2dLU(in_channel)

        else:
            self.invconv = InvConv2d(in_channel)

        self.coupling = AffineCoupling(in_channel, affine=affine)

    def forward(self, input):
        out, logdet = self.actnorm(input)
        out, det1 = self.invconv(out)
        out, det2 = self.coupling(out)

        logdet = logdet + det1
        if det2 is not None:
            logdet = logdet + det2 # 对数行列式总和

        return out, logdet

    def reverse(self, output):
        input = self.coupling.reverse(output)
        input = self.invconv.reverse(input)
        input = self.actnorm.reverse(input)

        return input


def gaussian_log_p(x, mean, log_sd):
    return -0.5 * log(2 * pi) - log_sd - 0.5 * (x - mean) ** 2 / torch.exp(2 * log_sd)


def gaussian_sample(eps, mean, log_sd): # 调节样本阈值（去掉正态分布中两端不常见数据）
    return mean + torch.exp(log_sd) * eps

def gaussian_sample_reverse(input, mean, log_sd): # 归一化
    return (input - mean) / torch.exp(log_sd)


class Block(nn.Module):
    def __init__(self, in_channel, n_flow, split=True, affine=True, conv_lu=True):
        super().__init__()

        squeeze_dim = in_channel * 4

        self.flows = nn.ModuleList() # 可储存不同module，并自动将每个module的parameters添加到网络之中的容器，需要自己写forward
        for i in range(n_flow):
            self.flows.append(Flow(squeeze_dim, affine=affine, conv_lu=conv_lu))

        self.split = split

        if split:
            self.prior = ZeroConv2d(in_channel * 2, in_channel * 4)

        else:
            self.prior = ZeroConv2d(in_channel * 4, in_channel * 8)

    def forward(self, input): # 遵循Glow论文图二(b)
        b_size, n_channel, height, width = input.shape
        squeezed = input.view(b_size, n_channel, height // 2, 2, width // 2, 2)
        squeezed = squeezed.permute(0, 1, 3, 5, 2, 4)
        out = squeezed.contiguous().view(b_size, n_channel * 4, height // 2, width // 2)

        logdet = 0

        for flow in self.flows: # 多次遍历flow
            out, det = flow(out)
            logdet = logdet + det

        if self.split:
            out, z_new = out.chunk(2, 1)
            mean, log_sd = self.prior(out).chunk(2, 1)
            log_p = gaussian_log_p(z_new, mean, log_sd)
            log_p = log_p.view(b_size, -1).sum(1)

            z_new = gaussian_sample_reverse(z_new, mean, log_sd)

        else:
            zero = torch.zeros_like(out)
            mean, log_sd = self.prior(zero).chunk(2, 1)
            log_p = gaussian_log_p(out, mean, log_sd)
            log_p = log_p.view(b_size, -1).sum(1)
            z_new = out

            z_new = gaussian_sample_reverse(z_new, mean, log_sd)

        return out, logdet, log_p, z_new

    def reverse(self, output, eps=None, reconstruct=False):
        input = output

        if reconstruct:
            if self.split:
                input = torch.cat([output, eps], 1)

            else:
                input = eps

        else:
            if self.split:
                mean, log_sd = self.prior(input).chunk(2, 1)
                z = gaussian_sample(eps, mean, log_sd)
                input = torch.cat([output, z], 1)

            else:
                zero = torch.zeros_like(input)
                # zero = F.pad(zero, [1, 1, 1, 1], value=1)
                mean, log_sd = self.prior(zero).chunk(2, 1)
                z = gaussian_sample(eps, mean, log_sd)
                input = z

        for flow in self.flows[::-1]:
            input = flow.reverse(input)

        b_size, n_channel, height, width = input.shape

        unsqueezed = input.view(b_size, n_channel // 4, 2, 2, height, width)
        unsqueezed = unsqueezed.permute(0, 1, 4, 2, 5, 3)
        unsqueezed = unsqueezed.contiguous().view(
            b_size, n_channel // 4, height * 2, width * 2
        )

        return unsqueezed


class Glow(nn.Module):
    def __init__(
        self, in_channel, n_flow, n_block, affine=True, conv_lu=True
    ):
        super().__init__()

        self.blocks = nn.ModuleList()
        n_channel = in_channel
        for i in range(n_block - 1):
            self.blocks.append(Block(n_channel, n_flow, affine=affine, conv_lu=conv_lu))
            n_channel *= 2
        self.blocks.append(Block(n_channel, n_flow, split=False, affine=affine))

    def forward(self, input):
        log_p_sum = 0
        logdet = 0
        out = input
        z_outs = []

        for block in self.blocks: # 遍历每一块->块内遍历flow
            out, det, log_p, z_new = block(out)
            z_outs.append(z_new)
            logdet = logdet + det

            if log_p is not None:
                log_p_sum = log_p_sum + log_p

        return log_p_sum, logdet, z_outs

    def reverse(self, z_list, reconstruct=False):
        for i, block in enumerate(self.blocks[::-1]):
            if i == 0:
                input = block.reverse(z_list[-1], z_list[-1], reconstruct=reconstruct)

            else:
                input = block.reverse(input, z_list[-(i + 1)], reconstruct=reconstruct)

        return input
