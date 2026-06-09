import torch
import torch.nn as nn
from .dnpd import DNPDDefense
from .tcd import TCDDefense
from .fdni import FDNIDefense

class EDFDefense(nn.Module):
    """
    集成防御框架 (Ensemble Defense Framework, EDF)

    组合多种轻量级防御方法
    """

    def __init__(self, base_model,
                 use_dnpd=True, dnpd_scale=0.05,
                 use_tcd=True, tcd_prob=0.2,
                 use_fdni=True, fdni_scale=0.03):
        super().__init__()
        self.base_model = base_model
        self.use_dnpd = use_dnpd
        self.use_tcd = use_tcd
        self.use_fdni = use_fdni

        # 初始化各个防御组件
        if use_dnpd:
            self.dnpd_scale = dnpd_scale
        if use_tcd:
            self.tcd_prob = tcd_prob
        if use_fdni:
            self.fdni_scale = fdni_scale

    def add_frequency_noise(self, x):
        """频域噪声注入"""
        import torch.fft as fft
        x_freq = fft.fft2(x, dim=(-2, -1))
        noise_real = torch.randn_like(x_freq.real) * self.fdni_scale
        noise_imag = torch.randn_like(x_freq.imag) * self.fdni_scale
        x_freq_noisy = torch.complex(x_freq.real + noise_real, x_freq.imag + noise_imag)
        return fft.ifft2(x_freq_noisy, dim=(-2, -1)).real

    def forward(self, x, timestep):
        """前向传播时应用集成防御"""
        if self.training:
            # 训练时不应用防御
            return self.base_model(x, timestep)
        else:
            # 推理时应用多种防御

            # 1. 频域噪声注入
            if self.use_fdni:
                x = self.add_frequency_noise(x)

            # 2. 时间步混淆
            if self.use_tcd and torch.rand(1).item() < self.tcd_prob:
                max_offset = 30
                offset = torch.randint(-max_offset, max_offset + 1, (1,)).item()
                timestep = torch.clamp(timestep + offset, 0, 999)

            # 3. 获取基础预测
            noise_pred = self.base_model(x, timestep)

            # 4. 动态噪声扰动
            if self.use_dnpd:
                perturbation = torch.randn_like(noise_pred) * self.dnpd_scale
                scale = (timestep.float() / 1000.0).view(-1, 1, 1, 1)
                perturbation = perturbation * scale
                noise_pred = noise_pred + perturbation

            return noise_pred

def apply_edf_defense(ddpm_model,
                     use_dnpd=True, dnpd_scale=0.05,
                     use_tcd=True, tcd_prob=0.2,
                     use_fdni=True, fdni_scale=0.03):
    """
    应用EDF集成防御到DDPM模型

    Args:
        ddpm_model: DDPM模型
        use_dnpd: 是否使用DNPD
        dnpd_scale: DNPD扰动强度
        use_tcd: 是否使用TCD
        tcd_prob: TCD混淆概率
        use_fdni: 是否使用FDNI
        fdni_scale: FDNI噪声强度

    Returns:
        defended_model: 添加了防御的模型
    """
    ddpm_model.model = EDFDefense(
        ddpm_model.model,
        use_dnpd=use_dnpd, dnpd_scale=dnpd_scale,
        use_tcd=use_tcd, tcd_prob=tcd_prob,
        use_fdni=use_fdni, fdni_scale=fdni_scale
    )
    return ddpm_model
