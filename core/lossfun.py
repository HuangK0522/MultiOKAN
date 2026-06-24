from torch import nn
import torch

def MAE(pred_y, batch_y):
    return nn.L1Loss()(pred_y, batch_y)


def MSE(pred_y, batch_y):
    return nn.MSELoss()(pred_y, batch_y)


def SmoothL1Loss(pred_y, batch_y):
    return nn.SmoothL1Loss()(pred_y, batch_y)


def MSE_SmoothL1(pred_y, batch_y):
    return 0.7 * nn.MSELoss()(pred_y, batch_y) + 0.3 * nn.SmoothL1Loss()(pred_y, batch_y)


# ── Dynamic SSIM weight state ─────────────────────────────────────────────────
# Decays every `decay_every` epochs: alpha *= decay_factor (floor: min_alpha).
# Call update_ssim_alpha(epoch) once per epoch from the training loop.
_ssim_state = {
    "alpha":        0.2,   # initial SSIM weight
    "decay_factor": 0.1,   # multiply by this on each decay event
    "decay_every":  300,   # epochs between decay events
    "min_alpha":    1e-4,  # floor so SSIM never vanishes completely
    "last_decay":   0,     # epoch index of last decay
}

def update_ssim_alpha(epoch: int) -> None:
    """Decay SSIM weight by decay_factor every decay_every epochs.
    Schedule: 0.2 → 0.02 (ep 300) → 0.002 (ep 600) → 0.0002 (ep 900) …"""
    s = _ssim_state
    if epoch > 0 and (epoch - s["last_decay"]) >= s["decay_every"]:
        s["alpha"] = max(s["alpha"] * s["decay_factor"], s["min_alpha"])
        s["last_decay"] = epoch


def _ssim(x, y, kernel_size=11, sigma=1.5, C1=4e-4, C2=36e-4):
    """SSIM on (B, C, H, W); returns scalar mean.
    C1/C2 sized for data range ~[-1,1] (L=2): (0.01*2)^2, (0.03*2)^2.
    Variance terms clamped to >=0 to prevent floating-point instability."""
    import torch.nn.functional as F
    B, C, H, W = x.shape
    coords = torch.arange(kernel_size, dtype=x.dtype, device=x.device) - kernel_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = (g.unsqueeze(0) * g.unsqueeze(1)).view(1, 1, kernel_size, kernel_size)
    kernel = kernel.expand(C, 1, kernel_size, kernel_size)
    pad = kernel_size // 2
    mu_x  = F.conv2d(x,   kernel, padding=pad, groups=C)
    mu_y  = F.conv2d(y,   kernel, padding=pad, groups=C)
    mu_x2, mu_y2, mu_xy = mu_x**2, mu_y**2, mu_x * mu_y
    sig_x2 = (F.conv2d(x * x, kernel, padding=pad, groups=C) - mu_x2).clamp(min=0)
    sig_y2 = (F.conv2d(y * y, kernel, padding=pad, groups=C) - mu_y2).clamp(min=0)
    sig_xy =  F.conv2d(x * y, kernel, padding=pad, groups=C) - mu_xy
    num = (2 * mu_xy + C1) * (2 * sig_xy + C2)
    den = (mu_x2 + mu_y2 + C1) * (sig_x2 + sig_y2 + C2)
    return (num / den).mean()


def MSE_SSIM(pred_y, batch_y):
    """(1−α)·MSE + α·(1−SSIM), where α decays via update_ssim_alpha().
    Handles (B,1,F,H,W) or (B,C,H,W)."""
    alpha = _ssim_state["alpha"]
    mse = nn.MSELoss()(pred_y, batch_y)
    if pred_y.dim() == 5:
        B, _, F, H, W = pred_y.shape
        x = pred_y.reshape(B * F, 1, H, W)
        y = batch_y.reshape(B * F, 1, H, W)
    else:
        x, y = pred_y, batch_y
    ssim_val = _ssim(x, y)
    return (1.0 - alpha) * mse + alpha * (1.0 - ssim_val)


def CEL(pred_y, batch_y):
    return nn.CrossEntropyLoss()(pred_y, batch_y)


def Log(pred_y, batch_y):
    return nn.LogSoftmax()(pred_y, batch_y)


class Regularization(torch.nn.Module):
    def __init__(self,model,weight_decay,p=2,dist=False):
        '''
        :param model 模型
        :param weight_decay:正则化参数
        :param p: 范数计算中的幂指数值，默认求2范数,
                  当p=2为L2正则化,p=1为L1正则化
        '''
        super(Regularization, self).__init__()
        if weight_decay <= 0:
            raise ValueError("param weight_decay can not <=0")
        self.dist = dist
        self.check_dist(model)
        self.weight_decay=weight_decay
        self.p=p
        self.weight_list=self.get_weight(self.model)
 
    def to(self,device):
        '''
        指定运行模式
        :param device: cude or cpu
        :return:
        '''
        self.device=device
        super().to(device)
        return self
 
    def forward(self, model):
        self.check_dist(model)
        self.weight_list=self.get_weight(self.model)#获得最新的权重
        reg_loss = self.regularization_loss(self.weight_list, self.weight_decay, self.p)
        return reg_loss
 
    def check_dist(self, model):
        if self.dist:
            self.model=model.module
        else:
            self.model=model

    def get_weight(self,model):
        '''
        获得模型的权重列表
        :param model:
        :return:
        '''
        weight_list = []
        for name, param in model.named_parameters():
            if 'weight' in name:
                weight = (name, param)
                weight_list.append(weight)
        return weight_list
 
    def regularization_loss(self,weight_list, weight_decay, p=2):
        '''
        计算张量范数
        :param weight_list:
        :param p: 范数计算中的幂指数值，默认求2范数
        :param weight_decay:
        :return:
        '''
        reg_loss=0
        for name, w in weight_list:
            l2_reg = torch.norm(w, p=p)
            reg_loss = reg_loss + l2_reg
 
        reg_loss=weight_decay*reg_loss
        return reg_loss

