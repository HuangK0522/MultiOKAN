import time
import torch
import torch.nn.functional as F
from timm.utils import AverageMeter

from utils import reduce_tensor, get_progress
from .base_method import Base_method

class Template(Base_method):

    def __init__(self, args, ds_config, base_criterion):
        Base_method.__init__(self, args, ds_config, base_criterion)
        self.model = self.build_model(args)

    def build_model(self, args):
        return None  # Waiting
    
    def cal_loss(self, pred_y, batch_y):
        """criterion of the model."""
        loss = self.base_criterion(pred_y, batch_y)
        if "AE" not in self.args.model_type:
            return loss

        grad_match_lambda = float(getattr(self.args, "grad_match_lambda", 0.0))
        grad_weight_lambda = float(getattr(self.args, "grad_weight_lambda", 0.0))

        if grad_match_lambda > 0:
            pred_dx, pred_dy = self._spatial_diff(pred_y)
            label_dx, label_dy = self._spatial_diff(batch_y)
            grad_match_loss = 0.5 * (
                self._pixel_loss_map(pred_dx, label_dx).mean()
                + self._pixel_loss_map(pred_dy, label_dy).mean()
            )
            loss = loss + grad_match_lambda * grad_match_loss

        if grad_weight_lambda > 0:
            weight = self._label_grad_weight(batch_y).detach()
            grad_weight_loss = (self._pixel_loss_map(pred_y, batch_y) * weight).mean()
            loss = loss + grad_weight_lambda * grad_weight_loss

        return loss

    def _pixel_loss_map(self, pred_y, batch_y):
        loss_name = str(getattr(self.args, "lossfun", "MSE")).lower()
        if loss_name == "mse":
            return (pred_y - batch_y).pow(2)
        if loss_name in ["mae", "l1", "l1loss"]:
            return torch.abs(pred_y - batch_y)
        if loss_name == "smoothl1loss":
            return F.smooth_l1_loss(pred_y, batch_y, reduction="none")
        return (pred_y - batch_y).pow(2)

    def _spatial_diff(self, data):
        dx = data.diff(dim=-1)
        dy = data.diff(dim=-2)
        return dx, dy

    def _label_grad_weight(self, label):
        dx, dy = self._spatial_diff(label)
        grad = torch.zeros_like(label)
        grad[..., :, 1:] += dx.abs()
        grad[..., :, :-1] += dx.abs()
        grad[..., 1:, :] += dy.abs()
        grad[..., :-1, :] += dy.abs()

        eps = float(getattr(self.args, "grad_weight_eps", 1e-6))
        max_weight = float(getattr(self.args, "grad_weight_max", 10.0))
        grad_mean = grad.mean(dim=(-2, -1), keepdim=True)
        weight = grad / (grad_mean + eps)
        if max_weight > 0:
            weight = torch.clamp(weight, max=max_weight)
        return weight

    def predict(self, batch_x):
        """Forward the model"""
        pred_y = self.model(batch_x)
        return pred_y

    def train_one_epoch(self, train_loader, epoch, num_updates, **kwargs):
        """Train the model with train_loader."""
        data_time_m = AverageMeter()
        losses_m = AverageMeter()
        self.model.train()
        log_buffer = "Training..."
        progress = get_progress()
        
        end = time.time()
        with progress:
            if self.rank == 0:
                train_pbar = progress.add_task(description=log_buffer, total=len(train_loader))
            
            for batch_x, batch_y in train_loader:
                data_time_m.update(time.time() - end)
                if self.by_epoch or not self.dist:
                    self.optimizer.zero_grad()

                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

                pred_y = self.predict(batch_x)
                loss = self.cal_loss(pred_y, batch_y)

                if not self.dist:
                    loss.backward()
                else:
                    self.model.backward(loss)

                if self.by_epoch or not self.dist:
                    self.optimizer.step()
                else:
                    self.model.step()
                
                if not self.dist and not self.by_epoch:
                    self.scheduler.step()

                torch.cuda.synchronize()
                num_updates += 1

                if self.dist:
                    losses_m.update(reduce_tensor(loss), batch_x.size(0))
                else:
                    losses_m.update(loss.item(), batch_x.size(0))

                if self.rank == 0:
                    log_buffer = 'train loss: {:.4e}'.format(loss.item())
                    log_buffer += ' | data time: {:.4e}'.format(data_time_m.avg)
                    progress.update(train_pbar, advance=1)#, description=f"{log_buffer}")

                end = time.time()  # end for
        
        if self.by_epoch:
            self.scheduler.step(epoch)

        try:
            import core.lossfun as _lf
            if hasattr(_lf, 'update_ssim_alpha'):
                _lf.update_ssim_alpha(epoch)
        except Exception:
            pass

        if hasattr(self.optimizer, 'sync_lookahead'):
            self.optimizer.sync_lookahead()

        return num_updates, losses_m
