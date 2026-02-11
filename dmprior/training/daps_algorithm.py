import torch
import tqdm
import numpy as np
from ..utils.scheduler import Scheduler
from ..utils.diffusion import DiffusionSampler
import time
import gc


class LangevinDynamics:

    def __init__(self, num_steps, lr, tau=0.01, lr_min_ratio=0.01):
        """
            Initializes the Langevin dynamics sampler with the given parameters.

            Parameters:
                num_steps (int): Number of steps in the sampling process.
                lr (float): Learning rate.
                tau (float): Noise parameter.
                lr_min_ratio (float): Minimum learning rate ratio.
        """
        super().__init__()
        self.num_steps = num_steps
        self.lr = lr
        self.tau = tau
        self.lr_min_ratio = lr_min_ratio

    def sample(self, x0hat, operator, measurement, sigma, ratio, verbose=False):
        
        """
            Samples using Langevin dynamics.

            Parameters:
                x0hat (torch.Tensor): Initial state.
                operator (Operator): Operator module.
                measurement (torch.Tensor): Measurement tensor.
                sigma (float): Current sigma value.
                ratio (float): Current step ratio.
                record (bool): Whether to record the trajectory.
                verbose (bool): Whether to display progress bar.

            Returns:
                torch.Tensor: The final sampled state.
        """
        pbar = tqdm.trange(self.num_steps) if verbose else range(self.num_steps)
        lr = self.get_lr(ratio)
        x0hat = x0hat.detach()
        x = x0hat.clone().detach().requires_grad_(True)
        optimizer = torch.optim.SGD([x], lr)
        for _ in pbar:
            optimizer.zero_grad(set_to_none=True)

            gradient = operator.gradient(x, measurement, return_loss=False, update=True, ratio=ratio, tau=self.tau) / (2 * self.tau ** 2)
            gradient += (x - x0hat) / sigma ** 2
            x.grad = gradient

            optimizer.step()
            with torch.no_grad():
                epsilon = torch.randn_like(x)
                x.data = x.data + np.sqrt(2 * lr) * epsilon
            if torch.isnan(x).any():
                return torch.zeros_like(x)
        result = x.detach().clone()
        if x.grad is not None:
            x.grad = None
        del optimizer, x

        return result

    def get_lr(self, ratio):
        p = 1
        multiplier = (1 ** (1 / p) + ratio * (self.lr_min_ratio ** (1 / p) - 1 ** (1 / p))) ** p
        return multiplier * self.lr


class DAPS:

    def __init__(self, net, forward_op, annealing_scheduler_config={}, diffusion_scheduler_config={}, lgvd_config={}):
        """
            Initializes the DAPS sampler with the given configurations.

            Parameters:
                annealing_scheduler_config (dict): Configuration for annealing scheduler.
                diffusion_scheduler_config (dict): Configuration for diffusion scheduler.
                lgvd_config (dict): Configuration for Langevin dynamics.
        """
        super(DAPS, self).__init__()
        self.net = net
        self.net.eval().requires_grad_(False)
        self.forward_op = forward_op
        self.net.training = False
        self.annealing_scheduler = Scheduler(**annealing_scheduler_config)
        self.diffusion_scheduler_config = diffusion_scheduler_config
        self.lgvd = LangevinDynamics(**lgvd_config)
        for p in self.net.parameters():
            p.requires_grad_(False)

    def inference(self, observation, init_y=None, num_samples=1, verbose=True):
        """
            Samples using the DAPS method.

            Parameters:
                operator (nn.Module): Operator module.
                measurement (torch.Tensor): Measurement tensor.
                evaluator (Evaluator): Evaluation function.
                record (bool): Whether to record the trajectory.
                verbose (bool): Whether to display progress bar.

            Returns:
                torch.Tensor: The final sampled state.
        """

        for module in self.net.modules():
            module._forward_hooks.clear()
            module._backward_hooks.clear()
        gc.collect()
        torch.cuda.empty_cache()
        
        t0 = time.time()
        if num_samples > 1:
            observation = observation.repeat(num_samples, 1, 1, 1)
        device = self.forward_op.device
        self.net.training = False
        if self.forward_op.type == 'SR':
            self.forward_op.initialise_C(observation)

        pbar = tqdm.trange(self.annealing_scheduler.num_steps) if verbose else range(self.annealing_scheduler.num_steps)
        if init_y is not None:
            #this is 176 176 176 so need to add num_samples and 1 channel dimension
            if len(init_y.shape) == 3:
                init_y = init_y.unsqueeze(0).unsqueeze(0).repeat(num_samples, 1, 1, 1, 1)
            noise = torch.randn_like(init_y)
            xt = init_y + noise * self.annealing_scheduler.sigma_max
        else:
            xt = torch.randn(num_samples, 1, self.net.img_resolution, self.net.img_resolution, self.net.img_resolution, device=device) * self.annealing_scheduler.sigma_max
        xt = xt.detach().clone()

        for step in pbar:
            sigma = self.annealing_scheduler.sigma_steps[step]

            # 1. reverse diffusion
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                diffusion_scheduler = Scheduler(**self.diffusion_scheduler_config, sigma_max=sigma)
                sampler = DiffusionSampler(diffusion_scheduler)
                del diffusion_scheduler

                with torch.no_grad():
                    x0hat = sampler.sample(self.net, xt, SDE=False, verbose=False)
                del sampler

            # 2. langevin dynamics
            x0y = self.lgvd.sample(x0hat, self.forward_op, observation, sigma, step / self.annealing_scheduler.num_steps).detach()
            del x0hat
            torch.cuda.empty_cache()

            # 3. forward diffusion
            noise = torch.randn_like(x0y) * self.annealing_scheduler.sigma_steps[step + 1]
            xt.copy_(x0y + noise)
            del x0y, noise

        result = xt.detach().clone()
        result = result.clamp(-1.0, 1.0)
        del observation, xt
        gc.collect()
        torch.cuda.empty_cache()

        print("Total inference time: ", time.time() - t0)
        return result