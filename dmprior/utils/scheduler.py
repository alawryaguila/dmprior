import torch
import copy

class Scheduler:
    def __init__(self, num_steps=10, sigma_max=100, sigma_min=0.01, sigma_final=None, schedule='linear',
                 timestep='poly-7', scaling='none', device='cuda'):
        self.num_steps = num_steps
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.sigma_final = sigma_final if sigma_final is not None else sigma_min
        self.schedule = schedule
        self.timestep = timestep
        self.device = device

        steps = torch.linspace(0, 1, num_steps, device=device)
        sigma_fn, sigma_derivative_fn, sigma_inv_fn = self.get_sigma_fn(schedule)
        time_step_fn = self.get_time_step_fn(timestep, sigma_max, sigma_min)
        scaling_fn, scaling_derivative_fn = self.get_scaling_fn(scaling)

        if self.schedule == 'vp':
            self.sigma_max = sigma_fn(torch.tensor(1.0, device=device)) * scaling_fn(torch.tensor(1.0, device=device))

        time_steps = torch.stack([time_step_fn(s) for s in steps])
        time_steps = torch.cat([time_steps, sigma_inv_fn(torch.tensor(self.sigma_final, device=device)).unsqueeze(0)])
        sigma_steps = torch.stack([sigma_fn(t) for t in time_steps])
        scaling_steps = torch.stack([scaling_fn(t) for t in time_steps])

        scaling_factor = torch.stack([
            1 - scaling_derivative_fn(time_steps[i]) / scaling_fn(time_steps[i]) * (time_steps[i] - time_steps[i + 1])
            for i in range(num_steps)
        ])

        factor_steps = torch.stack([
            2 * scaling_fn(time_steps[i]) ** 2 * sigma_fn(time_steps[i]) * sigma_derivative_fn(time_steps[i]) *
            (time_steps[i] - time_steps[i + 1])
           for i in range(num_steps)
        ])
        #factor_steps = torch.stack([
        #    2 * sigma_fn(time_steps[i]) * sigma_derivative_fn(time_steps[i]) * (time_steps[i] - time_steps[i + 1])
        #    for i in range(num_steps)
        #])
        
        self.sigma_steps = sigma_steps
        self.time_steps = time_steps
        self.factor_steps = torch.clamp(factor_steps, min=0.0)  # Ensure non-negative
        self.scaling_factor = scaling_factor
        self.scaling_steps = scaling_steps

    def get_sigma_fn(self, schedule):
        if schedule == 'sqrt':
            sigma_fn = lambda t: torch.sqrt(t)
            sigma_derivative_fn = lambda t: 0.5 / torch.sqrt(t)
            sigma_inv_fn = lambda sigma: sigma ** 2

        elif schedule == 'linear':
            sigma_fn = lambda t: t
            sigma_derivative_fn = lambda t: torch.ones_like(t)
            sigma_inv_fn = lambda t: t

        elif schedule == 'vp':
            beta_d = 19.9
            beta_min = 0.1
            sigma_fn = lambda t: torch.sqrt(torch.exp(beta_d * t**2 / 2 + beta_min * t) - 1)
            sigma_derivative_fn = lambda t: (
                (beta_d * t + beta_min) * torch.exp(beta_d * t**2 / 2 + beta_min * t) / 2 / sigma_fn(t)
            )
            sigma_inv_fn = lambda sigma: (
                torch.sqrt(beta_min ** 2 + 2 * beta_d * torch.log(sigma**2 + 1)) / beta_d - beta_min / beta_d
            )

        else:
            raise NotImplementedError(f"Schedule '{schedule}' not supported.")
        return sigma_fn, sigma_derivative_fn, sigma_inv_fn

    def get_scaling_fn(self, schedule):
        if schedule == 'vp':
            beta_d = 19.9
            beta_min = 0.1
            scaling_fn = lambda t: 1 / torch.sqrt(torch.exp(beta_d * t**2 / 2 + beta_min * t))
            scaling_derivative_fn = lambda t: (
                - (beta_d * t + beta_min) / 2 / torch.sqrt(torch.exp(beta_d * t**2 / 2 + beta_min * t))
            )
        else:
            scaling_fn = lambda t: torch.ones_like(t)
            scaling_derivative_fn = lambda t: torch.zeros_like(t)
        return scaling_fn, scaling_derivative_fn

    def get_time_step_fn(self, timestep, sigma_max, sigma_min):
        if timestep == 'log':
            def get_fn(r): return sigma_max ** 2 * (sigma_min ** 2 / sigma_max ** 2) ** r
        elif timestep.startswith('poly'):
            p = int(timestep.split('-')[1])
            def get_fn(r): return (sigma_max ** (1 / p) + r * (sigma_min ** (1 / p) - sigma_max ** (1 / p))) ** p
        elif timestep == 'vp':
            def get_fn(r): return 1 - r * (1 - 1e-3)
        else:
            raise NotImplementedError(f"Timestep '{timestep}' not supported.")
        return lambda r: torch.tensor(float(get_fn(r.item())), device=self.device)

    @classmethod
    def get_partial_scheduler(cls, scheduler, new_sigma_max):
        new_scheduler = copy.deepcopy(scheduler)
        mask = scheduler.sigma_steps < new_sigma_max
        num_steps = torch.sum(mask).item() + 1

        new_scheduler.num_steps = num_steps - 1
        new_scheduler.sigma_max = new_sigma_max
        new_scheduler.sigma_steps = scheduler.sigma_steps[-num_steps:]
        new_scheduler.time_steps = scheduler.time_steps[-num_steps:]
        new_scheduler.factor_steps = scheduler.factor_steps[-num_steps:]
        new_scheduler.scaling_factor = scheduler.scaling_factor[-num_steps:]
        new_scheduler.scaling_steps = scheduler.scaling_steps[-num_steps:]
        return new_scheduler
