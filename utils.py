import torch
from torch import nn
from scipy.io import savemat
import matplotlib.pyplot as plt

GAMMA = 4257.747892

# substitute for spatial-time-convertor stuff - faster and seems to make better RF pulses
class LearnablePulse(nn.Module):
    def __init__(self, Nt, ld, max_rf_hz=500):
        super().__init__()
        
        self.Nt = Nt
        self.ld = ld
        self.max_amp = max_rf_hz / GAMMA
        self.p = 5

        self.real = nn.Parameter(torch.randn(Nt, **ld) * 1e-2)
        self.imag = nn.Parameter(torch.randn(Nt, **ld) * 1e-2)
    
    def bound(self, x):
        # softplus, p=5 (for slightly sharper curve)
        # return x / (1 + (x.abs() / self.max_amp).pow(self.p)).pow(1.0 / self.p)

        # tanh (works better)
        return self.max_amp * torch.tanh(x / self.max_amp)

    def forward(self, B1=None):
        B = 1 if B1 is None else B1.shape[0]

        r = self.bound(self.real).unsqueeze(0).expand(B, -1)
        i = self.bound(self.imag).unsqueeze(0).expand(B, -1)
        
        return r, i

# maybe don't use this, since it just seems to make learning more unstable
# was used to test bloch-siegert off resonance stuff though
class OscLearnablePulse(LearnablePulse):
    def __init__(self, Nt, ld, dt=10e-6):
        super().__init__(Nt=Nt, ld=ld)

        self.dt = dt

        self.amp = nn.Parameter(torch.tensor(1e-3, **ld))
        self.freq = nn.Parameter(torch.tensor(4000, **ld)) # Hz
        self.phase = nn.Parameter(torch.tensor(0.0, **ld)) # rad
    
    def forward(self, B1=None):
        B = 1 if B1 is None else B1.shape[0]

        t = torch.arange(self.Nt, **self.ld) * self.dt
        phi = 2 * torch.pi * self.freq * t + self.phase

        rot_real = self.amp * torch.cos(phi)
        rot_imag = self.amp * torch.sin(phi)

        r = (self.real + rot_real).unsqueeze(0).expand(B, -1)
        i = (self.imag + rot_imag).unsqueeze(0).expand(B, -1)
        
        return r, i

def save_mat(
        rRF, iRF,
        target_profile,
        predict_profile,
        loss,
        args,
        epoch, step,
        pulse,
):
    save_dict = {
        'rRF': rRF.numpy(force=True), # 800 doubles
        'iRF': iRF.numpy(force=True), # 800 doubles
        'target_profile': target_profile.numpy(force=True),     # phase map, 5850 doubles
        'predict_profile': predict_profile.numpy(force=True),   # magnetization map, 5850 doubles
        'loss': loss.numpy(force=True), # 1 double
        'epoch': epoch, # 1 int
        'step': step, # 1 int
    }

    if isinstance(pulse, OscLearnablePulse):
        save_dict.update(
            {
                'amp': pulse.amp.numpy(force=True),
                'freq': pulse.freq.numpy(force=True),
                'phase': pulse.phase.numpy(force=True),
            }
        )

    name = args.log_path + f'mats/{epoch}_{step}.mat'
    
    # print(f'saving mat with name "{name}"')
    savemat(name, save_dict)
