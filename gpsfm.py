import time, os, yaml, math, sys
from argparse import ArgumentParser, ArgumentTypeError
from contextlib import nullcontext
from datetime import datetime
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import csv
import scipy.io as sio

import torch
from torch import nn
import torch.nn.functional as F

from utils import LearnablePulse
from utils import save_mat

import signal
stop_training = False
def _request_stop(signum, _):
    global stop_training
    stop_training = True
    print(f"\nReceived signal {signum}. Will stop after the current epoch", flush=True)

signal.signal(signal.SIGQUIT, _request_stop) # ctrl+\

now = datetime.now
GAMMA = 4257.747892

class BlochSim(nn.Module):
    def __init__(
            self,
            T=8e-3,                 # [0, T), seconds
            nB0=64, nB1=64,         # voxel count, equivalent to nvox, nvoy
            dt=10e-6,               # seconds
            B0_range=(0, 150),      # Hz ?
            B1_range=(0.35, 1.75),  # relative (no units)
            FOV=16,                 # cm
            ld=None,                # device/dtype dict
        ):
        super().__init__()

        self.T = T
        self.nB0, self.nB1 = nB0, nB1
        self.dt = dt
        self.B0_low, self.B0_high = B0_range
        self.B1_low, self.B1_high = B1_range
        self.FOV = FOV
        self.ld = ld

        self.Nt = int(self.T / self.dt)

        self.register_buffer('Xgrid', torch.linspace(-self.FOV / 2, self.FOV / 2, self.nB0, **self.ld).reshape(1, 1, 1, self.nB0, 1))
        self.register_buffer('Ygrid', torch.linspace(-self.FOV / 2, self.FOV / 2, self.nB1, **self.ld).reshape(1, 1, 1, 1, self.nB1))
    
    def forward(
            self,
            rRF, iRF,           # both [B, Nt]
            Gx=None, Gy=None,   # both [B, Nt]
            B0=None, B1=None,   # both [B, nB0, nB1]
            M0=None,            # if None, default to (0, 0, 1)
            fatmap=None,        # [B, nB0, nB1]
            co=0,               # Hz, carrier offset - relative to water = 3T * 42.58 MHz/T = 127.74 Hz
        ):
        '''
        To learn the pulse:
            B0, B1 = None
            M0 = 0 (or maybe unit along y?)
            fatmap = 0
        
        To simulate pulse with inhomogeneities
            B0, B1 = field maps
            M0 = 0 (or maybe unit along y?)
            fatmap = corresponding fat map
        '''

        B = rRF.shape[0]

        # water & fat chemical shift, one peak for now
        fat_ratios = torch.tensor([1.0], **self.ld)
        delta = torch.tensor([0.0, -434.32], **self.ld)
        P = delta.shape[0]

        # in the future could look like:
        # fat_ratios = torch.tensor([     0.087, 0.693, 0.128, 0.004, 0.039, 0.048], **ld)
        # delta = torch.tensor(     [0.0, -3.80, -3.40, -2.60, -1.94, -0.39, 0.60 ], **ld)

        # assert torch.allclose(fat_ratios.sum(), torch.tensor(1.0, **ld))
        assert fat_ratios.shape[0] == delta.shape[0] - 1

        mx = torch.zeros([B, P, self.nB0, self.nB1], **self.ld)
        my = torch.zeros([B, P, self.nB0, self.nB1], **self.ld)
        mz = torch.ones([B, P, self.nB0, self.nB1], **self.ld)

        # [B, P, nB0, nB1, 3]
        m = torch.stack([mx, my, mz], dim=-1)

        if M0 is not None:
            # M0: [B, nB0, nB1, 3]
            m = M0.unsqueeze(1).repeat(1, P, 1, 1, 1).to(**self.ld)
        
        # [B, nB0, nB1], no Nt yet
        if B0 is None:
            B0 = torch.linspace(self.B0_low, self.B0_high, self.nB0, **self.ld).reshape(1, self.nB0, 1)
        if B1 is None:
            # B1 = torch.linspace(self.B1_low, self.B1_high, self.nB1, **ld).reshape(1, 1, self.nB1)
            B1 = torch.ones([self.nB1], **self.ld).reshape(1, 1, self.nB1)

        if fatmap is None:
            fatmap = torch.zeros_like(B0, **self.ld)
        
        B0 = B0.unsqueeze(1) + delta.reshape(1, P, 1, 1) # [B, P, nB0, nB1]
        
        b1 = GAMMA * torch.sqrt(rRF ** 2 + iRF ** 2).reshape(B, self.Nt, 1, 1) * B1.unsqueeze(1) # [B, Nt] * [B, 1, nB0, nB1]
        b1 = b1.unsqueeze(2).repeat(1, 1, P, 1, 1) # [B, Nt, P, nB0, nB1]

        sM_f = (
            B0.unsqueeze(1) # [B, 1, P, nB0, nB1]
            + GAMMA
            * ( # [B, Nt, 1, 1->nB0, 1->nB1]
                Gx.reshape(B, self.Nt, 1, 1, 1) * self.Xgrid
                + Gy.reshape(B, self.Nt, 1, 1, 1) * self.Ygrid
            )
            - co
            # + torch.sqrt((co - delta.reshape(1, 1, P, 1, 1)) ** 2 + b1 ** 2) - co
        )

        # bloch siegert term.
        sM_f_rf = -sM_f
        denom = sM_f_rf.sign() * torch.max(sM_f_rf.abs(), 5 * b1) #?
        omega_bs = b1 ** 2 / (2 * denom)

        beff = torch.sqrt(b1 ** 2 + (sM_f + omega_bs) ** 2) # [B, Nt, P, nB0, nB1]

        # broadcast [B, Nt] -> [B, Nt, P, nB0, nB1]
        phi = torch.atan2(iRF + 1e-6, rRF + 1e-6).reshape(B, self.Nt, 1, 1, 1)
        beta = torch.atan2((sM_f + omega_bs) + 1e-6, b1 + 1e-6)
        theta = 2 * torch.pi * beff * self.dt

        # phi, beta, theta     -> calculate_R                -> reshape
        # [B, Nt, P, nB0, nB1] -> [B, Nt, P, nB0, nB1, 3, 3] -> [B, Nt, P * nB0 * nB1, 3, 3]
        R = self.calculate_R(phi, beta, theta).reshape(B, self.Nt, P * self.nB0 * self.nB1, 3, 3)
        # [B, Nt, D, 3, 3] -> [B, P, nB0, nB1, 3, 3]
        R = self.matrix_chain_multiply(R).reshape(B, P, self.nB0, self.nB1, 3, 3)

        # [B, P, nB0, nB1, 3, 3] @ [B, P, nB0, nB1, 3, 1] -> [B, P, nB0, nB1, 3]
        m = torch.matmul(R, m.unsqueeze(-1)).squeeze(-1)

        # [B, nB0, nB1, 3]
        m_w = m[:, 0, ...]
        m_f = torch.sum(m[:, 1:, ...] * fat_ratios.unsqueeze(0), dim=1)

        fatmap = fatmap.unsqueeze(-1) # for broadcasting to last dimension=3
        return m_w * (1.0 - fatmap) + m_f * fatmap

    def calculate_R(self, phi, beta, theta):
        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)
        cos_beta = torch.cos(beta)
        sin_beta = torch.sin(beta)
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)

        k = 1.0 - cos_theta
        
        # axis components
        nx = cos_beta * cos_phi
        ny = cos_beta * sin_phi
        nz = sin_beta

        R11 = cos_theta + k * nx * nx
        R12 = k * nx * ny - nz * sin_theta
        R13 = k * nx * nz + ny * sin_theta

        R21 = k * ny * nx + nz * sin_theta
        R22 = cos_theta + k * ny * ny
        R23 = k * ny * nz - nx * sin_theta

        R31 = k * nz * nx - ny * sin_theta
        R32 = k * nz * ny + nx * sin_theta
        R33 = cos_theta + k * nz * nz

        R = torch.stack([
            torch.stack([R11, R12, R13], dim=-1),
            torch.stack([R21, R22, R23], dim=-1),
            torch.stack([R31, R32, R33], dim=-1)
        ], dim=-2)

        return R

    def matrix_chain_multiply(self, R):
        # take in [B, Nmats, D, 3, 3] (probably we have B=1)
        # turn to [B, D, Nmats, 3, 3]
        R = R.flip(1).permute(0, 2, 1, 3, 4)
        N = R.shape[2]

        while N > 1:
            if N % 2 == 1: # odd length
                spare = R[..., -1:, :, :] # keep the first column (right-most factor)
                R = R[..., :-1, :, :] # drop it from the pairing slice
                N -= 1
            else: # even length
                spare = None

            left = R[..., 0::2, :, :] # [B, D, Nmats / 2, 3, 3]
            right = R[..., 1::2, :, :] # [B, D, Nmats / 2, 3, 3]
            R = torch.matmul(left, right)

            if spare is not None:                  # prepend the untouched right-most factor
                R = torch.cat((R, spare), dim=2)

            N = R.shape[2]
        
        # print(f'R shape: {R.shape}')
        return R.squeeze(2) # [B, D, 3, 3]

def train_epoch(
        RFpulse,              # pulse, opt
        bloch,              # bloch simulator
        target_phase,       # [B, nB0, nB1] angle
        B1,                 # [B, 1, nB1] - for stc's and bloch, since not using linear B1 grid spacing...
        args, log,          # args, log has {time, epoch, batch, loss, running_loss}
        ld,                 # device/dtype data dict
        epoch,
):
    pulse, opt = RFpulse

    B = B1.shape[0]
    flip_angle = torch.tensor(torch.pi / 9, **ld).reshape(1, 1, 1).expand(B, args.nB0, args.nB1) # pi/9 = 20 deg for flip angle

    if args.inc_B1 == 'include':
        target_phase = target_phase.expand(B, args.nB0, args.nB1)
        fatmap = torch.linspace(0, 1, B).reshape(B, 1, 1).expand(B, args.nB0, args.nB1)
    
    def closure():
        # ------ I know, terrible code reuse... -------------------------------------
        input_real, input_imag = pulse(B1)

        tzeros = torch.zeros_like(input_real, **ld)
        predict_profile = bloch(
            rRF=input_real, iRF=input_imag,
            Gx=tzeros, Gy=tzeros,
            B1=B1,
            M0=None,
            fatmap=fatmap if args.inc_B1 == 'include' else None,
            co=args.offset,
        )

        ang = torch.angle(predict_profile[..., 0] + 1j * predict_profile[..., 1])
        tilt = torch.arccos(torch.clamp(predict_profile[..., 2], min=-1 + 1e-6, max=1 - 1e-6))

        angle_loss = (1.0 - torch.cos(ang - target_phase.detach())).mean()
        tilt_var_loss = torch.relu(torch.var(tilt) - 0.051 ** 2) # a std below 0.05 (equiv to 95% within +/- 0.1 rad of pi/6 target) is good enough
        tilt_avg_loss = F.mse_loss(tilt, flip_angle)

        loss_ = angle_loss + 0.1 * tilt_var_loss + 0.3 * tilt_avg_loss
        # ---------------------------------------------------------------------------
            
        opt.zero_grad(set_to_none=True)
        loss_.backward()
        
        return loss_

    best_loss = float('inf')
    running_loss = 0.0
    stop_flag = 0
    for batch in tqdm(range(args.max_batches)):
        torch.cuda.synchronize()
        bstart = time.monotonic()

        if args.opt == 'LBFGS':
            loss = opt.step(closure)

        with torch.no_grad() if args.opt == 'LBFGS' else nullcontext():
            input_real, input_imag = pulse(B1) # OK just use B=1...

            # predict
            tzeros = torch.zeros_like(input_real, **ld) # time - [B, Nt]
            predict_profile = bloch(
                rRF=input_real, iRF=input_imag,
                Gx=tzeros, Gy=tzeros,   # don't want gradients (aspatial learning or something)
                B1=B1,
                M0=None, # None -> default (0, 0, 1)
                fatmap=fatmap if args.inc_B1 == 'include' else None, # None -> zero
                co=args.offset,
            )

            ang = torch.angle(predict_profile[..., 0] + 1j * predict_profile[..., 1])
            tilt = torch.arccos(torch.clamp(predict_profile[..., 2], min=-1 + 1e-6, max=1 - 1e-6))

            angle_loss = (1.0 - torch.cos(ang - target_phase.detach())).mean()
            tilt_var_loss = torch.relu(torch.var(tilt) - 0.051 ** 2) # a std below 0.05 (equiv to 95% within +/- 0.1 rad of pi/6 target) is good enough
            tilt_avg_loss = F.mse_loss(tilt, flip_angle)
            
            loss = angle_loss + 0.1 * tilt_var_loss + 0.3 * tilt_avg_loss # TODO: can still reduce the 0.01 ?

            if args.opt != 'LBFGS':
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        dloss = loss.detach().item()
        running_loss += dloss

        al = angle_loss.detach().item()
        tvl = tilt_var_loss.detach().item()
        tal = tilt_avg_loss.detach().item()

        log.writerow([
            now(),
            epoch,
            batch,
            dloss,
            running_loss / (batch + 1)
        ])

        # could plot stuff here
        if batch % 200 == 0 or dloss < best_loss:
            save_mat(
                rRF=input_real, iRF=input_imag,
                target_profile=target_phase,
                predict_profile=predict_profile,
                loss=loss,
                args=args,
                epoch=epoch, step=batch,
                pulse=pulse,
            )

        if dloss < best_loss:
            stop_flag = 0
            best_loss = dloss
            
            torch.save(pulse.state_dict(), args.log_path + f'pulse_{epoch}.pth')
        else:
            stop_flag += 1
        
        torch.cuda.synchronize()
        bend = time.monotonic()

        # print(f'Loop took {bend - bstart:.4f}s', end='\r')
        print(f'{epoch}-{batch} | {bend - bstart:.3f}s | loss: {dloss:.2e}, | best: {best_loss:.2e} | '
              f'minmax: {torch.min(ang).item():.3f}, {torch.max(ang).item():.3f} | '
              f'al,tvl,tal: {al:.2e}, {tvl:.2e}, {tal:.2e} #####')
    
    return best_loss

# 
def atan2mod(val):
    tau, pi = 2 * np.pi, np.pi
    return (val - pi) % tau - pi

class Choice:
    def __init__(self, *vals):
        self.vals = vals
    
    def __getattr__(self, name):
        if name in self.vals:
            return name
        else:
            raise AttributeError(name)
    
    def __call__(self, s):
        if s in self.vals:
            return s
        else:
            raise ArgumentTypeError(f'Got argument {s}, but must be one of {self.vals}')

def cbool(s):
    if s in [True, 'True']:     return True
    elif s in [False, 'False']: return False
    else:
        raise ValueError(f'Must be "True" or "False"')

if __name__ == '__main__':
    start = time.monotonic()

    parser = ArgumentParser()

    # simulation parameters
    mode_choice = Choice('learn', 'measure')
    parser.add_argument('--mode', type=mode_choice, default=mode_choice.learn)
    parser.add_argument('--nB0', type=int, default=90)
    parser.add_argument('--nB1', type=int, default=65)
    parser.add_argument('--B0-range', type=tuple, default=(-250, 250))
    parser.add_argument('--B1-range', type=tuple, default=(0.05, 2.0))
    sign_choice = Choice('plus', 'minus') # in the future could do {plus, minus-w1, minus-w2}, or something
    parser.add_argument('--B0-sign', type=sign_choice, default=sign_choice.plus)
    inc_choice = Choice('include', 'exclude')
    parser.add_argument('--inc-B1', type=inc_choice, default=inc_choice.include)
    parser.add_argument('--phase-range', type=tuple, default=(-np.pi/4, np.pi/4))
    parser.add_argument('--offset', type=float, default=0.0)
    parser.add_argument('--tag', type=str, default=None) # Can give learned pulses same tag for easier use
    parser.add_argument('--max_rf_hz', type=float, default=500)

    parser.add_argument('--dt', type=float, default=10e-6)
    parser.add_argument('--pulse-length', type=int, default=1200) # TODO: could increase this to maybe 12ms if still not getting good results

    # data parameters (for measuring)
    parser.add_argument('--B0-inhom', type=str, default='20250219_Brain_data.mat') # for now
    parser.add_argument('--B1-inhom', type=str, default='20250219_Brain_data.mat')
    parser.add_argument('--phi-1', type=str, default=None)      # Positive linear in B0, no B1                  - Pos linear in B0, pos quadratic in B1
    parser.add_argument('--phi-21', type=str, default=None)    # Negative B0, negative carrier offset w/ B1    - Pos linear in B0, no B1
    parser.add_argument('--phi-22', type=str, default=None)    # Negative B0, positive carrier offset w/ B1    - Neg linear in B0, no B1

    # learning parameters
    parser.add_argument('--lr', type=float, default=None) # None is a mark for if lr was unprovided, goes to 1e-3 by default
    parser.add_argument('--max-epochs', type=int, default=25)
    parser.add_argument('--max-batches', type=int, default=15000)
    opt_choice = Choice(
        'SGD',
        'SGD-mom',
        'SGD-nes',
        'LBFGS',
        'Adagrad',
        'RMSprop',
        'Rprop',
        'ASGD',
        'Adam',
        'AdamW',
    )
    parser.add_argument('--opt', type=opt_choice, default=opt_choice.AdamW)

    # technical parameters
    parser.add_argument('--gpu-num', type=int, default=1)
    parser.add_argument('--compile', type=cbool, default=True)
    parser.add_argument('--fullgraph', type=cbool, default=False)
    parser.add_argument('--reduce-overhead', type=cbool, default=False)

    parser.add_argument('--matmulprecision', type=str, default='high')
    parser.add_argument('--allowf32matmul', type=cbool, default=True)

    args = parser.parse_args()
    print(f'args:\n\t{args}')

    learn_additional = f'sign={args.B0_sign}_offset={args.offset:.4f}_opt={args.opt}_tag={args.tag}'
    measure_additional = f'tag={args.tag}'
    args.taskname = (
        f'B1B0_testing_{now().strftime('%Y-%m-%d-%H:%M:%S')}_'
        f'mode={args.mode}_'
        f'{learn_additional if args.mode == "learn" else measure_additional}'
    )
    print(f'taskname: {args.taskname}')
    
    # logging and some setup
    args.log_path = f'test_log/{args.taskname}/'
    os.makedirs(args.log_path + 'mats/', exist_ok=True)
    with open(args.log_path + 'config.yml', 'w') as f:
        yaml.dump(vars(args), f)
    
    wrt = open(args.log_path + 'wrt.txt', 'w')
    wrt.write(f'{sys.argv}\n')
    wrt.write(f'tag: {args.tag}\n') # "tag: None" if not set, might as well do this here?
    wrt.flush()
    
    compile_options = {}
    if args.fullgraph:
        compile_options['fullgraph'] = True
    if args.reduce_overhead:
        compile_options['mode'] = 'reduce-overhead'

    if args.matmulprecision != 'none':
        torch.set_float32_matmul_precision(args.matmulprecision)
    
    torch.backends.cuda.matmul.allow_tf32 = args.allowf32matmul

    # device and dtype stuff
    cuda_gpu = f'cuda:{args.gpu_num}'
    device = cuda_gpu if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    dtype = torch.float32

    ld = { # location data (and type I guess)
        'device': device,
        'dtype': dtype,
    }

    torch.set_default_device(device)
    torch.set_default_dtype(dtype)

    print(f'device: {torch.get_default_device()} - dtype: {torch.get_default_dtype()}')


    # actual setup
    if args.mode == 'learn':
        csv_file = open(args.log_path + 'log.csv', 'w', newline='')
        log = csv.writer(csv_file)
        log.writerow([
            'time',
            'epoch',
            'batch',
            'loss',
            'running_loss',
        ])

        bloch = BlochSim(
            T=args.dt * args.pulse_length,
            nB0=args.nB0, nB1=args.nB1,
            dt=args.dt,
            B0_range=args.B0_range,
            B1_range=args.B1_range,
            ld=ld,
        )
        
        pulse = LearnablePulse(args.pulse_length, ld, max_rf_hz=args.max_rf_hz).to(**ld)

        if args.compile:
            bloch = torch.compile(bloch, **compile_options)
        
        lr = 1e-4 if args.lr is None else args.lr
        match args.opt:
            case 'SGD':         opt = torch.optim.SGD    (pulse.parameters(), lr=lr)
            case 'SGD-mom':     opt = torch.optim.SGD    (pulse.parameters(), lr=lr, momentum=0.9)
            case 'SGD-nes':     opt = torch.optim.SGD    (pulse.parameters(), lr=lr, momentum=0.9, nesterov=True)
            case 'LBFGS':       opt = torch.optim.LBFGS  (
                                    pulse.parameters(), lr=1.0 if args.lr is None else args.lr,
                                    max_iter=15, history_size=50,
                                    tolerance_grad=1e-7, tolerance_change=1e-9,
                                    line_search_fn=None,
                                )
            case 'Adagrad':     opt = torch.optim.Adagrad(pulse.parameters(), lr=lr)
            case 'RMSprop':     opt = torch.optim.RMSprop(pulse.parameters(), lr=lr, alpha=0.99, eps=1e-8)
            case 'Rprop':       opt = torch.optim.Rprop  (pulse.parameters(), lr=lr, etas=(0.5, 1.2), step_sizes=(1e-6, 50))
            case 'ASGD':        opt = torch.optim.ASGD   (pulse.parameters(), lr=lr, lambd=1e-4, alpha=0.75, t0=1e6)
            case 'Adam':        opt = torch.optim.Adam   (pulse.parameters(), lr=lr)
            case 'AdamW':       opt = torch.optim.AdamW  (pulse.parameters(), lr=lr)
            case _:             raise ValueError(f'optimizer ??? {args.opt}')

        phimin, phimax = args.phase_range
        minB0, maxB0 = args.B0_range
        minB1, maxB1 = args.B1_range

        # upper bound - lower bound
        phase_range = phimax - phimin

        alpha = phase_range / (maxB0 - minB0)
        beta  = phase_range / (maxB1 ** 2 - minB1 ** 2)

        if args.B0_sign == 'minus':
            alpha *= 3.3

        B0_grid = torch.linspace(minB0, maxB0, args.nB0, **ld)
        B0_phase = alpha * (B0_grid).reshape(1, args.nB0, 1)

        # https://www.desmos.com/calculator/ywczy9si5z
        N, H, L = args.nB1, maxB1, minB1
        gamma = 1 / math.e - 1 # not Larmor-gamma - with B1 range lower want this negative...?
        
        denom = (L - H * N ** gamma) / (H - L)
        num = L * (1 + denom)
        spread = num / (torch.arange(1, N + 1, **ld) ** gamma + denom)
        
        B1_grid = spread.reshape(1, 1, args.nB1)
        B1_phase = beta * (B1_grid ** 2).reshape(1, 1, args.nB1)

        # # co = 0.0 whenever sign is +
        # # so then we only care about B0
        # if args.B1_sign == 'plus':
        #     B1_phase = torch.zeros([1, 1, args.nB1], **ld)
        #     # I want to learn B1-insensitivity, as well as a linear relationship with B0,
        #     # so I actually do want to pass B1_grid to the simulator,
        #     # and not default to ones (which means no inhomogeneity).
        #     # B1_grid = None
        # elif args.B1_sign == 'minus':
        #     pass

        # if args.B0_sign == 'minus':
        #     # scale = -1 # doesn't actually work, not linearly independent
        #     scale = 3.3
        #     B0_phase = scale * B0_phase
        
        if args.inc_B1 == 'include':
            B0_phase = B0_phase - atan2mod(2 * np.pi * args.offset * args.dt * args.pulse_length) # evaluates to zero when args.offset is zero
        elif args.inc_B1 == 'exclude':
            B1_phase = torch.zeros([1, 1, args.nB1], **ld)
        
        target_phase = 0.5 * (B0_phase + B1_phase)
        
        act_phimin, act_phimax = torch.min(target_phase).item(), torch.max(target_phase).item()
        print(f'target phase min-max: {act_phimin:.4f}, {act_phimax:.4f}')

        wrt.write(f'alpha, beta: {alpha, beta}\n')
        wrt.write(f'phimin, phimax: {act_phimin, act_phimax}\n')
        wrt.flush()

        for epoch in range(args.max_epochs):
            best_loss = train_epoch(
                RFpulse=(pulse, opt),
                bloch=bloch,
                target_phase=target_phase,
                B1=B1_grid.expand(10, 1, args.nB1) if args.inc_B1 == 'include' else B1_grid, # [1, 1, nB1]
                args=args, log=log,
                ld=ld,
                epoch=epoch,
            )
            wrt.write(f'epoch {epoch} best_loss: {best_loss}\n')
            wrt.flush()

            if stop_training:
                break
        
        csv_file.close()
    elif args.mode == 'measure':
        print(f'\tstarting measuring - {now()}')

        if args.tag is not None:
            pulse_paths = []
            for dir in os.listdir('test_log'):
                if not os.path.exists(f'test_log/{dir}/wrt.txt'):
                    continue
                if 'learn' not in dir:
                    continue

                with open(f'test_log/{dir}/wrt.txt', 'r') as f:
                    lines = f.readlines()
                    if len(lines) < 5: # argv line, tag line, coeffs line, min/max line, >=1 epoch lines
                        continue

                    tag = lines[1].strip()
                    if tag[5:] == args.tag: # format `tag: {tag}`
                        pulse_paths.append(f'test_log/{dir}')
            
            if len(pulse_paths) != 3:
                raise ValueError(f'Non-unique tag! Got {len(pulse_paths)} paths but wanted 3.')
            
            get_conf = lambda path: yaml.load(open(f'{path}/config.yml', 'r'), Loader=yaml.FullLoader)

            map_pos = lambda off, B0s: 0 if off != 0 else 2 - int(B0s == 'plus') # nonzero offset -> 0, pos B0-sign -> 1, neg B0-sign -> 2
            get_params = lambda path: (
                (conf := get_conf(path))['offset'],
                conf['B0_sign']
            )
            
            pulse_paths.sort(key=lambda path: map_pos(*get_params(path)))
        else:
            # (pos, inc - alpha1), (pos, exc - alpha1), (neg, exc - alpha2)
            pulse_paths = [args.phi_1, args.phi_21, args.phi_22]
            if None in pulse_paths:
                raise ValueError(
                    f'No tag was given, so you must provide all pulses, but you didn\'t:\tpulse_paths - {pulse_paths}'
                )
        
        print(f'\tdone getting pulse paths - {now()}')
        
        wrt.write(f'pulse paths:\n\t{"\n\t".join(pulse_paths)}\n')
        wrt.flush()

        pulses = [] # phi1, phi21, phi22
        coeffs = [] # (alpha1, beta), (alpha1, beta), (alpha2, beta)
        phi_minmaxes = [] # idk what i'll use phi_minmaxes for to be honest
        offsets = [] # delta_omega, 0, 0
        if '.pth' in pulse_paths[0]: # given saved models
            for path in pulse_paths:
                pulse = LearnablePulse(args.pulse_length, ld, max_rf_hz=args.max_rf_hz).to(**ld)
                pulse.load_state_dict(torch.load(path))
                pulses.append(pulse)

                with open(f'{os.path.dirname(path)}/wrt.txt', 'r') as f:
                    # just assume a tag exists even though we probably havent used it here
                    # realistically the only pulses we're gonna use are past the point where I started including tags
                    coeff, phi_minmax = f.readlines()[2:4]
                    coeffs.append(coeff)
                    phi_minmaxes.append(phi_minmax)
                    offsets.append(get_params(path)[0])
        else:
            # given path to directory in test_log. we have to find a suitable saved pulse
            # e.g. lowest loss, and hopefully valid, meaning max magnitude less than 500 Hz limit
            for path, label in zip(pulse_paths, ['phi1', 'phi21', 'phi22']):
                with open(f'{path}/wrt.txt', 'r') as f:
                    lines = f.readlines()
                
                coeff, phi_minmax = lines[2:4]
                coeffs.append(coeff)
                phi_minmaxes.append(phi_minmax)
                offsets.append(get_params(path)[0])

                # `epoch {#} best_loss: {loss}`
                parse_epoch_loss = lambda line: (int((parts := line.strip().split(' '))[1]), float(parts[-1]))
                epoch_losses = [parse_epoch_loss(line) for line in lines[4:] if line]

                epoch_losses.sort(key=lambda p: p[1])
                min_epoch = epoch_losses[0][0]

                pulse = LearnablePulse(args.pulse_length, ld, max_rf_hz=args.max_rf_hz).to(**ld)
                pulse.load_state_dict(torch.load(f'{path}/pulse_{min_epoch}.pth', map_location=device))
                pulses.append(pulse)

                torch.save(pulse.state_dict(), f'test_log/{args.taskname}/pulse_{min_epoch}_{label}.pth')
        
        print(f'\tdone loading pulses etc. - {now()}')

        # parse coeffs and phi_minmaxes
        for idx, (coeff, minmax) in enumerate(zip(coeffs, phi_minmaxes)):
            coeffs[idx] = eval(coeff.strip()[13:])          # alpha, beta: ({alpha}, {beta})
            phi_minmaxes[idx] = eval(minmax.strip()[16:])   # phimin, phimax: ({min}, {max})
        
        # just validating that everything seems normal
        assert all(coeffs[0][1] == beta for _, beta in coeffs)
        assert coeffs[0][0] == coeffs[1][0] and coeffs[0][0] != coeffs[2][0]
        
        alpha1, beta = coeffs[0]
        alpha2, _ = coeffs[2]

        wrt.write(f'alpha1, alpha2, beta: {alpha1, alpha2, beta}\n')
        wrt.write(f'phimins, phimaxes: {phi_minmaxes}\n')
        wrt.flush()

        print(f'\tloading inhom\'s - {now()}')

        # NOTE NOTE NOTE !#!#!#!#!#!#!#!#!#!#!#! NOTE NOTE NOTE
        # NOTE NOTE NOTE !#!#!#!#!#!#!#!#!#!#!#! NOTE NOTE NOTE

        # B0_inhom = torch.tensor(sio.loadmat(args.B0_inhom)['B0'], **ld)
        # B1_inhom = torch.tensor(sio.loadmat(args.B1_inhom)['B1'], **ld)
        
        B0_inhom = torch.linspace(-250,  250, 150, **ld).reshape(150, 1,   1 ).expand(150, 100, 32)
        B1_inhom = torch.linspace( 0.05, 2,   100, **ld).reshape(1,   100, 1 ).expand(150, 100, 32)
        fatmap =   torch.linspace( 0,    1,   32,  **ld).reshape(1,   1,   32).expand(150, 100, 32)

        # NOTE NOTE NOTE !#!#!#!#!#!#!#!#!#!#!#! NOTE NOTE NOTE
        # NOTE NOTE NOTE !#!#!#!#!#!#!#!#!#!#!#! NOTE NOTE NOTE

        sio.savemat(
            f'test_log/{args.taskname}/mats/inhoms.mat',
            {
                'B0': B0_inhom.numpy(force=True),
                'B1': B1_inhom.numpy(force=True),
                'fatmap': fatmap.numpy(force=True),
            }
        )
        
        print(f'\tB0_inhom shape: {B0_inhom.shape}') # 32x32x28, just treat the z-dimension as batch I guess

        B0_inhom = B0_inhom.permute(2, 0, 1)
        B1_inhom = B1_inhom.permute(2, 0, 1)
        fatmap = fatmap.permute(2, 0, 1)

        T = args.dt * args.pulse_length
        bloch = BlochSim(
            T=T,
            nB0=B0_inhom.shape[1], nB1=B0_inhom.shape[2],
            dt=args.dt,
            ld=ld,
        )

        with torch.no_grad():
            pulses = [pulse(B1=B1_inhom) for pulse in pulses]

            print(f'\tmeasuring - {now()}')

            measM1, measM21, measM22 = [
                bloch(
                    rRF=input_real, iRF=input_imag,
                    Gx=torch.zeros_like(input_real, **ld), Gy=torch.zeros_like(input_real, **ld),
                    B0=B0_inhom, B1=B1_inhom,
                    fatmap=fatmap,
                    co=co,
                )
                for (input_real, input_imag), co in zip(pulses, offsets)
            ]

            measure_phase = lambda m: torch.angle(m[..., 0] + 1j * m[..., 1])
            phi1, phi21, phi22 = [measure_phase(measM) for measM in [measM1, measM21, measM22]]

            measure_tilt = lambda m: torch.arccos(torch.clamp(m[..., 2], min=-1, max=1))
            tilt1, tilt21, tilt22 = [measure_tilt(measM) for measM in [measM1, measM21, measM22]]

            sio.savemat(
                f'test_log/{args.taskname}/mats/measurements.mat',
                {
                    label: (rRF + 1j * iRF).numpy(force=True)
                    for (rRF, iRF), label in zip(pulses, ['RFphi1', 'RFphi21', 'RFphi22'])
                } | {
                    label: phi.permute(1, 2, 0).numpy(force=True)
                    for phi, label in zip([phi1, phi21, phi22], ['phi1', 'phi21', 'phi22'])
                } | {
                    label: tilt.permute(1, 2, 0).numpy(force=True)
                    for tilt, label in zip([tilt1, tilt21, tilt22], ['tilt1', 'tilt21', 'tilt22'])
                }
            )

            # ------- B1 CALCULATION -------
            # intended phase shift from carrier offset
            offset = offsets[0]
            ps = atan2mod(2 * np.pi * offset * args.dt * args.pulse_length) # NOTE: refactor all this - use the actual config.yml files
            deltaB1 = torch.sqrt(torch.max((2 * (phi1 - phi21) + ps) / beta, 0.0)) # might have to double this

            # ------- B0 CALCULATION -------
            # delta = -434.32
            # N = 500
            
            # fp = torch.linspace(0, 1, N)
            # fp_lut = lut(N=N, delta=delta)

            # eta = torch.clamp(phi22 - (alpha2 / alpha1) * phi21, min=0, max=2 * np.pi)

            # idx = torch.searchsorted(fp_lut, eta).clamp(1, N - 1)
            # l, r = idx - 1, idx

            # x0, x1 = fp_lut[l], fp_lut[r]
            # t = torch.clamp((eta - x0) / (x1 - x0 + 1e-7), min=0, max=1) # linear interp weight

            # fp_meas = (1 - t) * fp[l] + t * fp[r]
            # phase = alpha1 * delta
            # psi21 = torch.angle(1 - fp_meas + fp_meas * torch.polar(torch.ones_like(phase), phase))

            # deltaB0 = 2 * (phi21 - psi21) / alpha1

            # --- signals for the two no-B1 pulses
            S21 = measM21[..., 0] + 1j * measM21[..., 1]
            S22 = measM22[..., 0] + 1j * measM22[..., 1]
            R = S22 / (S21 + 1e-12)
            r2 = (R.real ** 2 + R.imag ** 2)      # |R|^2

            theta1 = alpha1 * (-434.32)        # rad
            theta2 = alpha2 * (-434.32)
            A1 = 4 * torch.sin(0.5 * theta1) ** 2
            A2 = 4 * torch.sin(0.5 * theta2) ** 2

            u = (1 - r2) / (A2 - r2 * A1 + 1e-12)
            u = torch.clamp(u, 0.0, 0.25)
            root = torch.sqrt(torch.clamp(0.25 - u, min=0.0))
            fp_a = 0.5 + root
            fp_b = 0.5 - root

            def phiM(fp, th):
                num = fp * torch.sin(th)
                den = 1 - fp + fp * torch.cos(th)
                
                return torch.atan2(num, den)

            argR = torch.atan2(R.imag, R.real)
            den_ab = (alpha2 - alpha1) + 1e-12

            num_a = argR - (phiM(fp_a, theta2) - phiM(fp_a, theta1))
            num_b = argR - (phiM(fp_b, theta2) - phiM(fp_b, theta1))
            dB0_a = num_a / den_ab
            dB0_b = num_b / den_ab

            res_a = torch.abs(argR - ((alpha2 - alpha1) * dB0_a + phiM(fp_a, theta2) - phiM(fp_a, theta1)))
            res_b = torch.abs(argR - ((alpha2 - alpha1) * dB0_b + phiM(fp_b, theta2) - phiM(fp_b, theta1)))
            pick_a = (res_a <= res_b)

            fp_meas  = torch.where(pick_a, fp_a, fp_b)
            deltaB0  = torch.where(pick_a, dB0_a, dB0_b)

            # differences (e.g. accuracy)
            diffB0 = deltaB0 - B0_inhom
            diffB1 = deltaB1 - B1_inhom
            diff_fat = fp_meas - fatmap

            print(f'saving at: "test_log/{args.taskname}/mats/predictions.mat"')
            B1_mask = torch.where(B1_inhom == 0, 0.0, 1.0)
            sio.savemat(
                f'test_log/{args.taskname}/mats/predictions.mat',
                {
                    'B0': deltaB0.permute(1, 2, 0).numpy(force=True),
                    'B1': (deltaB1 * B1_mask).permute(1, 2, 0).numpy(force=True),
                    'fatmap': fp_meas.permute(1, 2, 0).numpy(force=True),
                    'diffB0': diffB0.permute(1, 2, 0).numpy(force=True),
                    'diffB1': diffB1.permute(1, 2, 0).numpy(force=True),
                    'diff_fat': diff_fat.permute(1, 2, 0).numpy(force=True),
                }
            )

            print(f'\tdone - {now()}')

            print(f'avg B0diff:   {diffB0.abs().mean().item():.4f}')
            print(f'avg B1diff:   {diffB1.abs().mean().item():.4f}')
            print(f'avg fat diff: {diff_fat.abs().mean().item():.4f}')
    
    wrt.close()
    
    print(f'Done - took {time.monotonic() - start}')
    torch.cuda.empty_cache()
