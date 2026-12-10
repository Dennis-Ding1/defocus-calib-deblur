"""Non-blind deconvolution: Wiener filtering and TV-regularised ADMM.

Both solvers use the same boundary treatment so that results differ only by
the PSF and the prior. The observed image is extended to twice its size by
even reflection; for the symmetric PSFs used here blurring commutes with that
reflection, so the extended image obeys the circular-convolution model exactly
and no boundary ringing is introduced.

Everything runs in PyTorch (GPU if available) on float32 tensors.
"""
import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _even_extend(y):
    y = torch.cat([y, torch.flip(y, dims=[-1])], dim=-1)
    return torch.cat([y, torch.flip(y, dims=[-2])], dim=-2)


def _otf(k, shape):
    """Transfer function of kernel k (centred, odd size) on an image grid of `shape`."""
    kh, kw = k.shape
    pad = torch.zeros(shape, dtype=torch.float32, device=k.device)
    pad[:kh, :kw] = k
    pad = torch.roll(pad, shifts=(-(kh // 2), -(kw // 2)), dims=(0, 1))
    return torch.fft.rfft2(pad)


def _abs2(c):
    """|c|^2 of a complex tensor from its parts (complex abs on CUDA needs a JIT library that is not always installed)."""
    return c.real ** 2 + c.imag ** 2


def _prep(y, k):
    y = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=DEVICE)
    k = torch.as_tensor(np.asarray(k), dtype=torch.float32, device=DEVICE)
    ye = _even_extend(y)
    return y.shape, ye, _otf(k, ye.shape)


def blur(x, k):
    """Blur image x with kernel k using the same reflective boundary as the solvers."""
    shape, xe, H = _prep(x, k)
    out = torch.fft.irfft2(torch.fft.rfft2(xe) * H, s=xe.shape)
    return out[:shape[0], :shape[1]].cpu().numpy()


def wiener(y, k, nsr):
    """Wiener deconvolution with a constant noise-to-signal power ratio."""
    shape, ye, H = _prep(y, k)
    X = torch.conj(H) * torch.fft.rfft2(ye) / (_abs2(H) + nsr)
    return torch.fft.irfft2(X, s=ye.shape)[:shape[0], :shape[1]].cpu().numpy()


def admm_tv(y, k, lam, rho=None, iters=100, x0=None):
    """Solve  min_x 0.5 ||k * x - y||^2 + lam * TV(x)  (anisotropic TV) by ADMM.

    Splitting z = Dx with D the horizontal and vertical forward differences;
    the x-update is a single FFT division, the z-update a soft threshold.
    """
    shape, ye, H = _prep(y, k)
    if rho is None:
        rho = 10.0 * lam
    s = ye.shape
    dx = torch.zeros(s, device=DEVICE)
    dx[0, 0], dx[0, -1] = -1.0, 1.0
    dy = torch.zeros(s, device=DEVICE)
    dy[0, 0], dy[-1, 0] = -1.0, 1.0
    Dx, Dy = torch.fft.rfft2(dx), torch.fft.rfft2(dy)
    denom = _abs2(H) + rho * (_abs2(Dx) + _abs2(Dy))
    Hty = torch.conj(H) * torch.fft.rfft2(ye)

    def grad(x):
        return torch.roll(x, -1, dims=1) - x, torch.roll(x, -1, dims=0) - x

    x = ye.clone() if x0 is None else _even_extend(torch.as_tensor(x0, dtype=torch.float32, device=DEVICE))
    zx, zy = grad(x)
    ux, uy = torch.zeros_like(x), torch.zeros_like(x)
    thr = lam / rho
    for _ in range(iters):
        rhs = Hty + rho * (torch.conj(Dx) * torch.fft.rfft2(zx - ux) + torch.conj(Dy) * torch.fft.rfft2(zy - uy))
        x = torch.fft.irfft2(rhs / denom, s=s)
        gx, gy = grad(x)
        vx, vy = gx + ux, gy + uy
        zx = torch.sign(vx) * torch.clamp(vx.abs() - thr, min=0.0)
        zy = torch.sign(vy) * torch.clamp(vy.abs() - thr, min=0.0)
        ux, uy = vx - zx, vy - zy
    return x[:shape[0], :shape[1]].cpu().numpy()


def psnr(x, ref, peak=1.0):
    mse = np.mean((np.asarray(x, np.float64) - np.asarray(ref, np.float64)) ** 2)
    return 10.0 * np.log10(peak ** 2 / mse)
