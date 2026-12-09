"""
Chin 4B: the fourth-order gradient splitting, and the gradient-descent
rule that steps it.

One engine, Chin4BGradientRecons. The forward and its adjoint are
ptychomodels' chin4b_forward and chin4b_backward (multislice.highorder);
what lives here is the host side -- the three drift kernels on ptypy's
geometry, the planes they put the slabs on, and the one piece of the
gradient the library's adjoint leaves out (see _gradient_term_adjoint).

THE SLABS SIT WHERE THE MULTISLICE SLICES SIT. Slice n is a uniform slab
of thickness dz = slice_thickness centred on z_n = n dz, the probe lives
at z_0 and the exit wave at z_{N-1}, exactly the planes of
MultisliceGradientSweep. Inside a slab the scheme is

    drift a1 dz, T, drift a2 dz, T, drift a1 dz,   a1 + a2 + a1 = 1,

with the two transmissions at z_n -+ dz / (2 sqrt 3). Putting the probe
at z_0 and the exit at z_{N-1} makes the two end drifts
(a1 - 1/2) dz = -dz / (2 sqrt 3) each, a short BACK-propagation, and the
total drift (N - 1) dz, the multislice sweep's. That is what makes a
run here comparable with the 3PIE and multislice runs on the same
data and lets either warm-start the other: same object planes, same
probe plane, same detector distance. Dropping the end drifts instead,
as chin4b_forward allows, is only harmless in the far field; in the near
field a drift before the detector changes the intensity.

THE KERNEL IS FRESNEL, and only Fresnel. Chin 4B is fourth order because
the double commutator [V, [T, V]] it adds is, for the PARAXIAL kinetic
operator, the local multiplication by g; with the angular-spectrum
kernel it is not, and the scheme quietly drops to second order (see
ptychomodels.multislice.chin). The drifts are therefore
exp(-i d K^2 / 2 k0) with the carrier removed, whatever ptypy uses
elsewhere. Whether the paraxial kernel is good enough is a property of
the grid: on the aphid at bin 8 (sin theta_max 0.066) it is 2.8e-3 rad
off the angular spectrum per 32.5 um gap at the band corner, at bin 4
(0.13) 4.6e-2 rad, and unbinned (0.53) 17 rad, where Chin 4B is the
wrong model and the engine warns.

THE STEP IS PLAIN GRADIENT DESCENT, SCALED BY A GAUSS-NEWTON MAJORISER
SO THAT alpha = 1 IS ePIE. The amplitude-loss seed is 2 (Psi - Psi'),
Psi' the modulus-projected wave, so for a single slice

    O - grad_O / (2 max|P|^2)  =  O + conj(P) (psi' - psi) / max|P|^2,

ePIE's object step at alpha = 1: the gradient divided by twice the
largest curvature of the linearised model. A stack needs that curvature
per slab, and a single max|P|^2 is not it, for three reasons, all of
which diverged the aphid at bin 4 within seven views when ignored:

  * the slabs' gradients are nearly parallel and all reach the exit, so
    N full steps overshoot it N-fold. By Cauchy-Schwarz,
    ||sum_n J_n d_n||^2 <= N sum_n ||J_n d_n||^2, hence a factor 1/N;
  * the wave arriving at slab n is not the probe: the near-field drifts
    focus it once the object has structure, and the residual coming
    back picks up |O_m| at every slab downstream. 3PIE handles both by
    normalising each slice by its own incident wave;
  * Chin enters through T = O^(1/2) twice per slab, at planes a and b,
    so dT = dO / (2 sqrt O): the second plane's wave already carries T,
    and the sensitivity there is |psi_b| / (2 |O|^(1/2)), which diverges
    as |O| -> 0. Unscaled, a cold-start step drove pixels there and the
    gradient went from 1e5 to NaN in three views.

So slab n steps by alpha / (2 N L_n) with

    L_n = max_r  1/2 sum_modes (|psi_a|^2 + |psi_b|^2 / |O_n|)
                 * prod_{m > n} max |O_m|^2,

the max taken over the canvas after summing the batch's views, so
overlapping views do not add up to an overshoot. For one slice and
O ~ 1 that is max|P|^2, i.e. ePIE; near |O| = 0 it shrinks the step
instead of exploding. The probe steps by beta / (2 sum_views
prod_m max|O_m|^2), the bound on the whole stack it multiplies. The
incident waves cost one extra forward pass per update. At batch_size 1
this is the per-view Gauss-Seidel sweep 3PIE runs.
"""
import numpy as np
import torch

from ptychomodels.core.detector import amplitude_seed
from ptychomodels.multislice.highorder import (
    CHIN_4B_A1,
    CHIN_4B_A2,
    chin4b_backward,
    chin4b_forward,
    slice_gradient_term,
)
from ptychomodels.multislice.highorder.forward import _apply, _transmission

from .core.base import PtychoModelsEngine
from ptypy.utils.verbose import logger
from ptypy.engines import register

#: chin4b_forward's eps on the amplitude, reused so the two clamp alike
_EPS = 1e-10
#: chin4b_forward's transmission power: T = O^(1/2) exp(i g_coeff g)
_CHI_FRAC = 0.5


@register()
class Chin4BGradientRecons(PtychoModelsEngine):
    """
    Chin 4B multislice, gradient descent on the analytic gradient, scaled
    so that alpha = beta = 1 is the ePIE step.

    Defaults:

    [name]
    default = Chin4BGradientRecons
    type = str
    help =

    [batch_size]
    default = 1
    type = int
    lowlim = 1
    help = Scan positions per update
    doc = 1 is the per-view Gauss-Seidel sweep, as 3PIE. Larger batches take
          one simultaneous step, normalised by the batch's summed curvature
          on the canvas, so they are stable but take smaller steps per view.

    [alpha]
    default = 1.0
    type = float
    lowlim = 0.0
    help = Object step, in units of the majorised (ePIE) step
    doc = Slab n's gradient is divided by 2 N L_n, L_n the per-slab curvature
          bound in the module docstring; for one slice that is exactly ePIE's
          object step.

    [beta]
    default = 1.0
    type = float
    lowlim = 0.0
    help = Probe step, in units of the majorised (ePIE) step
    doc = The gradient is divided by 2 sum_views prod_n max|O_n|^2.

    [gradient_term]
    default = True
    type = bool
    help = Include the g = grad(chi).grad(chi) correction in the transmissions
    doc = The double-commutator term that makes the scheme fourth order. g is a
          central difference of the current object, and its dependence on the
          object is carried into the gradient here. False runs the bare
          symmetric splitting, second order.
    """

    STEPS = ("gd",)
    GRADIENT_STEPS = ("gd",)
    BATCHED_STEPS = ("gd",)
    MODEL = "multislice, Chin 4B, gradient descent"

    def _configure(self):
        if isinstance(self.p.slice_thickness, (list, tuple)):
            raise NotImplementedError("Chin4BGradientRecons takes a uniform slice thickness")
        self._dz = float(self.p.slice_thickness)
        self._g_on = bool(self.p.gradient_term)
        logger.info(
            "Chin 4B: %d slabs of %.4g m, Fresnel drifts, gradient term %s (%s order)"
            % (int(self.p.number_of_slices), self._dz,
               "on" if self._g_on else "off", "fourth" if self._g_on else "second")
        )

    # ---- propagators ------------------------------------------------------

    def _build_propagators(self, H1, n_slices):
        """The three drifts: -dz/(2 sqrt 3) at either end, 2 a1 dz between
        slabs and a2 dz inside one. H1, the multislice gap, is kept for
        nothing but the base's bookkeeping."""
        self.H1 = H1
        geom = next(iter(self.ptycho.model.scans.values())).geometries[0]
        self._k0 = 2.0 * np.pi / float(geom.lam)
        res = np.asarray(geom.resolution, dtype=float).ravel()
        self._psize = float(res.mean())
        if res.size > 1 and abs(res[0] - res[-1]) > 1e-6 * self._psize:
            raise NotImplementedError("the gradient term takes square pixels, got %s" % res)
        shape = tuple(int(v) for v in H1.shape[-2:])

        end = (CHIN_4B_A1 - 0.5) * self._dz  # = -dz / (2 sqrt 3)
        self.H_end = self._drift(end, shape)
        self.H_2a1 = self._drift(2.0 * CHIN_4B_A1 * self._dz, shape)
        self.H_a2 = self._drift(CHIN_4B_A2 * self._dz, shape)

        sin_max = float(geom.lam) / (2.0 * self._psize)
        if sin_max > 0.1:
            logger.warning(
                "Fresnel drift kernel at sin(theta_max) = %.3f: the paraxial "
                "phase error at the band edge grows as sin^4 and is no longer "
                "negligible (4.6e-2 rad per 32.5 um at 0.13). Chin 4B needs the "
                "Fresnel kernel, so bin the data rather than change it." % sin_max)
        logger.info("Chin 4B drifts: ends %.4g m, between %.4g m, inside %.4g m"
                    % (end, 2.0 * CHIN_4B_A1 * self._dz, CHIN_4B_A2 * self._dz))

    def _drift(self, d, shape):
        """The Fresnel transfer function exp(-i d K^2 / 2 k0) over d (which
        may be negative) on the propagation grid, carrier removed, shaped
        to broadcast as (1, 1, 1, Ny, Nx). Same sign and FFT frame as
        ptypy's angular-spectrum kernel, which it matches to the paraxial
        error (checked in thickptycho-results/apid/check_chin4b_engine.py)."""
        ky = 2.0 * np.pi * np.fft.fftfreq(shape[0], d=self._psize)
        kx = 2.0 * np.pi * np.fft.fftfreq(shape[1], d=self._psize)
        K2 = ky[:, None] ** 2 + kx[None, :] ** 2
        kernel = np.exp(-1j * d * K2 / (2.0 * self._k0))
        return torch.as_tensor(kernel, dtype=torch.complex64, device=self._device).view(
            1, 1, 1, *shape)

    # ---- the model region -------------------------------------------------

    def _on_grid(self, patch):
        """The patch on the propagation grid, vacuum (1) outside it."""
        if self._pad == 1:
            return patch
        grid = patch.new_ones(patch.shape[:3] + self._grid)
        grid[self._centre] = patch
        return grid

    def _core_fn(self):
        return self._chin_core

    def _chin_core(self, patch, probe, measured, weight):
        """The amplitude fidelity's gradient for a batch, and the curvature
        bounds that scale it.

        patch is (B, 1, Nz, Ny, Nx) complex. Returns pattern, grad_O
        (B, Nz, Ny, Nx) and grad_probe (pmode, Ny, Nx) summed over the
        batch, both in torch's .grad convention, then the per-slab
        curvature map (B, Nz, Ny, Nx) and the probe bound (B,), see the
        module docstring.
        """
        amp = patch.abs()
        phase = self._continuous_phase(patch)
        g = slice_gradient_term(amp, phase, self._psize, _EPS) if self._g_on else None
        kernels = (self.H_end, self.H_2a1, self.H_a2)

        exit_wave = chin4b_forward(amp, phase, probe, *kernels, self._dz, self._k0, g=g, eps=_EPS)
        pattern, seed = amplitude_seed(self._exit_to_detector(exit_wave), measured, weight=weight)
        grad_amp, grad_phase, grad_probe = chin4b_backward(
            amp, phase, probe, *kernels, self._dz, self._k0,
            self._exit_from_detector(seed), g=g, eps=_EPS,
        )
        if g is not None:
            da, dp = self._gradient_term_adjoint(amp, phase, grad_amp, grad_phase)
            grad_amp = grad_amp + da
            grad_phase = grad_phase + dp

        # dL/dO* from dL/d|O| and dL/d(arg O): radial and tangential parts,
        # no factor 1/2 (see ChebyshevGradientRecons._batch_gradients)
        safe = amp.clamp_min(torch.finfo(amp.dtype).tiny)
        unit = patch / safe
        grad_O = (grad_amp + 1j * grad_phase / safe) * unit
        curvature, probe_bound = self._curvature(amp, phase, g, probe)
        return pattern, grad_O[:, 0], grad_probe.sum(dim=0), curvature, probe_bound

    def _curvature(self, amp, phase, g, probe):
        """Per-slab curvature map and per-view probe bound of the
        linearised model (module docstring), from one forward pass that
        records the wave arriving at each slab's two transmission planes.

        The pass is chin4b_forward's sweep step for step; only the two
        intensities are kept. The g factor's modulus exp(-g_coeff Im g)
        is within 1e-4 of 1 on any grid this engine accepts and is left
        out of the bound.
        """
        n_slabs = amp.shape[2]
        g_coeff = (2.0 - 3.0 ** 0.5) / 48.0 * self._dz / self._k0
        T = _transmission(amp, phase, g, _CHI_FRAC, g_coeff, _EPS)
        amp_c = amp[:, 0].clamp_min(_EPS)                    # (B, Nz, Ny, Nx)

        psi = _apply(self.H_end, probe[:, :, None])
        local = []
        for n in range(n_slabs):
            ia = psi.abs().square().sum(dim=1)[:, 0]
            psi = _apply(self.H_a2, psi * T[:, None, :, n])
            ib = psi.abs().square().sum(dim=1)[:, 0]
            psi = psi * T[:, None, :, n]
            if n < n_slabs - 1:
                psi = _apply(self.H_2a1, psi)
            local.append(0.5 * (ia + ib / amp_c[:, n]))
        local = torch.stack(local, dim=1)                    # (B, Nz, Ny, Nx)

        # prod_{m >= n} max|O_m|^2, then shifted to prod_{m > n}
        d2 = amp_c.amax(dim=(-2, -1)).square()               # (B, Nz)
        incl = torch.flip(torch.cumprod(torch.flip(d2, [1]), dim=1), [1])
        downstream = torch.cat([incl[:, 1:], torch.ones_like(incl[:, :1])], dim=1)
        return local * downstream[..., None, None], incl[:, 0]

    @staticmethod
    def _continuous_phase(patch):
        """arg O per slice, measured from that slice's mean phase over the
        patch rather than from the real axis.

        The transmissions are O^(1/2), so the model sees the phase itself
        and not just O: a principal-value angle flips T's sign wherever a
        slice crosses +-pi, which happens as soon as a slice's vacuum
        phase drifts there, and nothing in the data would object. Taking
        each slice relative to its own mean puts the cut half a turn from
        everything the slice holds. The reference is a constant per slice,
        so d(phase)/dO is still that of angle(O).
        """
        ref = patch.sum(dim=(-2, -1), keepdim=True).detach()
        ref = ref / ref.abs().clamp_min(torch.finfo(ref.real.dtype).tiny)
        return (patch * ref.conj()).angle() + ref.angle()

    def _gradient_term_adjoint(self, amp, phase, grad_amp, grad_phase):
        """The part of (dL/d amp, dL/d phase) that flows through g.

        chin4b_backward treats g as given; here it is a function of the
        object, g = (D_y chi)^2 + (D_x chi)^2 with chi = phase - i log amp.
        Both transmissions take chi and g only through
        log T = i (chi_frac chi + g_coeff g), so the cotangent on g is the
        one on chi scaled by g_coeff / chi_frac -- and the cotangent on chi
        is read back off the two real gradients the adjoint returned,
        dL/dphase = Re(c) and dL/damp = -Im(c) / amp. From there it is the
        chain through the squares and the central differences, whose
        transpose is minus themselves on the periodic grid.
        """
        g_coeff = (2.0 - 3.0 ** 0.5) / 48.0 * self._dz / self._k0
        amp_c = amp.clamp_min(_EPS)
        grad_chi_direct = grad_phase - 1j * grad_amp * amp_c
        grad_g = (g_coeff / _CHI_FRAC) * grad_chi_direct

        chi = torch.complex(phase, -torch.log(amp_c))
        h2 = 2.0 * self._psize
        gy = (torch.roll(chi, -1, dims=-2) - torch.roll(chi, 1, dims=-2)) / h2
        gx = (torch.roll(chi, -1, dims=-1) - torch.roll(chi, 1, dims=-1)) / h2
        cy = grad_g * (2.0 * gy).conj()
        cx = grad_g * (2.0 * gx).conj()
        grad_chi = (
            (torch.roll(cy, 1, dims=-2) - torch.roll(cy, -1, dims=-2))
            + (torch.roll(cx, 1, dims=-1) - torch.roll(cx, -1, dims=-1))
        ) / h2
        # amp below eps is clamped in the forward, so it has no gradient there
        d_amp = torch.where(amp > _EPS, -grad_chi.imag / amp_c, torch.zeros_like(amp))
        return d_amp, grad_chi.real

    # ---- the host side ----------------------------------------------------

    @torch.no_grad()
    def _update_batch(self, positions, do_probe):
        """One majorised gradient step over the batch.

        Gradients and curvature bounds are all taken from the state
        BEFORE the step, so a batch is one simultaneous update and the
        per-view writes below only sum it onto the canvas.
        """
        positions = np.asarray(positions)
        patch = self._on_grid(self._patches_batch(positions))
        probe = self._probe_on_grid()
        weight = None if self.maskb is None else self.maskb[positions]
        pattern, grad_O, grad_probe, curvature, probe_bound = self._core(
            patch, probe, self.amp_dat[positions] ** 2, weight
        )
        for k, pos in enumerate(positions.tolist()):
            self._accumulate_error(pos, pattern[k][None])
        grad_O, grad_probe, curvature = (
            self._crop(grad_O), self._crop(grad_probe), self._crop(curvature))

        # per-slab bound: the batch's views summed on the canvas, then the max
        if len(positions) == 1:
            L = curvature[0].amax(dim=(-2, -1))
        else:
            canvas = curvature.new_zeros((curvature.shape[1], self.ony, self.onx))
            for k, pos in enumerate(positions.tolist()):
                canvas[self._window(pos)] += curvature[k]
            L = canvas.amax(dim=(-2, -1))
        tiny = torch.finfo(L.dtype).tiny
        n_slabs = int(self.ob_g.shape[0])
        step_O = (float(self.p.alpha) / (2.0 * n_slabs * L.clamp_min(tiny)))[:, None, None]
        for k, pos in enumerate(positions.tolist()):
            self._write_patch(pos, -step_O * grad_O[k])
        if do_probe:
            step_P = float(self.p.beta) / (2.0 * probe_bound.sum().clamp_min(tiny))
            self._write_probe(-step_P * grad_probe)

    def _result_info(self, info):
        info.kernel = "fresnel"
        info.gradient_term = self._g_on
        info.chin_a1 = CHIN_4B_A1
        info.chin_a2 = CHIN_4B_A2
        info.step = "gd"
