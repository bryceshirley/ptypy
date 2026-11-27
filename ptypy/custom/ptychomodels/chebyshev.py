"""
ChebyshevGradientRecons slabs: the model, and the Adam rule that steps it.

One engine: the exact slab exponential in a few thick slabs rather than
many thin slices, driven by Adam. There is no per-view rule to separate
out -- the slab recurrence is worth its setup only over a batch, and the
adjoint returns a batch gradient anyway -- so unlike born.py the model
is not worth naming apart from the rule that steps it.
"""
import numpy as np
import torch

from ptychomodels.chebyshev import chebyshev_gradients, chebyshev_setup

from .core.base import PtychoModelsEngine
from ptypy.utils.verbose import logger
from ptypy.engines import register


@register()
class ChebyshevGradientRecons(PtychoModelsEngine):
    """
    Defaults:

    [name]
    default = ChebyshevGradientRecons
    type = str
    help =

    [batch_size]
    default = 8
    type = int
    lowlim = 1
    help = Scan positions per update

    [alpha]
    default = 0.01
    type = float
    lowlim = 0.0
    help = Object learning rate
    doc = An Adam LEARNING RATE, not the projection step size the base
          declares. The inherited 1.0 is a projection step and diverges here:
          on the aphid it put the first iteration at 9e5 against 3e2 for the
          per-view rules. 0.01 is the rate the aphid runs use; NanoMAX was
          stable to 8e-3.

    [beta]
    default = 0.01
    type = float
    lowlim = 0.0
    help = Probe learning rate
    doc = Adam's step is in parameter units, so this carries the ratio of the
          two moduli and is not tied to the object's rate. Raise it when the
          probe lags; NanoMAX wanted 60x the object's.

    [number_of_slabs]
    default = 3
    type = int
    lowlim = 1
    help = Slabs the stack is propagated in
    doc = The slices are divided into this many contiguous groups and each
          group is exponentiated exactly. Independent of number_of_slices,
          which still sets how finely depth is resolved: slabs are the
          propagation, slices are the unknowns.

    [chebyshev_tol]
    default = 1e-4
    type = float
    lowlim = 0.0
    help = Accuracy the polynomial degree is chosen for

    [phase_cap]
    default = None
    type = tuple
    help = (lo, hi) slab phase in radians the expansion must cover
    doc = A little below the minimum slab phase to about twice the maximum.
          None estimates it from the object at setup and widens it, which is
          safe for a vacuum start but not for a warm one: the caps are fixed
          when the kernel is built, and a slab that leaves the rectangle is
          outside what the polynomial was fitted to.

    [amp_cap]
    default = (0.8, 1.2)
    type = tuple
    help = (lo, hi) slab amplitude the expansion must cover; (1, 1) for phase only

    [band_frac]
    default = 0.6666666666666666
    type = float
    help = Fraction of the Nyquist band the propagator keeps
    doc = The expansion is fitted on a rectangle containing the field of
          values, and the band edge is one of its corners. Too generous a
          band reaches the sqrt branch point and setup raises.
    """

    STEPS = ("adam",)
    BATCHED_STEPS = ("adam",)
    MODEL = "ChebyshevGradientRecons slab, adam"

    def _configure(self):
        N = int(self.p.number_of_slices)
        self._slabs = max(1, min(int(self.p.number_of_slabs), N))
        edges = np.linspace(0, N, self._slabs + 1).round().astype(int)
        self._groups = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]
        self._background = "vacuum"
        logger.info(
            "ChebyshevGradientRecons: %d slices in %d slabs %s, dz_slab %.4g m"
            % (N, len(self._groups), self._groups,
               float(self.p.slice_thickness) * N / len(self._groups))
        )

    def _build_propagators(self, H1, n_slices):
        """The ChebyshevGradientRecons kernel instead of cumulative propagators.

        The base hands over the single-gap kernel; this model does not
        step with it, so what is built here is the polynomial for a
        whole slab and the band mask it is fitted on.
        """
        self.H1 = H1
        # _grid is assigned after this call, so take the shape from the
        # kernel the base just built rather than from the engine
        shape = tuple(int(v) for v in H1.shape[-2:])
        geom = next(iter(self.ptycho.model.scans.values())).geometries[0]
        dz_slab = float(self.p.slice_thickness) * n_slices / len(self._groups)
        caps = self._phase_caps(dz_slab, geom)
        self._kernel = chebyshev_setup(
            shape,
            float(np.mean(geom.resolution)),
            float(geom.lam),
            dz_slab,
            phase_cap=caps,
            amp_cap=tuple(float(v) for v in self.p.amp_cap),
            tol=float(self.p.chebyshev_tol),
            band_frac=float(self.p.band_frac),
            device=self._device,
            dtype=torch.complex64,
        )
        self._phase_range = caps
        logger.info("ChebyshevGradientRecons kernel: degree %d, phase cap %s, slab dz %.4g m"
                    % (self._kernel.coeffs.shape[0], caps, dz_slab))

    def _phase_caps(self, dz_slab, geom):
        """The rectangle the polynomial is fitted on.

        Fixed once, so it has to cover every slab the reconstruction
        will visit. From a vacuum start the object has no phase yet, so
        the cap is taken from what a slab of this thickness could
        plausibly reach rather than from the current object.
        """
        given = self.p.phase_cap
        if given is not None:
            return tuple(float(v) for v in given)
        k0 = 2.0 * np.pi / float(geom.lam)
        # a refractive contrast of 1e-3 over the slab, both signs, widened
        reach = k0 * 1e-3 * dz_slab
        return (-2.0 * reach, 2.0 * reach)

    def _check_caps(self):
        """Warn when the object has left the rectangle the polynomial was
        fitted on.

        The caps are fixed when the kernel is built. Outside them the
        expansion is evaluated where it was never fitted, so the forward
        model is wrong and so are the gradients it returns -- which
        drives the object further out. The failure is silent and looks
        like a slab of pixel-scale noise, so it is worth one reduction
        an iteration to catch it.
        """
        lo, hi = self._phase_range
        rows, cols = self._sample_roi()
        # what the polynomial sees is one SLAB's phase, not the stack's:
        # with several slabs a stack sum compares a quantity the kernel is
        # never handed against a cap fitted for a third of it, and cries
        # off a reconstruction that is well inside the rectangle.
        ph = self.ob_g.angle()[:, rows, cols]
        slabs = [ph[a:b].sum(dim=0) for a, b in self._groups]
        out = max(float(((s < lo) | (s > hi)).to(ph.real.dtype).mean())
                  for s in slabs)
        if out > 1e-3:
            logger.warning(
                "%.1f%% of the worst slab is outside the ChebyshevGradientRecons phase cap "
                "(%.3g, %.3g): the expansion is being evaluated where it was "
                "not fitted, and the gradients are not trustworthy. Widen "
                "phase_cap or take a smaller step." % (100.0 * out, lo, hi))
        return out

    def _core_fn(self):
        return self._chebyshev_core

    def _chebyshev_core(self, patch, probe, measured, weight):
        """Gradients of the amplitude fidelity for one batch of views.

        The detector maps come from the base, so this model follows the
        host's geometry: a Fourier plane for far field, an
        angular-spectrum propagation over the recorded distance for near
        field. Without them the recurrence's own k-space output would be
        taken as the detector field, which is only right in the far
        field and silently wrong everywhere else.
        """
        return chebyshev_gradients(
            patch.abs(), patch.angle(), probe, self._kernel, self._groups,
            measured, blur=None,
            to_detector=self._exit_to_detector,
            from_detector=self._exit_from_detector,
        )

    def _on_grid(self, patch):
        """The patch on the propagation grid, filled with vacuum outside.

        The ChebyshevGradientRecons generator is built from amplitude and phase
        directly, so there is no gauge to carry: the fill is 1, not a
        slice background.
        """
        if self._pad == 1:
            return patch
        grid = patch.new_ones(patch.shape[:3] + self._grid)
        grid[self._centre] = patch
        return grid

    def _result_info(self, info):
        info.number_of_slabs = len(self._groups)
        info.groups = np.asarray(self._groups, dtype=int)
        info.chebyshev_degree = int(self._kernel.coeffs.shape[0])
        info.step = "adam"

    def _batch_gradients(self, positions):
        """(grad_object, grad_probe) for a batch, on the canvas frame.

        The model differentiates amplitude and phase separately, which
        is what the recurrence is built on. They are recombined into
        one complex gradient here so the host's object canvas, its
        accumulators and its Adam state stay complex like every other
        engine's.
        """
        patch = self._on_grid(self._patches_batch(positions))
        probe = self._probe_on_grid()
        pattern, grad_amp, grad_phase, grad_probe = self._core(
            patch, probe, self.amp_dat[positions] ** 2, None
        )
        for k, pos in enumerate(positions.tolist()):
            self._accumulate_error(pos, pattern[k][None])

        # dL/dO* from dL/d|O| and dL/d(arg O), with O = |O| e^{i phi}:
        # the amplitude part is radial and the phase part tangential.
        #
        # NO FACTOR OF 1/2. dL = L_A dA + L_phi dphi and dA = Re(e^{-i phi} dO),
        # dphi = Im(e^{-i phi} dO)/A give dL = Re[(L_A - i L_phi/A) e^{-i phi} dO],
        # and torch's .grad for a real loss is the whole of dL/dO*, not half
        # of it. An earlier version divided by two on the dL = 2 Re[...]
        # convention and so halved every object gradient -- checked against
        # autograd through chebyshev_forward, which agrees to 2e-15 without
        # the factor and is off by exactly 0.5 with it.
        amp = patch.abs().clamp_min(torch.finfo(patch.real.dtype).tiny)
        unit = patch / amp
        grad_O = grad_amp * unit + 1j * grad_phase * unit / amp
        # the patches carry an object-mode axis, and the probe gradient a
        # batch axis, that the canvas and the probe buffer do not
        if grad_O.dim() == 5 and grad_O.shape[1] == 1:
            grad_O = grad_O.squeeze(1)
        if grad_probe.dim() == 4 and grad_probe.shape[0] == 1:
            grad_probe = grad_probe.squeeze(0)
        # chebyshev_vjp documents its probe cotangent as
        # dL = 2 Re <grad_probe, d(probe)>, so torch's .grad is twice it.
        # The object gradients are plain real derivatives and need no
        # factor -- both checked against autograd, which agrees to 1e-15
        # on the object and was off by exactly 0.5 on the probe until this.
        grad_probe = 2.0 * grad_probe
        return self._crop(grad_O), self._crop(grad_probe)

    def engine_iterate(self, num=1):
        out = super().engine_iterate(num)
        self._check_caps()
        return out

