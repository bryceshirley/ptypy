"""
Multislice: the forward sweep and the rules that step it.

THE RULE IS THE ENGINE, as in born.py: MultisliceGradientSweep holds the
sweep and both updates but is not registered, and each engine below
fixes one rule, so there is no [step] to set.

  ThreePIERecons        the per-view 3PIE step: forward sweep, modulus
      projection, backward sweep, one position at a time.
  MultisliceAdamRecons  Adam on the analytic gradient, over a batch.
"""
import torch

from ptychomodels import (
    modulus_projection,
    multislice_gradients,
    multislice_sweep_exit,
    pie3_projection_step,
)

from .core.base import PtychoModelsEngine
from ptypy.utils.verbose import logger
from ptypy.engines import register


class MultisliceGradientSweep(PtychoModelsEngine):
    """The multislice sweep and both of its updates. NOT REGISTERED.

    Defaults:

    [name]
    default = MultisliceGradientSweep
    type = str
    help =

    [beta_wave]
    default = 1.0
    type = float
    help = Coupling that carries the correction between slices
    doc = 3PIE as published uses one coefficient for both this and the probe update; set
          beta_wave = beta to reproduce that. The default leaves the transport undamped, which
          a deep stack needs to update its front slices.
    """

    MODEL = "multislice"
    STEPS = ("3pie", "adam")

    def __init__(self, ptycho_parent, pars=None):
        super().__init__(ptycho_parent, pars)
        self.article = dict(
            title="Ptychographic transmission microscopy in three dimensions "
                  "using a multi-slice approach",
            author="A. M. Maiden et al.",
            journal="J. Opt. Soc. Am. A",
            volume=29,
            year=2012,
            page=1606,
            doi="10.1364/JOSAA.29.001606",
            comment="The 3PIE reconstruction algorithm",
        )
        ptycho_parent.citations.add_article(**self.article)

    def _configure(self):
        N = int(self.p.number_of_slices)
        logger.info(
            "multislice: N = %d slice%s%s, step %s"
            % (N, "" if N == 1 else "s",
               " (no propagation; 3pie is ePIE)" if N == 1 else "", self._step)
        )


    def _on_grid(self, patch):
        """The patch on the propagation grid, padded with ones: the sweep
        multiplies by the transmission, so vacuum outside the patch is 1."""
        if self._pad == 1:
            return patch
        grid = patch.new_ones(patch.shape[:3] + self._grid)
        grid[self._centre] = patch
        return grid

    def _core_fn(self):
        return self._adam_core if self._step == "adam" else self._pie_core

    @torch.no_grad()
    def _update_view(self, pos, do_probe):
        patch = self._on_grid(self._patches(pos))
        probe = self._probe_on_grid()
        measured = (self.amp_dat[pos] ** 2)[None]

        mask = None if self._mask_model is None else self._mask_model[pos]
        pattern, updated, dP = self._core(patch, probe, measured, mask, do_probe)
        self._accumulate_error(pos, pattern)
        self._write_patch(pos, self._crop((updated - patch)[0, 0]))
        if dP is not None:
            self._write_probe(self._crop(dP[0]))

    def _pie_core(self, patch, probe, measured, mask, do_probe):
        """Forward sweep, projection and backward sweep, the region p.compile
        is given. In exit waves rather than far fields: the sweep ends in real
        space and the step wants the corrected exit wave, so a round trip to
        the far field would be four transforms that cancel."""
        exit_wave, entrances = multislice_sweep_exit(patch, probe, self.H1)
        pattern, correction = modulus_projection(self._exit_to_detector(exit_wave), measured)
        if mask is not None:
            correction = correction * mask
        updated, dP = pie3_projection_step(
            patch, exit_wave, entrances, self._exit_from_detector(correction), self.H1,
            beta_obj=float(self.p.alpha), beta_probe=float(self.p.beta),
            beta_wave=float(self.p.beta_wave), update_probe=do_probe,
        )
        return pattern, updated, dP

    def _adam_core(self, patch, probe, measured, weight):
        """The same region on the adam path."""
        return multislice_gradients(
            patch, probe, self.H1, measured, weight=weight,
            to_detector=self._exit_to_detector, from_detector=self._exit_from_detector,
        )

    def _batch_gradients(self, positions):
        patch = self._on_grid(self._patches_batch(positions))
        probe = self._probe_on_grid()
        weight = None if self.maskb is None else self.maskb[positions]
        pattern, grad_O, grad_probe = self._core(
            patch, probe, self.amp_dat[positions] ** 2, weight
        )
        for k, pos in enumerate(positions.tolist()):
            self._accumulate_error(pos, pattern[k][None])
        return self._crop(grad_O), self._crop(grad_probe)


@register()
class ThreePIERecons(MultisliceGradientSweep):
    """Multislice with the per-view 3PIE step.

    Forward sweep, modulus projection, backward sweep, one position at a
    time: the Gauss-Seidel rule of Maiden et al., where each position
    reads the slices the previous one has just written. The correction
    is carried between slices by [beta_wave], and the sweep works in
    exit waves rather than far fields, so no round trip to the detector
    plane is paid per slice.

    Not batchable: a batch would be a different algorithm rather than an
    approximation of this one. Use MultisliceAdamRecons for that.

    Defaults:

    [name]
    default = ThreePIERecons
    type = str
    help =
    """

    STEPS = ("3pie",)
    BATCHED_STEPS = ()
    MODEL = "multislice, 3PIE"


@register()
class MultisliceAdamRecons(MultisliceGradientSweep):
    """Multislice with Adam on the analytic gradient, over a batch.

    multislice_gradients supplies the gradient of the amplitude
    fidelity through the whole stack; Adam drives it. Unlike 3PIE there
    is no ordering between positions inside an iteration, so the batch
    is a genuine simultaneous update rather than a reordering, and the
    sweep runs under no_grad with the gradients written analytically
    into .grad -- a tape over a 44-slice stack would hold the whole
    forward sweep per position.

    Defaults:

    [name]
    default = MultisliceAdamRecons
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
    """

    STEPS = ("adam",)
    BATCHED_STEPS = ("adam",)
    MODEL = "multislice, adam"
