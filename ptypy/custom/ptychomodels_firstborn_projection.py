"""
Projection engine for the inter-slice first Born model, backed by
ptychomodels.research.multiprobe.

At order 1 the series is a multi-probe thin-sample model: the detector
wave is a coherent sum of N thin-sample exit waves, slice j paired with
the probe propagated to its depth. That is the structure the projection
algorithms of thin-sample ptychography need, so DM and RAAR carry over
by holding a stack of per-slice exit waves in place of one exit wave.

Research: this is not one of the engines the hosts reproduce.
"""

import numpy as np
import torch
from ptychomodels import intensity
from ptychomodels.research.multiprobe import (
    fourier_projection,
    multiprobe_exits,
    multiprobe_readout,
    probe_from_normals,
    probe_normals,
    slice_probes,
)

from ptypy.custom.ptychomodels_born import IntersliceBorn_ptychomodels
from ptypy.engines import register
from ptypy.utils.verbose import logger

#: (a, b, c) of ptypy's generalised projection, as a function of the relaxation
FAMILY = {
    "dm": lambda r: (-r, 1.0, 1.0 + r),
    "raar": lambda r: (1.0 - 2.0 * r, r, 2.0),
}


@register()
class FirstBornProjection_ptychomodels(IntersliceBorn_ptychomodels):
    """
    Defaults:

    [name]
    default = FirstBornProjection_ptychomodels
    type = str
    help =

    [step]
    default = dm
    type = str
    help = Projection rule: 'dm' or 'raar'
    doc = Both are members of the generalised projection family with ptypy's own
          (a, b, c), so a run here is comparable with ptypy's projectional engines
          without a change of convention.

    [relax]
    default = 1.0
    type = float
    lowlim = 0.0
    help = alpha for 'dm', beta for 'raar'
    doc = RAAR relaxes towards the overlap constraint as this falls and is the
          difference map at alpha = 1 when it is 1. ptypy's own defaults are 1.0 for
          DM and 0.75 for RAAR.

    [overlap_max_iterations]
    default = 10
    type = int
    lowlim = 1
    help = Maximum alternating object/probe fits in the overlap phase
    doc = The object fit is exact given the probe, so with the probe held this loop
          runs once whatever the setting.

    [overlap_converge_factor]
    default = 0.05
    type = float
    lowlim = 0.0
    help = Relative probe change at which the overlap loop stops

    [probe_update_start]
    default = 2
    type = int
    lowlim = 0
    help = Number of iterations before probe update starts
    doc = ptypy's projectional default rather than the stochastic engines' one: the
          exit waves are still far from any product for the first iterations, and a
          probe fitted against them does not recover.

    [object_inertia]
    default = 1e-4
    type = float
    lowlim = 0.0
    help = Weight of the current object in the update
    doc = As in ptypy's projectional engines, and for the same reason: the overlap
          fit divides by the illumination, and a projection rule has no step size to
          damp that, so a thinly lit pixel is otherwise amplified without bound.

    [probe_inertia]
    default = 1e-9
    type = float
    lowlim = 0.0
    help = Weight of the current probe estimate in the update
    """

    STEPS = ("dm", "raar")
    MODEL = "inter-slice first Born, projection"

    def _configure(self):
        if int(self.p.order) != 1:
            logger.warning("the multi-probe form is first Born; order %d ignored"
                           % int(self.p.order))
        self.p.order = 1
        super()._configure()
        self._abc = FAMILY[self._step](float(self.p.relax))
        logger.info("%s: (a, b, c) = (%.3g, %.3g, %.3g)" % ((self._step,) + self._abc))

    def _core_fn(self):
        return self._projection_core

    def engine_prepare(self):
        super().engine_prepare()
        if self._mask_model is not None:
            raise ValueError(
                "the projection rules here do not carry a detector mask yet: the "
                "modulus projection is taken on the whole frame"
            )
        # one stack of per-slice exit waves per scan position, which is what
        # replaces the single exit wave of a thin-sample projection engine
        self._exits = torch.zeros(
            (self.n_pos, self.Mp, 1, int(self.p.number_of_slices), *self._grid),
            dtype=self.ob_g.dtype, device=self._device,
        )
        self._seeded = False
        # the scale the object inertia is measured against, as in ptypy
        self._mean_power = float(np.mean(
            [s.mean_power for s in self.di.storages.values()]))
        self._first_gauge = self._on_grid(self._patches(0))[1]
        logger.info("exit-wave stack: %s, %.1f MiB; mean power %.4g"
                    % (tuple(self._exits.shape),
                       self._exits.numel() * self._exits.element_size() / 2**20,
                       self._mean_power))

    def _projection_core(self, patch, gauge, probe, measured, exits):
        """One position's exit-wave update, the region p.compile is given.

        The pattern returned is the CURRENT model's, not the auxiliary's, so
        that the error history is the same quantity the other engines report
        and the comparison against them is like for like.
        """
        overlap = multiprobe_exits(gauge, probe)
        pattern = intensity(self._to_detector(multiprobe_readout(overlap, gauge)))
        a, b, c = self._abc
        _, projected = fourier_projection(
            c * overlap + (1.0 - c) * exits, gauge, measured,
            to_detector=self._to_detector, from_detector=self._from_detector,
        )
        return pattern, (1.0 - a - b) * exits + a * overlap + b * projected

    @torch.no_grad()
    def engine_iterate(self, num=1):
        err = None
        for _ in range(num):
            do_probe = self.curiter >= self.p.probe_update_start
            self._err = torch.zeros(3, dtype=torch.float64, device=self._device)
            for pos in range(self.n_pos):
                self._update_exits(pos)
            self._overlap_phase(do_probe)
            err = (self._err / float(self.n_pos)).cpu().numpy()
            self._err_history.append(err.copy())
            self.curiter += 1
        return {"all": err}

    def _update_exits(self, pos):
        patch, gauge = self._on_grid(self._patches(pos))
        probe = self._probe_on_grid()
        if not self._seeded:
            self._exits[pos] = multiprobe_exits(gauge, probe)[0]
        pattern, stack = self._core(
            patch, gauge, probe, (self.amp_dat[pos] ** 2)[None], self._exits[pos][None]
        )
        self._accumulate_error(pos, pattern)
        self._exits[pos] = stack[0]

    def _overlap_phase(self, do_probe):
        """Alternate the two fits until the probe stops moving, as ptypy's
        projectional engines do. With the probe held the object fit is the
        exact least squares, so one pass is the whole of it."""
        if not do_probe:
            self._overlap_update(False)
            return
        first = None
        for k in range(int(self.p.overlap_max_iterations)):
            before = self.pr_g
            self._overlap_update(True)
            change = float((self.pr_g - before).abs().square().sum()
                           / self.pr_g.abs().square().sum().clamp_min(1e-30))
            first = change if first is None else first
            if k and change < float(self.p.overlap_converge_factor) * first:
                break

    def _overlap_update(self, do_probe):
        """Refit the slices and the probe against every position at once.

        The slices are solved for in the plain transmission O and not in the
        gauge's perturbation: the background a_j is taken over each position's
        own window, so two positions sharing a canvas pixel do not share an
        a_j and their perturbations are not the same quantity. Dividing the
        slice probe by a_j puts both on the canvas's own scale, after which
        the accumulation is the ordinary one.
        """
        N = int(self.p.number_of_slices)
        # ptypy's cfact fill: the buffers start at the current estimate
        # weighted by the inertia, so an unlit pixel keeps the value it had
        # rather than dividing by nothing
        cfact_o = float(self.p.object_inertia) * self._mean_power
        numerator = cfact_o * self.ob_g
        denominator = torch.full_like(self.ob_g.real, cfact_o)

        probe = self._probe_on_grid()
        p_num = p_den = last = None
        if do_probe:
            cfact_p = float(self.p.probe_inertia) * self.n_pos / self.Mp
            p_num = cfact_p * slice_probes(self._first_gauge, probe).squeeze(2)
            p_den = torch.full_like(p_num.real, cfact_p)

        for pos in range(self.n_pos):
            _, gauge = self._on_grid(self._patches(pos))
            exits = self._exits[pos][None]
            P_j = slice_probes(gauge, probe)
            scaled = P_j / gauge.a_slice.unsqueeze(1)
            # psi_j = (O_j / a_j - 1 + 1/N) P_j, so this is O_j (P_j / a_j)
            carried = exits + (1.0 - 1.0 / N) * P_j
            win = self._window(pos)
            numerator[win] += self._crop((scaled.conj() * carried).sum(dim=(0, 1, 2)))
            denominator[win] += self._crop(scaled.abs().square().sum(dim=(0, 1, 2)))
            if do_probe:
                num, den = probe_normals(exits, gauge)
                p_num = p_num + num
                p_den = p_den + den
                last = gauge

        self.ob_g = numerator / denominator
        if do_probe:
            self.pr_g = self._crop(probe_from_normals(p_num, p_den, last)[0])
            if self._support is not None:
                self.pr_g = self.pr_g * self._support
        self._seeded = True

    def _result_info(self, info):
        super()._result_info(info)
        info.relax = float(self.p.relax)
        info.abc = np.asarray(self._abc, dtype=float)
