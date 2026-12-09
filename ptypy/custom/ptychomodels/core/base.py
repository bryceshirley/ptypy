"""
Shared ptypy plugin interface for the ptychomodels engines.

The host side: views, containers, geometry, propagator kernels, the position
sweep, the error history and the output file. The propagation, its adjoint and
the step rules come from ptychomodels.

A subclass supplies STEPS, _build_propagators, _update_view and _core_fn, and
inherits the rest including the parameters below, which ptypy's parse_doc
picks up from this base class.
"""

import os

import numpy as np
import torch
from ptychomodels import intensity

from ptypy.custom.multislice_utils import normalize_slice_pad
from ptypy.core.manager import (
    Bragg3dModel,
    BlockFull,
    BlockVanilla,
    Full,
    Vanilla,
)
from ptypy.engines.base import PositionCorrectionEngine

from .geometry import Geometry
from .plotting import plot_error_history, plot_progress, plot_summary
from .runlog import RunLogging
from ptypy.utils.verbose import logger

__all__ = [
    "PtychoModelsEngine",
    "farfield_chirp",
    "nearfield_kernel",
    "slice_containers",
    "slice_step_kernel",
]










class PtychoModelsEngine(Geometry, RunLogging, PositionCorrectionEngine):
    """
    Host plumbing shared by the ptychomodels engines. Not registered: it
    solves nothing on its own.

    It sits on PositionCorrectionEngine and not on stochastic.EPIE.
    The engines here write their own sweep -- engine_iterate and
    engine_prepare are overridden -- and never call EPIE's
    fourier_update, object_update, probe_update, center_probe or
    position_update_local. The whole inheritance was supplying three
    parameter declarations, which are below. Dropping it removes a base
    class that also forbids MPI and carries a stochastic engine's
    adjustment coefficients that nothing here reads.

    Defaults:

    [alpha]
    default = 1.0
    type = float
    lowlim = 0.0
    help = Object step size, and the object learning rate under Adam

    [beta]
    default = 1.0
    type = float
    lowlim = 0.0
    help = Probe step size, and the probe learning rate under Adam

    [probe_update_start]
    default = 2
    type = int
    lowlim = 0
    help = Number of iterations before the probe is updated

    [terminal_log]
    default = auto
    type = str
    help = Mirror this process's stdout and stderr into a log file
    doc = 'auto' writes terminal.log inside the progress directory when
          plotting is on, else <fslices stem>_terminal.log. An explicit path
          is used as given; '' disables. A tee the run script installed
          itself is detected and left alone.

    [plot_interval]
    default = 0
    type = int
    lowlim = 0
    help = Iterations between diagnostic PNGs, 0 disables

    [plot_dir]
    default = None
    type = str
    help = Directory for the progress figures
    doc = None auto-creates iteration_progress_<engine>_<stamp>/ beside the
          working directory, so a folder of runs identifies its solver and
          its date without the log.

    [plot_style]
    default = summary
    type = str
    help = Which progress figure: 'summary' or 'slices'
    doc = 'summary' is the summed object phase beside every probe mode with
          its occupancy -- what a person checks between iterations on a deep
          stack, and what the Born comparison figures use. 'slices' is the
          per-slice gallery with zooms, better when the depth structure is
          the thing being watched.

    [plot_zoom_center]
    default = None
    type = tuple
    help = Fractional (x, y) centre of the object zoom box, origin lower-left

    [plot_phase_clim]
    default = None
    type = tuple
    help = Explicit (vmin, vmax) for the phase panels; None uses percentiles

    [sample_roi]
    default = None
    type = tuple
    help = (y0, y1, x0, x1) window of the object canvas that holds the sample
    doc = The canvas is larger than the scanned field and its border is
          never constrained by data: it collects the ring of edge artefacts
          every near-field reconstruction grows, at a phase far beyond
          anything in the sample. Diagnostics that reduce over the object --
          the figure contrast, the Chebyshev cap check -- read this window
          instead of the whole canvas so the border does not speak for the
          sample. Values at or below 1 are read as fractions of the canvas,
          larger ones as pixels. None is the whole canvas.

    [plot_scalebar]
    default = None
    type = tuple
    help = Red scale bars (full_um, zoom_um) on the object panels

    [plot_phase_zero_top]
    default = False
    type = bool
    help = Shift each slice so the background sits at 0 and the bar tops there


    [number_of_slices]
    default = 2
    type = int
    help = The number of slices
    doc = Defines how many slices are used for the multi-slice object. 1 is the
          single-slice limit: no inter-slice propagation, and the models collapse to
          ordinary ptychography.

    [slice_thickness]
    default = 1e-6
    type = float, list, tuple
    help = Thickness of a single slice in meters
    doc = A uniform gap; a list is not yet supported here. The propagator is built once
          and raised to the powers each model needs, so the two engines share an
          operator exactly.

    [fix_probe_int]
    default = False
    type = bool
    help = Hold the probe's total intensity at its initial value
    doc = Off by default: the probe's total power looks like a gauge the data cannot see,
          but the overlap does constrain it. Available for a host that wants it.

    [compile]
    default = False
    type = bool
    help = Hand the per-view model region to torch.compile
    doc = The package's entry points survive compilation in one graph, fullgraph=True, and
          match eager to within 3e-7. Off by default because the gain depends on how much of
          the sweep the region is; worth turning on for more slices, more probe modes or
          bigger grids.

    [batch_size]
    default = 1
    type = int
    lowlim = 1
    help = Scan positions per update; only with step 'adam'
    doc = The projection steps are Gauss-Seidel over positions, so a batch is a different
          algorithm and they refuse it. Adam has no such ordering. A larger batch costs
          memory in proportion, the adjoint holding one sweep per position.

    [compile_mode]
    default = reduce-overhead
    type = str
    help = torch.compile mode, when compile is on
    doc = 'reduce-overhead' uses CUDA graphs, which is what a launch-bound region needs and
          what a batch-1 sweep usually is; 'max-autotune' measures the same. 'default' has no
          graphs and can be slower than eager, its guards costing without the launches being
          collapsed.

    [fslices]
    default = slices.h5
    type = str
    help = File path for the slice data
    doc =

    [warm_slices]
    default = None
    type = str
    help = A previous run's fslices file to start the object and probe from
    doc = Loads BOTH the object stack and the probe, which is the only
          consistent thing to do: it is their product that fits the data, so
          a probe that absorbed the object comes with the shrunken stack that
          matches it. Requires the same slice count and the same scan, since
          neither the canvas nor the depth is interpolated. None starts from
          1 + 1e-3 noise as usual.

    [shuffle]
    default = False
    type = bool
    help = Reshuffle the position order every iteration

    [seed]
    default = 123
    type = int
    help = Seed for the position order and the object start; 0 leaves them free
    doc = Set the same non-zero seed for both runs of a paired comparison.

    [slice_pad]
    default = 1
    type = int, str
    help = Zero-padding factor for inter-slice near-field propagation
    doc = Positive integer or ``"auto"``. Padding keeps the real-space pixel
          size and enlarges the propagation grid, which raises the
          angular-spectrum sampling limit for a fixed slice spacing, at pad^2
          times the pixels per transform, and is the only guard against
          aliasing the inter-slice propagation now that no band limit is
          applied to the kernel.

    [device]
    default = cuda
    type = str
    help = Torch device the object, probe and propagators live on

    [cpu_threads]
    default = 1
    type = int
    lowlim = 0
    help = Torch thread count to hold while this engine runs on the CPU
    doc = One update is a few transforms of a single frame, which is small enough that
          the thread pool spends more on barriers than the arithmetic saves; the default
          thread count is one per core and costs an order of magnitude on a large host.
          0 leaves the host's setting alone. Ignored on cuda.
    """

    #: the scan models these engines accept. Formerly inherited from the
    #: stochastic base; declared here now that they sit on
    #: PositionCorrectionEngine directly.
    SUPPORTED_MODELS = [Full, Vanilla, Bragg3dModel, BlockVanilla, BlockFull]

    #: step rules the subclass accepts; the first is its default
    STEPS = ()
    #: step rules that go through _update_batch: a gradient formed over the
    #: whole batch and applied at once, rather than a per-view proposal the
    #: subclass has to combine. Dispatching on this rather than on the
    #: literal 'adam' is what lets another gradient rule exist.
    GRADIENT_STEPS = ("adam",)

    #: step rules that may take batch_size > 1. 'adam' is a gradient rule
    #: with no ordering. A projection rule qualifies only if the subclass
    #: implements _update_views, i.e. it combines the batch's proposals
    #: itself instead of writing them back one over another.
    BATCHED_STEPS = ("adam",)
    #: what the subclass calls itself in the slice file
    MODEL = "ptychomodels"

    def engine_initialize(self):
        super().engine_initialize()
        self._device = torch.device(self.p.device)
        # MPS has no float64; the error accumulator drops to float32 there
        self._acc_dtype = torch.float32 if self._device.type == "mps" else torch.float64
        self._threads = None
        cpu_threads = int(self.p.cpu_threads)
        if self._device.type == "cpu" and 0 < cpu_threads < torch.get_num_threads():
            self._threads = torch.get_num_threads()
            torch.set_num_threads(cpu_threads)
            logger.info("torch threads %d -> %d for the CPU run"
                        % (self._threads, cpu_threads))
        # An engine that offers one rule does not declare [step] at all: the
        # rule is the engine. Only the engines with a genuine choice -- the
        # projection family's dm/raar, multislice's 3pie/adam -- carry it.
        self._step = str(self.p.get("step", None) or self.STEPS[0]).lower()
        if self._step not in self.STEPS:
            raise ValueError(
                "step must be one of %s, got %r" % (sorted(self.STEPS), self._step)
            )
        self._batch = max(1, int(self.p.batch_size))
        if self._batch > 1 and self._step not in self.BATCHED_STEPS:
            raise ValueError(
                "batch_size %d needs one of %s: %r is Gauss-Seidel over "
                "positions and a batch is a different algorithm, not an "
                "approximation of it"
                % (self._batch, sorted(self.BATCHED_STEPS), self._step)
            )
        self._configure()
        self._setup_infra()
        self._core = self._core_fn()
        if bool(self.p.compile):
            # fullgraph: a break anywhere gives the kernel launches back
            mode = str(self.p.compile_mode)
            self._core = torch.compile(self._core, mode=mode, fullgraph=True)
            logger.info("per-view model region compiled (%s, fullgraph)" % mode)
        if self._step == "adam":
            # alpha and beta are the learning rates here, not a second pair;
            # their inherited default of 1.0 is a projection step size
            self.ob_g.requires_grad_(True)
            self.pr_g.requires_grad_(True)
            self._optimizer = torch.optim.Adam(
                [
                    {"params": [self.ob_g], "lr": float(self.p.alpha)},
                    {"params": [self.pr_g], "lr": float(self.p.beta)},
                ]
            )
            logger.info(
                "adam: object lr %g (alpha), probe lr %g (beta), batch %d"
                % (float(self.p.alpha), float(self.p.beta), self._batch)
            )
            if float(self.p.alpha) >= 1.0 or float(self.p.beta) >= 1.0:
                # Adam's step is in parameter units, so the probe's rate has to
                # carry the ratio of the two moduli
                logger.warning(
                    "adam with alpha %g, beta %g: these are the inherited "
                    "PROJECTION step sizes, and as learning rates they are "
                    "large enough to diverge. On NanoMAX the object was "
                    "stable to alpha 8e-3 with beta 60x that."
                    % (float(self.p.alpha), float(self.p.beta))
                )

    # ---- hooks a subclass fills in -------------------------------------

    def _configure(self):
        """Read the model-specific parameters and log what will be run.
        Called before the device arrays exist."""


    def _core_fn(self):
        """The per-view region handed to torch.compile when p.compile."""
        raise NotImplementedError

    def _update_view(self, pos, do_probe):
        raise NotImplementedError

    def _update_views(self, positions, do_probe):
        """One SIMULTANEOUS update of a batch of positions, for a
        projection rule listed in BATCHED_STEPS.

        The batch's per-position proposals overlap wherever the scan
        does, so an implementation has to combine them onto the object
        once rather than write them back in turn — writing them in turn
        is the Gauss-Seidel sweep with stale reads, which is neither
        algorithm. Not reached unless batch_size > 1."""
        raise NotImplementedError(
            "%s lists a batched projection step but implements no "
            "_update_views" % type(self).__name__
        )

    def _result_info(self, info):
        """Add model-specific fields to the slice file."""

    # ---- device setup ---------------------------------------------------


    def _report_illumination_scale(self):
        """Warn when the probe is far off the data's amplitude scale.

        Left alone ptypy normalises the illumination against the data and this
        never fires; it catches a hand-set illumination.photons that is wrong,
        which the first modulus projection would otherwise have to make up in
        one step. Reported rather than corrected."""
        free = intensity(torch.fft.fft2(self.pr_g[None, :, None], norm="ortho"))
        mismatch = float((self.amp_dat.square().mean() / free.mean()).sqrt())
        if not 0.2 < mismatch < 5.0:
            logger.warning(
                "the illumination is %.3g x off the data's amplitude scale; set "
                "illumination.photons, or the first modulus projection has to make "
                "it up in one step" % mismatch
            )


    def engine_prepare(self):
        """Pick up the probe support, which only exists by this point.

        BaseEngine.prepare builds _probe_support and then calls this;
        engine_initialize runs earlier and would silently get an empty dict,
        leaving the probe unconstrained without any error. Fetched once, not
        per position, which would be a host transfer per view."""
        # BaseEngine.engine_prepare is abstract and the stochastic base's
        # was a no-op, so there is nothing to defer to: this is the whole
        # of it.
        support = self._probe_support.get(next(iter(self._probe[0].S)))
        self._support = (
            None
            if support is None
            else torch.as_tensor(support, dtype=torch.float32, device=self._device)
        )
        if support is not None:
            logger.info(
                "probe support: ptypy circular, area fraction %.3f"
                % float(self.p.probe_support)
            )
        elif self.p.probe_support is not None:
            # the exact shape the bug above took, so it cannot be silent twice
            logger.warning(
                "probe_support = %s was asked for but ptypy built no support for "
                "this storage; the probe will be left unconstrained"
                % (self.p.probe_support,)
            )

    # ---- the canvas, the grid and the detector --------------------------

    def _window(self, pos):
        """The canvas slice of the patch at pos, all slices at once. Basic
        slicing, so the patch is a view: nothing is gathered and the
        write-back is an in-place add."""
        r, c = self.origins[pos]
        return (slice(None), slice(r, r + self.fny), slice(c, c + self.fnx))

    def _patches(self, pos):
        """The object patches of one position, in the detector frame."""
        # [None, None] and not .view: a window into the canvas is strided
        return self.ob_g[self._window(pos)][None, None]

    def _patches_batch(self, positions):
        """Object patches for a batch, as (B, 1, Nz, fny, fnx): B windows
        stacked, the patches being contiguous rectangles."""
        return torch.stack([self.ob_g[self._window(p)] for p in positions]).unsqueeze(1)

    def _scatter_grad_batch(self, canvas, positions, grad):
        """Accumulate a batch of patch gradients onto the canvas, one add per
        member: positions overlap wherever the scan does, and separate adds
        accumulate there where a single indexed assignment would not."""
        if canvas.grad is None:
            canvas.grad = torch.zeros_like(canvas)
        for k, pos in enumerate(positions):
            canvas.grad[self._window(pos)] += grad[k]








    def _sample_roi(self):
        """(row_slice, col_slice) of the canvas the sample lives in.

        From p.sample_roi, as (y0, y1, x0, x1) in canvas pixels or, for
        values at or below 1, in fractions of the canvas. None, or a
        window that does not intersect the canvas, gives the whole thing.
        """
        roi = self.p.get("sample_roi", None)
        ny, nx = (int(v) for v in self.ob_g.shape[-2:])
        if roi is None:
            return (slice(None), slice(None))
        y0, y1, x0, x1 = (float(v) for v in roi)
        def px(v, n):
            return int(round(v * n)) if abs(v) <= 1.0 else int(round(v))
        y0, y1 = sorted((max(0, px(y0, ny)), min(ny, px(y1, ny))))
        x0, x1 = sorted((max(0, px(x0, nx)), min(nx, px(x1, nx))))
        if y1 - y0 < 2 or x1 - x0 < 2:
            logger.warning("sample_roi %s is empty on a %dx%d canvas; "
                           "using the whole canvas" % (roi, ny, nx))
            return (slice(None), slice(None))
        return (slice(y0, y1), slice(x0, x1))

    def _crop(self, grid):
        """Back from the padded propagation grid to the detector frame."""
        return grid[self._centre] if self._pad != 1 else grid

    def _write_patch(self, pos, delta):
        self.ob_g[self._window(pos)] += delta

    def _write_probe(self, delta):
        self.pr_g += delta
        if self._support is not None:
            self.pr_g *= self._support
        if bool(self.p.fix_probe_int):
            self.pr_g *= (self._probe_power / self.pr_g.abs().square().sum()).sqrt()


    # ---- the sweep ------------------------------------------------------

    def _accumulate_error(self, pos, pattern):
        """Masked-mean amplitude l2 and Poisson-weighted intensity l2."""
        amp_dat = self.amp_dat[pos]
        I_dat = amp_dat**2
        weight = 1.0 if self.maskb is None else self.maskb[pos]
        norm = float(I_dat.numel()) if self.maskb is None else self.maskb[pos].sum().clamp_min(1)
        model = pattern[0]
        self._err += torch.stack(
            [
                (weight * (model.clamp_min(0).sqrt() - amp_dat) ** 2).sum() / norm,
                (weight * (model - I_dat) ** 2 / (I_dat + 1.0)).sum() / norm,
                model.new_zeros(()),
            ]
        ).to(self._acc_dtype)

    def _position_order(self):
        if not self.p.shuffle:
            return np.arange(self.n_pos)
        rng = self._order_rng if self._order_rng is not None else np.random
        return rng.permutation(self.n_pos)

    def engine_iterate(self, num=1):
        err = None
        for _ in range(num):
            do_probe = self.curiter >= self.p.probe_update_start
            self._err = torch.zeros(3, dtype=self._acc_dtype, device=self._device)
            order = self._position_order()
            if self._step in self.GRADIENT_STEPS:
                # one path at every batch size, so batch 1 cannot drift from it
                for start in range(0, len(order), self._batch):
                    self._update_batch(order[start:start + self._batch], do_probe)
            elif self._batch > 1:
                # a projection rule over a batch: the subclass has to
                # combine the batch's proposals, see _update_views
                for start in range(0, len(order), self._batch):
                    self._update_views(order[start:start + self._batch], do_probe)
            else:
                for pos in order:
                    self._update_view(int(pos), do_probe)
            err = (self._err / float(self.n_pos)).cpu().numpy()
            self._err_history.append(err.copy())
            self.curiter += 1
            if self._plot_int and self.curiter % self._plot_int == 0:
                self._plot_progress()
        return {"all": err}

    @torch.no_grad()
    def _update_batch(self, positions, do_probe):
        """One Adam step over several positions at once. Under no_grad: the
        gradients are the analytic adjoint written into .grad, so a tape over
        the sweep would hold memory for nothing. Subclasses implement
        _batch_gradients."""
        positions = np.asarray(positions)
        grad_O, grad_probe = self._batch_gradients(positions)
        self._scatter_grad_batch(self.ob_g, positions, grad_O)
        if do_probe:
            if self.pr_g.grad is None:
                self.pr_g.grad = torch.zeros_like(self.pr_g)
            self.pr_g.grad += grad_probe
        self._optimizer.step()
        self._optimizer.zero_grad(set_to_none=True)

    def _batch_gradients(self, positions):
        """(grad_O, grad_probe) for a batch, grad_O as (B, Nz, fny, fnx)
        in the detector frame and grad_probe summed over the batch."""
        raise NotImplementedError

    def engine_finalize(self):
        self._write_slices()
        if self._threads is not None:
            torch.set_num_threads(self._threads)
        return super().engine_finalize()

    def _plot_progress(self):
        """The progress figures for this iteration. Diagnostics only --
        nothing here is read back into the reconstruction."""
        # detached: on the adam path these are leaf tensors carrying grad,
        # and the figures are diagnostics that must not touch the graph
        err = float(self._err_history[-1][0]) if self._err_history else None
        if str(self.p.get("plot_style", "summary")) == "summary":
            plot_summary(
                self.pr_g, self.ob_g, self.curiter, self.plot_progress_dir,
                psize=float(np.mean(self._obs.psize)),
                title="%s, %s" % (type(self).__name__, self.MODEL),
                err=err, roi=self._sample_roi(),
            )
        else:
            plot_progress(
                self.pr_g.detach(), self.ob_g.detach(),
                self.curiter, self.plot_progress_dir,
                psize=tuple(float(v) for v in self._obs.psize),
                engine_name=type(self).__name__,
                zoom_center=self.p.get("plot_zoom_center", None),
                phase_clim=self.p.get("plot_phase_clim", None),
                scalebar=self.p.get("plot_scalebar", None),
                phase_zero_top=bool(self.p.get("plot_phase_zero_top", False)),
            )
        plot_error_history(self._err_history, self.plot_progress_dir,
                           engine_name=type(self).__name__)

    def _write_slices(self):
        """Host-side mirror of the device store, then the product object in
        self.ob, and the per-slice output file."""
        from ptypy import io
        from ptypy.utils import Param

        oID = next(iter(self._object[0].S))
        pID = next(iter(self._probe[0].S))
        for i in range(int(self.p.number_of_slices)):
            self._object[i].S[oID].data[0][:] = self.ob_g[i].detach().cpu().numpy()
        self._probe[0].S[pID].data[:] = self.pr_g.detach().cpu().numpy()
        self.ob.fill(self._object[0])
        for i in range(1, int(self.p.number_of_slices)):
            self.ob *= self._object[i]

        info = Param()
        info.number_of_slices = self.p.number_of_slices
        info.slice_thickness = self.p.slice_thickness
        info.step = self._step
        info.slice_pad = self._pad
        self._result_info(info)
        info.objects = {
            ob.ID: {ID: S._to_dict() for ID, S in ob.storages.items()} for ob in self._object
        }
        info.probes = {
            pr.ID: {ID: S._to_dict() for ID, S in pr.storages.items()} for pr in self._probe
        }
        # h5write cannot serialise ptypy's own class types
        h5opt = io.h5options["UNSUPPORTED"]
        io.h5options["UNSUPPORTED"] = "ignore"
        logger.info("Saving to %s" % self.p.fslices)
        io.h5write(
            str(self.p.fslices),
            header={"description": "%s result details." % self.MODEL},
            content=info,
        )
        io.h5options["UNSUPPORTED"] = h5opt
