"""
The inter-slice Born series: the model, and every rule that steps it.

The order-M truncation of multislice: order 1 is the inter-slice first
Born model, order = number_of_slices is exact multislice. The sequential
depth of an update is the order rather than the slice count.

IntersliceBornModel is the model and knows nothing about how its
unknowns move. THE RULE IS THE ENGINE: each engine below fixes one, so
there is no [step] to set and no engine/step pair that does not make
sense.

  FirstBornLineSearchRecons    the exact minimiser along the projection
      direction. Order 1 only, where the field is affine in the step.
  FirstBornPIERecons           the per-view ePIE step, over positions. Order 1.
  IntersliceBornAdamRecons     Adam on the analytic gradient, over a
      batch, at any order.
  FirstBornProjectionalRecons  the projection family, DM and RAAR,
      which replace the sweep itself rather than the rule inside it.

The projection rules are possible at all because at order 1 the series
is a multi-probe thin-sample model: the detector wave is a coherent sum
of N thin-sample exit waves, slice j paired with the probe propagated to
its depth. That is the structure thin-sample DM and RAAR need, with a
stack of per-slice exit waves in place of one exit wave.
"""
import numpy as np
import torch

from ptychomodels import (
    FirstBornLineSearch,
    amplitude_seed,
    born_backward,
    born_forward,
    born_gradients,
    born_projection_step,
    centre,
    cumulative_propagators,
    intensity,
    modulus_projection,
    order_gram,
    remainder_coeffs,
    residual_coeffs,
)
from ptychomodels.born.coeffs.residual import forward_with_residual_fit
from ptychomodels.reconstruction.projectional import (
    compensate_probe_change,
    generalized_step,
    probe_from_entrance_normals,
    probe_normals_entrance,
    overlap_set,
    readout,
    slice_probes,
)

from .core.base import PtychoModelsEngine
from ptypy.engines import register
from ptypy.utils.verbose import logger


class IntersliceBornModel(PtychoModelsEngine):
    """
    Defaults:

    [name]
    default = IntersliceBornModel
    type = str
    help =

    [order]
    default = 1
    type = int
    help = Born truncation order M
    doc = 1 is the inter-slice first Born model; M = number_of_slices is exact multislice,
          the series being nilpotent after N orders. Clamped into [1, number_of_slices].

    [background]
    default = mean
    type = str
    help = Background gauge the series expands about: 'vacuum' or 'mean'
    doc = The model expands in O_j = a_j (1 + dO_j) with a_j frozen for the update.
          'vacuum' takes a_j = 1; 'mean' takes the patch mean of each slice, so the
          truncated series carries only the deviation from the average.

    [fidelity]
    default = amplitude
    type = str
    help = Functional the line search minimises: 'amplitude' or 'gaussian'
    doc = 'amplitude' is the masked amplitude l2 the error history reports, minimised by one
          Newton step. 'gaussian' is the intensity Gaussian likelihood, for which the step is
          exact but of a different functional from the one the direction came from.

    [coeff_fit]
    default = none
    type = str
    help = Tune c_m: 'none', 'remainder', 'residual' or 'per_position'
    doc = With unit coefficients a truncated series is not the best order-M
          approximation of multislice, and on PrScO3 the detector error GROWS
          from 1.5 at M = 1 to 72 at M = 8 before returning to the multislice
          floor only at M = 16. Fitting c_m reweights the exit-block sum, each
          order still being the true m-th order field, and the remainder fit
          reaches that floor by M = 8.
          .
          'remainder' least-squares projects the retained orders onto the
          object's own multislice field. It is DATA-FREE -- the target is the
          operator's, not the measurement's -- so the coefficients cannot
          absorb object error, but it costs a sequential multislice sweep per
          calibration view. 'residual' instead minimises the series residual
          from the order Gram, needing no multislice target and no extra
          sweep. Measured: residual is better at M <= 3, remainder floors two
          orders earlier and is cheaper per iteration beyond that.
          .
          'per_position' is the residual fit with no sharing: the order Gram
          is per view already, so solving it per row costs nothing extra and
          gives every position its own c_m, refitted on the batch in hand at
          every step. There is no calibration subsample and no refresh
          interval -- coeff_views and coeff_interval are ignored. It is the
          honest fit where a shared vector is an approximation, since the
          truncation error depends on what each position actually
          illuminates; the risk it takes is that per-view coefficients CAN
          absorb per-view object error, which the data-free remainder fit
          cannot. Adam only: the per-view path's step has no coefficient
          slot.
          .
          Both shared fits are no-ops at M = 1 under the line search, which
          rescales its whole direction and absorbs any common factor.

    [tikhonov]
    default = 0.0
    type = float
    lowlim = 0.0
    help = Tikhonov cutoff on the slice update, as a fraction of Nyquist
    doc = Suppresses the LOW spatial frequencies of each slice's update by
          the filter |k|^2 / (|k|^2 + kc^2) with kc this fraction of the
          Nyquist frequency. 0 disables it.
          .
          Low frequencies are the weakly constrained ones in a depth stack,
          because a smooth phase can be moved between slices almost freely:
          that is the depth null space the Gram's small eigenvalues
          describe, and left alone it fills the slices with low-frequency
          artefacts as the iterations proceed. Hu, Zhang and Maiden report
          exactly this (Opt. Lett. 49, 4839) and regularise it away.
          .
          THE FORM IS NOT THEIRS. Their paper states what the regulariser
          controls but not its expression, which lives in their MATLAB
          Code 1; this is the standard Tikhonov high-pass that does what
          they describe, not a reproduction of their code.

    [slice_taper]
    default = 1.0
    type = float
    lowlim = 0.0
    uplim = 1.0
    help = Update-rate of the detector-side slice relative to the far side
    doc = Ramps the step linearly across depth, 1.0 being no taper. The same
          paper tapers the slices so the ones nearest the detector update
          more slowly, because otherwise the algorithm puts everything into
          them and downstream features take many iterations to appear --
          the near slice can explain the data on its own, so it gets there
          first and the rest never has to.

    [coeff_views]
    default = 8
    type = int
    lowlim = 1
    help = Calibration views the shared coefficient vector is fitted over
    doc = Taken evenly spaced across the scan, not at random, so the fit does
          not move with the position order. The moments are additive over
          views but the basis is not, so these are chunked one view at a
          time: at 32 views, M = 8 and 21 slices the whole-batch basis
          measured 15.7 GiB against 1.6 GiB for the fit turned off.

    [coeff_interval]
    default = 1
    type = int
    lowlim = 1
    help = Iterations between refits; the vector is held in between

    [coeff_ridge]
    default = 1e-12
    type = float
    lowlim = 0.0
    help = Ridge on the equilibrated Gram of the coefficient solve

    [coeff_max]
    default = 5.0
    type = float
    lowlim = 1.0
    help = Largest |c_m| a refit may return before it is rejected
    doc = A SAFETY RAIL ON A STARTING OBJECT, not a regulariser. From
          1 + 1e-3 noise the low orders carry signal while the high ones are
          round-off, so the fit is well posed in the directions that exist
          and unconstrained in the rest. remainder_coeffs only guards the
          case where EVERY order is round-off, which this is not, so the
          solve happily puts a huge coefficient on a direction carrying
          nothing. Measured on the aphid at M = 4: the iteration-0 fit
          returned |c| = [1, 1, 1.24, 618] at a relative residual of 5e-3 --
          a good fit by its own measure -- and the first Adam step through
          that model took the error to 1.7e7 and never recovered.
          .
          A rejected refit leaves the previous vector in place, which is
          unit coefficients until the first accepted one, so the run starts
          as the untuned series and picks the fit up once the orders it
          weights are real.
    """

    MODEL = "inter-slice Born"

    def __init__(self, ptycho_parent, pars=None):
        super().__init__(ptycho_parent, pars)
        self.article = dict(
            title="Parallel-in-depth ptychography of thick samples",
            author="B. Shirley et al.",
            journal="in preparation",
            volume=0,
            year=2026,
            page=0,
            doi="",
            comment="The inter-slice Born series reconstruction algorithm",
        )
        ptycho_parent.citations.add_article(**self.article)

    def _configure(self):
        N = int(self.p.number_of_slices)
        self._M = max(1, min(int(self.p.order), N))
        if int(self.p.order) != self._M:
            logger.warning(
                "order %d clamped to %d (number_of_slices)" % (int(self.p.order), self._M)
            )
        self._background = str(self.p.background or "mean").lower()
        logger.info(
            "inter-slice Born series: order M = %d of N = %d%s, background %s"
            % (self._M, N, " (exact multislice)" if self._M == N else "",
               self._background)
        )
        self._configure_coeffs()

    def _update_weights(self):
        """(taper, tikhonov filter) for the object update, built once.

        The taper is a per-slice scalar, the filter a per-pixel spectral
        weight; they act on different axes and compose.
        """
        if getattr(self, "_tik", None) is not None:
            return self._taper, self._tik
        N = int(self.p.number_of_slices)
        end = float(self.p.slice_taper)
        # slice N-1 sits at the exit, nearest the detector
        ramp = torch.linspace(1.0, end, N, device=self._device,
                              dtype=self.ob_g.real.dtype)
        self._taper = ramp.view(-1, 1, 1)
        cut = float(self.p.tikhonov)
        if cut <= 0:
            self._tik = None
        else:
            ny, nx = self.ob_g.shape[-2:]
            ky = torch.fft.fftfreq(ny, device=self._device).view(-1, 1)
            kx = torch.fft.fftfreq(nx, device=self._device).view(1, -1)
            k2 = (ky * ky + kx * kx) / 0.25          # 1.0 at Nyquist
            self._tik = (k2 / (k2 + cut * cut)).to(self.ob_g.real.dtype)
        return self._taper, self._tik

    def _regularise(self, update):
        """Taper across depth and high-pass within each slice."""
        taper, tik = self._update_weights()
        update = update * taper
        if tik is not None:
            update = torch.fft.ifft2(torch.fft.fft2(update) * tik)
        return update

    def _build_propagators(self, H1, n_slices):
        # H1 is kept as well as its cumulative powers: the remainder fit
        # needs the single-gap kernel to step its multislice target.
        self.H1 = H1
        self.H = cumulative_propagators(H1, n_slices)

    def _core_fn(self):
        return self._adam_core if self._step == "adam" else self._epie_core

    COEFF_FITS = ("none", "remainder", "residual", "per_position")
    #: the rules whose forward goes through born_forward's order sum, and so
    #: have somewhere to put a per-position vector. The projection step and
    #: the line search do not.
    COEFF_STEPS = ("adam", "precond")

    def _configure_coeffs(self):
        """Validate the fit and start it at unit coefficients."""
        self._coeff_fit = str(self.p.coeff_fit or "none").lower()
        if self._coeff_fit not in self.COEFF_FITS:
            raise ValueError("coeff_fit must be one of %s, got %r"
                             % (list(self.COEFF_FITS), self.p.coeff_fit))
        #: None means unit coefficients, which is what born_forward and
        #: born_gradients already do with coeffs=None -- so 'none' costs
        #: nothing rather than multiplying by ones.
        self._coeffs = None
        self._coeffs_now = None
        self._coeff_table = None
        self._coeff_delta = None
        self._coeff_rejected = 0.0
        if self._coeff_fit == "none":
            return
        if self._coeff_fit == "per_position":
            if self._step not in self.COEFF_STEPS:
                raise ValueError(
                    "coeff_fit 'per_position' needs one of %s: %r has no "
                    "order sum to weight, so the coefficients would be "
                    "fitted and then ignored"
                    % (list(self.COEFF_STEPS), self._step))
            logger.info(
                "coeff_fit per_position: residual fit on every position, "
                "refitted every batch, |c| capped at %g"
                % float(self.p.coeff_max))
            return
        if self._M == 1:
            logger.warning(
                "coeff_fit %r at order 1 fits a single scalar on the one "
                "scattered order. That is a rescale of the whole series, "
                "which the line search absorbs into its own step; it is "
                "only meaningful on the other rules." % self._coeff_fit)
        logger.info("coeff_fit %s: %d views, every %d iteration(s), ridge %g"
                    % (self._coeff_fit, int(self.p.coeff_views),
                       int(self.p.coeff_interval), float(self.p.coeff_ridge)))

    @torch.no_grad()
    def _refresh_coeffs(self):
        """Refit c_m on the calibration views, if this iteration is due.

        One shared vector per refresh rather than one per position: the
        coefficients describe the OPERATOR's truncation, which the scan
        does not change, and a per-view vector would let them absorb
        per-view object error instead.
        """
        if self._coeff_fit == "none":
            return
        if self.curiter % max(1, int(self.p.coeff_interval)):
            return
        if self._coeff_fit == "per_position":
            # nothing to refresh: the fit happens inside the forward, on
            # the orders it has just built. See _fused_forward.
            return
        n = max(1, min(int(self.p.coeff_views), self.n_pos))
        # evenly spaced, not sampled: a fit that moved with the position
        # order would make the run depend on [shuffle]
        views = np.unique(np.linspace(0, self.n_pos - 1, n).round().astype(int))
        patch, gauge = self._on_grid(self._patches_batch(views))
        probe = self._probe_on_grid()
        ridge = float(self.p.coeff_ridge)
        if self._coeff_fit == "remainder":
            c, delta = remainder_coeffs(
                patch, gauge, probe, self.H1, self._M,
                ridge=ridge, views_per_chunk=1,
            )
        else:
            # the Gram is additive over views, so summing before the solve
            # is the fit over all of them rather than a mean of their fits
            c, delta = residual_coeffs(
                order_gram(gauge, probe, self._M).sum(dim=0), self._M, ridge)
        biggest = float(c.abs().max())
        limit = float(self.p.coeff_max)
        if not np.isfinite(biggest) or biggest > limit:
            logger.warning(
                "coeffs @ it %d REJECTED: |c|max %.4g over coeff_max %g -- the "
                "high orders are still round-off and the fit is unconstrained "
                "there. Keeping %s."
                % (self.curiter, biggest, limit,
                   "unit coefficients" if self._coeffs is None
                   else "the last accepted vector"))
            return
        self._coeffs = c.to(torch.complex64)
        self._coeff_delta = float(delta)
        logger.info(
            "coeffs @ it %d: |c| %s, rel. residual %.3e"
            % (self.curiter,
               np.array2string(self._coeffs.abs().cpu().numpy(),
                               precision=3, max_line_width=200),
               self._coeff_delta)
        )

    @torch.no_grad()
    def _fit_all_positions(self):
        """Fit every position's c_m once, for the whole iteration.

        FITTED ONCE, NOT PER BATCH. The fit is a function of the object
        and the probe, which do move within a sweep, but refitting
        inside the update made the coefficients a side effect of the
        batch loop: the gradient, the Gauss-Newton product and the
        Hutchinson probe each refitted the same positions separately,
        and what got logged was whichever batch ran last. One table per
        iteration costs the same total work -- every position is fitted
        exactly once either way -- and makes the vector an input to the
        iteration rather than an artefact of it.

        The solve is per position and exact: order_gram's Gram carries a
        leading batch axis, and residual_coeffs on it is the GMRES
        least-squares problem over the Krylov space the Born orders
        span, one independent problem per row.
        """
        table = torch.ones((self.n_pos, self._M), dtype=torch.complex64,
                           device=self._device)
        deltas, rejected = [], 0
        limit = float(self.p.coeff_max)
        for start in range(0, self.n_pos, self._batch):
            idx = np.arange(start, min(start + self._batch, self.n_pos))
            _, gauge = self._on_grid(self._patches_batch(idx))
            c, delta = residual_coeffs(
                order_gram(gauge, self._probe_on_grid(), self._M),
                self._M, float(self.p.coeff_ridge))
            # PER ROW: a position whose high orders are still round-off
            # falls back to the untuned series on its own, rather than
            # disarming the fit for the positions that are ready
            bad = (~torch.isfinite(c.abs()).all(dim=-1)
                   | (c.abs().amax(dim=-1) > limit))
            c = torch.where(bad[..., None], torch.ones_like(c), c)
            table[idx] = c.to(torch.complex64)
            deltas.append(float(delta.mean()))
            rejected += int(bad.sum())
        self._coeff_table = table
        self._coeff_delta = float(np.mean(deltas))
        self._coeff_rejected = rejected / max(self.n_pos, 1)

    def _position_coeffs(self, positions):
        """This iteration's vectors for these positions, shaped for
        born_forward's `coeffs[n] * exit_block`."""
        c = self._coeff_table[np.asarray(positions)]
        return c.transpose(0, 1)[..., None, None, None, None]

    @torch.no_grad()
    def _fused_forward(self, gauge, probe):
        """The detector field and the GMRES coefficients of that field,
        from one recursion.

        No refit and nothing stale: forward_with_residual_fit builds the
        M + 1 orders once, solves the per-position least squares on the
        Gram of those very orders, and sums the same orders with the
        result. The vector returned here is then handed to the adjoint,
        so the gradient is the gradient of the model that was evaluated
        rather than of one fitted on a previous pass.
        """
        psi, c, delta = forward_with_residual_fit(
            gauge, probe, self._M, float(self.p.coeff_ridge))
        limit = float(self.p.coeff_max)
        bad = ~torch.isfinite(c.abs()).all(dim=-1) | (c.abs().amax(dim=-1) > limit)
        if bool(bad.any()):
            # a position whose high orders are still round-off falls back
            # to the untuned series alone, and its field has to be rebuilt
            c = torch.where(bad[..., None], torch.ones_like(c), c)
            psi = born_forward(gauge, probe, self._M,
                               c.transpose(0, 1)[..., None, None, None, None])
        self._coeff_table = c.to(torch.complex64)
        self._coeff_delta = float(delta.mean())
        self._coeff_rejected = float(bad.to(c.real.dtype).mean())
        return psi, c.transpose(0, 1)[..., None, None, None, None]

    def _batch_coeffs(self, positions):
        """What this batch multiplies its orders by.

        None under 'per_position': there is nothing to look up, because
        the vector is solved inside the forward from the orders it has
        just built. The core sets _coeffs_now once it has them.
        """
        if self._coeff_fit == "per_position":
            return None
        return self._coeffs

    def engine_iterate(self, num=1):
        """One refit per iteration, before the sweep that uses it.

        Wrapped here rather than in the sweep so every rule inheriting
        this model gets it. The projection engine replaces this method
        and does not consume coefficients -- see its _configure.
        """
        err = None
        for _ in range(num):
            self._refresh_coeffs()
            err = super().engine_iterate(1)
            self._log_position_coeffs()
        return err

    def _log_position_coeffs(self):
        """The spread across the WHOLE scan, not one batch.

        A mean hides the only thing a per-position fit is for: if c_m is
        the same at every frame then it is a shared fit paid for many
        times over, and the spread is what says which it is. The fit now
        lives inside the forward, so what is held here is the last
        batch's -- a sample of the scan, not all of it.
        """
        if self._coeff_fit != "per_position" or self._coeff_table is None:
            return
        mag = self._coeff_table.abs()
        fmt = lambda t: np.array2string(t.cpu().numpy(), precision=4)
        logger.info(
            "coeffs @ it %d (last batch, %d positions): |c| mean %s +/- %s, range %s to "
            "%s, GMRES rel. residual %.3e, %.1f%% fell back to unity"
            % (self.curiter, mag.shape[0], fmt(mag.mean(dim=0)),
               fmt(mag.std(dim=0)), fmt(mag.amin(dim=0)), fmt(mag.amax(dim=0)),
               self._coeff_delta, 100.0 * self._coeff_rejected))

    def _result_info(self, info):
        info.order = self._M
        info.background = self._background
        info.coeff_fit = self._coeff_fit
        if self._coeff_table is not None:
            # every position's vector, (n_pos, M)
            info.coeffs = self._coeff_table.cpu().numpy()
            info.coeff_residual = self._coeff_delta
            info.coeff_rejected_fraction = self._coeff_rejected
        elif self._coeffs is not None:
            # under 'per_position' this is (B, M) for the last batch, not a
            # single vector: the label says which
            info.coeffs = self._coeffs.cpu().numpy()
            info.coeff_residual = self._coeff_delta
            if self._coeff_fit == "per_position":
                info.coeff_rejected_fraction = self._coeff_rejected

    def _on_grid(self, patch):
        """The patch on the propagation grid, with the gauge taken over the
        patch, as (object, gauge). Outside the patch the grid is filled with
        the background a_j and not with ones: the series expands in O/a - 1,
        so ones would leave a spurious scatterer covering the whole grid."""
        gauge = centre(patch, self.H, self._background)
        if self._pad == 1:
            return patch, gauge
        grid = patch.new_empty(patch.shape[:3] + self._grid)
        grid[...] = gauge.a_slice
        grid[self._centre] = patch
        return grid, gauge._replace(dO=(grid / gauge.a_slice - 1.0).unsqueeze(1))


class IntersliceBornGradientSweep(IntersliceBornModel):
    """The gradient-family updates, shared by the three engines below.

    NOT REGISTERED. The model above carries the geometry, the gauge and
    the series order; this adds the sweep over positions and the three
    rules that can run inside it. Which rule is not a parameter: each
    registered engine below fixes one, so there is no [step] to set and
    no combination of engine and step that does not make sense.

    The projection engine takes the model and not this: it replaces the
    sweep, rather than the rule inside it.

    Defaults:

    [name]
    default = IntersliceBornGradientSweep
    type = str
    help =

    [damp]
    default = 1.0
    type = float
    lowlim = 0.0
    uplim = 1.0
    help = Contraction of the exact line-search step
    doc = 1.0 leaves the step exact, which is what the search is for. It is
          worth less than one only under a SHARED step over a batch: there one
          gamma serves every position, and the minimiser of the summed fidelity
          can overshoot the positions whose direction is worst scaled, which
          shows up as the error falling for a few iterations and then climbing.
          Damping trades the exactness for a step every position tolerates.
          Has no effect on the per-view path, whose step is already per
          position, nor on 'epie' or 'adam'.
    """

    #: the line search can reduce a batch to one exact step, so it can
    #: drive a simultaneous update; see _update_views
    def _configure(self):
        """The model's configure, plus the constraint that belongs to the
        rule: the exact line search is a quartic in the step only while
        the detector field is linear in the object, which is order 1."""
        super()._configure()
        if self._M > 1 and self._step == "line_search":
            raise ValueError(
                "step 'line_search' is defined at order 1 only: beyond it the "
                "detector field is a degree-M polynomial in the step and the "
                "likelihood stops being a quartic. Use 'epie' or 'adam' at "
                "order %d." % self._M
            )
        logger.info("step %s" % self._step)

    STEPS = ("epie", "line_search", "adam")
    BATCHED_STEPS = ("adam", "line_search")

    @torch.no_grad()
    def _update_views(self, positions, do_probe):
        """A batch of positions updated SIMULTANEOUSLY, under the line
        search's shared step.

        The per-position projection proposals are formed in parallel and
        summed onto the object once, so a pixel several positions see is
        written a single time -- that sum is the search direction. The
        search then returns ONE exact step along it
        (step(shared=True) minimises the summed fidelity, the quartic
        coefficients being additive over positions), and that step is
        what makes the batch safe: a simultaneous update has no step
        size that is right a priori, and this one is measured rather
        than guessed.

        Only the line search gets here. A plain projection step over a
        batch would still need a step size pulled out of the air, which
        is the thing the batch guard exists to prevent."""
        if self._step != "line_search":
            raise ValueError(
                "a batched projection update needs step 'line_search', got %r"
                % self._step
            )
        positions = np.asarray(positions)
        patch, gauge = self._on_grid(self._patches_batch(positions))
        probe = self._probe_on_grid()
        measured = self.amp_dat[positions] ** 2
        mask = None if self._mask_model is None else self._mask_model[positions]

        # the same region the single-position sweep uses, so p.compile
        # covers this path too rather than silently leaving it eager
        pattern, updated, dP = self._core(patch, gauge, probe, measured, mask, do_probe)
        for k, pos in enumerate(positions.tolist()):
            self._accumulate_error(pos, pattern[k][None])

        # sum the proposals onto one object-sized canvas: separate adds,
        # because positions overlap wherever the scan does and a single
        # indexed assignment would keep only the last writer
        canvas = torch.zeros_like(self.ob_g)
        delta = self._crop((updated - patch)[:, 0])
        for k, pos in enumerate(positions.tolist()):
            canvas[self._window(pos)] += delta[k]

        # regularised BEFORE the search, not after: the line search returns
        # the exact minimiser along whatever direction it is handed, so
        # filtering afterwards would leave gamma exact for a direction that
        # is no longer the one being taken
        canvas = self._regularise(canvas)

        # read the COMBINED direction back at each position; outside the
        # frame a direction is zero, not the background the object pads with
        combined = torch.stack(
            [canvas[self._window(p)] for p in positions.tolist()]
        ).unsqueeze(1)
        if self._pad != 1:
            grid = combined.new_zeros(combined.shape[:3] + self._grid)
            grid[self._centre] = combined
            combined = grid

        weight = None if self.maskb is None else self.maskb[positions]
        search = FirstBornLineSearch(
            gauge, probe, measured,
            fidelity=str(self.p.fidelity).lower(), weight=weight,
            to_detector=self._to_detector,
        )
        # contract the exact step; 1.0 leaves it exact. See [damp]: this
        # matters only because the step below is SHARED over the batch.
        damp = float(self.p.damp)
        # the search works in dO, and the direction has to carry dO's OWN
        # rank: the object-mode axis _on_grid inserts. At one position a
        # rank-5 direction right-aligns onto exactly that layout, which is
        # why the single-position path can omit it; at a batch the same
        # tensor would put the batch on the object-mode axis instead.
        direction = (combined / gauge.a_slice).unsqueeze(1)
        gamma = damp * search.direction_object(direction).step(shared=True)
        search.advance(gamma, direction)
        self.ob_g += gamma.reshape(()) * canvas

        if dP is not None:
            dP_sum = dP.sum(dim=0, keepdim=True)
            gamma_p = damp * search.direction_probe(dP_sum).step(shared=True)
            self._write_probe(self._crop(gamma_p.reshape(()) * dP_sum[0]))

    @torch.no_grad()
    def _update_view(self, pos, do_probe):
        """One scan position, projection step. adam goes through
        _update_batch instead, at every batch size."""
        patch, gauge = self._on_grid(self._patches(pos))
        probe = self._probe_on_grid()
        measured = (self.amp_dat[pos] ** 2)[None]

        mask = None if self._mask_model is None else self._mask_model[pos]
        pattern, updated, dP = self._core(patch, gauge, probe, measured, mask, do_probe)
        self._accumulate_error(pos, pattern)
        if self._step == "line_search":
            updated, dP = self._searched(pos, patch, gauge, probe, updated, dP)
        self._write_patch(pos, self._crop((updated - patch)[0, 0]))
        if dP is not None:
            self._write_probe(self._crop(dP[0]))

    def _epie_core(self, patch, gauge, probe, measured, mask, do_probe):
        """Forward, projection and step, the region p.compile is given.
        Nothing here mutates ob_g or pr_g, which would rule out CUDA
        graphs.

        One region for both sweeps, so a batched update is compiled on
        the same terms as a single-position one. batch_size is fixed for
        the run, so `simultaneous` is a constant here and does not add a
        guard."""
        psi_det = self._to_detector(
            born_forward(gauge, probe, self._M, self._coeffs))
        pattern, correction = modulus_projection(psi_det, measured)
        if mask is not None:
            correction = correction * mask
        updated, dP = born_projection_step(
            patch, gauge, probe, self._M, self._from_detector(correction),
            beta_obj=float(self.p.alpha), beta_probe=float(self.p.beta),
            update_probe=do_probe, simultaneous=self._batch > 1,
        )
        return pattern, updated, dP

    def _searched(self, pos, patch, gauge, probe, updated, dP):
        """Replace the projection's step size by the exact minimiser along the
        same direction. The search rescales the whole direction, so alpha and
        beta play no part and the returned step may be negative."""
        weight = None if self.maskb is None else self.maskb[pos][None]
        search = FirstBornLineSearch(
            gauge, probe, (self.amp_dat[pos] ** 2)[None],
            fidelity=str(self.p.fidelity).lower(), weight=weight,
            # the crop and chirp the forward goes through, or the search
            # minimises on the propagation grid while being scored on the frame
            to_detector=self._to_detector,
        )
        direction = (updated - patch) / gauge.a_slice  # the search works in dO
        gamma = search.direction_object(direction).step()
        search.advance(gamma, direction)
        stepped = patch + gamma.view(-1, 1, 1, 1, 1) * (updated - patch)
        if dP is None:
            return stepped, None
        return stepped, search.direction_probe(dP).step().view(-1, 1, 1, 1) * dP

    def _adam_core(self, patch, gauge, probe, measured, weight):
        """The same region on the adam path. The coefficients were fitted
        once for the iteration; _batch_gradients put this batch's in
        _coeffs_now rather than refitting here."""
        if self._coeff_fit != "per_position":
            return born_gradients(
                gauge, probe, self._M, measured, weight=weight,
                to_detector=self._to_detector,
                from_detector=self._from_detector, coeffs=self._coeffs,
            )
        # the fused path: one recursion for the field and its own fit
        psi, coeffs = self._fused_forward(gauge, probe)
        self._coeffs_now = coeffs
        pattern, seed = amplitude_seed(
            self._to_detector(psi), measured, weight=weight)
        grad_O, grad_probe, _ = born_backward(
            gauge, probe, self._M, self._from_detector(seed), coeffs)
        return pattern, grad_O[:, 0], grad_probe.sum(dim=2).sum(dim=0)

    def _batch_gradients(self, positions):
        """The order-M adjoint over a batch. The gauge is per position,
        centre() reducing over the patch axes."""
        self._coeffs_now = self._batch_coeffs(positions)
        patch, gauge = self._on_grid(self._patches_batch(positions))
        probe = self._probe_on_grid()
        weight = None if self.maskb is None else self.maskb[positions]
        pattern, grad_O, grad_probe = self._core(
            patch, gauge, probe, self.amp_dat[positions] ** 2, weight
        )
        for k, pos in enumerate(positions.tolist()):
            self._accumulate_error(pos, pattern[k][None])
        return self._crop(grad_O), self._crop(grad_probe)


#: (a, b, c) of ptypy's generalised projection, as a function of the relaxation
FAMILY = {
    "dm": lambda r: (-r, 1.0, 1.0 + r),
    "raar": lambda r: (1.0 - 2.0 * r, r, 2.0),
}


@register()
class FirstBornProjectionalRecons(IntersliceBornModel):
    """
    Defaults:

    [name]
    default = FirstBornProjectionalRecons
    type = str
    help =

    [step]
    default = dm
    type = str
    help = Projection rule: 'dm' or 'raar'
    doc = Both are members of the generalised projection family with ptypy's own
          (a, b, c), so a run here is comparable with ptypy's projectional engines
          without a change of convention.

    [fix_probe_int]
    default = True
    type = bool
    help = Hold the probe's total intensity at its initial value
    doc = ON here, unlike the per-view engines. A projection rule has no step
          size, and only the Fourier auxiliary is tied to the data, so the exit
          stack's overall scale drifts and the overlap fit follows it. Left off,
          the aphid run put 9.9e13 photons in a probe the data gives 3.2e9,
          with the error still falling throughout. Turn off only to reproduce
          that.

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

    [fourier_power_bound]
    default = None
    type = float
    lowlim = 0.0
    help = pbound, the per-view bound on the mean squared amplitude deviation
    doc = None derives it per view from fourier_relax_factor, as ptypy's
          projectional engines do. Set 0 for the unrelaxed modulus projection,
          which takes the whole step however far the view is from the data.

    [fourier_relax_factor]
    default = 0.05
    type = float
    lowlim = 0.0
    help = Sets pbound per view when fourier_power_bound is None
    doc = pbound = 0.25 relax^2 pbound_stub, ptypy's own expression.

    [position_refinement_amplitude_px]
    default = 3.0
    type = float
    lowlim = 0.0
    help = Trial shift size in PIXELS, overriding position_refinement.amplitude
    doc = ptypy's amplitude and max_shift are metres and their defaults (1 um,
          2 um) are 60 and 120 pixels at the NanoMAX sampling, which scrambles
          a scan whose step is ~100 nm. These are in pixels because that is
          the unit the search actually moves in: the positions are integer
          index arrays here, so a trial shift is an integer add.

    [position_refinement_max_px]
    default = 10.0
    type = float
    lowlim = 0.0
    help = Largest total displacement from the original position, in pixels

    [inertia_mode]
    default = per_slice
    type = str
    help = How object_inertia is scaled: 'per_slice' or 'global'
    doc = 'global' is ptypy's own cfact, one absolute floor from the mean
          diffraction power. That assumes every object pixel is lit alike,
          which is true for one slice and false for a stack under a diverging
          probe: measured on NanoMAX the downstream slice is illuminated over
          7.0x the area of the upstream one at 7x lower peak, so one floor is
          negligible for the bright slice and dominant for the faint one.
          'per_slice' makes the inertia a fraction of each slice's OWN
          accumulated illumination, which is what calling it an inertia meant.

    [chunk_size]
    default = 32
    type = int
    lowlim = 1
    help = Scan positions pushed through the model at once
    doc = Memory only: a projection rule has no ordering between positions, so
          every position's Fourier step is independent of the rest and the
          result does not depend on this. One position at a time leaves the
          GPU launch-bound -- the transforms are small and the sweep is 670 of
          them -- so this is close to pure speed. Peak workspace scales with
          chunk_size * probe_modes * slices.

    """

    STEPS = ("dm", "raar")
    #: positions are chunked by [chunk_size], which is memory only -- a
    #: projection rule has no ordering between them. batch_size means
    #: nothing here, so it is refused rather than inherited as 'adam'.
    BATCHED_STEPS = ()
    MODEL = "inter-slice first Born, projection"

    def _configure(self):
        if int(self.p.order) != 1:
            logger.warning("the multi-probe form is first Born; order %d ignored"
                           % int(self.p.order))
        self.p.order = 1
        if str(self.p.coeff_fit or "none").lower() != "none":
            # The fit reweights the exit-block sum of born_forward. This
            # engine never calls it: its forward is the chord overlap set and
            # its readout the affine D[psi], neither of which has an order
            # sum to reweight. It is also order 1, where there is one
            # scattered order and a coefficient is a rescale.
            logger.warning(
                "coeff_fit %r ignored: the projection engine's readout is "
                "the chord form, which has no order sum to reweight"
                % self.p.coeff_fit)
            self.p.coeff_fit = "none"
        # The exit stack is the iterate here, and it is held relative to the
        # gauge: psi_j = (O_j / a_j - 1 + 1/N) P_j. A gauge taken over the
        # current patch moves with the object, so last sweep's stack means
        # something else this sweep and the iterate is quietly rescaled under
        # the algorithm. Measured on NanoMAX: the object runs away by
        # iteration 4 with 'mean' and is monotone with 'vacuum'. The PIE
        # engines rebuild their exit waves every step and so are free to
        # drift; a projection engine is not.
        if str(self.p.background) != "vacuum":
            logger.warning(
                "background %r drifts with the object, which a persistent "
                "exit stack cannot carry; using 'vacuum'" % self.p.background)
            self.p.background = "vacuum"
        super()._configure()
        self._abc = FAMILY[self._step](float(self.p.relax))
        logger.info("%s: (a, b, c) = (%.3g, %.3g, %.3g)" % ((self._step,) + self._abc))

    def _core_fn(self):
        return self.projection_update_chunk

    def engine_prepare(self):
        super().engine_prepare()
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
        # pbound per view, in the order _collect_views walked them
        explicit = self.p.fourier_power_bound
        relax = float(self.p.fourier_relax_factor)
        names = sorted(n for n, v in self.di.views.items() if v.active)
        bounds = np.array(
            [0.25 * relax**2 * self.di.views[n].storage.pbound_stub
             if explicit is None else float(explicit) for n in names],
            dtype=np.float64,
        )
        self._pbound = torch.as_tensor(
            bounds, dtype=torch.float32, device=self._device)
        self._chunk = max(1, int(self.p.chunk_size))
        self._pos_shift = np.zeros((self.n_pos, 2), dtype=np.int64)
        self._slice_probes = None
        self._num_acc = torch.zeros_like(self.ob_g)
        self._den_acc = torch.zeros_like(self.ob_g.real)
        self._acc_valid = False
        self._den_valid = False
        logger.info("exit-wave stack: %s, %.1f MiB; mean power %.4g; "
                    "pbound %.4g to %.4g"
                    % (tuple(self._exits.shape),
                       self._exits.numel() * self._exits.element_size() / 2**20,
                       self._mean_power, bounds.min(), bounds.max()))
        logger.info("sweeping %d positions in chunks of %d"
                    % (self.n_pos, self._chunk))

    def projection_update_chunk(self, patch, gauge, probe, measured, exits,
                                pbound, mask, probes):
        """One chunk's exit-wave update, the region p.compile is given.

        ptychomodels' generalised step, not a reimplementation of it:
        that one forms the overlap set, the auxiliary and the readout
        once each and takes BOTH the error and the correction from the
        single readout. Computing the current stack's pattern
        separately, as this did, doubled the transforms per chunk --
        the readout is the expensive part -- for an error that ptypy's
        own projectional engines do not report anyway. They report the
        auxiliary's, which is what comes back here.
        """
        return generalized_step(
            gauge, probe, exits, measured, *self._abc,
            to_detector=self._to_detector, from_detector=self._from_detector,
            mask=mask, power_bound=pbound,
            probes=probes,
        )

    @torch.no_grad()
    def engine_iterate(self, num=1):
        """Fourier -> overlap -> position update, the phase order of
        ptypy's projectional engines, so a run here lines up against them
        phase by phase."""
        err = None
        for _ in range(num):
            do_probe = self.curiter >= self.p.probe_update_start
            self._err = torch.zeros(3, dtype=self._acc_dtype, device=self._device)
            self._zero_accumulators()
            for start in range(0, self.n_pos, self._chunk):
                self.fourier_update_chunk(start)
            self._acc_valid = True
            self._den_valid = True
            self.overlap_update(do_probe)
            self.position_update()
            err = (self._err / float(self.n_pos)).cpu().numpy()
            self._err_history.append(err.copy())
            self.curiter += 1
            # this sweep replaces the base's, so the base's plot hook has
            # to be repeated here or plot_interval is silently ignored
            if self._plot_int and self.curiter % self._plot_int == 0:
                self._plot_progress()
        return {"all": err}

    def _accumulate_error(self, idx, pattern):
        """The parent's error, over a CHUNK: it reads pattern[0] and would
        otherwise score one position of each chunk and drop the rest. Still
        a sum of per-position masked means, so the total is unchanged and
        the history stays comparable with the other engines."""
        amp_dat = self.amp_dat[idx]
        I_dat = amp_dat**2
        if self.maskb is None:
            weight = torch.ones_like(I_dat)
            norm = float(I_dat.shape[-1] * I_dat.shape[-2])
        else:
            weight = self.maskb[idx]
            norm = weight.sum(dim=(-2, -1)).clamp_min(1)
        model = pattern
        amp = (weight * (model.clamp_min(0).sqrt() - amp_dat) ** 2).sum(dim=(-2, -1))
        poisson = (weight * (model - I_dat) ** 2 / (I_dat + 1.0)).sum(dim=(-2, -1))
        self._err += torch.stack(
            [(amp / norm).sum(), (poisson / norm).sum(), model.new_zeros(())]
        ).to(self._acc_dtype)

    def _probes(self, gauge, probe):
        """P_j for the current probe, built once and held until it moves.

        The slice probes depend on the probe and the propagators only:
        gauge.H broadcasts over the batch, so every chunk and every
        accumulation pass was rebuilding the same tensor. Cached here
        and dropped by _drop_probes whenever the probe is refitted.
        """
        if self._slice_probes is None:
            with torch.no_grad():
                self._slice_probes = slice_probes(gauge, probe).clone()
        return self._slice_probes

    def _drop_probes(self):
        self._slice_probes = None

    def _chunk_at(self, start):
        """(positions, slice) for the chunk starting here: _patches_batch
        walks positions one by one, the tensors index as a view."""
        stop = min(start + self._chunk, self.n_pos)
        return range(start, stop), slice(start, stop)

    def fourier_update_chunk(self, start):
        """One chunk of positions through the Fourier step, together."""
        positions, idx = self._chunk_at(start)
        patch, gauge = self._on_grid(self._patches_batch(positions))
        probe = self._probe_on_grid()
        if not self._seeded:
            self._exits[idx] = overlap_set(gauge, probe, self._probes(gauge, probe))
        mask = None if self._mask_model is None else self._mask_model[idx]
        # built OUTSIDE the compiled region: a tensor produced inside a CUDA
        # graph is the graph's buffer, and holding one across calls reads
        # memory the next capture has overwritten
        pattern, stack = self._core(
            patch, gauge, probe, self.amp_dat[idx] ** 2, self._exits[idx],
            self._pbound[idx], mask, self._probes(gauge, probe),
        )
        self._accumulate_error(idx, pattern)
        self._exits[idx] = stack
        # the overlap numerator, from the chunk that is already in hand: the
        # object fit needs exactly these patches and these slice probes, and
        # gathering them again in the overlap phase is a second pass over
        # every position for nothing. Valid until the probe moves.
        self._accumulate_overlap(start, gauge, probe, stack)

    def overlap_update(self, do_probe):
        """Alternate the two fits until the probe stops moving, as ptypy's
        projectional engines do. With the probe held the object fit is the
        exact least squares, so one pass is the whole of it."""
        if not do_probe:
            self._overlap_sweep(False)
            return
        first = None
        for k in range(int(self.p.overlap_max_iterations)):
            before = self.pr_g
            self._overlap_sweep(True)
            change = float((self.pr_g - before).abs().square().sum()
                           / self.pr_g.abs().square().sum().clamp_min(1e-30))
            first = change if first is None else first
            if k and change < float(self.p.overlap_converge_factor) * first:
                break

    def _patches_batch(self, positions, dy=0, dx=0):
        """The parent's batched gather, optionally read dy/dx pixels off.

        The trial shift is an integer add on the window origin, clamped
        so a window cannot leave the canvas; nothing is interpolated,
        which is what makes a whole chunk of trials cost one gather.
        """
        if not (dy or dx):
            return super()._patches_batch(positions)
        windows = []
        for pos in positions:
            r, c = self.origins[pos]
            r = int(np.clip(r + dy, 0, self.ony - self.fny))
            c = int(np.clip(c + dx, 0, self.onx - self.fnx))
            windows.append(self.ob_g[:, r:r + self.fny, c:c + self.fnx])
        return torch.stack(windows).unsqueeze(1)

    def _trial_error(self, positions, dy, dx):
        """Masked-mean amplitude error per view for the MODEL image at a
        trial shift. The model image and not the stored stack: a shift
        moves where the object is read, and the stack is the iterate
        rather than the fit."""
        patch, gauge = self._on_grid(self._patches_batch(positions, dy, dx))
        probe = self._probe_on_grid()
        pattern = intensity(self._to_detector(
            readout(overlap_set(gauge, probe), gauge, probe)))
        idx = slice(positions[0], positions[-1] + 1)
        fdev = pattern.clamp_min(0).sqrt() - self.amp_dat[idx]
        if self.maskb is None:
            return fdev.square().mean(dim=(-2, -1))
        w = self.maskb[idx]
        return (w * fdev.square()).sum(dim=(-2, -1)) / w.sum(
            dim=(-2, -1)).clamp_min(1)

    def position_update(self):
        """Annealing refinement, evaluated on the GPU in chunks.

        ptypy's own position_update walks every view in Python and runs
        1 + nshifts forward models per view through the pods on the CPU.
        Measured on this scan that is 3350 transforms an iteration, 33 s
        against 2.4 s for everything else. The algorithm is unchanged --
        random shifts in the four quadrants, keep one that lowers the
        Fourier error, amplitude decaying towards the stop -- but the
        positions here are integer index arrays, so a trial shift is an
        integer add and a whole chunk is tried at once.

        Shifts are whole pixels where ptypy's are continuous, so this is
        the coarser search and it stops helping once the residual error
        is sub-pixel.
        """
        if not self.do_position_refinement:
            return
        pr = self.p.position_refinement
        start, stop = pr.start or 0, pr.stop or self.p.numiter
        if not (stop > self.curiter >= start) or self.curiter % pr.interval:
            return
        reach = max(1, int(round(float(self.p.position_refinement_amplitude_px)
                                 * (max(0.0, (stop - self.curiter)
                                        / max(1, stop - start))
                                    if pr.amplitude_decay else 1.0))))
        cap = max(1, int(round(float(self.p.position_refinement_max_px))))

        moved = 0
        for chunk_start in range(0, self.n_pos, self._chunk):
            positions, _ = self._chunk_at(chunk_start)
            positions = list(positions)
            best = self._trial_error(positions, 0, 0)
            pick = np.zeros((len(positions), 2), dtype=np.int64)
            for i in range(int(pr.nshifts)):
                a, b = np.random.randint(1, reach + 1, 2)
                dy, dx = int((-1) ** i * a), int((-1) ** (i // 2) * b)
                total = self._pos_shift[positions] + np.array([dy, dx])
                if np.abs(total).max() > cap:
                    continue
                err = self._trial_error(positions, dy, dx)
                take = (err < best).cpu().numpy()
                best = torch.where(err < best, err, best)
                pick[take] = (dy, dx)
            self.origins[positions] += pick
            self._pos_shift[positions] += pick
            moved += int((pick != 0).any(axis=1).sum())
        if moved:
            # the stack was built at the old positions; the overlap fit
            # reads the object at the new ones, so the accumulators are stale
            self._acc_valid = False
            self._den_valid = False
        logger.info("positions: %d of %d moved, reach %d px, cap %d px"
                    % (moved, self.n_pos, reach, cap))

    def _sync_positions(self):
        """Carry the integer shifts onto ptypy's views, so what the host
        saves is what the engine actually used."""
        psize = np.asarray(self._obs.psize)
        names = sorted(n for n, v in self.di.views.items() if v.active)
        for k, name in enumerate(names):
            if not self._pos_shift[k].any():
                continue
            ob_view = self.di.views[name].pod.ob_view
            ob_view.coord = ob_view.coord + self._pos_shift[k] * psize
            ob_view.storage.update_views(ob_view)

    def _accumulate_overlap(self, start, gauge, probe, exits):
        """Add one chunk's object normals onto the canvas buffers."""
        N = int(self.p.number_of_slices)
        P_j = self._probes(gauge, probe)
        scaled = P_j / gauge.a_slice.unsqueeze(1)
        # shifted: psi_j = (O_j / a_j - 1 + 1/N) P_j
        # chord:   psi_j = (O_j / a_j - 1)       P_j
        # either way this recovers O_j (P_j / a_j)
        # psi_j = (O_j / a_j - 1) P_j, so this recovers O_j (P_j / a_j)
        back = 1.0
        carried = exits + back * P_j
        num_b = self._crop((scaled.conj() * carried).sum(dim=(1, 2)))
        den_b = self._crop(scaled.abs().square().sum(dim=(1, 2)))
        # the canvas add stays per position: windows overlap wherever the
        # scan does, and one indexed assignment would not accumulate there
        for k, pos in enumerate(range(start, start + num_b.shape[0])):
            win = self._window(pos)
            self._num_acc[win] += num_b[k]
            if not self._den_valid:
                self._den_acc[win] += den_b[k]

    def _zero_accumulators(self):
        self._num_acc.zero_()
        if not self._den_valid:
            self._den_acc.zero_()

    def _overlap_sweep(self, do_probe):
        """Refit the slices and the probe against every position at once.

        The slices are solved for in the plain transmission O and not in the
        gauge's perturbation: the background a_j is taken over each position's
        own window, so two positions sharing a canvas pixel do not share an
        a_j and their perturbations are not the same quantity. Dividing the
        slice probe by a_j puts both on the canvas's own scale, after which
        the accumulation is the ordinary one.
        """
        # ptypy's cfact fill: the buffers start at the current estimate
        # weighted by the inertia, so an unlit pixel keeps the value it had
        # rather than dividing by nothing
        if not self._acc_valid:
            self._zero_accumulators()
            self._reaccumulate()
        inertia = float(self.p.object_inertia)
        if str(self.p.inertia_mode) == "global":
            cfact_o = inertia * self._mean_power
        else:
            # a fraction of each slice's own illumination, so a slice spread
            # thin by the probe's divergence is damped like the bright one
            lit = self._den_acc.mean(dim=(-2, -1), keepdim=True).clamp_min(
                torch.finfo(self._den_acc.dtype).tiny)
            cfact_o = inertia * lit
        numerator = cfact_o * self.ob_g + self._num_acc
        denominator = self._den_acc + cfact_o

        probe = self._probe_on_grid()
        p_num = p_den = None
        if do_probe:
            cfact_p = float(self.p.probe_inertia) * self.n_pos / self.Mp
            p_num = cfact_p * probe.unsqueeze(2)
            p_den = torch.full_like(p_num.real, cfact_p)

        if do_probe:
            for start in range(0, self.n_pos, self._chunk):
                positions, idx = self._chunk_at(start)
                _, gauge = self._on_grid(self._patches_batch(positions))
                exits = self._exits[idx]
                num, den = probe_normals_entrance(exits, gauge, probe)
                # the probe is shared between positions, so a chunk's
                # normals are summed over its batch before accumulating
                p_num = p_num + num.sum(dim=0, keepdim=True)
                p_den = p_den + den.sum(dim=0, keepdim=True)

        self.ob_g = numerator / denominator
        if do_probe:
            solved = probe_from_entrance_normals(p_num, p_den)
            self.pr_g = self._crop(solved[0])
            if self._support is not None:
                self.pr_g = self.pr_g * self._support
            if bool(self.p.fix_probe_int):
                # The per-view path applies this in _write_probe, which this
                # engine never reaches: it SOLVES the probe rather than
                # stepping it, so the constraint was silently skipped here.
                #
                # It is not cosmetic for a projection rule. The exit stack is
                # the iterate and only the Fourier AUXILIARY is held to the
                # data, so the stack's overall scale is free to drift; the
                # overlap fit then returns whatever probe that drift implies,
                # and the next sweep's exits are built from it. Measured on
                # the aphid: the probe reached 9.9e13 photons against 3.2e9
                # in the data, a factor of 3e4, while the reported error kept
                # falling because probe x object still matched the auxiliary.
                # Pinning the probe's power breaks the loop at the only place
                # the two halves are tied to a physical quantity.
                self.pr_g = self.pr_g * (
                    self._probe_power
                    / self.pr_g.abs().square().sum().clamp_min(1e-30)
                ).sqrt()
            delta = probe - self._probe_on_grid()
            if float(delta.abs().max()) > 0:
                for start in range(0, self.n_pos, self._chunk):
                    positions, idx = self._chunk_at(start)
                    _, g = self._on_grid(self._patches_batch(positions))
                    self._exits[idx] = compensate_probe_change(
                        self._exits[idx], g, delta)
            # the slice probes, and so both accumulators, are stale now
            self._drop_probes()
            self._acc_valid = False
            self._den_valid = False
        self._seeded = True

    def _reaccumulate(self):
        """Rebuild the object normals when the probe has moved under them,
        which is the only thing that stales the fused pass."""
        probe = self._probe_on_grid()
        for start in range(0, self.n_pos, self._chunk):
            positions, idx = self._chunk_at(start)
            _, gauge = self._on_grid(self._patches_batch(positions))
            self._accumulate_overlap(start, gauge, probe, self._exits[idx])
        self._acc_valid = True
        self._den_valid = True

    def engine_finalize(self):
        """Carry the refined positions onto the host's views before the
        parent writes anything out: without this the engine reconstructs
        at positions the saved file knows nothing about."""
        if self.do_position_refinement:
            self._sync_positions()
        return super().engine_finalize()

    def _result_info(self, info):
        super()._result_info(info)
        info.relax = float(self.p.relax)
        info.abc = np.asarray(self._abc, dtype=float)


@register()
class FirstBornLineSearchRecons(IntersliceBornGradientSweep):
    """First Born with the exact line search, and nothing to tune.

    The sweep carries three rules at any order; this fixes the pair
    that belong together. The line search is defined at
    order 1 ALONE -- there the detector field is affine in the step, so
    the intensity is quadratic in it, the Gaussian likelihood is a
    quartic, and its minimiser is a root of the derivative cubic, found
    with one extra forward evaluation and no step-size parameter. At
    order M the field is a degree-M polynomial and that collapses. So
    "first Born" and "line search" are not two independent choices, and
    pinning both is what this engine is for.

    [damp] still applies: under a SHARED step over a batch one gamma
    serves every position, and the exact minimiser of the summed
    fidelity can overshoot the worst-scaled of them.

    Defaults:

    [name]
    default = FirstBornLineSearchRecons
    type = str
    help =

    [order]
    default = 1
    type = int
    lowlim = 1
    uplim = 1
    help = Fixed at 1; the line search exists only at first Born
    doc = Declared rather than coerced, so a parameter file asking for a
          higher order fails instead of silently reconstructing with a step
          rule that does not apply. Use IntersliceBornAdamRecons or raise
          the order on a rule that allows it.
    """

    STEPS = ("line_search",)
    BATCHED_STEPS = ("line_search",)
    MODEL = "inter-slice first Born, line search"


@register()
class FirstBornPIERecons(IntersliceBornGradientSweep):
    """First Born with the per-view ePIE step.

    The preconditioned projection step, one position at a time: the
    Gauss-Seidel sweep, where each position reads the object the
    previous one has just written. Unlike the line search it carries a
    step size -- alpha for the object, beta for the probe -- and unlike
    the projection engines it holds no exit stack, so it is the cheapest
    of the three in memory.

    Pinned to order 1 for the name: the series costs a sequential pass
    per order, and ePIE is where the first-Born model is usually
    compared against ePIE on a thin sample.

    Defaults:

    [name]
    default = FirstBornPIERecons
    type = str
    help =

    [order]
    default = 1
    type = int
    lowlim = 1
    uplim = 1
    help = Fixed at 1; the ePIE comparison is a first-Born one
    """

    STEPS = ("epie",)
    #: ePIE is Gauss-Seidel -- each position reads what the last one wrote --
    #: so it cannot be batched. Emptied rather than inherited, or the
    #: batch_size error would offer the parent's rules, which this engine
    #: does not have.
    BATCHED_STEPS = ()
    MODEL = "inter-slice first Born, ePIE"


@register()
class IntersliceBornAdamRecons(IntersliceBornGradientSweep):
    """Adam on the analytic gradient, over a batch, at any order.

    The one gradient rule here that is not tied to first Born. ePIE and
    the line search both step the order-1 structure -- the line search
    needs the field affine in the step, ePIE is the thin-sample
    projection generalised -- whereas Adam only needs a gradient, and
    born_gradients supplies one at every order. So this is the rule for
    order > 1, where the series is a genuine M-term truncation rather
    than the first Born model.

    Adam's per-parameter step is scale-free, which matters here: a
    uniform factor on the gradient is invisible to it, so the slice
    preconditioners and the gauge's common scale drop out, and what
    survives is the RELATIVE weighting between slices.

    The gradients are written into .grad analytically and the sweep
    runs under no_grad, so no tape is built over the batch.

    Defaults:

    [name]
    default = IntersliceBornAdamRecons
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
    MODEL = "inter-slice Born, adam"


@register()
class IntersliceBornPreconditionedRecons(IntersliceBornGradientSweep):
    """Gradient descent preconditioned by the illumination, as an
    alternative to Adam.

    WHAT IS WRONG WITH THE ALTERNATIVES. Adam normalises each parameter
    by its own gradient history, which is scale-free and therefore
    blind to the one thing a depth stack most needs: the slices are not
    equally lit. Measured on NanoMAX the downstream slice is
    illuminated over 7.0x the area of the upstream one at 7x lower
    peak, so a single learning rate is simultaneously too large for the
    bright slice and too small for the faint one, and Adam cannot see
    the difference because it rescales both to the same step. ePIE's
    step has the right shape -- divide by the illumination -- but it is
    Gauss-Seidel and cannot be batched.

    THIS IS ePIE'S DENOMINATOR ON A BATCHED GRADIENT. born_backward
    already returns the total incident field on every slice, which is
    exactly the quantity ePIE divides by, so the step costs nothing
    beyond what the adjoint has computed. Per slice,

        O_j <- O_j - alpha grad_j / (max_frame |illum_j|^2 + eps)

    which is scale-correct in depth and has one knob rather than
    Adam's three.

    A PER-ORDER PRECONDITIONER IS NOT INCLUDED, deliberately. Scaling
    the m-th Born order by a constant is absorbed exactly by the
    coefficient fit -- verified: the fitted c_m come back divided by
    the same factor, the residual is identical to twelve decimals and
    the model to 5e-12 -- and gram_solve already equilibrates the Gram
    by its own column norms. A per-(order, slice) weighting would NOT
    be absorbed, but that is a richer model with M x Nz coefficients
    rather than a preconditioner, and belongs in the fit.

    Defaults:

    [name]
    default = IntersliceBornPreconditionedRecons
    type = str
    help =

    [batch_size]
    default = 8
    type = int
    lowlim = 1
    help = Scan positions per update

    [alpha]
    default = 0.3
    type = float
    lowlim = 0.0
    help = Object step, AFTER the illumination division
    doc = The division makes this dimensionless and O(1), like ePIE's alpha
          and unlike a learning rate: 1.0 is the full Gauss-Newton step for a
          slice the probe fully covers.

    [beta]
    default = 0.3
    type = float
    lowlim = 0.0
    help = Probe step, after the same division by the object's illumination

    [precond_floor]
    default = 1e-2
    type = float
    lowlim = 0.0
    help = Floor on the illumination denominator, as a fraction of its max
    doc = The denominator is near zero wherever a slice is barely lit, and
          dividing there amplifies noise without bound. ptypy's projectional
          engines call the same quantity an inertia; this is the fraction of
          the brightest illumination that the faintest is treated as having.

    [precond_blend]
    default = 0.1
    type = float
    lowlim = 0.0
    uplim = 1.0
    help = rPIE blend between the local denominator and the slice maximum
    doc = den = (1 - b) |illum(r)|^2 + b max|illum|^2, Maiden's rPIE
          denominator. THE TWO ENDS BOTH FAIL and in opposite ways, which is
          what this interpolates between. b = 0 is the local Gauss-Newton
          diagonal, which is near zero wherever the probe is faint and
          amplifies noise without bound there. b = 1 is one scalar per slice,
          measured on the aphid to reconstruct only the brightest central
          patch while the error falls monotonically, because the gradient is
          itself proportional to the illumination and dividing by the global
          maximum leaves a dim pixel with a vanishing step. An intermediate b
          steps a dim pixel at a rate the data there can support without
          dividing by its own noise.

    [hutchinson_decay]
    default = 0.7
    type = float
    lowlim = 0.0
    uplim = 1.0
    help = Running-average weight on the previous Hutchinson estimate
    doc = diag(A) = E_z[conj(z) A z] for Rademacher z needs only one probe
          per refresh -- measured, a single probe recovers a tenfold better
          diagonal than the illumination and sixteen probes add 20% on top,
          because J^H J is strongly diagonally dominant and the estimator's
          variance is small. Averaging across refreshes damps what variance
          there is for free, and the object moves slowly enough for a stale
          contribution to stay useful.

    [hutchinson_interval]
    default = 0
    type = int
    lowlim = 0
    help = Batches between Hutchinson refreshes; 0 means once per iteration
    doc = THE ESTIMATE IS NOT PER BATCH. Refreshing it every batch costs an
          extra jvp and adjoint on every update -- 32 of them per iteration
          at 64 frames and batch 2, which more than doubles the iteration
          and oversamples an estimator whose variance is already small. The
          running average exists precisely because the object moves slowly
          between refreshes, so the default refreshes once per sweep and the
          overhead is a few percent.

    [precond_mode]
    default = rpie
    type = str
    help = 'rpie', 'hutchinson', 'pixel', 'slice_max' or 'slice_norm'
    doc = 'hutchinson' is the stochastic estimate of the TRUE Gauss-Newton
          diagonal, rather than the |illumination|^2 that equals it only at
          order 1. Measured departure of |illumination|^2 from the true
          diagonal: nil at M = 1, 8% at M = 2 with |dO| = 0.1, and 43% at
          |dO| = 0.6; one Hutchinson probe cuts each by about ten. It costs
          one extra jvp and adjoint per refresh and is blended and floored
          exactly like 'rpie', the near-zero problem being orthogonal to
          which diagonal is used.
          .
          'rpie' blends the local denominator towards the slice maximum by
          [precond_blend]; it is the recommended one and the two modes below
          are its endpoints, kept so the endpoints' failures are reproducible.
          .
          'pixel' is the diagonal of the Gauss-Newton Hessian -- the batch's
          accumulated |illumination|^2 at EVERY canvas pixel -- which is what
          ePIE and ptypy's overlap fit both divide by. It is the only one of
          these that rescales a dim pixel relative to a bright one.
          .
          'slice_max' divides a whole slice by its brightest pixel, one
          scalar per depth. MEASURED TO FAIL on the aphid: the gradient is
          itself proportional to the local illumination, so dividing by the
          global maximum leaves a weakly lit pixel with a vanishing step and
          the reconstruction appears only in the brightest central patch
          while the error falls monotonically throughout. Kept because it is
          the obvious thing to try and the failure is worth being able to
          reproduce.
          .
          'slice_norm' is the layer-wise rule: each slice is stepped by
          alpha |O_j| / |grad_j|, so the RELATIVE change per depth is fixed
          and no illumination is needed. It is scale-correct in depth like
          'pixel' but blind within a slice, so it is the control that says
          whether depth scaling or transverse scaling is what mattered.
    """

    STEPS = ("precond",)
    BATCHED_STEPS = ("precond",)
    GRADIENT_STEPS = ("precond",)

    def engine_prepare(self):
        out = super().engine_prepare()
        self._hutch = None
        self._hutch_calls = 0
        self._hutch_rng = torch.Generator(device=self._device)
        self._hutch_rng.manual_seed(int(self.p.seed) + 17)
        return out
    MODEL = "inter-slice Born, illumination-preconditioned gradient"


    def _gauss_newton_product(self, gauge, probe, coeffs, positions, p_canvas):
        """J^H J p for the batch, in stored-object coordinates on the canvas.

        Forward-mode for J and the hand-written adjoint for J^H: the jvp
        builds no tape, so the pair costs about two forward sweeps rather
        than holding one.
        """
        patches = torch.stack(
            [p_canvas[self._window(pos)] for pos in positions]).unsqueeze(1)
        if self._pad != 1:
            grid = patches.new_zeros(patches.shape[:3] + self._grid)
            grid[self._centre] = patches
            patches = grid
        # the model is parametrised by the perturbation; the gauge is frozen
        # through the solve, so the change of variables is a division. The
        # unsqueeze is the object-mode axis _on_grid inserts into dO, as in
        # the line search's direction.
        direction = (patches / gauge.a_slice).unsqueeze(1)

        def forward(dO):
            return self._to_detector(
                born_forward(gauge._replace(dO=dO), probe, self._M, coeffs))

        _, Jp = torch.func.jvp(forward, (gauge.dO,), (direction,))
        JtJp, _, _ = born_backward(
            gauge, probe, self._M, self._from_detector(2.0 * Jp), coeffs)
        out = torch.zeros_like(p_canvas)
        for k, pos in enumerate(positions):
            out[self._window(pos)] += self._crop(JtJp[k, 0])
        return out

    @torch.no_grad()
    def _hutchinson_ratio(self, positions, den_illum):
        """Running Rademacher correction to the illumination denominator.

        A RATIO, not the diagonal itself, and that distinction is the
        whole of the bookkeeping. One refresh probes a single batch, so
        the raw sample is non-zero only inside that batch's windows; a
        running average of it decays the rest of the canvas towards
        zero and the denominator there collapses onto the floor, which
        measured WORSE than the illumination it replaced -- the error
        stalled at 371 where the plain rPIE diagonal reached 199.

        Held as sample / |illumination|^2 instead, the untouched canvas
        keeps the illumination denominator exactly (ratio 1) and the
        probed windows carry the Lambda^H Lambda factor the derivation
        says is missing at M > 1. The ratio is also O(1) and bounded,
        where the diagonal spans the illumination's whole dynamic range.
        """
        every = int(self.p.hutchinson_interval)
        if every <= 0:
            every = max(1, int(np.ceil(self.n_pos / self._batch)))
        self._hutch_calls += 1
        if self._hutch is None:
            self._hutch = torch.ones_like(den_illum)
        if (self._hutch_calls - 1) % every:
            return self._hutch

        patch, gauge = self._on_grid(self._patches_batch(positions))
        probe = self._probe_on_grid()
        coeffs = self._batch_coeffs(positions)
        z = torch.where(
            torch.rand(self.ob_g.shape, device=self.ob_g.device,
                       generator=self._hutch_rng) < 0.5,
            -torch.ones_like(self.ob_g), torch.ones_like(self.ob_g))
        Az = self._gauss_newton_product(gauge, probe, coeffs, positions, z)
        # A is positive semidefinite, so a negative sample is estimator
        # noise rather than curvature
        sample = (z.conj() * Az).real.clamp_min(0.0)

        support = torch.zeros_like(den_illum, dtype=torch.bool)
        for pos in positions:
            support[self._window(pos)] = True
        floor = 1e-6 * den_illum.amax().clamp_min(
            torch.finfo(den_illum.dtype).tiny)
        ratio = (sample / den_illum.clamp_min(floor)).clamp(0.05, 20.0)
        decay = float(self.p.hutchinson_decay)
        self._hutch = torch.where(
            support, decay * self._hutch + (1.0 - decay) * ratio, self._hutch)
        return self._hutch


    def _core_fn(self):
        return self._precond_core

    def _precond_core(self, patch, gauge, probe, measured, weight):
        """Like the adam core, but keeping the illumination the adjoint
        already builds instead of throwing it away."""
        if self._coeff_fit == "per_position":
            psi, coeffs = self._fused_forward(gauge, probe)
        else:
            coeffs = self._coeffs
            psi = born_forward(gauge, probe, self._M, coeffs)
        self._coeffs_now = coeffs
        psi_det = self._to_detector(psi)
        pattern, seed = amplitude_seed(psi_det, measured, weight=weight)
        grad_O, grad_probe, illum = born_backward(
            gauge, probe, self._M, self._from_detector(seed), coeffs)
        return pattern, grad_O[:, 0], grad_probe.sum(dim=2).sum(dim=0), illum

    def _batch_gradients(self, positions):
        self._coeffs_now = self._batch_coeffs(positions)
        patch, gauge = self._on_grid(self._patches_batch(positions))
        probe = self._probe_on_grid()
        weight = None if self.maskb is None else self.maskb[positions]
        pattern, grad_O, grad_probe, illum = self._core(
            patch, gauge, probe, self.amp_dat[positions] ** 2, weight)
        for k, pos in enumerate(positions.tolist()):
            self._accumulate_error(pos, pattern[k][None])
        # illum is (B, pmode, omode, nz, Ny, Nx); grad_O has already dropped
        # the object-mode axis, so the power must too or the division
        # broadcasts it back in
        self._power = self._crop(illum.abs().square().sum(dim=1)[:, 0])
        return self._crop(grad_O), self._crop(grad_probe)

    @torch.no_grad()
    def _update_batch(self, positions, do_probe):
        """Accumulate the batch's gradient AND its denominator on the
        canvas, then divide once and step.

        The order matters. Dividing each position's gradient by its own
        denominator and adding the quotients is not the same as adding
        both and dividing at the end, and only the second is the batch's
        normal equations: a pixel two positions see should be stepped by
        their summed gradient over their summed illumination, not by the
        sum of two separately normalised steps.
        """
        positions = np.asarray(positions)
        grad_O, grad_probe = self._batch_gradients(positions)
        alpha, mode = float(self.p.alpha), str(self.p.precond_mode)
        tiny = torch.finfo(self.ob_g.real.dtype).tiny

        if mode in ("pixel", "rpie", "hutchinson"):
            num = torch.zeros_like(self.ob_g)
            den = torch.zeros(self.ob_g.shape, dtype=self._power.dtype,
                              device=self._power.device)
            for k, pos in enumerate(positions):
                window = self._window(pos)
                num[window] += grad_O[k]
                den[window] += self._power[k]
            if mode == "hutchinson":
                den = den * self._hutchinson_ratio(positions, den)
            # per slice and relative to that slice's own brightest pixel, so
            # a faint slice is not held to a bright one's scale -- ptypy's
            # 'per_slice' inertia, same reason
            peak = den.amax(dim=(-2, -1), keepdim=True).clamp_min(tiny)
            if mode in ("rpie", "hutchinson"):
                b = float(self.p.precond_blend)
                den = (1.0 - b) * den + b * peak
            den = den.clamp_min(float(self.p.precond_floor) * peak)
            self.ob_g -= alpha * self._regularise(num / den)
        elif mode == "slice_norm":
            num = torch.zeros_like(self.ob_g)
            for k, pos in enumerate(positions):
                num[self._window(pos)] += grad_O[k]
            scale = (self.ob_g.abs().square().sum(dim=(-2, -1), keepdim=True).sqrt()
                     / num.abs().square().sum(dim=(-2, -1), keepdim=True)
                     .sqrt().clamp_min(tiny))
            self.ob_g -= alpha * self._regularise(scale * num)
        else:  # slice_max, kept to reproduce the failure
            per_slice = self._power.amax(dim=(-2, -1), keepdim=True)
            floor = float(self.p.precond_floor) * per_slice.amax(
                dim=-3, keepdim=True).clamp_min(tiny)
            step = grad_O / per_slice.clamp_min(floor)
            for k, pos in enumerate(positions):
                self.ob_g[self._window(pos)] -= alpha * self._regularise(step[k])

        if do_probe:
            self._write_probe(-float(self.p.beta) * grad_probe)


@register()
class IntersliceBornNewtonCGRecons(IntersliceBornPreconditionedRecons):
    """Inexact Newton: a few CG steps on the batch's Gauss-Newton system.

    WHY, MEASURED. A diagonal preconditioner keeps only the l = j block
    of J^H J, and the blocks it drops are most of the operator: 77% of
    it at 2 slices, 87% at 4 and 93% at 8, growing with depth because
    what it drops IS the depth coupling. Refining the diagonal cannot
    reach that -- a Hutchinson estimate improves the diagonal tenfold
    and still leaves the same floor. CG needs only J^H J v, which is one
    forward-mode jvp and one adjoint, and so uses the off-diagonal
    blocks without ever forming or inverting them.

    EARLY TERMINATION IS THE REGULARISER. The depth Gram is numerically
    rank deficient -- about 29 channels of 44 on the aphid, 1 of 2 on
    the Diamond geometry -- and inverting it outright is what made the
    depth-coupled preconditioner amplify data-null channels. Krylov
    semi-convergence explores the dominant eigendirections first, so
    stopping after [cg_iterations] steps is a rank-truncated solve that
    never reaches the null ones. No explicit truncation, and no need to
    assume the illumination is slowly varying, which an analytic
    depth-block inverse would need.

    RE-LINEARISED EVERY BATCH, which is not optional at M > 1: the
    Jacobian is constant at order 1 and moves at ~1.3 per unit object
    change beyond it, so curvature computed once goes stale. Order 1 is
    the case where this engine is least likely to pay, the model being
    affine there and the exact line search already available.

    Defaults:

    [name]
    default = IntersliceBornNewtonCGRecons
    type = str
    help =

    [cg_iterations]
    default = 4
    type = int
    lowlim = 1
    help = CG steps per batch; each costs one jvp and one adjoint
    doc = Both the solve accuracy and the amount of regularisation. More
          steps fit the batch's Newton system better AND reach further into
          the poorly determined depth directions, so this trades the two
          against each other and is not a convergence tolerance to be
          tightened freely.

    [cg_tol]
    default = 0.1
    type = float
    lowlim = 0.0
    help = Relative residual at which CG stops early
    doc = Loose on purpose. A Newton step solved to high accuracy on a
          model that is only locally valid buys nothing, and at M > 1 the
          linearisation is stale by the next batch anyway.
    """

    STEPS = ("newton_cg",)
    BATCHED_STEPS = ("newton_cg",)
    GRADIENT_STEPS = ("newton_cg",)
    COEFF_STEPS = ("adam", "precond", "newton_cg")
    MODEL = "inter-slice Born, Newton-CG"


    @torch.no_grad()
    def _update_batch(self, positions, do_probe):
        positions = np.asarray(positions)
        patch, gauge = self._on_grid(self._patches_batch(positions))
        probe = self._probe_on_grid()
        weight = None if self.maskb is None else self.maskb[positions]
        self._coeffs_now = self._batch_coeffs(positions)
        pattern, grad_O, grad_probe, illum = self._precond_core(
            patch, gauge, probe, self.amp_dat[positions] ** 2, weight)
        # _precond_core solves the fit inside the forward, so the vector
        # the CG operator must reuse is only known after it has run
        coeffs = self._coeffs_now
        for k, pos in enumerate(positions.tolist()):
            self._accumulate_error(pos, pattern[k][None])

        tiny = torch.finfo(self.ob_g.real.dtype).tiny
        rhs = torch.zeros_like(self.ob_g)
        den = torch.zeros(self.ob_g.shape, dtype=illum.real.dtype,
                          device=illum.device)
        power = self._crop(illum.abs().square().sum(dim=1)[:, 0])
        for k, pos in enumerate(positions):
            window = self._window(pos)
            rhs[window] -= self._crop(grad_O)[k]
            den[window] += power[k]
        peak = den.amax(dim=(-2, -1), keepdim=True).clamp_min(tiny)
        b = float(self.p.precond_blend)
        den = ((1.0 - b) * den + b * peak).clamp_min(
            float(self.p.precond_floor) * peak)

        # preconditioned CG on J^H J x = rhs, started from x = 0 so that one
        # iteration reproduces the preconditioned gradient step exactly and
        # the engine degrades gracefully to its parent
        dot = lambda a, c: (a.conj() * c).sum().real
        x = torch.zeros_like(rhs)
        r = rhs.clone()
        z = r / den
        p = z.clone()
        rz = dot(r, z)
        r0 = rz.sqrt()
        for _ in range(int(self.p.cg_iterations)):
            Ap = self._gauss_newton_product(gauge, probe, coeffs, positions, p)
            curvature = dot(p, Ap)
            if curvature <= 0:
                # J^H J is positive semidefinite, so this is round-off in a
                # null direction: stop rather than step along it
                break
            step = rz / curvature
            x = x + step * p
            r = r - step * Ap
            z = r / den
            rz_new = dot(r, z)
            if rz_new.sqrt() <= float(self.p.cg_tol) * r0:
                break
            p = z + (rz_new / rz) * p
            rz = rz_new

        self.ob_g += float(self.p.alpha) * self._regularise(x)
        if do_probe:
            self._write_probe(-float(self.p.beta) * self._crop(grad_probe) / peak.amax())
