"""Geometry: propagators, the detector maps, and the view collection.

Everything that turns ptypy's geometry into the tensors the models step
with -- the inter-slice kernel and its cumulative powers, the far-field
chirp or the near-field transfer function, the maps between the model's
far field and the detector frame, and the per-view index arrays.

Separated from the engine because it is the one part that depends on
how ptypy describes an experiment rather than on how a reconstruction
proceeds, and because the single largest method in the package,
_setup_infra at 78 lines, lives here with the three module functions it
calls.
"""

import os

import numpy as np
import torch

from ptypy.custom.multislice_utils import normalize_slice_pad
from ptypy.utils.verbose import logger



def slice_containers(ob, n):
    """n copies of the object container, under IDs no other engine has taken:
    ptypy answers a duplicate container ID with an UnboundLocalError rather
    than a message."""
    pool = getattr(ob.owner, "containers", {})
    out = []
    for i in range(n):
        ID, k = f"{ob.ID}_o_{i}", 1
        while ID in pool:
            ID = f"{ob.ID}_o{k}_{i}"
            k += 1
        out.append(ob.copy(ID))
    return out


def slice_step_kernel(geom, slice_thickness, n_slices, pad=1):
    """The single-gap angular-spectrum kernel on the (optionally padded)
    propagation grid, as [*pshape] complex128.

    ptychomodels raises it to whatever powers a model needs — the
    cumulative powers for the Born series, one step at a time for the
    multislice sweep — which is what keeps the two the same operator and
    the exactness at order = N exact. Evaluating ptypy's geometry
    separately at each depth z_j would be slightly different kernels, and
    the two models would stop agreeing where they should.

    NO BAND LIMIT. The angular-spectrum support mask of Matsushima and
    Shimobaba is the usual guard against aliasing the discrete chirp,
    and an earlier version applied it here at the full depth. It is the
    wrong thing for this model: the mask is a property of the
    DISCRETISATION, but applying it makes the forward model itself say
    that the deeper slices contribute nothing above the limit. On the
    NanoMAX geometry that zeroed |H_1| over 65% of the frequency plane
    while the detector collects to nearly twice the retained angle, so
    every high-angle photon had to be explained by the first slice
    alone and the deeper slices' high frequencies were unconstrained by
    any datum. The transfer function is unimodular and is left so; the
    evanescent region is zero because it is physically zero, not
    because of a mask. Aliasing is controlled by the propagation grid
    instead -- see [slice_pad].
    """
    from ptypy.core import geometry
    from ptypy.utils import Param

    energy = float(np.ravel(geom.energy)[0])
    pshape = tuple(int(v) * int(pad) for v in geom.shape)
    gaps = (
        slice_thickness
        if isinstance(slice_thickness, (list, tuple))
        else [slice_thickness] * (n_slices - 1)
    )
    if len(set(gaps)) > 1:
        raise NotImplementedError("this engine takes a uniform slice separation")
    if not gaps:
        # ptypy's geometry raises on a zero distance rather than returning identity
        return np.ones(pshape, dtype=np.complex128), pshape

    gpar = Param()
    gpar.energy = energy
    gpar.psize = geom.resolution
    gpar.shape = pshape
    gpar.propagation = "nearfield"
    gpar.distance = gaps[0] if gaps else 0.0
    # an ownerless Geo pins its propagator to complex64; rebuild at full
    # precision through the public helper. The kernel is NaN in the evanescent region.
    G = geometry.Geo(owner=None, pars=gpar)
    kernel = np.nan_to_num(
        np.asarray(geometry.get_propagator(G.p, dtype=np.complex128).kernel, dtype=np.complex128)
    )
    return kernel, pshape


def nearfield_kernel(geometry, tol=1e-5):
    """The angular-spectrum transfer function of a ptypy NEAR-FIELD
    geometry, or None when the geometry is a far-field one.

    Near-field ptychography does not put the detector in a Fourier
    plane: the measured field is the exit wave propagated a finite
    distance, ifft(fft(w) K), with K unimodular on the propagating
    frequencies. The models here hand the host a far-field block and
    let it map onto the detector, so for these geometries that map is a
    convolution rather than a transform, and _to_detector branches on
    it. Same structure as the far-field path, different last step.

    ptypy's own near-field propagator is exactly this kernel
    (BasicNearfieldPropagator.fw), so the engine and the host's other
    near-field engines propagate identically.
    """
    if str(getattr(geometry.p, "propagation", "farfield")) != "nearfield":
        return None
    kernel = np.asarray(geometry.propagator.kernel)
    off = np.abs(np.abs(kernel) - 1.0)
    if off.max() > tol and not np.allclose(kernel[off > tol], 0.0):
        raise NotImplementedError(
            "a unimodular near-field kernel is needed; |kernel| departs from 1 "
            "by %.2e away from its evanescent zeros" % off.max())
    return kernel


def farfield_chirp(propagator, tol=1e-5):
    """The entrance-plane chirp of a ptypy far-field propagator, or None when
    the geometry needs none. Only pre_fft is kept: post_fft is unimodular and
    cancels between the forward intensity and the adjoint residual. A geometry
    breaking those assumptions raises rather than reconstructing the wrong
    thing."""
    pre = np.asarray(propagator.pre_fft)
    post = np.asarray(propagator.post_fft)
    pre_i = np.asarray(propagator.pre_ifft)
    post_i = np.asarray(propagator.post_ifft)

    if (np.asarray(propagator.crop_pad) != 0).any():
        raise NotImplementedError("this engine does not support crop_pad geometries")
    if np.abs(np.abs(post) - 1.0).max() > tol:
        raise NotImplementedError(
            "a unimodular far-field post-filter is needed; |post_fft| departs from 1 by %.2e"
            % np.abs(np.abs(post) - 1.0).max()
        )
    if np.abs(pre_i - np.conj(post)).max() > tol or np.abs(post_i - np.conj(pre)).max() > tol:
        raise NotImplementedError("a conjugate-inverse far-field filter pair is needed")
    if np.abs(pre - 1.0).max() < tol:
        return None
    return pre


class Geometry:
    """The geometry half of PtychoModelsEngine, mixed in rather than
    inherited: these methods read and write the engine's attributes and
    are split out for size, not because they stand alone."""

    def _setup_infra(self):
        N = int(self.p.number_of_slices)
        self._obs = next(iter(self.ob.storages.values()))
        self._prs = next(iter(self.pr.storages.values()))
        self.Mp, self.fny, self.fnx = self._prs.data.shape
        self.ony, self.onx = self._obs.data.shape[-2:]

        self._object = slice_containers(self.ob, N)
        self._probe = [self.pr]
        seed = int(self.p.seed)
        rng = np.random.default_rng(seed if seed else None)
        ob0 = np.ones_like(self._obs.data[0])
        for i in range(N):
            noise = (rng.random(ob0.shape) - 0.5) + 1j * (rng.random(ob0.shape) - 0.5)
            for st in self._object[i].storages.values():
                st.data[0][:] = ob0 + 1e-3 * noise
        logger.info(
            "object start: 1 + 1e-3 noise, seed %s" % (seed if seed else "free (not reproducible)")
        )

        oID = next(iter(self._object[0].S))
        self.ob_g = torch.as_tensor(
            np.stack([self._object[i].S[oID].data[0] for i in range(N)]),
            dtype=torch.complex64,
            device=self._device,
        )
        self.pr_g = torch.as_tensor(
            np.ascontiguousarray(self._prs.data), dtype=torch.complex64, device=self._device
        )
        if self.p.get("warm_slices", None):
            self._load_warm_slices(str(self.p.warm_slices), N)

        self._order_rng = np.random.default_rng(seed + 1) if seed else None

        geom = next(iter(self.ptycho.model.scans.values())).geometries[0]
        spad = self.p.get("slice_pad", 1)
        if isinstance(spad, str) and spad.strip().lower() != "auto":
            spad = int(spad)
        # one slice: nothing for the pad to protect, at pad^2 the pixels
        self._pad = 1 if N == 1 else normalize_slice_pad(
            spad, geom.shape, geom.resolution, float(np.ravel(geom.energy)[0]), self.p.slice_thickness
        )
        self.det_shape = tuple(int(v) for v in geom.shape)
        step, pshape = slice_step_kernel(
            geom, self.p.slice_thickness, N, pad=self._pad,
        )
        logger.info(
            "inter-slice propagation grid: %dx%d (pad %d of the %dx%d frame)"
            % (pshape + (self._pad,) + self.det_shape)
        )
        H1 = torch.as_tensor(step, dtype=torch.complex64, device=self._device).view(
            1, 1, 1, *pshape
        )
        self._build_propagators(H1, N)
        self._grid = pshape
        self._off = (pshape[0] - self.det_shape[0]) // 2
        self._centre = (
            Ellipsis,
            slice(self._off, self._off + self.det_shape[0]),
            slice(self._off, self._off + self.det_shape[1]),
        )

        geometry = next(iter(self.di.views.values())).pod.geometry
        near = nearfield_kernel(geometry)
        self._nearfield = (
            None if near is None
            else torch.as_tensor(near, dtype=torch.complex64, device=self._device)
        )
        chirp = None if near is not None else farfield_chirp(geometry.propagator)
        self._chirp = (
            None if chirp is None
            else torch.as_tensor(chirp, dtype=torch.complex64, device=self._device)
        )
        if self._nearfield is not None:
            logger.info("near-field geometry: the detector map is an "
                        "angular-spectrum propagation, not a transform")
        self._collect_views()
        self._err_history = []
        self._plot_int = max(0, int(self.p.get("plot_interval", 0) or 0))
        if self._plot_int:
            from datetime import datetime
            d = self.p.get("plot_dir", None)
            # local time on purpose: this names a directory a person reads
            self.plot_progress_dir = str(d) if d else (
                "iteration_progress_%s_%s"
                % (type(self).__name__, datetime.now().strftime("%Y%m%d_%H%M%S")))
            os.makedirs(self.plot_progress_dir, exist_ok=True)
            logger.info("progress figures: %s" % self.plot_progress_dir)
        self._start_terminal_log()
        self._log_git_commit()
        if self._plot_int:
            self._save_run_script()
        self._support = None  # filled in engine_prepare, see there
        self._report_illumination_scale()
        self._probe_power = float(self.pr_g.abs().square().sum())

    def _load_warm_slices(self, path, N):
        """Object stack and probe from a previous run's fslices dump.

        BOTH OR NEITHER. The pair is what fits the data, not either half:
        a run that let the probe absorb the object -- as the projection
        engine does without a probe gauge -- carries a probe scaled up by
        whatever factor the object lost. Taking the slices alone would
        start the next run from a stack whose matching illumination has
        been thrown away, which is a worse start than vacuum.
        """
        import h5py

        with h5py.File(path, "r") as f:
            keys = sorted(f["content/objects"].keys(),
                          key=lambda k: int(k.rsplit("_", 1)[1]))
            if len(keys) > N:
                raise ValueError(
                    "warm_slices has %d slices and this run asks for %d: "
                    "merging a stack is not defined here, only splitting it"
                    % (len(keys), N))
            slices = []
            for k in keys:
                g = f["content/objects"][k]
                slices.append(np.asarray(g[next(iter(g))]["data"][0]))
            g = f["content/probes"]
            g = g[next(iter(g))]
            probe = np.asarray(g[next(iter(g))]["data"])

        ob = np.stack(slices)
        if ob.shape[0] != N:
            # The two-step strategy of Hu, Zhang and Maiden: recover the
            # illumination on a few thick slices, then refine on many thin
            # ones. Splitting a slice means sharing its TRANSMISSION, so
            # each of the g new slices takes the g-th root and their
            # product is what the coarse run found. Dividing the phase
            # instead would be the same thing only for a unit modulus.
            # groups need not be equal -- 44 from 5 is 9, 9, 9, 9, 8 --
            # so each new slice takes the root of its OWN group's size and
            # every group's product is still the coarse slice it came from
            old = ob.shape[0]
            src = np.minimum(np.arange(N) * old // N, old - 1)
            counts = np.bincount(src, minlength=old)[src]
            ob = ob[src] ** (1.0 / counts)[:, None, None]
            logger.info(
                "warm start regrouped: %d slices -> %d in groups of %s, each "
                "new slice the g-th root of its group's transmission"
                % (old, N, np.bincount(src).tolist()))
        if ob.shape[1:] != (self.ony, self.onx):
            raise ValueError(
                "warm_slices object is %s, this run's canvas is %s -- the "
                "scan must match" % (ob.shape[1:], (self.ony, self.onx)))
        if probe.shape[0] < self.Mp:
            raise ValueError("warm_slices has %d probe modes, asked for %d"
                             % (probe.shape[0], self.Mp))
        probe = probe[:self.Mp]
        if probe.shape[1:] != (self.fny, self.fnx):
            raise ValueError(
                "warm_slices probe is %s, this run's frame is %s"
                % (probe.shape[1:], (self.fny, self.fnx)))

        oID = next(iter(self._object[0].S))
        for i in range(N):
            self._object[i].S[oID].data[0][:] = ob[i]
        self._prs.data[:] = probe
        self.ob_g = torch.as_tensor(ob, dtype=torch.complex64, device=self._device)
        self.pr_g = torch.as_tensor(np.ascontiguousarray(probe),
                                    dtype=torch.complex64, device=self._device)
        ph = np.angle(ob).sum(axis=0)
        logger.info(
            "warm start from %s: %d slices, summed phase %.4g..%.4g rad, "
            "probe power %.4g" % (path, N, ph.min(), ph.max(),
                                  float((np.abs(probe) ** 2).sum()))
        )

    def _collect_views(self):
        names = sorted(n for n, v in self.di.views.items() if v.active)
        rows, cols, amps, masks = [], [], [], []
        trivial = True
        for n in names:
            pod = self.di.views[n].pod
            lo = np.asarray(pod.ob_view.dlow, dtype=np.int64)
            rows.append(np.arange(lo[0], lo[0] + self.fny))
            cols.append(np.arange(lo[1], lo[1] + self.fnx))
            # into the package's frame: intensity() fftshifts the model, so the
            # data is shifted with it. Without this every model pixel is paired
            # with the datum half a period away, which still "converges".
            I = np.fft.fftshift(np.asarray(self.di.views[n].data, dtype=np.float64))
            amps.append(np.sqrt(np.maximum(I, 0.0)))
            m = (
                np.ones_like(I, dtype=bool)
                if pod.mask is None
                else np.fft.fftshift(np.asarray(pod.mask) > 0)
            )
            trivial = trivial and bool(m.all())
            masks.append(m)

        self.n_pos = len(names)
        dev = self._device
        # patches are contiguous rectangles, so the origins are all that is
        # needed; kept on the host because basic slicing wants Python ints
        self.origins = np.stack([np.array([r[0], c[0]]) for r, c in zip(rows, cols)])
        self.rows = torch.as_tensor(np.stack(rows), device=dev)
        self.cols = torch.as_tensor(np.stack(cols), device=dev)
        self.amp_dat = torch.as_tensor(np.stack(amps), dtype=torch.float32, device=dev)
        self.maskb = (
            None if trivial
            else torch.as_tensor(np.stack(masks), dtype=torch.float32, device=dev)
        )
        # maskb is shifted, with amp_dat, where the error is evaluated; the
        # correction lives in the model's unshifted frame and needs its own copy
        self._mask_model = (
            None if self.maskb is None
            else torch.fft.ifftshift(self.maskb, dim=(-2, -1))
        )

    def _build_propagators(self, H1, n_slices):
        """Turn the single-gap kernel into whatever the model steps with.
        H1 is already on the device, shaped (1, 1, 1, *grid)."""
        self.H1 = H1

    def _probe_on_grid(self):
        if self._pad == 1:
            return self.pr_g[None]
        grid = self.pr_g.new_zeros((self.Mp, *self._grid))
        grid[self._centre] = self.pr_g
        return grid[None]

    def _to_detector(self, psi_k):
        """Model far field on the padded grid to the detector frame. A crop does
        not commute with propagation, so the field is carried to the exit plane
        and cropped there.

        Near-field geometries take the other branch: the detector plane
        is a real plane a finite distance away, so the exit wave is
        propagated onto it rather than transformed. Both branches are
        unitary, so the intensity scale is the same either way."""
        if self._nearfield is not None:
            return self._propagate_near(torch.fft.ifft2(psi_k, norm="ortho")[self._centre])
        if self._pad == 1 and self._chirp is None:
            return psi_k
        exit_wave = torch.fft.ifft2(psi_k, norm="ortho")[self._centre]
        if self._chirp is not None:
            exit_wave = self._chirp * exit_wave
        return torch.fft.fft2(exit_wave, norm="ortho")

    def _from_detector(self, correction):
        """The adjoint of _to_detector: the detector-frame residual back onto
        the padded grid the recursion runs on."""
        if self._nearfield is not None:
            frame = self._backpropagate_near(correction)
            if self._pad == 1:
                return torch.fft.fft2(frame, norm="ortho")
            padded = frame.new_zeros(frame.shape[:-2] + self._grid)
            padded[self._centre] = frame
            return torch.fft.fft2(padded, norm="ortho")
        if self._pad == 1 and self._chirp is None:
            return correction
        frame = torch.fft.ifft2(correction, norm="ortho")
        if self._chirp is not None:
            frame = self._chirp.conj() * frame
        padded = frame.new_zeros(frame.shape[:-2] + self._grid)
        padded[self._centre] = frame
        return torch.fft.fft2(padded, norm="ortho")

    def _exit_to_detector(self, exit_wave):
        """Exit wave on the propagation grid to the detector-frame spectrum in
        one transform: the same result as _to_detector(fft2(w)), which would
        undo the transform first."""
        w = exit_wave[self._centre] if self._pad != 1 else exit_wave
        if self._nearfield is not None:
            return self._propagate_near(w)
        if self._chirp is not None:
            w = self._chirp * w
        return torch.fft.fft2(w, norm="ortho")

    def _exit_from_detector(self, correction):
        """The adjoint of _exit_to_detector: a detector-frame correction back to
        a real-space one on the propagation grid."""
        if self._nearfield is not None:
            frame = self._backpropagate_near(correction)
            if self._pad == 1:
                return frame
            padded = frame.new_zeros(frame.shape[:-2] + self._grid)
            padded[self._centre] = frame
            return padded
        frame = torch.fft.ifft2(correction, norm="ortho")
        if self._chirp is not None:
            frame = self._chirp.conj() * frame
        if self._pad == 1:
            return frame
        padded = frame.new_zeros(frame.shape[:-2] + self._grid)
        padded[self._centre] = frame
        return padded

    def _propagate_near(self, exit_wave):
        """ifft(fft(w) K), ptypy's own near-field propagator, in ortho."""
        return torch.fft.ifft2(
            torch.fft.fft2(exit_wave, norm="ortho") * self._nearfield, norm="ortho")

    def _backpropagate_near(self, frame):
        """Its adjoint, which for a unimodular kernel is its inverse."""
        return torch.fft.ifft2(
            torch.fft.fft2(frame, norm="ortho") * self._nearfield.conj(), norm="ortho")
