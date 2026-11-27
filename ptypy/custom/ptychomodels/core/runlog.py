"""Terminal logging and run provenance for the ptychomodels engines.

The recorder is installed when this module is imported, which is before
Ptycho is built, so the engine's log can carry the WHOLE run -- data
import, POD creation, probe and object init -- and not just what
happens after engine_initialize. Writes pass straight through until an
engine attaches a file; the cap stops the buffer growing without bound
in a process that never attaches one.

Alongside it: a copy of the entry script and the ptypy commit, so a run
directory records what produced it without anyone having to remember.

Lifted from the engine that was removed. None of it is model-specific.
"""

import os
import subprocess
import sys

from ptypy.utils.verbose import logger

__all__ = ["RunLogging"]


class _TermRecorder:
    """Capped, order-preserving buffer shared by the stdout/stderr tees."""

    def __init__(self, cap=16 << 20):
        self.parts, self.n, self.cap = [], 0, cap

    def add(self, x):
        if self.n < self.cap:
            self.parts.append(x)
            self.n += len(x)

    def dump(self):
        return "".join(self.parts)


class _TeeStream:
    """Mirror writes to the live stream and the engine's terminal log.

    Until the log path is known (the engine does not exist yet during
    Ptycho init levels 1-3) the stream runs in RECORDER mode: writes pass
    through and accumulate in a shared capped buffer. When the engine
    resolves its log file, _start_terminal_log dumps that recording into
    the file and attaches the handle, so the terminal log carries the FULL
    run output -- data import, POD creation, probe/object init -- not just
    what follows engine_initialize.
    """

    _torch_tee = True

    def __init__(self, stream, fh=None, rec=None):
        self._s, self._f, self._rec = stream, fh, rec

    def attach(self, fh):
        self._f, self._rec = fh, None

    def write(self, x):
        self._s.write(x)
        if self._f is not None:
            self._f.write(x)
            self._f.flush()
        elif self._rec is not None:
            self._rec.add(x)

    def flush(self):
        self._s.flush()
        if self._f is not None:
            self._f.flush()

    def __getattr__(self, a):
        return getattr(self._s, a)


def _repoint_log_handlers():
    """Point ptypy's stream handlers at the current (wrapped) stderr."""
    import logging
    for lg in (logging.getLogger(), logging.getLogger("ptypy")):
        for h in lg.handlers:
            if isinstance(h, logging.StreamHandler) \
                    and not isinstance(h, logging.FileHandler):
                h.stream = sys.stderr


def _install_terminal_recorder():
    """Pass-through recorders on stdout/stderr, installed at import time.

    Run scripts import the engine modules before Ptycho is built, so the
    recording starts ahead of init level 1 and the engine's terminal log
    can include everything the run printed. Pure pass-through until an
    engine attaches a file; the cap stops the buffer growing without bound
    in a process that never does. A tee installed by a run script (the
    legacy _Tee pattern) is respected and nothing is wrapped over it.
    """
    cur = type(sys.stdout)
    if getattr(cur, "_torch_tee", False) or cur.__name__ == "_Tee":
        return
    rec = _TermRecorder()
    sys.stdout = _TeeStream(sys.stdout, rec=rec)
    sys.stderr = _TeeStream(sys.stderr, rec=rec)
    _repoint_log_handlers()


_install_terminal_recorder()


class RunLogging:
    """Terminal log, run-script copy and git commit, as a mixin."""

    def _start_terminal_log(self):
        """Attach the run's log file to the import-time terminal recorder.

        Engine-owned so every run is logged without each script rebuilding
        the tee, and COMPLETE: the recorder has been buffering since the
        engine module was imported, so the file starts with the full
        Ptycho init output (data import, POD creation, probe/object init),
        exactly what the legacy script-side _Tee captured. p.terminal_log
        gives the path; 'auto' resolves into the progress directory when
        plotting is on, else next to fslices; '' disables. Idempotent: a
        script's own tee, or a previous engine's attached log in this
        process, is detected and left alone.
        """
        spec = str(self.p.get("terminal_log", "auto") or "")
        if not spec:
            return
        cur = sys.stdout
        if isinstance(cur, _TeeStream):
            if cur._f is not None:
                return          # an earlier engine already logs this process
        elif getattr(type(cur), "_torch_tee", False) \
                or type(cur).__name__ == "_Tee":
            return              # the run script installed its own tee
        if spec.lower() == "auto":
            if self._plot_int > 0:
                path = os.path.join(self.plot_progress_dir, "terminal.log")
            else:
                path = os.path.splitext(str(self.p.fslices))[0] \
                    + "_terminal.log"
        else:
            path = spec
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        fh = open(path, "a")  # noqa: SIM115 - lives for the process
        if isinstance(cur, _TeeStream):
            if cur._rec is not None:
                fh.write(cur._rec.dump())
                fh.flush()
            cur.attach(fh)
            if isinstance(sys.stderr, _TeeStream):
                sys.stderr.attach(fh)
        else:
            # recorder was never installed (module imported some unusual
            # way): fall back to teeing from here on
            sys.stdout = _TeeStream(sys.stdout, fh=fh)
            sys.stderr = _TeeStream(sys.stderr, fh=fh)
        _repoint_log_handlers()
        logger.info("terminal log: %s" % path)

    def _save_run_script(self):
        """Copy the entry script into the progress directory, so a run
        folder records exactly what produced it."""
        import shutil
        src = os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else ""
        if not src.endswith(".py") or not os.path.isfile(src):
            return
        try:
            shutil.copy2(src, os.path.join(
                self.plot_progress_dir,
                "run_script_" + os.path.basename(src)))
            logger.info("run script saved: %s" % os.path.basename(src))
        except OSError as e:
            logger.warning("could not save the run script: %s" % e)

    def _log_git_commit(self):
        """Record the ptypy git commit (and dirty state) in the run log."""
        import subprocess
        here = os.path.dirname(os.path.abspath(__file__))
        try:
            head = subprocess.run(
                ["git", "-C", here, "rev-parse", "--short=12", "HEAD"],
                capture_output=True, text=True, timeout=5)
            if head.returncode != 0:
                return
            # -uno: the tracked files decide dirtiness, untracked scans of
            # a large data tree would stall the engine start
            dirty = subprocess.run(
                ["git", "-C", here, "status", "--porcelain", "-uno"],
                capture_output=True, text=True, timeout=5)
            flag = " (dirty)" if dirty.stdout.strip() else ""
            logger.info("ptypy git commit: %s%s"
                        % (head.stdout.strip(), flag))
        except (OSError, subprocess.SubprocessError):
            pass
