#!/usr/bin/env python3
"""Background XRF analysis with Qt progress, completion, and failure signals."""

import contextlib
import logging
import os
import sys
import threading
from copy import deepcopy
from pathlib import Path

import numpy as np
from qtpy import QtCore

from ..data.segmentation import SegmentationParameters


@contextlib.contextmanager
def capture_native_stderr(emit):
    """Capture writes to file descriptor 2, including native-library logs."""
    try:
        saved_stderr = os.dup(2)
    except OSError:
        yield
        return
    try:
        read_fd, write_fd = os.pipe()
    except OSError:
        os.close(saved_stderr)
        yield
        return

    def drain():
        with os.fdopen(read_fd, "r", errors="replace") as captured:
            for line in captured:
                line = line.rstrip("\r\n")
                if line:
                    emit(line)

    reader = threading.Thread(target=drain, name="analysis-stderr", daemon=True)
    try:
        os.dup2(write_fd, 2)
        os.close(write_fd)
        reader.start()
        yield
    finally:
        sys.__stderr__.flush()
        os.dup2(saved_stderr, 2)
        os.close(saved_stderr)
        reader.join()


@contextlib.contextmanager
def capture_analysis_output(emit):
    """Forward Python/native output and backend logs for either analysis stage."""

    class ProgressStream:
        def __init__(self):
            self.pending = ""
            self.active = True
            self.fallback = sys.stderr

        def write(self, text):
            if not self.active:
                return self.fallback.write(text)
            self.pending += text
            lines = self.pending.split("\n")
            self.pending = lines.pop()
            for line in lines:
                if line:
                    emit(line)

        def flush(self):
            if not self.active:
                return self.fallback.flush()
            if self.pending:
                emit(self.pending)
                self.pending = ""

        def close(self):
            # Backend logging may retain this wrapper; it owns no underlying file.
            pass

    class ProgressHandler(logging.Handler):
        def emit(self, record):
            emit(self.format(record))

    handler = ProgressHandler()
    handler.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
    loggers = [logging.getLogger(name) for name in ("tensorflow", "cellpose")]
    levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    stream = ProgressStream()
    try:
        with (
            capture_native_stderr(emit),
            contextlib.redirect_stdout(stream),
            contextlib.redirect_stderr(stream),
        ):
            yield
            stream.flush()
    finally:
        stream.active = False
        for logger, level in zip(loggers, levels, strict=True):
            logger.removeHandler(handler)
            logger.setLevel(level)


class AnalysisTask(QtCore.QObject):
    """Shared progress and cooperative cancellation for independent analysis jobs."""

    progress = QtCore.Signal(str)
    finished = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        self._abort = False

    @QtCore.Slot()
    def run(self):
        """Publish exactly one result or failure, never a cancelled result."""
        try:
            result = self.execute()
        except InterruptedError:
            self.failed.emit("")
        except Exception:
            import traceback

            self.failed.emit(traceback.format_exc())
        else:
            self.finished.emit(result)

    @QtCore.Slot()
    def abort(self):
        self._abort = True

    def report(self, message):
        """Check cancellation at explicit computation boundaries."""
        if self._abort:
            raise InterruptedError("Aborted")
        self.progress.emit(message)

    def execute(self):
        """Compute privately; callers publish and persist only successful output."""
        self.report("Initializing")
        with capture_analysis_output(self.progress.emit):
            result = self.compute()
            self.report("Analysis complete")
        return result

    def compute(self):
        raise NotImplementedError


class AnalysisWorker(AnalysisTask):
    """Acquire model weights and segment one map outside the GUI thread."""

    model_progress = QtCore.Signal(str, object, object)
    model_ready = QtCore.Signal()

    def __init__(
        self,
        image: np.ndarray,
        *,
        method_id="stardist",
        parameters: SegmentationParameters | None = None,
        model_path=None,
        model_directory=None,
    ):
        super().__init__()
        self.image = np.array(image, copy=True)
        self.method_id = method_id
        self.parameters = deepcopy(parameters or SegmentationParameters())
        self.model_path = model_path
        self.model_directory = model_directory
        self.model_error = None

    def compute(self):
        from .model_store import ModelDownloadError, ensure_model, model_for_method
        from .segmentation_backends import run_segmentation

        model = model_for_method(self.method_id)
        if (
            self.method_id == "cellpose3"
            and self.model_path is not None
            and not Path(self.model_path).is_file()
        ):
            self.model_error = f"The selected checkpoint is unavailable: {self.model_path}"
            raise ModelDownloadError(self.model_error)
        if model is not None and self.model_path is None:
            try:
                if self.model_directory is None:
                    raise ModelDownloadError("The model directory is not configured.")
                self.model_path = str(
                    ensure_model(
                        model,
                        self.model_directory,
                        progress=self.model_progress.emit,
                        cancelled=lambda: self._abort,
                    )
                )
            except ModelDownloadError as exc:
                self.model_error = str(exc)
                raise
        self.model_ready.emit()
        return run_segmentation(
            self.method_id,
            self.image,
            self.parameters,
            model_path=self.model_path,
            callback=self.report,
        )
