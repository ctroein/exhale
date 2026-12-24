"""Sequential clustering jobs with incremental publication and cooperative cancellation."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from qtpy import QtCore

from ..data.projectdata import ClusteringResult
from .analysisworker import AnalysisTask
from .clusteringmethods import clustering_method
from .segmentationio import clustering_relative_path, save_xrf_sample


class ClusteringBatchWorker(AnalysisTask):
    """Read and cluster one sample at a time; save before announcing completion."""

    sample_started = QtCore.Signal(int, object)
    work_progress = QtCore.Signal(int, int, str)
    sample_finished = QtCore.Signal(object)
    sample_failed = QtCore.Signal(object, str)

    def __init__(
        self,
        jobs,
        sources,
        method_id,
        parameters,
        project_dir,
        *,
        previous_results=None,
    ):
        super().__init__()
        self.jobs = tuple(jobs)
        self.sources = dict(sources)
        self.method_id = method_id
        self.parameters = deepcopy(parameters)
        self.previous_results = dict(previous_results or {})
        self.project_dir = Path(project_dir)

    def _check_cancel(self):
        if self._abort:
            raise InterruptedError("Aborted")

    def compute(self):
        completed = []
        method = clustering_method(self.method_id)
        total_work = sum(len(job.refs) + 1 for job in self.jobs)
        completed_work = 0
        for index, job in enumerate(self.jobs):
            self.report(f"Clustering {job.sample_name}")
            self.sample_started.emit(index, job)
            try:

                def progress(done, message, job=job, offset=completed_work):
                    status = f"{job.sample_name}: {message}"
                    self.report(status)
                    self.work_progress.emit(offset + done, total_work, status)

                progress(0, "Loading maps")
                parameters = self.parameters
                previous = self.previous_results.get(job.sample_id)
                retained = (
                    dict(
                        zip(
                            previous.element_refs, previous.xrf_sample.elements.items(), strict=True
                        )
                    )
                    if previous is not None and previous.parameters == parameters
                    else {}
                )
                missing = [
                    (ref, name, key)
                    for ref, name, key in zip(job.refs, job.names, job.keys, strict=True)
                    if ref not in retained or retained[ref][0] != key
                ]
                if not missing:
                    progress(len(job.refs), "Results up to date")
                    completed_work += len(job.refs) + 1
                    self.work_progress.emit(completed_work, total_work, job.sample_name)
                    continue
                new_refs, names, keys = zip(*missing, strict=True)
                arrays = []
                for ref in new_refs:
                    self._check_cancel()
                    arrays.append(self.sources[ref.source_id].load_array(ref))
                reused_count = len(job.refs) - len(new_refs)

                def element_progress(done, _total, name, reused=reused_count):
                    progress(reused + done, name)

                output = method.compute(
                    arrays,
                    replace(job, refs=new_refs, names=names, keys=keys) if reused_count else job,
                    parameters,
                    self.report,
                    progress=element_progress,
                    check_cancel=self._check_cancel,
                )
                retained.update(
                    (ref, (key, output.elements[key]))
                    for ref, key in zip(new_refs, keys, strict=True)
                )
                # Keep any still-valid, disabled maps with the same execution settings.
                current_keys = set(job.keys)
                refs = job.refs + tuple(
                    ref
                    for ref, (key, _) in retained.items()
                    if ref not in job.refs and key not in current_keys
                )
                output.elements = dict(retained[ref] for ref in refs)
                progress(len(job.refs), "Saving")
                save_xrf_sample(
                    output,
                    self.project_dir / clustering_relative_path(job.sample_id, self.method_id),
                    method_id=self.method_id,
                )
                self.sample_finished.emit(
                    ClusteringResult(
                        job.sample_id,
                        refs,
                        deepcopy(parameters),
                        output,
                        method_id=self.method_id,
                        sidecar=str(clustering_relative_path(job.sample_id, self.method_id)),
                    )
                )
                completed.append(job.sample_id)
                self.report(f"Completed {job.sample_name}")
            except InterruptedError:
                raise
            except Exception as exc:
                self.sample_failed.emit(job, str(exc))
            completed_work += len(job.refs) + 1
            self.work_progress.emit(completed_work, total_work, job.sample_name)
        return completed
