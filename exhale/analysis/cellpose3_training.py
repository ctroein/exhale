"""Fine-tune a Cellpose 3 checkpoint on a saved project's reviewed masks."""

import argparse
import json
from pathlib import Path

import numpy as np

from .. import exhale_version
from ..data.segmentation import SegmentationParameters
from ..fileio import staging_directory
from .segmentation_backends import _digest, prepare_segmentation_runtime, preprocess_map
from .trainingio import reviewed_candidates, reviewed_training_pair


def _training_arrays(raw, labels, scale):
    import cv2
    from fastremap import renumber

    from ._cellpose3 import dynamics, transforms
    from ._cellpose3.models import normalize_default

    image = transforms.convert_image(preprocess_map(raw, None), channels=None, nchan=2)
    image = transforms.normalize_img(image, **normalize_default)
    if scale != 1:
        image = transforms.resize_image(image, rsz=scale)
        labels = cv2.resize(
            labels.astype(np.float64), image.shape[:2][::-1], interpolation=cv2.INTER_NEAREST_EXACT
        ).astype(np.uint32)
    compact = renumber(labels)[0].astype(np.int32, copy=False)
    flows = dynamics.masks_to_flows(compact) * np.float32(5)
    targets = np.concatenate((flows, (compact > 0)[None]), axis=0).astype(np.float32, copy=False)
    return np.moveaxis(image, -1, 0), targets


def _batch_patch(image, target, size, rng):
    """Sample an aligned crop and reflect both the mask and its flow directions."""
    _, height, width = image.shape
    row = rng.integers(max(0, height - size) + 1)
    col = rng.integers(max(0, width - size) + 1)
    patches = []
    padding = ((0, 0), (0, max(0, size - height)), (0, max(0, size - width)))
    for array in (image, target):
        patches.append(np.pad(array[:, row : row + size, col : col + size], padding))
    image_patch, target_patch = patches
    if rng.random() < 0.5:
        image_patch = image_patch[:, ::-1, :]
        target_patch = target_patch[:, ::-1, :]
        target_patch[0] *= -1
    if rng.random() < 0.5:
        image_patch = image_patch[:, :, ::-1]
        target_patch = target_patch[:, :, ::-1]
        target_patch[1] *= -1
    return image_patch, target_patch


def _instance_score(labels, predicted):
    from fastremap import renumber

    from ._cellpose3.metrics import average_precision

    truth = renumber(labels)[0]
    prediction = renumber(predicted)[0]
    if not truth.any() and not prediction.any():
        return {"ap50": None, "tp": 0, "fp": 0, "fn": 0}
    ap, tp, fp, fn = average_precision(truth, prediction, threshold=0.5)
    return {"ap50": float(ap[0]), "tp": int(tp[0]), "fp": int(fp[0]), "fn": int(fn[0])}


def default_validation_count(sample_count):
    """Reserve about one fifth of the reviewed samples, leaving at least one for training."""
    return max(0, min(sample_count - 1, max(1, round(sample_count / 5))))


def validation_indices(sample_count, validation_count, seed):
    """Choose whole samples reproducibly for both the preview and the trainer."""
    if not 0 <= validation_count < sample_count:
        raise ValueError("The validation split must leave at least one training sample.")
    return set(np.random.default_rng(seed).choice(sample_count, validation_count, replace=False))


def train_cellpose3(
    project,
    base_checkpoint,
    destination,
    *,
    epochs=20,
    batch_size=4,
    patch_size=224,
    learning_rate=1e-4,
    validation_count=None,
    seed=0,
    callback=print,
    cancelled=lambda: False,
):
    """Train on one project's accepted raw pairs and publish a verified checkpoint and report."""
    candidates = reviewed_candidates(project)
    if not candidates:
        raise ValueError("No masks are marked as reviewed for training.")
    if epochs < 1 or batch_size < 1 or patch_size < 32 or patch_size % 16:
        raise ValueError(
            "Use positive epochs and batch size, and a patch size divisible by 16 (≥32)."
        )
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Use a positive finite learning rate.")
    if validation_count is None:
        validation_count = default_validation_count(len(candidates))
    held_out = validation_indices(len(candidates), validation_count, seed)
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"The output directory already exists: {destination}")

    base_checkpoint = Path(base_checkpoint).expanduser().resolve()
    base_sha256 = _digest(base_checkpoint)
    prepare_segmentation_runtime()
    import torch
    from torch.nn import functional as F

    from ._cellpose3.resnet_torch import CPnet
    from .segmentation_backends import run_segmentation

    network = CPnet([2, 32, 64, 128, 256], 3, 3)
    weights = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
    network.load_state_dict(weights, strict=True)
    # Keep the base model's inference scale and train on the corresponding resampled grid.
    scale = (network.diam_mean / network.diam_labels).item()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The base checkpoint has an invalid diameter scale.")

    def check_cancelled(_message=None):
        if cancelled():
            raise InterruptedError("Training stopped.")

    rng = np.random.default_rng(seed)
    samples = []
    training = []
    validation = []
    for index, candidate in enumerate(candidates):
        check_cancelled()
        with reviewed_training_pair(project, candidate) as (sample, channel, raw, labels):
            record = {
                "sample_id": sample.sample_id,
                "sample_name": sample.name,
                "candidate_id": candidate.candidate_id,
                "revision_id": candidate.revision_id,
                "source_ref": channel.ref.to_json(),
                "split": "validation" if index in held_out else "train",
            }
            samples.append(record)
            callback(f"{sample.name} · {record['split']}")
            if index in held_out:
                validation.append((record, raw, labels))
            else:
                training.append(_training_arrays(raw, labels, scale))
    if not any(target[2].any() for _, target in training):
        raise ValueError("No labelled nuclei are present in the training split at the model scale.")

    optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=1e-4)
    network.train()
    losses = []
    for epoch in range(epochs):
        order = rng.permutation(len(training))
        epoch_loss = 0.0
        for start in range(0, len(order), batch_size):
            check_cancelled()
            patches = [
                _batch_patch(*training[index], patch_size, rng)
                for index in order[start : start + batch_size]
            ]
            images, targets = zip(*patches, strict=True)
            xb = torch.from_numpy(np.stack(images))
            yb = torch.from_numpy(np.stack(targets))
            optimizer.zero_grad(set_to_none=True)
            prediction, _, _ = network(xb)
            flow_loss = F.mse_loss(prediction[:, :2], yb[:, :2])
            loss = 0.5 * flow_loss + F.binary_cross_entropy_with_logits(prediction[:, 2], yb[:, 2])
            if not torch.isfinite(loss):
                raise ValueError("Cellpose 3 encountered a non-finite training loss.")
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(patches)
        losses.append(epoch_loss / len(training))
        callback(f"Epoch {epoch + 1}/{epochs} · loss {losses[-1]:.5g}")

    if any(not torch.isfinite(parameter).all() for parameter in network.parameters()):
        raise ValueError("Cellpose 3 training produced non-finite weights.")

    params = SegmentationParameters()
    with staging_directory(destination.parent, prefix=".cellpose3-training-") as root:
        check_cancelled()
        checkpoint = root / "model.pt"
        torch.save(network.state_dict(), checkpoint)
        scores = []
        if validation:
            for record, raw, labels in validation:
                callback(f"Validating {record['sample_name']}")
                base = run_segmentation(
                    "cellpose3",
                    raw,
                    params,
                    model_path=str(base_checkpoint),
                    callback=check_cancelled,
                )
                trained = run_segmentation(
                    "cellpose3", raw, params, model_path=str(checkpoint), callback=check_cancelled
                )
                score = {
                    "sample_id": record["sample_id"],
                    "base": _instance_score(labels, base.labels),
                    "trained": _instance_score(labels, trained.labels),
                }
                scores.append(score)
                base_ap, trained_ap = (score[key]["ap50"] for key in ("base", "trained"))
                base_text = "—" if base_ap is None else f"{base_ap:.3f}"
                trained_text = "—" if trained_ap is None else f"{trained_ap:.3f}"
                callback(f"AP50 · base {base_text} · trained {trained_text}")
        else:
            callback("Checking the checkpoint with inference. No validation samples were selected.")
            with reviewed_training_pair(project, candidates[0]) as (_, _, raw, _):
                run_segmentation(
                    "cellpose3", raw, params, model_path=str(checkpoint), callback=check_cancelled
                )
        report = {
            "method": "cellpose3",
            "exhale_version": exhale_version,
            "torch_version": str(torch.__version__),
            "device": "cpu",
            "base_sha256": base_sha256,
            "checkpoint_sha256": _digest(checkpoint),
            "scale": scale,
            "epochs": epochs,
            "batch_size": batch_size,
            "patch_size": patch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "samples": samples,
            "training_loss": losses,
            "validation": scores,
        }
        (root / "training.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if destination.exists():
            raise FileExistsError(f"The output directory already exists: {destination}")
        check_cancelled()
        root.rename(destination)
    return destination / "model.pt"


def main():
    """Run training and held-out evaluation from an existing saved project."""
    from qtpy.QtCore import QSettings

    from .. import application_name
    from ..data.projectdata import ProjectData
    from ..model_settings import model_directory
    from ..project.projectio import load_project
    from .model_store import CELLPOSE3_MODEL, ensure_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Saved project file or directory")
    parser.add_argument(
        "destination", type=Path, help="New directory for the checkpoint and report"
    )
    parser.add_argument("--base-checkpoint", type=Path, help="Local base Cellpose 3 weights")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--validation-count", type=int, help="Number of whole samples to hold out")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    project_file = args.project / "project.xhp" if args.project.is_dir() else args.project
    project = ProjectData()
    try:
        for issue in load_project(project, project_file):
            print(issue)
        base_checkpoint = args.base_checkpoint
        if base_checkpoint is None:
            base_checkpoint = ensure_model(
                CELLPOSE3_MODEL, model_directory(QSettings("CIPA", application_name))
            )
        path = train_cellpose3(
            project,
            base_checkpoint,
            args.destination,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patch_size=args.patch_size,
            learning_rate=args.learning_rate,
            validation_count=args.validation_count,
            seed=args.seed,
        )
        print(f"Saved {path}")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    finally:
        project.clear()


if __name__ == "__main__":
    main()
