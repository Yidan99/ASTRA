"""Data, evaluation, configuration, and accumulation contracts."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cli_config import parse_training_args
from compare import reference_hist, reference_scores, evaluate_seg_results
from dataset.Dataset import CityscapesSeqDataLoad, RAW_CLASS_IDS, label_ids_to_train_ids
from experiment_utils import fast_hist, scores_from_hist, sha256, source_manifest
from train import parser
from training_core import finish_update


class DataTests(unittest.TestCase):
    def test_all_raw_ids_and_ignore(self):
        raw = np.arange(256, dtype=np.uint8).reshape(16, 16)
        allowed = np.concatenate([np.arange(34), [255]]).astype(np.uint8)[None]
        actual = label_ids_to_train_ids(allowed)
        for i, raw_id in enumerate(allowed[0]):
            expected = (
                RAW_CLASS_IDS.index(int(raw_id)) if raw_id in RAW_CLASS_IDS else 255
            )
            self.assertEqual(actual[0, i], expected)
        with self.assertRaises(ValueError):
            label_ids_to_train_ids(raw)

    def test_sequence_alignment_and_missing_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = root / "leftImg8bit_sequence/train/example"
            labels = root / "gtFine/train/example"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for offset, intensity in [(0, 20), (2, 60), (4, 100)]:
                Image.fromarray(np.full((32, 32, 3), intensity, np.uint8)).save(
                    images / f"example_000000_{19+offset:06d}_leftImg8bit.png"
                )
            gt = np.full((32, 32), 7, np.uint8)
            gt[:, 16:] = 8
            gt[:4] = 0
            Image.fromarray(gt).save(
                labels / "example_000000_000019_gtFine_labelIds.png"
            )
            ds = CityscapesSeqDataLoad(root, resize=(32, 32), normalize=False)
            sample = ds[0]
            self.assertEqual(len(ds), 1)
            self.assertEqual(sample["sample_id"], "example_000000_000019")
            for i, intensity in enumerate([20, 60, 100]):
                torch.testing.assert_close(
                    sample["images"][i], torch.full((3, 32, 32), intensity / 255)
                )
            self.assertTrue((sample["semantics"][0, 0, :4] == 255).all())
            self.assertTrue((sample["semantics"][0, 0, 4:, :16] == 0).all())
            self.assertTrue((sample["semantics"][0, 0, 4:, 16:] == 1).all())
            self.assertTrue((sample["semantics"][1:] == 255).all())
            self.assertEqual(tuple(sample["contour"].shape), (8, 8))
            (images / "example_000000_000023_leftImg8bit.png").unlink()
            with self.assertRaises(ValueError):
                CityscapesSeqDataLoad(root, resize=(32, 32))


class MetricTests(unittest.TestCase):
    def test_perfect_wrong_constant_random_and_partition(self):
        target = np.array([[0, 1, 2], [255, 1, 0]], dtype=np.int64)
        random = np.random.RandomState(13)
        for pred in [
            target.clip(0, 2),
            (target.clip(0, 2) + 1) % 3,
            np.zeros_like(target),
            random.randint(0, 3, target.shape),
        ]:
            expected = reference_hist(pred, target)
            actual = fast_hist(torch.tensor(pred), torch.tensor(target)).numpy()
            np.testing.assert_array_equal(actual, expected)
            combined = sum(
                reference_hist(pred[i : i + 1], target[i : i + 1]) for i in range(2)
            )
            np.testing.assert_array_equal(actual, combined)
            self.assertAlmostEqual(
                scores_from_hist(actual)["miou"], reference_scores(expected)["miou"]
            )
        self.assertEqual(
            reference_scores(reference_hist(target.clip(0, 2), target))["miou"], 1
        )
        self.assertEqual(
            reference_scores(reference_hist((target.clip(0, 2) + 1) % 3, target))[
                "miou"
            ],
            0,
        )
        with self.assertRaises(ValueError):
            reference_scores(np.zeros((19, 19), dtype=np.int64))
        with self.assertRaises(ValueError):
            reference_hist(np.full_like(target, 19), target)

    def test_saved_manifest_hash_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            array = np.array([[0, 1], [255, 2]], dtype=np.uint8)
            Image.fromarray(array).save(root / "target.png")
            Image.fromarray(array.clip(0, 2)).save(root / "pred.png")
            row = dict(
                sample_id="example",
                split="val",
                target="target.png",
                prediction="pred.png",
                target_sha256=sha256(root / "target.png"),
                prediction_sha256=sha256(root / "pred.png"),
            )
            (root / "predictions_manifest.json").write_text(
                json.dumps(dict(count=1, split="val", samples=[row]))
            )
            self.assertEqual(evaluate_seg_results(root)["miou"], 1)
            Image.fromarray(np.zeros_like(array)).save(root / "pred.png")
            with self.assertRaises(ValueError):
                evaluate_seg_results(root)


class TrainingContractTests(unittest.TestCase):
    def test_config_cli_override_and_typo_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "config.json"
            p.write_text(json.dumps({"epochs": 7, "batchsize": 2}))
            args = parse_training_args(parser(), ["--config", str(p), "--epochs", "3"])
            self.assertEqual(args.epochs, 3)
            self.assertEqual(args.batchsize, 2)
            p.write_text('{"epochz": 7}')
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(
                io.StringIO()
            ):
                parse_training_args(parser(), ["--config", str(p)])

    def test_accumulation_is_pixel_weighted(self):
        model = torch.nn.Linear(1, 1, bias=False)
        model.weight.data.fill_(0)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        # Two microbatches contribute three supervised observations in total.
        for x in [torch.tensor([[1.0], [2.0]]), torch.tensor([[3.0]])]:
            ((model(x) - 1) ** 2).sum().backward()
        finish_update(model, optimizer, valid_pixels=3, clip_norm=100)
        self.assertAlmostEqual(model.weight.item(), 0.4, places=6)
        self.assertIsNone(model.weight.grad)

    def test_manifest_excludes_generated_runs_and_includes_config(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            (p / "configs").mkdir()
            (p / "runs/source").mkdir(parents=True)
            (p / "train.py").write_text("pass\n")
            (p / "configs/region.json").write_text("{}")
            (p / "runs/source/train.py").write_text("untrusted artifact")
            names = [r["path"] for r in source_manifest(p)]
            self.assertEqual(names, ["configs/region.json", "train.py"])


if __name__ == "__main__":
    unittest.main()
