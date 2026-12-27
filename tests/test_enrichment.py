#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Creative Commons
# Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) license found in
# the LICENSE file in the root directory of this source tree.

"""Offline unit tests for enrich_coding_tasks.py and enrich_search_tasks.py."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import enrich_coding_tasks  # noqa: E402
import enrich_search_tasks  # noqa: E402


class TestEnrichmentScripts(unittest.TestCase):
    def test_coding_mcq_loads_from_different_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "coding_out.csv"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "enrich_coding_tasks.py"),
                    "--input",
                    str(REPO_ROOT / "hst_bench_coding.csv"),
                    "--output",
                    str(out_path),
                    "--only",
                    "coding_mcq",
                ],
                cwd=td,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            with open(out_path, newline="", encoding="utf-8") as f:
                rows = [
                    r for r in csv.DictReader(f) if r["origin_dataset"] == "coding_mcq"
                ]
            filled = sum(1 for r in rows if r["question"] and r["correct_answer"])
            self.assertEqual(filled, 80, msg=proc.stderr)

    def test_coding_only_preserves_existing_enriched_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "in.csv"
            step1_path = Path(td) / "step1.csv"
            step2_path = Path(td) / "step2.csv"
            with open(in_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=[
                        "task_id",
                        "origin_dataset_id",
                        "origin_dataset",
                        "avg_human_completion_time",
                    ],
                )
                w.writeheader()
                w.writerow(
                    {
                        "task_id": "t1",
                        "origin_dataset_id": "choice_0",
                        "origin_dataset": "coding_mcq",
                        "avg_human_completion_time": "0-0.1",
                    }
                )
                w.writerow(
                    {
                        "task_id": "t2",
                        "origin_dataset_id": "mbpp_61",
                        "origin_dataset": "MBPP",
                        "avg_human_completion_time": "0.5-2.5",
                    }
                )

            with (
                mock.patch.object(
                    enrich_coding_tasks,
                    "build_local_csv_lookup",
                    return_value={"choice_0": ("mcq question", "2", "")},
                ),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "enrich_coding_tasks.py",
                        "--input",
                        str(in_path),
                        "--output",
                        str(step1_path),
                        "--only",
                        "coding_mcq",
                    ],
                ),
            ):
                rc = enrich_coding_tasks.main()
            self.assertEqual(rc, 0)

            fake_mbpp = {"61": ("mbpp question", "def f(): pass", '["assert True"]')}
            with (
                mock.patch.object(
                    enrich_coding_tasks, "build_hf_lookup", return_value=fake_mbpp
                ),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "enrich_coding_tasks.py",
                        "--input",
                        str(step1_path),
                        "--output",
                        str(step2_path),
                        "--only",
                        "MBPP",
                    ],
                ),
            ):
                rc = enrich_coding_tasks.main()
            self.assertEqual(rc, 0)

            with open(step2_path, newline="", encoding="utf-8") as f:
                by_id = {r["task_id"]: r for r in csv.DictReader(f)}
            self.assertTrue(by_id["t1"]["question"])
            self.assertEqual(by_id["t1"]["correct_answer"], "2")
            self.assertEqual(by_id["t2"]["question"], "mbpp question")
            self.assertEqual(by_id["t2"]["correct_answer"], "def f(): pass")
            self.assertEqual(by_id["t2"]["tests"], '["assert True"]')

    def test_search_only_preserves_existing_enriched_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "in.csv"
            step1_path = Path(td) / "step1.csv"
            step2_path = Path(td) / "step2.csv"
            with open(in_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=[
                        "task_id",
                        "origin_dataset_id",
                        "origin_dataset",
                        "avg_human_completion_time",
                    ],
                )
                w.writeheader()
                w.writerow(
                    {
                        "task_id": "s1",
                        "origin_dataset_id": "4648920",
                        "origin_dataset": "PopQA",
                        "avg_human_completion_time": "0-0.1",
                    }
                )
                w.writerow(
                    {
                        "task_id": "s2",
                        "origin_dataset_id": "simple_qa_test_0",
                        "origin_dataset": "SimpleQA",
                        "avg_human_completion_time": "0-0.1",
                    }
                )

            with (
                mock.patch.object(
                    enrich_search_tasks,
                    "build_id_lookup",
                    return_value={"4648920": ("PopQA Q", "Iran")},
                ),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "enrich_search_tasks.py",
                        "--input",
                        str(in_path),
                        "--output",
                        str(step1_path),
                        "--only",
                        "PopQA",
                    ],
                ),
            ):
                rc = enrich_search_tasks.main()
            self.assertEqual(rc, 0)

            with (
                mock.patch.object(
                    enrich_search_tasks,
                    "build_index_lookup",
                    return_value={0: ("SimpleQA Q", "1989")},
                ),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "enrich_search_tasks.py",
                        "--input",
                        str(step1_path),
                        "--output",
                        str(step2_path),
                        "--only",
                        "SimpleQA",
                    ],
                ),
            ):
                rc = enrich_search_tasks.main()
            self.assertEqual(rc, 0)

            with open(step2_path, newline="", encoding="utf-8") as f:
                by_id = {r["task_id"]: r for r in csv.DictReader(f)}
            self.assertEqual(by_id["s1"]["question"], "PopQA Q")
            self.assertEqual(by_id["s1"]["correct_answer"], "Iran")
            self.assertEqual(by_id["s2"]["question"], "SimpleQA Q")
            self.assertEqual(by_id["s2"]["correct_answer"], "1989")

    def test_search_index_prefix_prevents_silent_misalignment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "in.csv"
            out_path = Path(td) / "out.csv"
            with open(in_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=[
                        "task_id",
                        "origin_dataset_id",
                        "origin_dataset",
                        "avg_human_completion_time",
                    ],
                )
                w.writeheader()
                w.writerow(
                    {
                        "task_id": "valid",
                        "origin_dataset_id": "simple_qa_test_0",
                        "origin_dataset": "SimpleQA",
                        "avg_human_completion_time": "0-0.1",
                    }
                )
                w.writerow(
                    {
                        "task_id": "short_prefix",
                        "origin_dataset_id": "simpleqa_test_1234",
                        "origin_dataset": "SimpleQA",
                        "avg_human_completion_time": "0-0.1",
                    }
                )

            fake_simpleqa = {
                0: ("Valid Q", "Valid A"),
                234: ("Wrong row 234", "Wrong A"),
            }
            with (
                mock.patch.object(
                    enrich_search_tasks, "build_index_lookup", return_value=fake_simpleqa
                ),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "enrich_search_tasks.py",
                        "--input",
                        str(in_path),
                        "--output",
                        str(out_path),
                    ],
                ),
            ):
                rc = enrich_search_tasks.main()
            self.assertEqual(rc, 0)

            with open(out_path, newline="", encoding="utf-8") as f:
                by_id = {r["task_id"]: r for r in csv.DictReader(f)}
            self.assertEqual(by_id["valid"]["question"], "Valid Q")
            self.assertEqual(by_id["short_prefix"]["question"], "")

    def test_search_index_prefix_handles_non_numeric_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "in.csv"
            out_path = Path(td) / "out.csv"
            with open(in_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=[
                        "task_id",
                        "origin_dataset_id",
                        "origin_dataset",
                        "avg_human_completion_time",
                    ],
                )
                w.writeheader()
                w.writerow(
                    {
                        "task_id": "bad_int",
                        "origin_dataset_id": "simple_qa_test_abc",
                        "origin_dataset": "SimpleQA",
                        "avg_human_completion_time": "0-0.1",
                    }
                )
                w.writerow(
                    {
                        "task_id": "no_prefix",
                        "origin_dataset_id": "42",
                        "origin_dataset": "SimpleQA",
                        "avg_human_completion_time": "0-0.1",
                    }
                )

            with (
                mock.patch.object(
                    enrich_search_tasks,
                    "build_index_lookup",
                    return_value={0: ("Valid Q", "Valid A")},
                ),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "enrich_search_tasks.py",
                        "--input",
                        str(in_path),
                        "--output",
                        str(out_path),
                    ],
                ),
            ):
                rc = enrich_search_tasks.main()
            self.assertEqual(rc, 0)

            with open(out_path, newline="", encoding="utf-8") as f:
                by_id = {r["task_id"]: r for r in csv.DictReader(f)}
            self.assertEqual(by_id["bad_int"]["question"], "")
            self.assertEqual(by_id["no_prefix"]["question"], "")

    def test_hf_token_respects_hf_home_without_resource_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hf_home = Path(td) / "custom_hf_home"
            hf_home.mkdir()
            (hf_home / "token").write_text("hf_test_token_123\n", encoding="utf-8")
            empty_home = Path(td) / "empty_home"
            empty_home.mkdir()

            env = os.environ.copy()
            env.pop("HF_TOKEN", None)
            env.pop("HUGGING_FACE_HUB_TOKEN", None)
            env.pop("HF_TOKEN_PATH", None)
            env["HF_HOME"] = str(hf_home)
            env["HOME"] = str(empty_home)

            code = (
                f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "import enrich_coding_tasks as ec, enrich_search_tasks as es; "
                "assert ec.hf_token() == 'hf_test_token_123', ec.hf_token(); "
                "assert es.hf_token() == 'hf_test_token_123', es.hf_token()"
            )
            proc = subprocess.run(
                [sys.executable, "-W", "error::ResourceWarning", "-c", code],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_only_flag_rejects_empty_argument_list(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "empty.csv"
            out_path = Path(td) / "out.csv"
            in_path.write_text(
                "task_id,origin_dataset_id,origin_dataset,avg_human_completion_time\n",
                encoding="utf-8",
            )
            for script in ("enrich_coding_tasks.py", "enrich_search_tasks.py"):
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / script),
                        "--input",
                        str(in_path),
                        "--output",
                        str(out_path),
                        "--only",
                    ],
                    cwd=td,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 2, msg=proc.stderr)
                self.assertIn("expected at least one argument", proc.stderr)


if __name__ == "__main__":
    unittest.main()
