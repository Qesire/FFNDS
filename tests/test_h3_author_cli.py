import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from tools.h3_author_compare import cli


class H3AuthorRunnerTests(unittest.TestCase):
    def setUp(self):
        self.recipe = cli.read_json(cli.DEFAULT_CONFIG)

    def test_control_and_functional_share_original_arguments(self):
        control = cli.author_argv("author_m5", "example", 0, Path("/tmp/result"), self.recipe)
        candidate = cli.author_argv("functional_m5", "example", 0, Path("/tmp/result"), self.recipe)
        candidate[candidate.index("--name") + 1] = "author_m5"
        self.assertEqual(control, candidate)
        self.assertEqual(control[control.index("--rule") + 1], "paper")
        self.assertEqual(control[control.index("--route-from") + 1], "warmup")

    def test_offload_window_shares_one_group(self):
        cli.validate_recipe(self.recipe, "block_offload")
        recipe = copy.deepcopy(self.recipe)
        recipe["functional"]["layers"] = [25]
        with self.assertRaisesRegex(ValueError, "same two-block"):
            cli.validate_recipe(recipe, "block_offload")

    def test_wrong_record_call_rejected(self):
        self.recipe["functional"]["record_step"] = 6
        with self.assertRaisesRegex(ValueError, "last original dense"):
            cli.validate_recipe(self.recipe, "author")

    def test_budget_preserves_rows_but_allows_key_role_exchange(self):
        stats = {"all": .3, "cond_rows": .2, "tgt_rows": .4, "cond->cond": .1, "cond->tgt": .5}
        first = {"sparse_call_share": .8, "sparse_layers": stats, "all_layers": dict(stats)}
        second = copy.deepcopy(first)
        second["sparse_layers"]["cond->cond"] = .2
        second["sparse_layers"]["cond->tgt"] = .4
        self.assertTrue(cli.same_pair_budget(first, second))
        second["sparse_layers"]["all"] = .31
        self.assertFalse(cli.same_pair_budget(first, second))

    def test_modal_protection_is_part_of_control(self):
        self.recipe["author"]["rule"] = "flat"
        with self.assertRaisesRegex(ValueError, "protected"):
            cli.validate_recipe(self.recipe, "author")

    def test_case_media_identity_and_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = root / "cases/example"
            case.mkdir(parents=True)
            (case / "prompt.txt").write_text("Synthetic fixture only")
            media = root / "input.bin"
            media.write_bytes(b"original")
            (case / "request.json").write_text(json.dumps({"images": ["input.bin"], "num_frames": 2,
                                                         "height": 8, "width": 8}))
            before = cli.case_identity(root, "example")
            media.write_bytes(b"changed")
            self.assertNotEqual(cli.digest_object(before), cli.digest_object(cli.case_identity(root, "example")))
            media.unlink()
            with self.assertRaises(FileNotFoundError):
                cli.case_identity(root, "example")
            with self.assertRaises(ValueError):
                cli.case_identity(root, "../outside")

    def test_task_stops_if_dense_resource_gate_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            config.write_text(json.dumps(self.recipe))
            cases = root / "cases.txt"
            cases.write_text("case_a\ncase_b\n")
            args = argparse.Namespace(config=str(config), placement="author", case_list=str(cases),
                                      upstream_dir=str(root), seeds=[0], model_path="external-model",
                                      output=str(root / "results"), tasks_file=str(root / "tasks.jsonl"))
            with mock.patch.object(cli, "validate_upstream", return_value={"commit": "fixture"}), \
                    mock.patch.object(cli, "case_identity", side_effect=lambda upstream, name: {"case": name}):
                self.assertEqual(cli.create_matrix(args), 0)
                tasks = [json.loads(line) for line in Path(args.tasks_file).read_text().splitlines()]
                self.assertEqual(tasks[0]["arms"], ["dense", "author_m5", "functional_m5"])
                self.assertEqual(tasks[1]["arms"], ["dense", "functional_m5", "author_m5"])
                with mock.patch.object(cli.subprocess, "call", return_value=2) as launch:
                    self.assertEqual(cli.run_task(argparse.Namespace(tasks_file=args.tasks_file, task_id=0)), 2)
                    self.assertEqual(launch.call_count, 1)
                    command = launch.call_args.args[0]
                    self.assertEqual(command[command.index("--arm") + 1], "dense")
                with self.assertRaises(FileExistsError):
                    cli.create_matrix(args)

    def test_duplicate_seeds_cannot_launch_colliding_jobs(self):
        args = argparse.Namespace(config=str(cli.DEFAULT_CONFIG), placement="author", seeds=[0, 0])
        with self.assertRaisesRegex(ValueError, "unique"):
            cli.create_matrix(args)

    def test_replaced_npz_cannot_reuse_old_completed_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gen_dense.npz"
            path.write_bytes(b"original")
            receipt = {"arm": "dense", "artifacts": {path.name: {"bytes": path.stat().st_size,
                                                                 "sha256": cli.digest_file(path)}}}
            cli.verify_artifacts(Path(directory), receipt, suffix="npz")
            path.write_bytes(b"replaced")
            with self.assertRaisesRegex(RuntimeError, "recorded bytes"):
                cli.verify_artifacts(Path(directory), receipt, suffix="npz")


if __name__ == "__main__":
    unittest.main()
