# Copyright 2026 AlQuraishi Laboratory
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Tests for splitting targets across jobs (--shards) and per-category sampling.

Run with either:
    pytest tests/
    python3 tests/test_sharding.py
"""

import json
import os
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import of3_accuracy_comparison as acc  # noqa: E402


def fake_resolved(tmp: Path, sizes: dict[str, int], seed: int = 1) -> dict:
    rng = random.Random(seed)
    resolved = {"queries": {}}
    for cat, n in sizes.items():
        qs = {f"{cat}_{i}": {"chains": [{"chain_ids": ["A"] * rng.randint(1, 3),
                                         "sequence": "A" * rng.randint(50, 1500)}]} for i in range(n)}
        p = tmp / f"query_{cat}.json"
        p.write_text(json.dumps({"queries": qs}))
        resolved["queries"][cat] = p
    return resolved


def test_shards_cover_every_target_once_and_are_balanced():
    with tempfile.TemporaryDirectory() as d:
        resolved = fake_resolved(Path(d), {"monomer_protein": 334, "interface_protein_protein": 235,
                                           "monomer_rna": 15})
        shards = acc.shard_assignment(resolved, 8)
        assert shards == acc.shard_assignment(resolved, 8)            # deterministic
        pairs = [(c, n) for sh in shards for c, ns in sh.items() for n in ns]
        assert len(pairs) == 584 and len(set(pairs)) == 584           # each target exactly once
        queries = {c: json.loads(p.read_text())["queries"] for c, p in resolved["queries"].items()}
        loads = [sum(acc.query_size(queries[c][n]) for c, ns in sh.items() for n in ns) for sh in shards]
        assert len(shards) == 8
        assert (max(loads) - min(loads)) / max(loads) < 0.02           # within 2% of each other


def test_more_shards_than_targets_drops_empty_shards():
    with tempfile.TemporaryDirectory() as d:
        resolved = fake_resolved(Path(d), {"monomer_rna": 3})
        shards = acc.shard_assignment(resolved, 8)
        assert len(shards) == 3


def test_query_size_counts_chain_copies():
    q = {"chains": [{"chain_ids": ["A", "B"], "sequence": "A" * 100},
                    {"chain_ids": ["C"], "sequence": None}]}
    assert acc.query_size(q) == 2 * 100 + 30


def make_bundle(tmp: Path, sizes: dict[str, int]) -> Path:
    bundle = tmp / "bundle"
    bundle.mkdir()
    queries, lines = {}, ["group,query"]
    for cat, n in sizes.items():
        for i in range(n):
            name = f"{cat[:4].upper()}{i:03d}"
            queries[name] = {"chains": [{"chain_ids": ["A"], "sequence": "A" * 100}]}
            lines.append(f"{cat},{name}")
    (bundle / "query.json").write_text(json.dumps({"queries": queries}))
    (bundle / "selection.csv").write_text("\n".join(lines) + "\n")
    (bundle / "runner.yaml").write_text("experiment_settings: {}\n")
    return bundle


def test_per_category_sampling_is_reproducible_and_capped():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        bundle = make_bundle(tmp, {"monomer_protein": 50, "monomer_rna": 5})
        r1 = acc.resolve_bundle(bundle, "all", [0, 1], tmp / "out1", per_category=20, sample_seed=0)
        r2 = acc.resolve_bundle(bundle, "all", [0, 1], tmp / "out2", per_category=20, sample_seed=0)
        r3 = acc.resolve_bundle(bundle, "all", [0, 1], tmp / "out3", per_category=20, sample_seed=1)

        def names(r, cat):
            return sorted(json.loads(Path(r["queries"][cat]).read_text())["queries"])

        assert len(names(r1, "monomer_protein")) == 20
        assert len(names(r1, "monomer_rna")) == 5                       # fewer than N: keep all
        assert names(r1, "monomer_protein") == names(r2, "monomer_protein")
        assert names(r1, "monomer_protein") != names(r3, "monomer_protein")
        targets = (tmp / "out1" / "inputs" / "targets.csv").read_text().splitlines()
        assert targets[0] == "category,query" and len(targets) == 26


def test_pending_lists_only_unfinished_targets():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        q = {"seeds": [0, 1], "queries": {"AAA": {"chains": []}, "BBB": {"chains": []}, "CCC": {"chains": []}}}
        (tmp / "q.json").write_text(json.dumps(q))
        pred = tmp / "pred"
        for name, n_models in [("AAA", 4), ("BBB", 2)]:        # AAA finished (2 seeds x 2 samples), BBB partial
            for k in range(n_models):
                seed_dir = pred / name / f"seed_{k // 2}"
                seed_dir.mkdir(parents=True, exist_ok=True)
                (seed_dir / f"{name}_seed_{k // 2}_sample_{k % 2 + 1}_model.cif").write_text("x")
        assert acc.finished_targets(pred, 4) == {"AAA"}

        class A:  # minimal argparse stand-in
            query_json, pred_dir, expected, out, list, only = str(tmp / "q.json"), str(pred), 4, str(tmp / "o.json"), False, None
        assert acc.pending(A) == 0
        assert sorted(json.loads((tmp / "o.json").read_text())["queries"]) == ["BBB", "CCC"]
        assert json.loads((tmp / "o.json").read_text())["seeds"] == [0, 1]
        A.only = "CCC"
        assert acc.pending(A) == 0
        assert list(json.loads((tmp / "o.json").read_text())["queries"]) == ["CCC"]
        A.only = "AAA"                                           # finished: nothing to do
        assert acc.pending(A) == 3


def test_job_script_is_valid_bash():
    import argparse
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        resolved = fake_resolved(tmp, {"monomer_protein": 6, "interface_protein_protein": 4})
        resolved["runner"] = {"experiment_settings": {}}
        args = argparse.Namespace(seed_list=[0, 1], samples=2, checkpoint="/ckpt.pt", of3_env="of3",
                                  shards=2, reuse_existing=False, bundle="/bundle", bench_repo="/bench",
                                  conda_sh="/conda.sh", ost_env="ost", workers=4, account=None, partition=None,
                                  gres="gpu:1", time="01:00:00", sbatch_extra=[], module=None)
        jobs = acc.write_config_jobs({"name": "cand"}, resolved, args, tmp / "configs" / "cand")
        assert len(jobs) == 2
        for script in jobs.values():
            text = script.read_text()
            assert "ulimit -c 0" in text and " pending " in text
            # The exact marker failure_reasons() parses: '--- <category>: <target> alone ---'
            assert any(f'echo "--- {cat}: $name alone ---"' in text for cat in ("monomer_protein", "interface_protein_protein"))
            assert subprocess.run(["bash", "-n", str(script)]).returncode == 0


def test_provenance_records_the_full_uncommitted_diff():
    import argparse
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        repo = tmp / "of3"
        (repo / "openfold3").mkdir(parents=True)
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run([*git, "init", "-q"], check=True)
        n_files = 25
        for i in range(n_files):
            (repo / "openfold3" / f"m{i}.py").write_text("x = 0\n")
        (repo / "openfold3" / "__init__.py").write_text("")
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
        for i in range(n_files):
            (repo / "openfold3" / f"m{i}.py").write_text("x = 1\n")
        (repo / "openfold3" / "new.py").write_text("")

        resolved = fake_resolved(tmp, {"monomer_rna": 1})
        resolved["runner"] = {"experiment_settings": {}}
        args = argparse.Namespace(seed_list=[0], samples=1, checkpoint="/ckpt.pt", of3_env="of3",
                                  shards=1, reuse_existing=False, bundle="/bundle", bench_repo="/bench",
                                  conda_sh="/conda.sh", ost_env="ost", workers=4, account=None, partition=None,
                                  gres="gpu:1", time="01:00:00", sbatch_extra=[], module=None)
        config_dir = tmp / "configs" / "cand"
        text = acc.write_config_jobs({"name": "cand"}, resolved, args, config_dir)["cand"].read_text()
        lines = text.splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith("python3 -c 'import openfold3"))
        end = next(i for i, line in enumerate(lines) if "provenance.diff) | tee" in line)
        subprocess.run(["bash", "-c", "\n".join(lines[start:end + 1])], check=True, capture_output=True,
                       env={**os.environ, "PYTHONPATH": str(repo)})
        provenance = (config_dir / "provenance.txt").read_text()
        assert provenance.count("OF3_DIRTY  M ") == n_files and "OF3_DIRTY ?? openfold3/new.py" in provenance
        assert (config_dir / "provenance.diff").read_text().count("+x = 1") == n_files


def test_failed_fetch_stops_a_branch_checkout():
    import argparse
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        repo = tmp / "of3"
        repo.mkdir()
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
        (repo / "f").write_text("x")
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
        subprocess.run([*git, "remote", "add", "origin", str(tmp / "unreachable")], check=True)
        commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        args = argparse.Namespace(of3_repo=str(repo), out_dir=tmp / "out")

        cfg = {"name": "branch", "git_ref": "main"}
        try:
            acc.prepare_checkout(cfg, args)
            raise AssertionError("a failed fetch must stop a checkout of a branch")
        except SystemExit as e:
            assert "fetch" in str(e)
        cfg = {"name": "sha", "git_ref": commit[:12]}            # present locally: no fetch needed
        acc.prepare_checkout(cfg, args)
        assert cfg["resolved_commit"] == commit


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)
