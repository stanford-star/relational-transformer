import inspect
import json
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import yaml
from rt.rustler import preprocess

from rt.data import EvalDataset, RustlerDataset, get_tasks
from rt.data.datasets import _resolve_cutoff, process_batch
from rt.eval import build_evaluator, run_and_report, run_ensemble
from rt.model import RelationalTransformer
from rt.train import main as train_main


def _write_fake_embeddings(
    pre_db_dir: Path, embedder: str = "all-MiniLM-L12-v2", d_text: int = 384
) -> None:
    texts = json.loads((pre_db_dir / "text.json").read_text())
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((len(texts), d_text)).astype(np.float32)
    emb_bf16 = torch.from_numpy(emb).to(torch.bfloat16).view(torch.int16).numpy()
    (pre_db_dir / f"text_emb_{embedder}.bin").write_bytes(emb_bf16.tobytes())
    meta_path = pre_db_dir / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta.setdefault("text_embeddings", {})[embedder] = {
        "file": f"text_emb_{embedder}.bin",
        "d_text": d_text,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")


def _sample_one(
    pre_dir: Path,
    db_name: str,
    split: str,
    row: int,
    *,
    task_name: str = "task",
    ctx_size: int = 256,
    local_ctx_size: int = 128,
    bfs_width: int = 64,
    num_walks: int = 200,
    prefer_latest: bool = False,
    context_seed: int = 0,
    db_cutoff: str | int | None = None,
    max_f2p_nbrs: int = 5,
    allow_missing_targets: bool | None = None,
    p2f_latest: bool = False,
    p2f_stratify: bool = False,
    p2f_detail_dfs: bool = False,
    emit_p2f_stats: bool = False,
) -> dict[str, np.ndarray]:
    tasks = get_tasks(str(pre_dir), [(db_name, task_name)], (split,))
    allow_missing = (
        (split == "test") if allow_missing_targets is None else allow_missing_targets
    )
    ds = RustlerDataset(
        tasks=tasks,
        pre_dir=str(pre_dir),
        global_rank=0,
        local_rank=0,
        world_size=1,
        local_ctx_size_list=[min(local_ctx_size, ctx_size)],
        bfs_width_list=[bfs_width],
        num_walks=num_walks,
        walk_length=10,
        prefer_latest_list=[prefer_latest],
        mask_prob_max=0.0,
        embedder="all-MiniLM-L12-v2",
        d_text=384,
        shuffle_seed=0,
        context_seed=context_seed,
        items_per_task=-1,
        quiet=True,
        ignore_data_errors=False,
        mmap_populate=False,
        legacy_boolean=False,
        timeout_per_item=30.0,
        vector_db_path=None,
        db_cutoff=db_cutoff,
        max_f2p_nbrs=max_f2p_nbrs,
        allow_missing_targets=allow_missing,
        p2f_latest=p2f_latest,
        p2f_stratify=p2f_stratify,
        p2f_detail_dfs=p2f_detail_dfs,
        emit_p2f_stats=emit_p2f_stats,
    )
    info = json.loads((pre_dir / db_name / "table_info.json").read_text())
    cap = {"train": "Train", "val": "Val", "test": "Test"}[split]
    node_idx = info[f"{task_name}:{cap}"]["node_idx_offset"] + row
    batch = ds._process_batch(ds.sampler.batch_for_nodes_py([node_idx], 0, ctx_size))
    return {
        k: (v[0].float().numpy() if v.dtype == torch.bfloat16 else v[0].numpy())
        if isinstance(v, torch.Tensor)
        else v
        for k, v in batch.items()
    }


def test_max_f2p_nbrs_handles_seven_db_fkeys_and_four_task_fkeys(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2021, 1, 1)

    tables_manifest = {}
    for i in range(7):
        name = f"p{i}"
        pl.DataFrame(
            {"pk": [0, 1], "val": [float(i), float(i + 10)], "ts": [t0, t0]}
        ).write_parquet(ds_dir / "db" / f"{name}.parquet")
        tables_manifest[name] = {"pkey": "pk", "time_col": "ts"}

    child_cols = {"pk": [0, 1], "x": [1.0, 2.0], "ts": [t0, t0]}
    child_fkeys = {}
    for i in range(7):
        child_cols[f"fk{i}"] = [0, 1]
        child_fkeys[f"fk{i}"] = f"p{i}"
    pl.DataFrame(child_cols).write_parquet(ds_dir / "db" / "child.parquet")
    tables_manifest["child"] = {"pkey": "pk", "time_col": "ts", "fkeys": child_fkeys}

    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump({"name": "wide", "tables": tables_manifest})
    )

    train_df = pl.DataFrame(
        {
            "e0": [0, 1],
            "e1": [0, 1],
            "e2": [0, 1],
            "e3": [0, 1],
            "cutoff": [t0 + timedelta(days=1), t0 + timedelta(days=2)],
            "vis": [t0 + timedelta(days=1), t0 + timedelta(days=2)],
            "lt": [t0 + timedelta(days=2), t0 + timedelta(days=3)],
            "seed": pl.Series([11, 22], dtype=pl.UInt64),
            "y": [0.0, 1.0],
        }
    )
    test_df = pl.DataFrame(
        {
            "e0": [0],
            "e1": [0],
            "e2": [0],
            "e3": [0],
            "cutoff": [t0 + timedelta(days=5)],
            "vis": [t0 + timedelta(days=5)],
            "lt": pl.Series([None], dtype=pl.Datetime("us")),
            "seed": pl.Series([33], dtype=pl.UInt64),
            "y": pl.Series([None], dtype=pl.Float64),
        }
    )
    train_df.write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    test_df.write_parquet(ds_dir / "tasks" / "task" / "test.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "binary_classification",
                "entity_table": "child",
                "entity_col": "e0",
                "fkeys": {"e1": "p1", "e2": "p2", "e3": "p3"},
                "target_col": "y",
                "time_col": "vis",
                "label_time_col": "lt",
                "seed_col": "seed",
                "remove_columns": [["task", "vis"]],
            }
        )
    )

    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "wide")

    meta_path = pre_dir / "wide" / "meta.json"
    meta = json.loads(meta_path.read_text())
    assert meta["max_f2p_nbrs"] == 7

    with pytest.raises(
        BaseException,
        match="db wide has up to 7 f2p neighbors per node, exceeding max_f2p_nbrs=5",
    ):
        _sample_one(pre_dir, "wide", "test", 0, ctx_size=128)

    sample = _sample_one(pre_dir, "wide", "test", 0, ctx_size=128, max_f2p_nbrs=7)
    assert sample["f2p_nbr_idxs"].shape == (128, 7)
    f2p_row = sample["f2p_nbr_idxs"][0]
    assert int((f2p_row >= 0).sum()) == 4
    valid_f2p = sample["f2p_nbr_idxs"][~sample["is_padding"]]
    assert int((valid_f2p >= 0).sum(axis=-1).max()) == 7

    col_index = json.loads((pre_dir / "wide" / "column_index.json").read_text())
    assert "vis of task" not in col_index
    assert "lt of task" not in col_index
    assert "seed of task" not in col_index
    assert "cutoff of task" in col_index

    meta.pop("max_f2p_nbrs")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    with pytest.raises(
        BaseException, match="7 f2p neighbors, exceeding max_f2p_nbrs=5"
    ):
        _sample_one(pre_dir, "wide", "test", 0, ctx_size=128)


def test_microsecond_db_and_label_time_and_fresh_context_unquotable_test(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t = datetime(2022, 6, 1, 12, 0, 0, 500_000)
    us = timedelta(microseconds=1)

    pl.DataFrame(
        {"pk": [0], "name": ["e0"], "published_time": [datetime(2022, 1, 1)]}
    ).write_parquet(ds_dir / "db" / "entities.parquet")
    pl.DataFrame(
        {
            "pk": [0, 1, 2, 3],
            "eid": [0, 0, 0, 0],
            "val": [10.0, 20.0, 30.0, 40.0],
            "published_time": [t - us, t, t + us, t + timedelta(days=5)],
        }
    ).write_parquet(ds_dir / "db" / "events.parquet")
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "micro",
                "val_timestamp": t.isoformat(timespec="microseconds"),
                "tables": {
                    "entities": {"pkey": "pk", "time_col": "published_time"},
                    "events": {
                        "pkey": "pk",
                        "time_col": "published_time",
                        "fkeys": {"eid": "entities"},
                    },
                },
            }
        )
    )

    train_df = pl.DataFrame(
        {
            "eid": [0, 0],
            "cutoff": [t - timedelta(days=2), t - timedelta(days=1)],
            "vis": [t - timedelta(days=2), t - timedelta(days=1)],
            "lt": [t, t + us],
            "seed": pl.Series([1, 2], dtype=pl.UInt64),
            "y": [100.0, 200.0],
        }
    )
    test_df = pl.DataFrame(
        {
            "eid": [0, 0],
            "cutoff": [t, t + timedelta(days=10)],
            "vis": [t, t + timedelta(days=10)],
            "lt": pl.Series([None, None], dtype=pl.Datetime("us")),
            "seed": pl.Series([3, 4], dtype=pl.UInt64),
            "y": pl.Series([None, None], dtype=pl.Float64),
        }
    )
    train_df.write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    test_df.write_parquet(ds_dir / "tasks" / "task" / "test.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "regression",
                "entity_table": "entities",
                "entity_col": "eid",
                "target_col": "y",
                "time_col": "vis",
                "label_time_col": "lt",
                "seed_col": "seed",
                "remove_columns": [["task", "vis"]],
            }
        )
    )

    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "micro")

    info = json.loads((pre_dir / "micro" / "table_info.json").read_text())
    ev_off = info["events:Db"]["node_idx_offset"]
    tr_off = info["task:Train"]["node_idx_offset"]
    te_off = info["task:Test"]["node_idx_offset"]
    assert tr_off < te_off

    s0 = _sample_one(pre_dir, "micro", "test", 0, ctx_size=128)
    seen0 = set(s0["node_idxs"][~s0["is_padding"]].tolist())
    assert ev_off + 0 in seen0
    assert ev_off + 1 in seen0
    assert ev_off + 2 not in seen0
    assert ev_off + 3 not in seen0
    assert tr_off + 0 in seen0
    assert tr_off + 1 not in seen0
    assert te_off + 1 not in seen0

    s1 = _sample_one(pre_dir, "micro", "test", 1, ctx_size=128)
    seen1 = set(s1["node_idxs"][~s1["is_padding"]].tolist())
    assert ev_off + 3 in seen1
    assert tr_off + 0 in seen1
    assert tr_off + 1 in seen1
    assert te_off + 0 not in seen1

    s1_iso = _sample_one(
        pre_dir,
        "micro",
        "test",
        1,
        ctx_size=128,
        db_cutoff=t.isoformat(timespec="microseconds") + "Z",
    )
    seen1_iso = set(s1_iso["node_idxs"][~s1_iso["is_padding"]].tolist())
    assert ev_off + 0 in seen1_iso
    assert ev_off + 1 in seen1_iso
    assert ev_off + 2 not in seen1_iso
    assert ev_off + 3 not in seen1_iso
    assert tr_off + 0 in seen1_iso
    assert tr_off + 1 not in seen1_iso

    t_utc = t.replace(tzinfo=timezone.utc)
    t_us = int(t_utc.timestamp() * 1_000_000)
    assert s0["timestamps"][0] == int(t_utc.timestamp())
    ts_raw = (pre_dir / "micro" / "timestamps_us.bin").read_bytes()
    ts_vals = struct.unpack(f"<{len(ts_raw) // 8}q", ts_raw)
    assert ts_vals[ev_off + 1] == t_us
    assert ts_vals[ev_off + 1] + 1 == ts_vals[ev_off + 2]


def test_grouped_split_always_quotable_train_and_non_transductive_test(
    tmp_path: Path,
) -> None:
    t = datetime(2022, 1, 10)

    def build_and_sample(
        test_rows: pl.DataFrame, target_pos: int, tag: str
    ) -> dict[str, np.ndarray]:
        ds_dir = tmp_path / f"ds_{tag}"
        (ds_dir / "db").mkdir(parents=True)
        (ds_dir / "tasks" / "task").mkdir(parents=True)
        pl.DataFrame(
            {
                "pk": [0, 1, 2, 3],
                "feat": [1.0, 2.0, 3.0, 4.0],
                "published_time": [t] * 4,
            }
        ).write_parquet(ds_dir / "db" / "items.parquet")
        (ds_dir / "manifest.yaml").write_text(
            yaml.safe_dump(
                {
                    "name": "grp",
                    "val_timestamp": t.isoformat(timespec="microseconds"),
                    "tables": {"items": {"pkey": "pk", "time_col": "published_time"}},
                }
            )
        )
        train_df = pl.DataFrame(
            {
                "iid": [0, 1],
                "cutoff": [t, t],
                "vis": [t, t],
                "lt": [t, t],
                "seed": pl.Series([100, 200], dtype=pl.UInt64),
                "qfeat": [10.0, 20.0],
                "y": [0.0, 1.0],
            }
        )
        train_df.write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
        test_rows.write_parquet(ds_dir / "tasks" / "task" / "test.parquet")
        (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
            yaml.safe_dump(
                {
                    "name": "task",
                    "kind": "forecast",
                    "task_type": "binary_classification",
                    "entity_table": "items",
                    "entity_col": "iid",
                    "target_col": "y",
                    "time_col": "vis",
                    "label_time_col": "lt",
                    "seed_col": "seed",
                    "remove_columns": [["task", "vis"]],
                }
            )
        )
        pre_dir = tmp_path / f"pre_{tag}"
        preprocess(str(ds_dir), str(pre_dir), source="test")
        _write_fake_embeddings(pre_dir / "grp")
        info = json.loads((pre_dir / "grp" / "table_info.json").read_text())
        te_off = info["task:Test"]["node_idx_offset"]
        tr_off = info["task:Train"]["node_idx_offset"]
        sample = _sample_one(
            pre_dir, "grp", "test", target_pos, ctx_size=64, prefer_latest=True
        )
        seen = set(sample["node_idxs"][~sample["is_padding"]].tolist())
        assert tr_off in seen or (tr_off + 1) in seen
        other_tests = {te_off + i for i in range(test_rows.height) if i != target_pos}
        assert seen.isdisjoint(other_tests)
        target_id = te_off + target_pos
        norm_nodes = np.where(
            sample["node_idxs"] == target_id, -999, sample["node_idxs"]
        )
        sample["norm_nodes"] = norm_nodes
        return sample

    row_a = pl.DataFrame(
        {
            "iid": [2],
            "cutoff": [t],
            "vis": [t],
            "lt": pl.Series([None], dtype=pl.Datetime("us")),
            "seed": pl.Series([300], dtype=pl.UInt64),
            "qfeat": [30.0],
            "y": pl.Series([None], dtype=pl.Float64),
        }
    )
    row_b = pl.DataFrame(
        {
            "iid": [3],
            "cutoff": [t],
            "vis": [t],
            "lt": pl.Series([None], dtype=pl.Datetime("us")),
            "seed": pl.Series([400], dtype=pl.UInt64),
            "qfeat": [40.0],
            "y": pl.Series([None], dtype=pl.Float64),
        }
    )
    alone = build_and_sample(row_a, 0, "alone")
    with_b_after = build_and_sample(pl.concat([row_a, row_b]), 0, "after")
    with_b_before = build_and_sample(pl.concat([row_b, row_a]), 1, "before")
    for other in (with_b_after, with_b_before):
        for k in (
            "norm_nodes",
            "col_name_idxs",
            "sem_types",
            "number_values",
            "datetime_values",
            "is_targets",
        ):
            np.testing.assert_array_equal(alone[k], other[k])


def test_val_timestamp_pre_freeze_stats_and_ensure_emittable(tmp_path: Path) -> None:
    t0 = datetime(2022, 1, 1, 0, 0, 0)
    t_freeze = datetime(2022, 1, 2, 12, 0, 0, 500_000)
    us = timedelta(microseconds=1)

    def run_pre(
        post_val: float, post_const: str, tag: str
    ) -> tuple[dict[str, np.ndarray], dict[str, int]]:
        ds_dir = tmp_path / f"ds_{tag}"
        (ds_dir / "db").mkdir(parents=True)
        (ds_dir / "tasks" / "task").mkdir(parents=True)
        pl.DataFrame(
            {
                "pk": [0, 1, 2],
                "x": [1.0, 3.0, post_val],
                "c": ["same", "same", post_const],
                "published_time": [t0, t_freeze, t_freeze + us],
            }
        ).write_parquet(ds_dir / "db" / "items.parquet")
        (ds_dir / "manifest.yaml").write_text(
            yaml.safe_dump(
                {
                    "name": "stats",
                    "val_timestamp": t_freeze.isoformat(timespec="microseconds"),
                    "tables": {"items": {"pkey": "pk", "time_col": "published_time"}},
                }
            )
        )
        train_df = pl.DataFrame(
            {
                "iid": [0, 1],
                "cutoff": [t0, t_freeze],
                "vis": [t0, t_freeze],
                "lt": [t0 + timedelta(hours=1), t_freeze + timedelta(hours=1)],
                "seed": pl.Series([1, 2], dtype=pl.UInt64),
                "y": [0.0, 1.0],
            }
        )
        train_df.write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
        (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
            yaml.safe_dump(
                {
                    "name": "task",
                    "kind": "forecast",
                    "task_type": "binary_classification",
                    "entity_table": "items",
                    "entity_col": "iid",
                    "target_col": "y",
                    "time_col": "vis",
                    "label_time_col": "lt",
                    "seed_col": "seed",
                    "remove_columns": [["task", "vis"]],
                }
            )
        )
        pre_dir = tmp_path / f"pre_{tag}"
        preprocess(str(ds_dir), str(pre_dir), source="test")
        _write_fake_embeddings(pre_dir / "stats")
        col_idx = json.loads((pre_dir / "stats" / "column_index.json").read_text())
        sample = _sample_one(pre_dir, "stats", "train", 1, ctx_size=64)
        return sample, col_idx

    s1, cols1 = run_pre(5.0, "same", "base")
    s2, cols2 = run_pre(1e6, "changed_after_freeze", "mutated")
    assert "c of items" not in cols1
    assert "c of items" not in cols2
    np.testing.assert_array_equal(s1["number_values"], s2["number_values"])


def test_legacy_v1_sidecar_absence_and_checkpoint_load(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2022, 1, 1)
    pl.DataFrame({"pk": [0, 1], "x": [1.0, 2.0], "ts": [t0, t0]}).write_parquet(
        ds_dir / "db" / "items.parquet"
    )
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {"name": "legacy", "tables": {"items": {"pkey": "pk", "time_col": "ts"}}}
        )
    )
    pl.DataFrame(
        {
            "iid": [0, 1],
            "ts": [t0 + timedelta(days=1), t0 + timedelta(days=2)],
            "y": [0.0, 1.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    pl.DataFrame(
        {
            "iid": [0],
            "ts": [t0 + timedelta(days=3)],
            "y": pl.Series([None], dtype=pl.Float64),
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "test.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "binary_classification",
                "entity_table": "items",
                "entity_col": "iid",
                "target_col": "y",
                "time_col": "ts",
            }
        )
    )
    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "legacy")
    for sidecar in ("timestamps_us.bin", "label_times_us.bin", "node_seeds.bin"):
        (pre_dir / "legacy" / sidecar).unlink(missing_ok=True)
    sample = _sample_one(pre_dir, "legacy", "train", 1, ctx_size=32, max_f2p_nbrs=5)
    assert sample["f2p_nbr_idxs"].shape == (32, 5)
    assert not sample["is_padding"][0]

    info = json.loads((pre_dir / "legacy" / "table_info.json").read_text())
    node_idx = info["task:Train"]["node_idx_offset"] + 1
    test_node_idx = info["task:Test"]["node_idx_offset"]
    tasks = get_tasks(str(pre_dir), [("legacy", "task")], ("train",))
    test_tasks = get_tasks(str(pre_dir), [("legacy", "task")], ("test",))
    batches = {}
    test_batch_5 = None
    for width in (5, 8, 16):
        ds = RustlerDataset(
            tasks=tasks,
            pre_dir=str(pre_dir),
            global_rank=0,
            local_rank=0,
            world_size=1,
            local_ctx_size_list=[32],
            bfs_width_list=[64],
            num_walks=200,
            walk_length=10,
            prefer_latest_list=[False],
            mask_prob_max=0.0,
            embedder="all-MiniLM-L12-v2",
            d_text=384,
            shuffle_seed=0,
            context_seed=0,
            items_per_task=-1,
            quiet=True,
            ignore_data_errors=False,
            mmap_populate=False,
            legacy_boolean=False,
            timeout_per_item=30.0,
            vector_db_path=None,
            db_cutoff=None,
            max_f2p_nbrs=width,
            allow_missing_targets=False,
            p2f_latest=False,
            p2f_stratify=False,
            p2f_detail_dfs=False,
            emit_p2f_stats=False,
        )
        batch = ds._process_batch(ds.sampler.batch_for_nodes_py([node_idx], 0, 32))
        assert batch["f2p_nbr_idxs"].shape == (1, 32, width)
        batches[width] = batch
        if width == 5:
            ds_test = RustlerDataset(
                tasks=test_tasks,
                pre_dir=str(pre_dir),
                global_rank=0,
                local_rank=0,
                world_size=1,
                local_ctx_size_list=[32],
                bfs_width_list=[64],
                num_walks=200,
                walk_length=10,
                prefer_latest_list=[False],
                mask_prob_max=0.0,
                embedder="all-MiniLM-L12-v2",
                d_text=384,
                shuffle_seed=0,
                context_seed=0,
                items_per_task=-1,
                quiet=True,
                ignore_data_errors=False,
                mmap_populate=False,
                legacy_boolean=False,
                timeout_per_item=30.0,
                vector_db_path=None,
                db_cutoff=None,
                max_f2p_nbrs=5,
                allow_missing_targets=True,
                p2f_latest=False,
                p2f_stratify=False,
                p2f_detail_dfs=False,
                emit_p2f_stats=False,
            )
            test_batch_5 = ds_test._process_batch(
                ds_test.sampler.batch_for_nodes_py([test_node_idx], 0, 32)
            )
            assert bool(test_batch_5["is_targets"][0, 0])
            assert not bool(test_batch_5["is_padding"][0, 0])

    for repo in ("stanford-star/rt-j", "stanford-star/rt-plurel"):
        try:
            net = RelationalTransformer.from_pretrained(
                repo, device="cpu", compile=False
            )
        except (OSError, ValueError) as e:
            pytest.skip(f"checkpoint {repo} unavailable offline: {e}")
        assert net.d_model == 512
        assert len(net.blocks) == 12
        net = net.eval().to(torch.bfloat16)
        with torch.inference_mode():
            loss_5, yhat_5, _, _ = net(batches[5], return_embeddings=False)
            assert torch.isfinite(loss_5)
            for width in (8, 16):
                loss_w, yhat_w, _, _ = net(batches[width], return_embeddings=False)
                torch.testing.assert_close(loss_w, loss_5, atol=0.0, rtol=0.0)
                torch.testing.assert_close(
                    yhat_w["number"], yhat_5["number"], atol=0.0, rtol=0.0
                )
            _, yhat_null, _, _ = net(test_batch_5, return_embeddings=False)
            assert torch.isfinite(yhat_null["number"]).all()


def test_example_jobs_match_core_signatures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent))
    from examples.eval.legacy import CONTEXT as legacy_context
    from examples.eval.plan import rt_j_jobs as eval_jobs
    from examples.finetune.run import eval_args, train_args
    from examples.icl.run import main as icl_run_main
    from examples.icl.tune import jobs as tune_jobs
    from examples.pretrain.phases import rt_j_jobs as pretrain_jobs
    from rt.eval import main as eval_main
    from rt.eval.legacy import run as legacy_run
    from rt.train import main as train_main

    def check(fn, kwargs):
        sig = inspect.signature(fn)
        unknown = set(kwargs) - set(sig.parameters)
        missing = {
            name
            for name, p in sig.parameters.items()
            if name not in kwargs and p.default is inspect.Parameter.empty
        }
        assert not unknown, f"{fn.__qualname__}: unknown {unknown}"
        assert not missing, f"{fn.__qualname__}: missing {missing}"

    for job in pretrain_jobs():
        check(train_main, job.args)
    for job in eval_jobs():
        check(eval_main, job.args)
    monkeypatch.setenv("RT_PRE_DIR", "/tmp/pre")
    monkeypatch.setenv("RT_OUT_ROOT", "/tmp/out")
    for job in tune_jobs(
        ckpt="stanford-star/rt-j",
        grid_stem="tune-rt-j--{db}--{table}",
        task_list=[("rel-f1", "driver-dnf")],
    ):
        check(eval_main, job.args)
    check(
        legacy_run,
        {
            "model_for_task": lambda _: None,
            "out_dir": "o",
            "pre_dir": "p",
            "db_task_list": "l",
            **legacy_context,
        },
    )
    assert "max_f2p_nbrs" in inspect.signature(icl_run_main).parameters
    check(
        train_main,
        train_args(
            task_type="clf",
            load_ckpt_path=None,
            db="d",
            task="t",
            train_splits=["train"],
            pre_dir="p",
            tokens_per_gpu=2**17,
            num_workers=2,
            eval_num_workers=2,
            total_steps=100,
            early_stop_after_steps=None,
            eval_freq=None,
            eval_splits=[],
            eval_rows=1024,
            eval_ensemble_size=1,
            seed=0,
            project="p",
            run_id="r",
            run_name="r",
            out_root="o",
        ),
    )
    check(
        eval_main,
        eval_args(
            load_ckpt_path="c",
            db="d",
            task="t",
            pre_dir="p",
            num_workers=2,
            splits=["test"],
            val_items=None,
            test_items=100,
            ctx_size_list=[1024],
            grid=[(1024, 256, False)],
            val_ensemble_size=1,
            test_ensemble_size=1,
            shuffle_seed=0,
            project="p",
            run_id="r",
            run_name="r",
            out_root="o",
        ),
    )


def test_fail_loud_invariants(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2022, 1, 1)
    pl.DataFrame({"pk": [0, 1], "x": [1.0, 2.0], "ts": [t0, t0]}).write_parquet(
        ds_dir / "db" / "items.parquet"
    )
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {"name": "inv", "tables": {"items": {"pkey": "pk", "time_col": "ts"}}}
        )
    )
    train_df = pl.DataFrame(
        {
            "iid": [0, 1],
            "ts": [t0 + timedelta(days=1), t0 + timedelta(days=2)],
            "lt": [t0 + timedelta(days=2), t0 + timedelta(days=3)],
            "seed": pl.Series([1, 2], dtype=pl.UInt64),
            "y": [0.0, 1.0],
        }
    )
    train_df.write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    base_task_manifest = {
        "name": "task",
        "kind": "forecast",
        "task_type": "binary_classification",
        "entity_table": "items",
        "entity_col": "iid",
        "target_col": "y",
        "time_col": "ts",
        "label_time_col": "lt",
        "seed_col": "seed",
    }

    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump({**base_task_manifest, "remove_columns": [["task", "y"]]})
    )
    with pytest.raises(BaseException, match="must not drop target_col y"):
        preprocess(str(ds_dir), str(tmp_path / "pre_drop_target"), source="test")

    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump({**base_task_manifest, "label_time_col": "missing_lt"})
    )
    with pytest.raises(BaseException, match="label_time_col missing_lt is missing"):
        preprocess(str(ds_dir), str(tmp_path / "pre_missing_lt"), source="test")

    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump({**base_task_manifest, "seed_col": "missing_seed"})
    )
    with pytest.raises(BaseException, match="seed_col missing_seed is missing"):
        preprocess(str(ds_dir), str(tmp_path / "pre_missing_seed"), source="test")

    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(base_task_manifest)
    )
    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "inv")

    with pytest.raises(BaseException, match="max_f2p_nbrs must be >= 1"):
        _sample_one(pre_dir, "inv", "train", 0, ctx_size=32, max_f2p_nbrs=0)

    for bad_cutoff in ("not-a-timestamp", True, 1.5):
        with pytest.raises(ValueError, match="invalid db_cutoff"):
            _resolve_cutoff(bad_cutoff, "inv", str(pre_dir))

    tasks = get_tasks(str(pre_dir), [("inv", "task")], ("train",))
    ds = RustlerDataset(
        tasks=tasks,
        pre_dir=str(pre_dir),
        global_rank=0,
        local_rank=0,
        world_size=1,
        local_ctx_size_list=[32],
        bfs_width_list=[64],
        num_walks=200,
        walk_length=10,
        prefer_latest_list=[False],
        mask_prob_max=0.0,
        embedder="all-MiniLM-L12-v2",
        d_text=384,
        shuffle_seed=0,
        context_seed=0,
        items_per_task=-1,
        quiet=True,
        ignore_data_errors=False,
        mmap_populate=False,
        legacy_boolean=False,
        timeout_per_item=30.0,
        vector_db_path=None,
        db_cutoff=None,
        max_f2p_nbrs=5,
        allow_missing_targets=False,
        p2f_latest=False,
        p2f_stratify=False,
        p2f_detail_dfs=False,
        emit_p2f_stats=False,
    )
    info = json.loads((pre_dir / "inv" / "table_info.json").read_text())
    node_idx = info["task:Train"]["node_idx_offset"]
    raw_batch = ds.sampler.batch_for_nodes_py([node_idx], 0, 32)
    with pytest.raises(
        AssertionError, match="batch max_f2p_nbrs=5 does not match expected 7"
    ):
        process_batch(raw_batch, 384, 7)

    for sidecar in ("timestamps_us.bin", "label_times_us.bin", "node_seeds.bin"):
        p = pre_dir / "inv" / sidecar
        orig = p.read_bytes()
        p.write_bytes(orig[:-1])
        try:
            with pytest.raises(BaseException, match=f"sidecar inv/{sidecar} has"):
                _sample_one(pre_dir, "inv", "train", 0, ctx_size=32, max_f2p_nbrs=5)
        finally:
            p.write_bytes(orig)


def test_allow_missing_targets_guard_and_eval_scoring_rejection(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2022, 1, 1)
    pl.DataFrame({"pk": [0, 1], "x": [1.0, 2.0], "ts": [t0, t0]}).write_parquet(
        ds_dir / "db" / "items.parquet"
    )
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {"name": "miss", "tables": {"items": {"pkey": "pk", "time_col": "ts"}}}
        )
    )
    pl.DataFrame(
        {
            "iid": [0, 1],
            "ts": [t0 + timedelta(days=1), t0 + timedelta(days=2)],
            "y": [0.0, 1.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    pl.DataFrame(
        {
            "iid": [0, 1],
            "ts": [t0 + timedelta(days=3), t0 + timedelta(days=4)],
            "y": pl.Series([1.0, None], dtype=pl.Float64),
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "val.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "binary_classification",
                "entity_table": "items",
                "entity_col": "iid",
                "target_col": "y",
                "time_col": "ts",
            }
        )
    )
    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "miss")

    tasks = get_tasks(str(pre_dir), [("miss", "task")], ("val",))
    ds_strict = RustlerDataset(
        tasks=tasks,
        pre_dir=str(pre_dir),
        global_rank=0,
        local_rank=0,
        world_size=1,
        local_ctx_size_list=[32],
        bfs_width_list=[64],
        num_walks=50,
        walk_length=5,
        prefer_latest_list=[False],
        mask_prob_max=0.0,
        embedder="all-MiniLM-L12-v2",
        d_text=384,
        shuffle_seed=0,
        context_seed=0,
        items_per_task=-1,
        quiet=True,
        ignore_data_errors=False,
        mmap_populate=False,
        legacy_boolean=False,
        timeout_per_item=30.0,
        vector_db_path=None,
        db_cutoff=None,
        max_f2p_nbrs=5,
        allow_missing_targets=False,
        p2f_latest=False,
        p2f_stratify=False,
        p2f_detail_dfs=False,
        emit_p2f_stats=False,
    )
    batch_strict = EvalDataset(ds_strict, eval_bs=2, eval_ctx_size=32)[0]
    assert int(batch_strict["batch_mask"].sum()) == 1
    with pytest.raises(BaseException, match="MissingTargetCol"):
        _sample_one(pre_dir, "miss", "val", 1, ctx_size=32, allow_missing_targets=False)

    ds_allow = RustlerDataset(
        tasks=tasks,
        pre_dir=str(pre_dir),
        global_rank=0,
        local_rank=0,
        world_size=1,
        local_ctx_size_list=[32],
        bfs_width_list=[64],
        num_walks=50,
        walk_length=5,
        prefer_latest_list=[False],
        mask_prob_max=0.0,
        embedder="all-MiniLM-L12-v2",
        d_text=384,
        shuffle_seed=0,
        context_seed=0,
        items_per_task=-1,
        quiet=True,
        ignore_data_errors=False,
        mmap_populate=False,
        legacy_boolean=False,
        timeout_per_item=30.0,
        vector_db_path=None,
        db_cutoff=None,
        max_f2p_nbrs=5,
        allow_missing_targets=True,
        p2f_latest=False,
        p2f_stratify=False,
        p2f_detail_dfs=False,
        emit_p2f_stats=False,
    )
    batch_allow = EvalDataset(ds_allow, eval_bs=2, eval_ctx_size=32)[0]
    assert int(batch_allow["batch_mask"].sum()) == 2

    ev_allow = build_evaluator(
        tasks,
        str(pre_dir),
        embedder="all-MiniLM-L12-v2",
        d_text=384,
        device="cpu",
        ctx_size_list=[32],
        local_ctx_size=32,
        bfs_width=64,
        num_walks=50,
        walk_length=5,
        tokens_per_gpu=64,
        items_per_task=2,
        num_workers=0,
        context_seed=0,
        prefer_latest=False,
        shuffle_seed=0,
        mmap_populate=False,
        prefetch_factor=2,
        vector_db_path=None,
        db_cutoff=None,
        max_f2p_nbrs=5,
        allow_missing_targets=True,
        p2f_latest=False,
        p2f_stratify=False,
        p2f_detail_dfs=False,
        emit_p2f_stats=False,
    )
    with pytest.raises(AssertionError, match="allow_missing_targets=False"):
        run_and_report(
            None,
            tasks,
            str(pre_dir),
            ctx_size=32,
            csv_out_dir=None,
            evaluator=ev_allow,
            embedder="all-MiniLM-L12-v2",
        )
    with pytest.raises(AssertionError, match="allow_missing_targets=False"):
        run_ensemble(
            None,
            str(pre_dir),
            None,
            tasks,
            grid=[(32, 64, False)],
            ctx_sizes=[32],
            val_items=None,
            test_items=2,
            context_seed=0,
            val_ensemble_size=1,
            test_ensemble_size=1,
            tune_only=False,
            tuning_out_path=tmp_path / "t.json",
            resume_path=tmp_path / "r.pt",
            csv_out_dir=None,
            targets={},
            use_wandb=False,
            embedder="all-MiniLM-L12-v2",
            allow_missing_targets=True,
        )


def test_per_table_label_time_isolation_and_labeled_val_fallback(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task_lt").mkdir(parents=True)
    (ds_dir / "tasks" / "task_legacy").mkdir(parents=True)
    t0 = datetime(2022, 1, 1)
    t_same = t0 + timedelta(days=5)

    pl.DataFrame({"pk": [0, 1], "feat": [1.0, 2.0], "ts": [t0, t0]}).write_parquet(
        ds_dir / "db" / "items.parquet"
    )
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {"name": "mixed", "tables": {"items": {"pkey": "pk", "time_col": "ts"}}}
        )
    )

    pl.DataFrame(
        {
            "iid": [0],
            "vis": [t0 + timedelta(days=1)],
            "lt": [t0 + timedelta(days=2)],
            "y": [0.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task_lt" / "train.parquet")
    pl.DataFrame(
        {
            "iid": [1],
            "vis": [t0 + timedelta(days=3)],
            "lt": [t0 + timedelta(days=4)],
            "y": [1.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task_lt" / "val.parquet")
    pl.DataFrame(
        {
            "iid": [0],
            "vis": [t0 + timedelta(days=10)],
            "lt": pl.Series([None], dtype=pl.Datetime("us")),
            "y": pl.Series([None], dtype=pl.Float64),
        }
    ).write_parquet(ds_dir / "tasks" / "task_lt" / "test.parquet")
    (ds_dir / "tasks" / "task_lt" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task_lt",
                "kind": "forecast",
                "task_type": "binary_classification",
                "entity_table": "items",
                "entity_col": "iid",
                "target_col": "y",
                "time_col": "vis",
                "label_time_col": "lt",
            }
        )
    )

    pl.DataFrame(
        {
            "iid": [0, 0],
            "ts": [t_same, t_same],
            "y": [0.0, 1.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task_legacy" / "train.parquet")
    (ds_dir / "tasks" / "task_legacy" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task_legacy",
                "kind": "forecast",
                "task_type": "binary_classification",
                "entity_table": "items",
                "entity_col": "iid",
                "target_col": "y",
                "time_col": "ts",
            }
        )
    )

    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "mixed")

    meta = json.loads((pre_dir / "mixed" / "meta.json").read_text())
    assert meta["label_time_tables"] == ["task_lt"]

    info = json.loads((pre_dir / "mixed" / "table_info.json").read_text())
    leg_off = info["task_legacy:Train"]["node_idx_offset"]
    s_leg = _sample_one(
        pre_dir,
        "mixed",
        "train",
        0,
        task_name="task_legacy",
        ctx_size=128,
        allow_missing_targets=False,
    )
    seen_leg = set(s_leg["node_idxs"][~s_leg["is_padding"]].tolist())
    assert leg_off + 1 not in seen_leg

    lt_val_node = info["task_lt:Val"]["node_idx_offset"]
    s_lt = _sample_one(
        pre_dir,
        "mixed",
        "test",
        0,
        task_name="task_lt",
        ctx_size=256,
        num_walks=0,
        allow_missing_targets=True,
    )
    seen_lt = set(s_lt["node_idxs"][~s_lt["is_padding"]].tolist())
    assert lt_val_node in seen_lt


def test_seed_bfs_clamped_by_target_timestamp(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2022, 1, 1)
    t_target = t0 + timedelta(days=2)
    t_future = t0 + timedelta(days=20)

    pl.DataFrame({"pk": [0], "name": ["e0"], "ts": [t0]}).write_parquet(
        ds_dir / "db" / "entities.parquet"
    )
    pl.DataFrame(
        {
            "pk": [0, 1],
            "eid": [0, 0],
            "val": [1.0, 999.0],
            "ts": [t0, t_future],
        }
    ).write_parquet(ds_dir / "db" / "events.parquet")
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "clamp",
                "tables": {
                    "entities": {"pkey": "pk", "time_col": "ts"},
                    "events": {
                        "pkey": "pk",
                        "time_col": "ts",
                        "fkeys": {"eid": "entities"},
                    },
                },
            }
        )
    )
    pl.DataFrame(
        {
            "eid": [0],
            "vis": pl.Series([None], dtype=pl.Datetime("us")),
            "lt": [t0],
            "y": [1.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    pl.DataFrame(
        {
            "eid": [0],
            "vis": [t_target],
            "lt": pl.Series([None], dtype=pl.Datetime("us")),
            "y": pl.Series([None], dtype=pl.Float64),
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "test.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "regression",
                "entity_table": "entities",
                "entity_col": "eid",
                "target_col": "y",
                "time_col": "vis",
                "label_time_col": "lt",
            }
        )
    )

    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "clamp")

    info = json.loads((pre_dir / "clamp" / "table_info.json").read_text())
    ev_off = info["events:Db"]["node_idx_offset"]
    tr_node = info["task:Train"]["node_idx_offset"]

    s = _sample_one(
        pre_dir,
        "clamp",
        "test",
        0,
        ctx_size=256,
        num_walks=0,
        allow_missing_targets=True,
    )
    seen = set(s["node_idxs"][~s["is_padding"]].tolist())
    assert tr_node in seen
    assert ev_off + 0 in seen
    assert ev_off + 1 not in seen


def test_rfc3339_timestamps_and_float_f32_overflow(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2022, 1, 1, 0, 0, 0)
    t_freeze = datetime(2022, 1, 2, 12, 0, 0, 500_000)
    us = timedelta(microseconds=1)

    pl.DataFrame(
        {
            "pk": [0, 1, 2],
            "x": [1.0, 3.0, 1e300],
            "ts": [t0, t_freeze, t_freeze + us],
        }
    ).write_parquet(ds_dir / "db" / "items.parquet")
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "rfc",
                "val_timestamp": "2022-01-02T14:00:00.500000+02:00",
                "tables": {"items": {"pkey": "pk", "time_col": "ts"}},
            }
        )
    )
    pl.DataFrame(
        {
            "iid": [0, 1, 2],
            "ts": [t0, t_freeze, t_freeze + timedelta(days=1)],
            "y": [0.0, 1.0, 0.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "binary_classification",
                "entity_table": "items",
                "entity_col": "iid",
                "target_col": "y",
                "time_col": "ts",
            }
        )
    )

    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "rfc")

    c_z = _resolve_cutoff("2022-01-02T12:00:00.500000Z", "rfc", str(pre_dir))
    c_off = _resolve_cutoff("2022-01-02T14:00:00.500000+02:00", "rfc", str(pre_dir))
    assert c_z == c_off

    s = _sample_one(
        pre_dir, "rfc", "train", 2, ctx_size=64, allow_missing_targets=False
    )
    assert np.isfinite(s["number_values"][~s["is_padding"]]).all()


def test_train_max_seconds_validation_and_early_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2022, 1, 1)
    pl.DataFrame({"pk": [0, 1], "x": [1.0, 2.0], "ts": [t0, t0]}).write_parquet(
        ds_dir / "db" / "items.parquet"
    )
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {"name": "tm", "tables": {"items": {"pkey": "pk", "time_col": "ts"}}}
        )
    )
    pl.DataFrame(
        {
            "iid": [0, 1, 0, 1],
            "ts": [t0 + timedelta(days=i + 1) for i in range(4)],
            "y": [0.0, 1.0, 0.0, 1.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    pl.DataFrame(
        {
            "iid": [0, 1],
            "ts": [t0 + timedelta(days=5), t0 + timedelta(days=6)],
            "y": [0.0, 1.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "val.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "binary_classification",
                "entity_table": "items",
                "entity_col": "iid",
                "target_col": "y",
                "time_col": "ts",
            }
        )
    )
    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "tm")

    import rt.train._train as train_mod

    eval_predict_calls = {"count": 0}

    class TinyNet(torch.nn.Module):
        def __init__(self, **_kwargs) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, batch, return_embeddings=False):
            del return_embeddings
            bs = batch["node_idxs"].shape[0]
            loss = (self.w - 1.0).pow(2).mean()
            return loss, {"number": torch.zeros(bs)}, None, None

        def predict(self, batch, ctx_size_list, device, eval_task):
            del eval_task
            eval_predict_calls["count"] += 1
            bs = batch["node_idxs"].shape[0]
            return {
                c: torch.arange(bs, dtype=torch.float32, device=device)
                for c in ctx_size_list
            }

    monkeypatch.setattr(train_mod, "RelationalTransformer", TinyNet)

    base_args = {
        "embedder": "all-MiniLM-L12-v2",
        "d_text": 384,
        "num_blocks": 1,
        "d_model": 64,
        "num_heads": 2,
        "d_ff": 128,
        "compile": False,
        "materialize_attn_masks": True,
        "loss_fn": "bce",
        "use_rel_time_emb": False,
        "use_degree_features": False,
        "load_ckpt_path": None,
        "delta_base_path": None,
        "db_task_list": [("tm", "task")],
        "train_splits": ["train"],
        "pre_dir": str(pre_dir),
        "stage_dir": None,
        "tokens_per_gpu": 64,
        "num_workers": 0,
        "prefetch_factor": 2,
        "ctx_size_list": [32],
        "local_ctx_size_list": [32],
        "bfs_width_list": [16],
        "prefer_latest_list": [False],
        "num_walks": 10,
        "walk_length": 3,
        "mask_prob_max": 0.0,
        "items_per_task": 100,
        "delta_finetune": False,
        "optimizer": "adamw",
        "lr": 1e-3,
        "wd": 0.0,
        "lr_warmup_steps": 0,
        "lr_decay_steps": 0,
        "grad_norm_max": 1.0,
        "total_bs": 2,
        "total_steps": 500,
        "early_stop_after_steps": None,
        "early_stop_patience_mult": 0.0,
        "early_stop_max_steps": None,
        "early_stop_trend_guard": False,
        "can_select_init_model": True,
        "swa_momentum": None,
        "seed": 0,
        "mmap_populate": False,
        "timeout_per_item": 30.0,
        "eval_freq": 500,
        "early_eval_steps": [],
        "keep_all_ckpts": False,
        "vector_db_path": None,
        "db_cutoff": None,
        "resume_save_mins": 60.0,
        "eval_splits": ["val"],
        "eval_db_task_list": [("tm", "task")],
        "eval_pre_dir": str(pre_dir),
        "eval_tokens_per_gpu": 64,
        "eval_num_workers": 0,
        "eval_prefetch_factor": 2,
        "eval_num_walks": 10,
        "eval_walk_length": 3,
        "eval_items_per_task": 2,
        "eval_ctx_size_list": [32],
        "eval_ctx_lcs_bw_pl_grid": None,
        "eval_mmap_populate": False,
        "eval_shuffle_seed": 0,
        "eval_context_seed": 0,
        "eval_ensemble_size": 1,
        "eval_live": True,
        "eval_vector_db_path": None,
        "eval_lcs_bw_pl_grid": [(32, 16, False)],
        "run_id": "r1",
        "targets": {},
        "project": "p",
        "wandb_entity": None,
        "run_name": "r1",
        "wandb_disabled": True,
        "out_root": str(tmp_path / "out"),
        "max_seconds": 0.0,
        "max_f2p_nbrs": 5,
        "p2f_latest": False,
        "p2f_stratify": False,
        "p2f_detail_dfs": False,
    }
    with pytest.raises(AssertionError, match="max_seconds must be positive"):
        train_main(**base_args)

    train_main(**{**base_args, "max_seconds": 0.0001})
    run_dir = tmp_path / "out" / "no-wandb-entity" / "p" / "r1"
    assert (run_dir / "latest.safetensors").exists()
    assert (run_dir / "best_clf.safetensors").exists()
    assert eval_predict_calls["count"] == 2
    from safetensors import safe_open

    with safe_open(run_dir / "latest.safetensors", framework="pt") as h:
        step = int((h.metadata() or {})["step"])
    assert 1 <= step < 500


def test_pre_1970_negative_and_clamped_timestamps_fast_path_parity(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    us = timedelta(microseconds=1)
    t_epoch = datetime(1970, 1, 1, 0, 0, 0)
    t_neg_sec = datetime(1969, 12, 31, 23, 59, 59, 0)
    t_neg_hi = datetime(1969, 12, 31, 23, 59, 59, 500_000)
    t_neg_prev = datetime(1969, 12, 31, 23, 59, 58, 999_999)
    t_clamped_lo = datetime(1900, 6, 1, 0, 0, 0)
    t_clamped_lo2 = datetime(1900, 6, 1, 0, 0, 1)
    t_clamped_hi = datetime(2050, 6, 1, 0, 0, 0)
    t_clamped_hi2 = datetime(2050, 6, 1, 0, 0, 0, 1)

    pl.DataFrame({"pk": [0], "name": ["e0"], "ts": [t_clamped_lo]}).write_parquet(
        ds_dir / "db" / "entities.parquet"
    )
    event_times = [
        t_clamped_lo,
        t_clamped_lo2,
        t_neg_prev,
        t_neg_sec,
        t_neg_hi - us,
        t_neg_hi,
        t_neg_hi + us,
        t_epoch,
        t_clamped_hi,
        t_clamped_hi2,
    ]
    pl.DataFrame(
        {
            "pk": list(range(len(event_times))),
            "eid": [0] * len(event_times),
            "val": [float(i) for i in range(len(event_times))],
            "ts": event_times,
        }
    ).write_parquet(ds_dir / "db" / "events.parquet")
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "negts",
                "tables": {
                    "entities": {"pkey": "pk", "time_col": "ts"},
                    "events": {
                        "pkey": "pk",
                        "time_col": "ts",
                        "fkeys": {"eid": "entities"},
                    },
                },
            }
        )
    )
    pl.DataFrame(
        {
            "eid": [0],
            "vis": [t_clamped_lo],
            "lt": [t_clamped_lo],
            "y": [0.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    pl.DataFrame(
        {
            "eid": [0, 0, 0, 0],
            "vis": [t_clamped_lo, t_neg_sec, t_neg_hi, t_clamped_hi],
            "lt": pl.Series([None, None, None, None], dtype=pl.Datetime("us")),
            "y": pl.Series([None, None, None, None], dtype=pl.Float64),
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "test.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "regression",
                "entity_table": "entities",
                "entity_col": "eid",
                "target_col": "y",
                "time_col": "vis",
                "label_time_col": "lt",
            }
        )
    )

    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "negts")

    info = json.loads((pre_dir / "negts" / "table_info.json").read_text())
    ev_off = info["events:Db"]["node_idx_offset"]

    expected_visible = [
        {0},
        {0, 1, 2, 3},
        {0, 1, 2, 3, 4, 5},
        {0, 1, 2, 3, 4, 5, 6, 7, 8},
    ]
    for row, exp_ids in enumerate(expected_visible):
        s = _sample_one(
            pre_dir,
            "negts",
            "test",
            row,
            ctx_size=256,
            local_ctx_size=256,
            bfs_width=64,
            allow_missing_targets=True,
        )
        seen_ev = {
            n - ev_off
            for n in s["node_idxs"][~s["is_padding"]].tolist()
            if ev_off <= n < ev_off + len(event_times)
        }
        assert seen_ev == exp_ids


@pytest.mark.parametrize("num_workers", [0, 2])
def test_reusable_evaluator_and_weak_dataset_cache_bit_exact_parity(
    tmp_path: Path, num_workers: int
) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2022, 1, 1)
    n_entities = 6
    n_events = 200
    pl.DataFrame(
        {
            "pk": list(range(n_entities)),
            "name": [f"e{i}" for i in range(n_entities)],
            "ts": [t0] * n_entities,
        }
    ).write_parquet(ds_dir / "db" / "entities.parquet")
    pl.DataFrame(
        {
            "pk": list(range(n_events)),
            "eid": [i % n_entities for i in range(n_events)],
            "val": [float(i) for i in range(n_events)],
            "ts": [t0 + timedelta(minutes=i + 1) for i in range(n_events)],
        }
    ).write_parquet(ds_dir / "db" / "events.parquet")
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "reuse",
                "tables": {
                    "entities": {"pkey": "pk", "time_col": "ts"},
                    "events": {
                        "pkey": "pk",
                        "time_col": "ts",
                        "fkeys": {"eid": "entities"},
                    },
                },
            }
        )
    )
    pl.DataFrame(
        {
            "eid": [i % n_entities for i in range(16)],
            "vis": [t0 + timedelta(minutes=10 + i * 5) for i in range(16)],
            "lt": [t0 + timedelta(minutes=12 + i * 5) for i in range(16)],
            "seed": pl.Series(list(range(1, 17)), dtype=pl.UInt64),
            "y": [float(i % 2) for i in range(16)],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    pl.DataFrame(
        {
            "eid": [i % n_entities for i in range(8)],
            "vis": [t0 + timedelta(minutes=120 + i * 5) for i in range(8)],
            "lt": pl.Series([None] * 8, dtype=pl.Datetime("us")),
            "seed": pl.Series(list(range(101, 109)), dtype=pl.UInt64),
            "y": [float(i % 2) for i in range(8)],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "val.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "binary_classification",
                "entity_table": "entities",
                "entity_col": "eid",
                "target_col": "y",
                "time_col": "vis",
                "label_time_col": "lt",
                "seed_col": "seed",
            }
        )
    )
    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "reuse")

    tasks = get_tasks(str(pre_dir), [("reuse", "task")], ("val",))

    class CaptureNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen: list[dict[str, torch.Tensor]] = []

        def predict(self, batch, ctx_size_list, device, eval_task):
            del device, eval_task
            self.seen.append(
                {k: v.clone() for k, v in batch.items() if isinstance(v, torch.Tensor)}
            )
            bs = batch["node_idxs"].shape[0]
            return {c: torch.zeros(bs, dtype=torch.float32) for c in ctx_size_list}

    configs = [
        (64, 16, False, 11),
        (32, 4, True, 22),
        (64, 8, True, 33),
        (32, 16, False, 44),
    ]
    common = {
        "embedder": "all-MiniLM-L12-v2",
        "d_text": 384,
        "device": "cpu",
        "ctx_size_list": [32, 64],
        "num_walks": 50,
        "walk_length": 6,
        "tokens_per_gpu": 128,
        "items_per_task": 8,
        "num_workers": num_workers,
        "prefer_latest": configs[0][2],
        "local_ctx_size": configs[0][0],
        "bfs_width": configs[0][1],
        "context_seed": configs[0][3],
        "shuffle_seed": 7,
        "mmap_populate": False,
        "prefetch_factor": 2,
        "vector_db_path": None,
        "db_cutoff": None,
        "max_f2p_nbrs": 5,
        "allow_missing_targets": False,
        "p2f_latest": False,
        "p2f_stratify": False,
        "p2f_detail_dfs": False,
        "emit_p2f_stats": False,
    }

    with build_evaluator(tasks, str(pre_dir), **common) as shared_ev:
        for lcs, bw, pl_flag, seed in configs:
            net_reused = CaptureNet()
            shared_ev.set_context(
                local_ctx_size=lcs,
                bfs_width=bw,
                prefer_latest=pl_flag,
                context_seed=seed,
            )
            list(
                shared_ev.evaluate_raw(
                    [(net_reused, "")], [32, 64], with_node_idxs=True
                )
            )

            net_fresh = CaptureNet()
            with build_evaluator(
                tasks,
                str(pre_dir),
                **{
                    **common,
                    "local_ctx_size": lcs,
                    "bfs_width": bw,
                    "prefer_latest": pl_flag,
                    "context_seed": seed,
                },
            ) as fresh_ev:
                list(
                    fresh_ev.evaluate_raw(
                        [(net_fresh, "")], [32, 64], with_node_idxs=True
                    )
                )

            assert len(net_reused.seen) == len(net_fresh.seen) == 4
            for b_reused, b_fresh in zip(net_reused.seen, net_fresh.seen, strict=True):
                assert b_reused.keys() == b_fresh.keys()
                for k in b_reused:
                    torch.testing.assert_close(
                        b_reused[k], b_fresh[k], atol=0.0, rtol=0.0
                    )

        with pytest.raises(AssertionError, match="local_ctx_size=128"):
            build_evaluator(tasks, str(pre_dir), **{**common, "local_ctx_size": 128})
        with pytest.raises(AssertionError, match="bfs_width must be >= 1"):
            build_evaluator(tasks, str(pre_dir), **{**common, "bfs_width": 0})
        with pytest.raises(AssertionError, match="local_ctx_size=128"):
            shared_ev.set_context(
                local_ctx_size=128,
                bfs_width=16,
                prefer_latest=False,
                context_seed=0,
            )
        ds_inner = next(iter(shared_ev.eval_loaders.values())).dataset.rustler_dataset
        with pytest.raises(BaseException, match="local_ctx_size=128"):
            ds_inner.sampler.batch_with_config_py(0, 2, 64, 128, 16, False, 0)

        with build_evaluator(
            tasks, str(pre_dir), **{**common, "mmap_populate": True}
        ) as pop_ev:
            net_pop = CaptureNet()
            list(pop_ev.evaluate_raw([(net_pop, "")], [32, 64], with_node_idxs=True))
            assert len(net_pop.seen) == 4

        meta_path = pre_dir / "reuse" / "meta.json"
        orig_meta = meta_path.read_text()
        meta_path.write_text(
            json.dumps({**json.loads(orig_meta), "max_f2p_nbrs": 9}, indent=2) + "\n"
        )
        try:
            with pytest.raises(
                BaseException,
                match="db reuse has up to 9 f2p neighbors per node, exceeding max_f2p_nbrs=5",
            ):
                build_evaluator(tasks, str(pre_dir), **common)
        finally:
            meta_path.write_text(orig_meta)


def test_high_degree_hub_walk_cache_and_determinism(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2022, 1, 1)
    n_trips = 4000
    pl.DataFrame(
        {"pk": [0, 1, 2, 3], "name": ["s0", "s1", "s2", "s3"], "ts": [t0] * 4}
    ).write_parquet(ds_dir / "db" / "stations.parquet")
    pl.DataFrame(
        {
            "pk": list(range(n_trips)),
            "start_id": [i % 4 for i in range(n_trips)],
            "end_id": [(i + 1) % 4 for i in range(n_trips)],
            "dur": [float(i % 60) for i in range(n_trips)],
            "ts": [t0 + timedelta(seconds=i + 1) for i in range(n_trips)],
        }
    ).write_parquet(ds_dir / "db" / "trips.parquet")
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "hub",
                "tables": {
                    "stations": {"pkey": "pk", "time_col": "ts"},
                    "trips": {
                        "pkey": "pk",
                        "time_col": "ts",
                        "fkeys": {"start_id": "stations", "end_id": "stations"},
                    },
                },
            }
        )
    )
    pl.DataFrame(
        {
            "sid": [i % 4 for i in range(20)],
            "vis": [t0 + timedelta(seconds=500 + i * 50) for i in range(20)],
            "lt": [t0 + timedelta(seconds=510 + i * 50) for i in range(20)],
            "seed": pl.Series(list(range(1, 21)), dtype=pl.UInt64),
            "y": [float(i % 2) for i in range(20)],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    pl.DataFrame(
        {
            "sid": [0],
            "vis": [t0 + timedelta(seconds=2000)],
            "lt": pl.Series([None], dtype=pl.Datetime("us")),
            "seed": pl.Series([999], dtype=pl.UInt64),
            "y": pl.Series([None], dtype=pl.Float64),
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "test.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "binary_classification",
                "entity_table": "stations",
                "entity_col": "sid",
                "target_col": "y",
                "time_col": "vis",
                "label_time_col": "lt",
                "seed_col": "seed",
            }
        )
    )
    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "hub")

    s1 = _sample_one(
        pre_dir,
        "hub",
        "test",
        0,
        ctx_size=256,
        local_ctx_size=128,
        bfs_width=32,
        num_walks=1000,
        context_seed=42,
        max_f2p_nbrs=2,
        allow_missing_targets=True,
    )
    s2 = _sample_one(
        pre_dir,
        "hub",
        "test",
        0,
        ctx_size=256,
        local_ctx_size=128,
        bfs_width=32,
        num_walks=1000,
        context_seed=42,
        max_f2p_nbrs=2,
        allow_missing_targets=True,
    )
    for k in (
        "node_idxs",
        "f2p_nbr_idxs",
        "col_name_idxs",
        "number_values",
        "is_targets",
        "is_padding",
    ):
        np.testing.assert_array_equal(s1[k], s2[k])
    info = json.loads((pre_dir / "hub" / "table_info.json").read_text())
    tr_off = info["trips:Db"]["node_idx_offset"]
    seen_trips = [
        n - tr_off
        for n in s1["node_idxs"][~s1["is_padding"]].tolist()
        if tr_off <= n < tr_off + n_trips
    ]
    assert seen_trips
    assert max(seen_trips) < 2000


def test_base_pre_dir_overlay_matches_full_preprocess(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2024, 1, 1)
    pl.DataFrame(
        {
            "id": [0, 1, 2],
            "x": [1.0, 2.0, 3.0],
            "ts": [t0, t0 + timedelta(days=1), t0 + timedelta(days=2)],
        }
    ).write_parquet(ds_dir / "db" / "items.parquet")
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "ov",
                "tables": {"items": {"pkey": "id", "time_col": "ts"}},
            }
        )
    )
    pl.DataFrame(
        {
            "item_id": [0, 1, 2],
            "vis": [
                t0 + timedelta(days=3),
                t0 + timedelta(days=4),
                t0 + timedelta(days=5),
            ],
            "lt": [
                t0 + timedelta(days=4),
                t0 + timedelta(days=5),
                t0 + timedelta(days=6),
            ],
            "seed": pl.Series([11, 22, 33], dtype=pl.UInt64),
            "y": [0.0, 1.0, 0.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    pl.DataFrame(
        {
            "item_id": [1],
            "vis": [t0 + timedelta(days=7)],
            "lt": pl.Series([None], dtype=pl.Datetime("us")),
            "seed": pl.Series([44], dtype=pl.UInt64),
            "y": pl.Series([None], dtype=pl.Float64),
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "test.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "binary_classification",
                "entity_table": "items",
                "entity_col": "item_id",
                "target_col": "y",
                "time_col": "vis",
                "label_time_col": "lt",
                "seed_col": "seed",
            }
        )
    )

    full_pre = tmp_path / "full_pre"
    preprocess(str(ds_dir), str(full_pre), source="test")
    _write_fake_embeddings(full_pre / "ov")

    base_pre = tmp_path / "base_pre"
    preprocess(str(ds_dir), str(base_pre), source="test", skip_tasks=True)
    base_db_dir = base_pre / "ov"
    ov_pre = tmp_path / "ov_pre"
    for p in base_db_dir.iterdir():
        p.chmod(0o444)
    base_db_dir.chmod(0o555)
    try:
        preprocess(
            str(ds_dir),
            str(ov_pre),
            source="test",
            base_pre_dir=str(base_db_dir),
        )
    finally:
        base_db_dir.chmod(0o755)
        for p in base_db_dir.iterdir():
            p.chmod(0o644)
    _write_fake_embeddings(ov_pre / "ov")

    ac_ds = tmp_path / "ac_ds"
    (ac_ds / "tasks" / "ac_task").mkdir(parents=True)
    (ac_ds / "manifest.yaml").write_text((ds_dir / "manifest.yaml").read_text())
    (ac_ds / "tasks" / "ac_task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "ac_task",
                "kind": "autocomplete",
                "task_type": "regression",
                "entity_table": "items",
                "target_col": "x",
            }
        )
    )
    with pytest.raises(BaseException, match="base_pre_dir is not supported"):
        preprocess(
            str(ac_ds),
            str(tmp_path / "ac_out"),
            source="test",
            base_pre_dir=str(base_db_dir),
        )

    full_meta = json.loads((full_pre / "ov" / "meta.json").read_text())
    ov_meta = json.loads((ov_pre / "ov" / "meta.json").read_text())
    assert ov_meta["num_nodes"] == full_meta["num_nodes"]
    assert ov_meta["max_f2p_nbrs"] == full_meta["max_f2p_nbrs"]
    assert ov_meta["label_time_tables"] == full_meta["label_time_tables"]
    assert json.loads((ov_pre / "ov" / "table_info.json").read_text()) == json.loads(
        (full_pre / "ov" / "table_info.json").read_text()
    )

    s_full = _sample_one(
        full_pre,
        "ov",
        "test",
        0,
        ctx_size=64,
        local_ctx_size=64,
        bfs_width=16,
        num_walks=20,
        context_seed=7,
        max_f2p_nbrs=1,
        allow_missing_targets=True,
    )
    s_ov = _sample_one(
        ov_pre,
        "ov",
        "test",
        0,
        ctx_size=64,
        local_ctx_size=64,
        bfs_width=16,
        num_walks=20,
        context_seed=7,
        max_f2p_nbrs=1,
        allow_missing_targets=True,
    )
    for k in (
        "node_idxs",
        "f2p_nbr_idxs",
        "sem_types",
        "number_values",
        "is_targets",
        "is_padding",
    ):
        np.testing.assert_array_equal(s_full[k], s_ov[k])


def test_multiclass_preprocess_model_train_and_delta_base(tmp_path: Path) -> None:
    from rt.eval.metrics import metric_for
    from rt.model import RelationalTransformer, save_model

    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2024, 1, 1)
    pl.DataFrame(
        {
            "id": [0, 1, 2],
            "x": [1.0, 2.0, 3.0],
            "ts": [t0, t0 + timedelta(days=1), t0 + timedelta(days=2)],
        }
    ).write_parquet(ds_dir / "db" / "items.parquet")
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "mc",
                "tables": {"items": {"pkey": "id", "time_col": "ts"}},
            }
        )
    )
    classes = ["alpha", "beta", "gamma"]
    pl.DataFrame(
        {
            "item_id": [0, 1, 2, 0, 1, 2],
            "note": ["n0", "n1", "n2", "n0", "n1", "n2"],
            "vis": [t0 + timedelta(days=3 + i) for i in range(6)],
            "lt": [t0 + timedelta(days=4 + i) for i in range(6)],
            "seed": pl.Series([1, 2, 3, 4, 5, 6], dtype=pl.UInt64),
            "y": ["alpha", "beta", "gamma", "beta", "gamma", "alpha"],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    pl.DataFrame(
        {
            "item_id": [0, 1, 2],
            "note": ["n0", "n1", "n2"],
            "vis": [t0 + timedelta(days=10 + i) for i in range(3)],
            "lt": [t0 + timedelta(days=11 + i) for i in range(3)],
            "seed": pl.Series([11, 12, 13], dtype=pl.UInt64),
            "y": ["gamma", "alpha", "beta"],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "val.parquet")
    pl.DataFrame(
        {
            "item_id": [0, 1],
            "note": ["n0", "n1"],
            "vis": [t0 + timedelta(days=15), t0 + timedelta(days=16)],
            "lt": pl.Series([None, None], dtype=pl.Datetime("us")),
            "seed": pl.Series([21, 22], dtype=pl.UInt64),
            "y": pl.Series([None, None], dtype=pl.String),
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "test.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "multiclass_classification",
                "classes": classes,
                "entity_table": "items",
                "entity_col": "item_id",
                "target_col": "y",
                "time_col": "vis",
                "label_time_col": "lt",
                "seed_col": "seed",
            }
        )
    )
    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "mc")

    tasks = get_tasks(str(pre_dir), [("mc", "task")], ("train", "val", "test"))
    assert len(tasks) == 3
    assert all(t.task_type == "mclf" and t.num_classes == 3 for t in tasks)

    test_sample = _sample_one(
        pre_dir,
        "mc",
        "test",
        0,
        ctx_size=64,
        local_ctx_size=64,
        bfs_width=16,
        num_walks=20,
        context_seed=0,
        max_f2p_nbrs=1,
        allow_missing_targets=True,
    )
    target_pos = np.flatnonzero(test_sample["is_targets"])
    assert target_pos.size == 1
    assert int(test_sample["sem_types"][target_pos[0]]) == 1

    base_ckpt_dir = tmp_path / "base_ckpt"
    base_ckpt_dir.mkdir()
    base_net = RelationalTransformer(
        num_blocks=0,
        d_model=32,
        d_text=384,
        num_heads=2,
        d_ff=64,
        compile=False,
        materialize_attn_masks=True,
        loss_fn="huber",
    )
    save_model(base_net.state_dict(), base_ckpt_dir / "model.safetensors")
    (base_ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "embedder": "all-MiniLM-L12-v2",
                "d_text": 384,
                "checkpoint_file": "model.safetensors",
                "model": {
                    "num_blocks": 0,
                    "d_model": 32,
                    "d_text": 384,
                    "num_heads": 2,
                    "d_ff": 64,
                    "materialize_attn_masks": True,
                    "loss_fn": "huber",
                },
            }
        )
    )

    out_root = tmp_path / "out"
    train_main(
        embedder="all-MiniLM-L12-v2",
        d_text=384,
        num_blocks=0,
        d_model=32,
        num_heads=2,
        d_ff=64,
        compile=False,
        materialize_attn_masks=True,
        loss_fn="ce",
        use_rel_time_emb=False,
        use_degree_features=False,
        load_ckpt_path=str(base_ckpt_dir),
        delta_base_path=None,
        db_task_list=[("mc", "task")],
        train_splits=["train"],
        pre_dir=str(pre_dir),
        stage_dir=None,
        tokens_per_gpu=64,
        num_workers=0,
        prefetch_factor=2,
        ctx_size_list=[32],
        local_ctx_size_list=[32],
        bfs_width_list=[16],
        prefer_latest_list=[False],
        num_walks=10,
        walk_length=3,
        mask_prob_max=0.0,
        items_per_task=100,
        delta_finetune=True,
        optimizer="adamw",
        lr=1e-3,
        wd=0.1,
        lr_warmup_steps=0,
        lr_decay_steps=0,
        grad_norm_max=1.0,
        total_bs=2,
        total_steps=2,
        early_stop_after_steps=None,
        early_stop_patience_mult=0.0,
        early_stop_max_steps=None,
        early_stop_trend_guard=False,
        can_select_init_model=False,
        swa_momentum=0.9,
        seed=0,
        mmap_populate=False,
        timeout_per_item=30.0,
        eval_freq=2,
        early_eval_steps=[],
        keep_all_ckpts=False,
        vector_db_path=None,
        db_cutoff=None,
        max_f2p_nbrs=1,
        p2f_latest=False,
        p2f_stratify=False,
        p2f_detail_dfs=False,
        eval_live=False,
        resume_save_mins=60.0,
        eval_splits=["val"],
        eval_db_task_list=[("mc", "task")],
        eval_pre_dir=str(pre_dir),
        eval_tokens_per_gpu=64,
        eval_num_workers=0,
        eval_prefetch_factor=2,
        eval_num_walks=10,
        eval_walk_length=3,
        eval_items_per_task=3,
        eval_ctx_size_list=[32],
        eval_mmap_populate=False,
        eval_shuffle_seed=0,
        eval_context_seed=0,
        eval_ensemble_size=2,
        eval_vector_db_path=None,
        eval_lcs_bw_pl_grid=[(32, 16, False)],
        eval_ctx_lcs_bw_pl_grid=None,
        run_id="mc_r1",
        targets={},
        project="p",
        wandb_entity=None,
        run_name="mc_r1",
        wandb_disabled=True,
        out_root=str(out_root),
        max_seconds=None,
    )
    run_dir = out_root / "no-wandb-entity" / "p" / "mc_r1"
    best_ckpt = run_dir / "best_swa_mclf.safetensors"
    assert best_ckpt.is_file()
    loaded = RelationalTransformer.from_pretrained(str(best_ckpt), device="cpu")
    assert loaded.num_classes == 3
    assert loaded.loss_fn == "ce"

    train_main(
        embedder="all-MiniLM-L12-v2",
        d_text=384,
        num_blocks=0,
        d_model=32,
        num_heads=2,
        d_ff=64,
        compile=False,
        materialize_attn_masks=True,
        loss_fn="ce",
        use_rel_time_emb=False,
        use_degree_features=False,
        load_ckpt_path=str(best_ckpt),
        delta_base_path=str(base_ckpt_dir),
        db_task_list=[("mc", "task")],
        train_splits=["train"],
        pre_dir=str(pre_dir),
        stage_dir=None,
        tokens_per_gpu=64,
        num_workers=0,
        prefetch_factor=2,
        ctx_size_list=[32],
        local_ctx_size_list=[32],
        bfs_width_list=[16],
        prefer_latest_list=[False],
        num_walks=10,
        walk_length=3,
        mask_prob_max=0.0,
        items_per_task=100,
        delta_finetune=True,
        optimizer="adamw",
        lr=1e-3,
        wd=0.1,
        lr_warmup_steps=0,
        lr_decay_steps=0,
        grad_norm_max=1.0,
        total_bs=2,
        total_steps=2,
        early_stop_after_steps=None,
        early_stop_patience_mult=0.0,
        early_stop_max_steps=None,
        early_stop_trend_guard=False,
        can_select_init_model=False,
        swa_momentum=0.9,
        seed=1,
        mmap_populate=False,
        timeout_per_item=30.0,
        eval_freq=None,
        early_eval_steps=[],
        keep_all_ckpts=False,
        vector_db_path=None,
        db_cutoff=None,
        max_f2p_nbrs=1,
        p2f_latest=False,
        p2f_stratify=False,
        p2f_detail_dfs=False,
        eval_live=False,
        resume_save_mins=60.0,
        eval_splits=[],
        eval_db_task_list=[("mc", "task")],
        eval_pre_dir=str(pre_dir),
        eval_tokens_per_gpu=64,
        eval_num_workers=0,
        eval_prefetch_factor=2,
        eval_num_walks=10,
        eval_walk_length=3,
        eval_items_per_task=3,
        eval_ctx_size_list=[32],
        eval_mmap_populate=False,
        eval_shuffle_seed=0,
        eval_context_seed=0,
        eval_ensemble_size=1,
        eval_vector_db_path=None,
        eval_lcs_bw_pl_grid=[(32, 16, False)],
        eval_ctx_lcs_bw_pl_grid=None,
        run_id="mc_r2",
        targets={},
        project="p",
        wandb_entity=None,
        run_name="mc_r2",
        wandb_disabled=True,
        out_root=str(out_root),
        max_seconds=None,
    )
    from rt.eval._eval import run_and_report
    from rt.eval.metrics import softmax
    from rt.eval.relbench import _emit_and_score

    assert (
        out_root / "no-wandb-entity" / "p" / "mc_r2" / "latest_swa.safetensors"
    ).is_file()

    with pytest.raises(AssertionError, match="mask_prob_max=0.0"):
        train_main(
            embedder="all-MiniLM-L12-v2",
            d_text=384,
            num_blocks=0,
            d_model=32,
            num_heads=2,
            d_ff=64,
            compile=False,
            materialize_attn_masks=True,
            loss_fn="ce",
            use_rel_time_emb=False,
            use_degree_features=False,
            load_ckpt_path=str(base_ckpt_dir),
            delta_base_path=None,
            db_task_list=[("mc", "task")],
            train_splits=["train"],
            pre_dir=str(pre_dir),
            stage_dir=None,
            tokens_per_gpu=64,
            num_workers=0,
            prefetch_factor=2,
            ctx_size_list=[32],
            local_ctx_size_list=[32],
            bfs_width_list=[16],
            prefer_latest_list=[False],
            num_walks=10,
            walk_length=3,
            mask_prob_max=0.1,
            items_per_task=100,
            delta_finetune=True,
            optimizer="adamw",
            lr=1e-3,
            wd=0.1,
            lr_warmup_steps=0,
            lr_decay_steps=0,
            grad_norm_max=1.0,
            total_bs=2,
            total_steps=1,
            early_stop_after_steps=None,
            early_stop_patience_mult=0.0,
            early_stop_max_steps=None,
            early_stop_trend_guard=False,
            can_select_init_model=False,
            swa_momentum=0.9,
            seed=0,
            mmap_populate=False,
            timeout_per_item=30.0,
            eval_freq=None,
            early_eval_steps=[],
            keep_all_ckpts=False,
            vector_db_path=None,
            db_cutoff=None,
            max_f2p_nbrs=1,
            p2f_latest=False,
            p2f_stratify=False,
            p2f_detail_dfs=False,
            eval_live=False,
            resume_save_mins=60.0,
            eval_splits=[],
            eval_db_task_list=[("mc", "task")],
            eval_pre_dir=str(pre_dir),
            eval_tokens_per_gpu=64,
            eval_num_workers=0,
            eval_prefetch_factor=2,
            eval_num_walks=10,
            eval_walk_length=3,
            eval_items_per_task=3,
            eval_ctx_size_list=[32],
            eval_mmap_populate=False,
            eval_shuffle_seed=0,
            eval_context_seed=0,
            eval_ensemble_size=1,
            eval_vector_db_path=None,
            eval_lcs_bw_pl_grid=[(32, 16, False)],
            eval_ctx_lcs_bw_pl_grid=None,
            run_id="mc_bad_mask",
            targets={},
            project="p",
            wandb_entity=None,
            run_name="mc_bad_mask",
            wandb_disabled=True,
            out_root=str(out_root),
            max_seconds=None,
        )

    ambiguous_logits = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    y_amb = np.array([2, 0, 1])
    mname_p, ll_prob = metric_for("mclf", y_amb, ambiguous_logits)
    mname_s, ll_soft = metric_for("mclf", y_amb, softmax(ambiguous_logits))
    assert mname_p == "log_loss" and ll_prob < 1e-10
    assert mname_s == "log_loss" and abs(ll_soft - 0.5514447) < 1e-4

    val_task = tasks[1]
    with pytest.raises(NotImplementedError, match="multiclass not supported"):
        _emit_and_score(
            None,
            val_task,
            str(pre_dir),
            "all-MiniLM-L12-v2",
            y_amb,
            softmax(ambiguous_logits),
            np.array([0, 1, 2]),
        )

    class _StubEval:
        allow_missing_targets = False
        global_rank = 0

        def evaluate_raw(self, _nets, _ctxs, with_node_idxs=False):
            assert with_node_idxs
            yield (
                val_task,
                32,
                y_amb,
                {"": ambiguous_logits},
                np.zeros(3),
                np.array([0, 1, 2]),
            )

    seen_preds = []
    import rt.eval._eval as eval_mod

    orig_emit = eval_mod._emit_and_score
    eval_mod._emit_and_score = lambda _c, _t, _p, _e, _l, pr, _n: (
        seen_preds.append(pr) or ("log_loss", 0.55, 3, "ok", None)
    )
    try:
        run_and_report(
            None,
            [val_task],
            str(pre_dir),
            ctx_size=32,
            csv_out_dir=None,
            evaluator=_StubEval(),
            embedder="all-MiniLM-L12-v2",
        )
    finally:
        eval_mod._emit_and_score = orig_emit
    assert len(seen_preds) == 1
    np.testing.assert_allclose(seen_preds[0], softmax(ambiguous_logits), atol=1e-6)


def test_p2f_sampling_stratified_recency_detail_dfs_and_all_node_p2f_stats(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2022, 1, 1)

    pl.DataFrame({"eid": [0], "name": ["entity_0"]}).write_parquet(
        ds_dir / "db" / "entities.parquet"
    )
    pl.DataFrame(
        {"did": [0], "eid": [0], "detail_val": [99.0], "ts": [t0 + timedelta(days=1)]}
    ).write_parquet(ds_dir / "db" / "detail.parquet")
    pl.DataFrame(
        {
            "rid": [0, 1],
            "eid": [0, 0],
            "rare_val": [10.0, 20.0],
            "ts": [t0 + timedelta(days=2), t0 + timedelta(days=3)],
        }
    ).write_parquet(ds_dir / "db" / "rare_child.parquet")
    n_events = 120
    pl.DataFrame(
        {
            "evid": list(range(n_events)),
            "eid": [0] * n_events,
            "ev_val": [float(i) for i in range(n_events)],
            "ts": [t0 + timedelta(hours=i) for i in range(n_events)],
        }
    ).write_parquet(ds_dir / "db" / "events.parquet")
    n_grand = 10
    pl.DataFrame(
        {
            "gid": list(range(n_grand)),
            "rid": [0] * n_grand,
            "g_val": [float(i) for i in range(n_grand)],
            "ts": [t0 + timedelta(days=2, hours=i) for i in range(n_grand)],
        }
    ).write_parquet(ds_dir / "db" / "grand_events.parquet")
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "p2f",
                "tables": {
                    "entities": {"pkey": "eid"},
                    "detail": {
                        "pkey": "did",
                        "time_col": "ts",
                        "fkeys": {"eid": "entities"},
                    },
                    "rare_child": {
                        "pkey": "rid",
                        "time_col": "ts",
                        "fkeys": {"eid": "entities"},
                    },
                    "events": {
                        "pkey": "evid",
                        "time_col": "ts",
                        "fkeys": {"eid": "entities"},
                    },
                    "grand_events": {
                        "pkey": "gid",
                        "time_col": "ts",
                        "fkeys": {"rid": "rare_child"},
                    },
                },
            }
        )
    )
    query_ts = t0 + timedelta(hours=90)
    pl.DataFrame({"eid": [0], "ts": [query_ts], "y": [1.0]}).write_parquet(
        ds_dir / "tasks" / "task" / "train.parquet"
    )
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "regression",
                "entity_table": "entities",
                "entity_col": "eid",
                "target_col": "y",
                "time_col": "ts",
            }
        )
    )

    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "p2f")
    info = json.loads((pre_dir / "p2f" / "table_info.json").read_text())

    plain = _sample_one(
        pre_dir,
        "p2f",
        "train",
        0,
        ctx_size=256,
        local_ctx_size=256,
        bfs_width=12,
        num_walks=0,
        prefer_latest=True,
        max_f2p_nbrs=1,
        p2f_latest=False,
        p2f_stratify=False,
        p2f_detail_dfs=False,
        emit_p2f_stats=False,
    )
    assert "p2f_stats" not in plain
    assert "datetime_values_f32" in plain
    assert "timestamps_i64" in plain

    strat = _sample_one(
        pre_dir,
        "p2f",
        "train",
        0,
        ctx_size=256,
        local_ctx_size=256,
        bfs_width=12,
        num_walks=0,
        prefer_latest=True,
        max_f2p_nbrs=1,
        p2f_latest=True,
        p2f_stratify=True,
        p2f_detail_dfs=True,
        emit_p2f_stats=True,
    )
    assert strat["p2f_stats"].shape == (256, 8)
    valid = ~strat["is_padding"]
    visited = set(strat["node_idxs"][valid].tolist())
    detail_idx = info["detail:Db"]["node_idx_offset"]
    rare0_idx = info["rare_child:Db"]["node_idx_offset"]
    rare1_idx = rare0_idx + 1
    ev_off = info["events:Db"]["node_idx_offset"]
    ent_idx = info["entities:Db"]["node_idx_offset"]

    assert detail_idx in visited
    assert rare0_idx in visited and rare1_idx in visited
    ev_visited = [n - ev_off for n in visited if ev_off <= n < ev_off + n_events]
    assert ev_visited
    assert max(ev_visited) <= 90
    assert any(idx >= 85 for idx in ev_visited)

    ent_mask = valid & (strat["node_idxs"] == ent_idx)
    assert ent_mask.any()
    ent_stats = strat["p2f_stats"][ent_mask][0]
    assert np.isclose(ent_stats[0], np.log1p(91 + 1 + 2), atol=0.05)
    assert ent_stats[6] == 1.0

    rare0_mask = valid & (strat["node_idxs"] == rare0_idx)
    assert rare0_mask.any()
    rare0_stats = strat["p2f_stats"][rare0_mask][0]
    assert np.isclose(rare0_stats[0], np.log1p(n_grand), atol=1e-4)
    assert rare0_stats[6] == 1.0


def test_timestamps_i64_year_2050_and_datetime_f32(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t_future = datetime(2050, 6, 15, 12, 0, 0)
    t_query = datetime(2050, 6, 20, 12, 0, 0)
    pl.DataFrame(
        {"pk": [0, 1], "ts": [t_future, t_future + timedelta(hours=1)], "x": [1.0, 2.0]}
    ).write_parquet(ds_dir / "db" / "items.parquet")
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {"name": "y2050", "tables": {"items": {"pkey": "pk", "time_col": "ts"}}}
        )
    )
    pl.DataFrame({"iid": [0], "ts": [t_query], "y": [3.0]}).write_parquet(
        ds_dir / "tasks" / "task" / "train.parquet"
    )
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "regression",
                "entity_table": "items",
                "entity_col": "iid",
                "target_col": "y",
                "time_col": "ts",
            }
        )
    )
    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "y2050")

    sample = _sample_one(
        pre_dir,
        "y2050",
        "train",
        0,
        ctx_size=32,
        local_ctx_size=32,
        num_walks=0,
        max_f2p_nbrs=1,
    )
    expected_query = int((t_query - datetime(1970, 1, 1)).total_seconds())
    expected_item = int((t_future - datetime(1970, 1, 1)).total_seconds())
    assert expected_query > 2**31 - 1
    assert expected_item > 2**31 - 1
    valid = ~sample["is_padding"]
    ts64 = sample["timestamps_i64"][valid]
    assert expected_query in ts64.tolist()
    assert expected_item in ts64.tolist()
    assert sample["datetime_values_f32"].dtype == np.float32

    from rt.model.net import _rel_time_features

    feats = _rel_time_features(
        torch.from_numpy(sample["timestamps_i64"][None, :]),
        torch.from_numpy(sample["is_targets"][None, :]),
        torch.from_numpy(sample["is_padding"][None, :]),
    )
    assert feats.shape == (1, 32, 19)
    assert torch.isfinite(feats).all()
    item_pos = np.flatnonzero(valid & (sample["timestamps_i64"] == expected_item))[0]
    assert np.isclose(
        float(feats[0, item_pos, 2]),
        np.log1p((expected_query - expected_item) / 86400.0),
        atol=1e-4,
    )


def test_quantile_head_rel_time_and_degree_features_parity_and_roundtrip(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2022, 1, 1)
    pl.DataFrame(
        {
            "pk": [0, 1, 2, 3],
            "x": [1.0, 2.0, 3.0, 4.0],
            "ts": [t0 + timedelta(days=i) for i in range(4)],
        }
    ).write_parquet(ds_dir / "db" / "items.parquet")
    pl.DataFrame(
        {
            "ev": list(range(12)),
            "pk": [i % 4 for i in range(12)],
            "v": [float(i) for i in range(12)],
            "ts": [t0 + timedelta(days=i // 4, hours=i) for i in range(12)],
        }
    ).write_parquet(ds_dir / "db" / "events.parquet")
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "qdb",
                "tables": {
                    "items": {"pkey": "pk", "time_col": "ts"},
                    "events": {
                        "pkey": "ev",
                        "time_col": "ts",
                        "fkeys": {"pk": "items"},
                    },
                },
            }
        )
    )
    pl.DataFrame(
        {
            "iid": [0, 1, 2, 3],
            "ts": [t0 + timedelta(days=10 + i) for i in range(4)],
            "y": [0.0, 0.0, 5.0, 25.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    pl.DataFrame(
        {
            "iid": [0, 1, 2, 3],
            "ts": [t0 + timedelta(days=20 + i) for i in range(4)],
            "y": [0.0, 1.0, 10.0, 20.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "val.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "regression",
                "entity_table": "items",
                "entity_col": "iid",
                "target_col": "y",
                "time_col": "ts",
            }
        )
    )
    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "qdb")

    torch.manual_seed(0)
    base_net = RelationalTransformer(
        num_blocks=0,
        d_model=32,
        d_text=384,
        num_heads=2,
        d_ff=64,
        compile=False,
        materialize_attn_masks=True,
        loss_fn="huber",
    )
    with torch.no_grad():
        base_net.dec_dict["number"].weight.normal_(0.0, 0.1)
        base_net.dec_dict["number"].bias.fill_(0.25)

    from rt.model import save_model

    base_ckpt = tmp_path / "base_ckpt"
    base_ckpt.mkdir()
    save_model(base_net.state_dict(), base_ckpt / "model.safetensors")
    (base_ckpt / "config.json").write_text(
        json.dumps(
            {
                "embedder": "all-MiniLM-L12-v2",
                "d_text": 384,
                "checkpoint_file": "model.safetensors",
                "model": {
                    "num_blocks": 0,
                    "d_model": 32,
                    "d_text": 384,
                    "num_heads": 2,
                    "d_ff": 64,
                    "materialize_attn_masks": True,
                    "loss_fn": "huber",
                },
            }
        )
    )

    q_net = RelationalTransformer(
        num_blocks=0,
        d_model=32,
        d_text=384,
        num_heads=2,
        d_ff=64,
        compile=False,
        materialize_attn_masks=True,
        loss_fn="quantile",
        use_rel_time_emb=True,
        use_degree_features=True,
    )
    q_net.load_state_dict(base_net.state_dict(), strict=False)

    tasks = get_tasks(str(pre_dir), [("qdb", "task")], ("train",))
    ds = RustlerDataset(
        tasks=tasks,
        pre_dir=str(pre_dir),
        global_rank=0,
        local_rank=0,
        world_size=1,
        local_ctx_size_list=[32],
        bfs_width_list=[16],
        num_walks=10,
        walk_length=3,
        prefer_latest_list=[True],
        mask_prob_max=0.0,
        embedder="all-MiniLM-L12-v2",
        d_text=384,
        shuffle_seed=0,
        context_seed=0,
        items_per_task=-1,
        quiet=True,
        ignore_data_errors=False,
        mmap_populate=False,
        legacy_boolean=False,
        timeout_per_item=30.0,
        vector_db_path=None,
        db_cutoff=None,
        max_f2p_nbrs=1,
        allow_missing_targets=False,
        p2f_latest=True,
        p2f_stratify=True,
        p2f_detail_dfs=True,
        emit_p2f_stats=True,
    )
    batch = EvalDataset(ds, eval_bs=2, eval_ctx_size=32)[0]
    batch.pop("batch_mask")
    base_net = base_net.eval().to(torch.bfloat16)
    q_net = q_net.eval().to(torch.bfloat16)
    with torch.inference_mode():
        _, yhat_base, _, _ = base_net(batch, return_embeddings=False)
        loss_q, yhat_q, _, _ = q_net(batch, return_embeddings=False)
    assert torch.isfinite(loss_q)
    torch.testing.assert_close(
        yhat_q["number"], yhat_base["number"], atol=0.0, rtol=0.0
    )

    multi_batch = {k: v.clone() for k, v in batch.items()}
    multi_batch["is_targets"][:, 1] = True
    loss_multi, yhat_multi, _, _ = q_net(multi_batch, return_embeddings=False)
    assert torch.isfinite(loss_multi)
    assert yhat_multi["number"].shape == (2, 32, 1)

    no_stats = {k: v for k, v in batch.items() if k != "p2f_stats"}
    with pytest.raises(AssertionError, match="use_degree_features=True requires"):
        q_net(no_stats, return_embeddings=False)

    from rt.train._train import main as train_main

    out_root = tmp_path / "out"
    train_main(
        embedder="all-MiniLM-L12-v2",
        d_text=384,
        num_blocks=0,
        d_model=32,
        num_heads=2,
        d_ff=64,
        compile=False,
        materialize_attn_masks=True,
        loss_fn="quantile",
        use_rel_time_emb=True,
        use_degree_features=True,
        load_ckpt_path=str(base_ckpt),
        delta_base_path=None,
        db_task_list=[("qdb", "task")],
        train_splits=["train"],
        pre_dir=str(pre_dir),
        stage_dir=None,
        tokens_per_gpu=64,
        num_workers=0,
        prefetch_factor=2,
        ctx_size_list=[32],
        local_ctx_size_list=[32],
        bfs_width_list=[16],
        prefer_latest_list=[True],
        num_walks=10,
        walk_length=3,
        mask_prob_max=0.0,
        items_per_task=100,
        delta_finetune=True,
        optimizer="adamw",
        lr=1e-3,
        wd=0.1,
        lr_warmup_steps=0,
        lr_decay_steps=0,
        grad_norm_max=1.0,
        total_bs=2,
        total_steps=3,
        early_stop_after_steps=2,
        early_stop_patience_mult=0.5,
        early_stop_max_steps=4,
        early_stop_trend_guard=True,
        can_select_init_model=True,
        swa_momentum=0.9,
        seed=0,
        mmap_populate=False,
        timeout_per_item=30.0,
        eval_freq=3,
        early_eval_steps=[0, 1],
        keep_all_ckpts=False,
        vector_db_path=None,
        db_cutoff=None,
        max_f2p_nbrs=1,
        p2f_latest=True,
        p2f_stratify=True,
        p2f_detail_dfs=True,
        eval_live=False,
        resume_save_mins=60.0,
        eval_splits=["val"],
        eval_db_task_list=[("qdb", "task")],
        eval_pre_dir=str(pre_dir),
        eval_tokens_per_gpu=64,
        eval_num_workers=0,
        eval_prefetch_factor=2,
        eval_num_walks=10,
        eval_walk_length=3,
        eval_items_per_task=4,
        eval_ctx_size_list=[32],
        eval_mmap_populate=False,
        eval_shuffle_seed=0,
        eval_context_seed=0,
        eval_ensemble_size=1,
        eval_vector_db_path=None,
        eval_lcs_bw_pl_grid=[(32, 16, True)],
        eval_ctx_lcs_bw_pl_grid=None,
        run_id="q_r1",
        targets={},
        project="p",
        wandb_entity=None,
        run_name="q_r1",
        wandb_disabled=True,
        out_root=str(out_root),
        max_seconds=None,
    )
    run_dir = out_root / "no-wandb-entity" / "p" / "q_r1"
    saved_cfg = json.loads((run_dir / "config.json").read_text())
    assert saved_cfg["model"]["loss_fn"] == "quantile"
    assert saved_cfg["model"]["use_rel_time_emb"] is True
    assert saved_cfg["model"]["use_degree_features"] is True
    ckpt_path = run_dir / "best_swa_reg.safetensors"
    assert ckpt_path.is_file()

    reloaded = RelationalTransformer.from_pretrained(str(ckpt_path), device="cpu")
    assert reloaded.loss_fn == "quantile"
    assert reloaded.use_rel_time_emb is True
    assert reloaded.use_degree_features is True
    assert reloaded.quantile_delta is not None
    assert reloaded.quantile_delta.out_features == 21
    reloaded = reloaded.eval().to(torch.bfloat16)
    with torch.inference_mode():
        _, yhat_rt, _, _ = reloaded(batch, return_embeddings=False)
    assert torch.isfinite(yhat_rt["number"]).all()

    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "config.json").write_text((run_dir / "config.json").read_text())
    corrupt_sd = {
        k: v for k, v in reloaded.state_dict().items() if k != "rel_time_enc.2.weight"
    }
    save_model(corrupt_sd, corrupt_dir / "model.safetensors")
    with pytest.raises(RuntimeError, match="Missing key"):
        RelationalTransformer.from_pretrained(str(corrupt_dir), device="cpu")


def test_adaptive_patience_bug_fix_early_evals_and_trend_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2022, 1, 1)
    pl.DataFrame(
        {"pk": [0, 1, 2, 3], "x": [1.0, 2.0, 3.0, 4.0], "ts": [t0] * 4}
    ).write_parquet(ds_dir / "db" / "items.parquet")
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {"name": "pat", "tables": {"items": {"pkey": "pk", "time_col": "ts"}}}
        )
    )
    pl.DataFrame(
        {
            "iid": [0, 1, 2, 3],
            "ts": [t0 + timedelta(days=i + 1) for i in range(4)],
            "y": [0.0, 1.0, 0.0, 1.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    pl.DataFrame(
        {
            "iid": [0, 1],
            "ts": [t0 + timedelta(days=10), t0 + timedelta(days=11)],
            "y": [0.0, 1.0],
        }
    ).write_parquet(ds_dir / "tasks" / "task" / "val.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "binary_classification",
                "entity_table": "items",
                "entity_col": "iid",
                "target_col": "y",
                "time_col": "ts",
            }
        )
    )
    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "pat")

    import rt.train._train as train_mod

    eval_steps: list[int] = []
    call_idx = {"n": 0}
    scores_by_call = [
        (80.0, 50.0),
        (79.0, 55.0),
        (78.0, 60.0),
        (77.0, 65.0),
        (76.0, 70.0),
    ]

    def fake_eval_avg(
        _evaluator,
        _seeds,
        nets_with_prefix,
        _ctxs,
        *,
        local_ctx_size,
        bfs_width,
        prefer_latest,
    ):
        del local_ctx_size, bfs_width, prefer_latest
        idx = min(call_idx["n"] // 2, len(scores_by_call) - 1)
        is_second = call_idx["n"] % 2 == 1
        val = scores_by_call[idx][1 if is_second else 0]
        if not is_second:
            eval_steps.append(idx)
        call_idx["n"] += 1
        return {p: {"val": {"auroc": {"mean": val}}} for _, p in nets_with_prefix}

    monkeypatch.setattr(train_mod, "eval_avg_metrics", fake_eval_avg)

    out_root = tmp_path / "out"
    base_args = {
        "embedder": "all-MiniLM-L12-v2",
        "d_text": 384,
        "num_blocks": 0,
        "d_model": 32,
        "num_heads": 2,
        "d_ff": 64,
        "compile": False,
        "materialize_attn_masks": True,
        "loss_fn": "bce",
        "use_rel_time_emb": False,
        "use_degree_features": False,
        "load_ckpt_path": None,
        "delta_base_path": None,
        "db_task_list": [("pat", "task")],
        "train_splits": ["train"],
        "pre_dir": str(pre_dir),
        "stage_dir": None,
        "tokens_per_gpu": 64,
        "num_workers": 0,
        "prefetch_factor": 2,
        "ctx_size_list": [32],
        "local_ctx_size_list": [32],
        "bfs_width_list": [16],
        "prefer_latest_list": [False],
        "num_walks": 10,
        "walk_length": 3,
        "mask_prob_max": 0.0,
        "items_per_task": 100,
        "delta_finetune": False,
        "optimizer": "adamw",
        "lr": 1e-3,
        "wd": 0.0,
        "lr_warmup_steps": 0,
        "lr_decay_steps": 0,
        "grad_norm_max": 1.0,
        "total_bs": 2,
        "total_steps": 10,
        "early_stop_after_steps": 3,
        "early_stop_patience_mult": 0.5,
        "early_stop_max_steps": 6,
        "early_stop_trend_guard": False,
        "can_select_init_model": True,
        "swa_momentum": 0.9,
        "seed": 0,
        "mmap_populate": False,
        "timeout_per_item": 30.0,
        "eval_freq": 5,
        "early_eval_steps": [0, 1, 3],
        "keep_all_ckpts": False,
        "vector_db_path": None,
        "db_cutoff": None,
        "max_f2p_nbrs": 1,
        "p2f_latest": False,
        "p2f_stratify": False,
        "p2f_detail_dfs": False,
        "eval_live": False,
        "resume_save_mins": 60.0,
        "eval_splits": ["val"],
        "eval_db_task_list": [("pat", "task")],
        "eval_pre_dir": str(pre_dir),
        "eval_tokens_per_gpu": 64,
        "eval_num_workers": 0,
        "eval_prefetch_factor": 2,
        "eval_num_walks": 10,
        "eval_walk_length": 3,
        "eval_items_per_task": 2,
        "eval_ctx_size_list": [32],
        "eval_mmap_populate": False,
        "eval_shuffle_seed": 0,
        "eval_context_seed": 0,
        "eval_ensemble_size": 1,
        "eval_vector_db_path": None,
        "eval_lcs_bw_pl_grid": [(32, 16, False)],
        "eval_ctx_lcs_bw_pl_grid": [(32, 32, 16, False), (32, 32, 8, True)],
        "run_id": "pat_r1",
        "targets": {},
        "project": "p",
        "wandb_entity": None,
        "run_name": "pat_r1",
        "wandb_disabled": True,
        "out_root": str(out_root),
        "max_seconds": None,
    }

    with pytest.raises(AssertionError, match="early_stop_patience_mult"):
        train_mod.main(**{**base_args, "early_stop_patience_mult": -0.1})
    with pytest.raises(AssertionError, match="early_stop_max_steps"):
        train_mod.main(**{**base_args, "early_stop_max_steps": 2})

    train_mod.main(**base_args)
    run_dir = out_root / "no-wandb-entity" / "p" / "pat_r1"
    ck = torch.load(run_dir / "resume.pt", map_location="cpu", weights_only=True)
    assert ck["step"] == 3
    assert ck["improved_at"] == 0
    assert ck["best"]["clf"]["swa"]["step"] == 0
    assert len(ck["val_hist"]["clf"]) == 3
    assert len(eval_steps) == 3


def test_megahub_causal_invariance_with_future_db_rows(tmp_path: Path) -> None:
    t0 = datetime(2022, 1, 1)

    def build_and_sample(
        n_past: int, n_future: int, tag: str, *, prefer_latest: bool
    ) -> tuple[dict[str, np.ndarray], datetime]:
        query_ts = t0 + timedelta(seconds=n_past + 10)
        ds_dir = tmp_path / f"ds_{tag}"
        (ds_dir / "db").mkdir(parents=True)
        (ds_dir / "tasks" / "task").mkdir(parents=True)
        pl.DataFrame({"eid": [0], "tag": ["e0"]}).write_parquet(
            ds_dir / "db" / "entities.parquet"
        )
        n_total = n_past + n_future
        ts_list = [t0 + timedelta(seconds=i) for i in range(n_past)] + [
            query_ts + timedelta(seconds=i + 1) for i in range(n_future)
        ]
        pl.DataFrame(
            {
                "evid": list(range(n_total)),
                "eid": [0] * n_total,
                "v": [float(i) for i in range(n_total)],
                "ts": ts_list,
            }
        ).write_parquet(ds_dir / "db" / "events.parquet")
        (ds_dir / "manifest.yaml").write_text(
            yaml.safe_dump(
                {
                    "name": f"mh_{tag}",
                    "tables": {
                        "entities": {"pkey": "eid"},
                        "events": {
                            "pkey": "evid",
                            "time_col": "ts",
                            "fkeys": {"eid": "entities"},
                        },
                    },
                }
            )
        )
        pl.DataFrame(
            {"eid": [0], "ts": [query_ts], "y": [1.0], "qseed": [42]}
        ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
        (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
            yaml.safe_dump(
                {
                    "name": "task",
                    "kind": "forecast",
                    "task_type": "regression",
                    "entity_table": "entities",
                    "entity_col": "eid",
                    "target_col": "y",
                    "time_col": "ts",
                    "seed_col": "qseed",
                }
            )
        )
        pre_dir = tmp_path / f"pre_{tag}"
        preprocess(str(ds_dir), str(pre_dir), source="test")
        _write_fake_embeddings(pre_dir / f"mh_{tag}")
        tasks = get_tasks(str(pre_dir), [(f"mh_{tag}", "task")], ("train",))
        ds = RustlerDataset(
            tasks=tasks,
            pre_dir=str(pre_dir),
            global_rank=0,
            local_rank=0,
            world_size=1,
            local_ctx_size_list=[256],
            bfs_width_list=[32],
            num_walks=0,
            walk_length=10,
            prefer_latest_list=[prefer_latest],
            mask_prob_max=0.0,
            embedder="all-MiniLM-L12-v2",
            d_text=384,
            shuffle_seed=0,
            context_seed=7,
            items_per_task=-1,
            quiet=True,
            ignore_data_errors=False,
            mmap_populate=True,
            legacy_boolean=False,
            timeout_per_item=30.0,
            vector_db_path=None,
            db_cutoff=None,
            max_f2p_nbrs=1,
            allow_missing_targets=False,
            p2f_latest=True,
            p2f_stratify=True,
            p2f_detail_dfs=True,
            emit_p2f_stats=True,
        )
        info = json.loads((pre_dir / f"mh_{tag}" / "table_info.json").read_text())
        node_idx = info["task:Train"]["node_idx_offset"]
        batch = ds._process_batch(ds.sampler.batch_for_nodes_py([node_idx], 0, 256))
        out = {
            k: (v[0].float().numpy() if v.dtype == torch.bfloat16 else v[0].numpy())
            for k, v in batch.items()
            if isinstance(v, torch.Tensor)
        }
        out["ev_off"] = np.array([info["events:Db"]["node_idx_offset"]])
        out["task_off"] = np.array([node_idx])
        return out, query_ts

    for n_past in (500, 18_000):
        for pl_flag in (True, False):
            a, qts = build_and_sample(
                n_past, 0, f"p{n_past}_f0_{int(pl_flag)}", prefer_latest=pl_flag
            )
            b, _ = build_and_sample(
                n_past, 20_000, f"p{n_past}_f20k_{int(pl_flag)}", prefer_latest=pl_flag
            )
            valid_a = ~a["is_padding"]
            valid_b = ~b["is_padding"]
            np.testing.assert_array_equal(valid_a, valid_b)
            np.testing.assert_array_equal(
                a["timestamps_i64"][valid_a], b["timestamps_i64"][valid_b]
            )
            np.testing.assert_array_equal(
                a["p2f_stats"][valid_a], b["p2f_stats"][valid_b]
            )
            assert (
                a["timestamps_i64"][valid_a]
                <= int((qts - datetime(1970, 1, 1)).total_seconds())
            ).all()
            rel_a = np.where(
                a["node_idxs"] == a["task_off"][0], -1, a["node_idxs"] - a["ev_off"][0]
            )
            rel_b = np.where(
                b["node_idxs"] == b["task_off"][0], -1, b["node_idxs"] - b["ev_off"][0]
            )
            np.testing.assert_array_equal(rel_a[valid_a], rel_b[valid_b])


def test_p2f_stats_cache_order_determinism_and_trailing_task_hub(
    tmp_path: Path,
) -> None:
    t0 = datetime(2022, 1, 1)

    def make_hub(tag: str, n_db: int, n_task_train: int, n_task_val: int) -> Path:
        ds_dir = tmp_path / f"ds_{tag}"
        (ds_dir / "db").mkdir(parents=True)
        (ds_dir / "tasks" / "task").mkdir(parents=True)
        pl.DataFrame({"eid": [0], "name": ["hub"]}).write_parquet(
            ds_dir / "db" / "entities.parquet"
        )
        pl.DataFrame(
            {
                "evid": list(range(n_db)),
                "eid": [0] * n_db,
                "v": [float(i) for i in range(n_db)],
                "ts": [t0 + timedelta(seconds=i) for i in range(n_db)],
            }
        ).write_parquet(ds_dir / "db" / "events.parquet")
        (ds_dir / "manifest.yaml").write_text(
            yaml.safe_dump(
                {
                    "name": tag,
                    "tables": {
                        "entities": {"pkey": "eid"},
                        "events": {
                            "pkey": "evid",
                            "time_col": "ts",
                            "fkeys": {"eid": "entities"},
                        },
                    },
                }
            )
        )
        task_base = t0 + timedelta(seconds=n_db + 3600)
        pl.DataFrame(
            {
                "eid": [0] * n_task_train,
                "ts": [task_base + timedelta(seconds=i) for i in range(n_task_train)],
                "y": [float(i % 2) for i in range(n_task_train)],
            }
        ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
        pl.DataFrame(
            {
                "eid": [0] * n_task_val,
                "ts": [
                    task_base + timedelta(seconds=n_task_train + i + 1)
                    for i in range(n_task_val)
                ],
                "y": [1.0] * n_task_val,
            }
        ).write_parquet(ds_dir / "tasks" / "task" / "val.parquet")
        (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
            yaml.safe_dump(
                {
                    "name": "task",
                    "kind": "forecast",
                    "task_type": "regression",
                    "entity_table": "entities",
                    "entity_col": "eid",
                    "target_col": "y",
                    "time_col": "ts",
                }
            )
        )
        pre_dir = tmp_path / f"pre_{tag}"
        preprocess(str(ds_dir), str(pre_dir), source="test")
        _write_fake_embeddings(pre_dir / tag)
        return pre_dir

    pre_a = make_hub("det_cold", 300, 300, 2)
    pre_b = make_hub("det_warm", 300, 300, 2)

    def make_ds(pre_dir: Path, name: str) -> tuple[RustlerDataset, int, int]:
        tasks = get_tasks(str(pre_dir), [(name, "task")], ("val",))
        ds = RustlerDataset(
            tasks=tasks,
            pre_dir=str(pre_dir),
            global_rank=0,
            local_rank=0,
            world_size=1,
            local_ctx_size_list=[128],
            bfs_width_list=[16],
            num_walks=0,
            walk_length=5,
            prefer_latest_list=[True],
            mask_prob_max=0.0,
            embedder="all-MiniLM-L12-v2",
            d_text=384,
            shuffle_seed=0,
            context_seed=0,
            items_per_task=-1,
            quiet=True,
            ignore_data_errors=False,
            mmap_populate=False,
            legacy_boolean=False,
            timeout_per_item=30.0,
            vector_db_path=None,
            db_cutoff=None,
            max_f2p_nbrs=1,
            allow_missing_targets=False,
            p2f_latest=True,
            p2f_stratify=True,
            p2f_detail_dfs=True,
            emit_p2f_stats=True,
        )
        info = json.loads((pre_dir / name / "table_info.json").read_text())
        return (
            ds,
            info["task:Val"]["node_idx_offset"],
            info["entities:Db"]["node_idx_offset"],
        )

    ds_cold, val_off_a, ent_a = make_ds(pre_a, "det_cold")
    b_cold = ds_cold._process_batch(
        ds_cold.sampler.batch_for_nodes_py([val_off_a + 1], 0, 128)
    )

    ds_warm, val_off_b, ent_b = make_ds(pre_b, "det_warm")
    ds_warm._process_batch(ds_warm.sampler.batch_for_nodes_py([val_off_b], 0, 128))
    b_warm = ds_warm._process_batch(
        ds_warm.sampler.batch_for_nodes_py([val_off_b + 1], 0, 128)
    )

    mask_a = (~b_cold["is_padding"][0]) & (b_cold["node_idxs"][0] == ent_a)
    mask_b = (~b_warm["is_padding"][0]) & (b_warm["node_idxs"][0] == ent_b)
    assert mask_a.any() and mask_b.any()
    torch.testing.assert_close(
        b_cold["p2f_stats"][0][mask_a][0],
        b_warm["p2f_stats"][0][mask_b][0],
        atol=0.0,
        rtol=0.0,
    )

    for tag, n_db, n_train in (
        ("trail_exact", 500, 5_000),
        ("trail_fast", 500, 17_000),
    ):
        pre_tr = make_hub(tag, n_db, n_train, 1)
        ds_tr, val_off_tr, ent_tr = make_ds(pre_tr, tag)
        b_tr = ds_tr._process_batch(
            ds_tr.sampler.batch_for_nodes_py([val_off_tr], 0, 128)
        )
        ent_mask = (~b_tr["is_padding"][0]) & (b_tr["node_idxs"][0] == ent_tr)
        assert ent_mask.any()
        st = b_tr["p2f_stats"][0][ent_mask][0].numpy()
        assert st[0] > 0.0
        assert st[1] > 0.0 or st[2] > 0.0
        assert st[6] == 1.0
        assert st[7] > 0.0


def test_net_num_classes_guard_quantile_buffer_and_tied_bucket_topup(
    tmp_path: Path,
) -> None:
    from rt.model.net import QUANTILE_LEVELS

    for bad_loss in ("huber", "l1", "bce", "quantile"):
        with pytest.raises(
            ValueError, match="num_classes is only valid with loss_fn='ce'"
        ):
            RelationalTransformer(
                num_blocks=0,
                d_model=32,
                d_text=384,
                num_heads=2,
                d_ff=64,
                compile=False,
                materialize_attn_masks=True,
                loss_fn=bad_loss,
                num_classes=3,
            )

    q_net = RelationalTransformer(
        num_blocks=0,
        d_model=32,
        d_text=384,
        num_heads=2,
        d_ff=64,
        compile=False,
        materialize_attn_masks=True,
        loss_fn="quantile",
    ).to(torch.bfloat16)
    assert "_quantile_pct" not in q_net.state_dict()
    assert q_net._quantile_pct.dtype == torch.int64
    torch.testing.assert_close(
        q_net._quantile_pct.to(torch.float32) / 100.0,
        torch.tensor(QUANTILE_LEVELS, dtype=torch.float32),
        atol=0.0,
        rtol=0.0,
    )

    ds_dir = tmp_path / "ds"
    (ds_dir / "db").mkdir(parents=True)
    (ds_dir / "tasks" / "task").mkdir(parents=True)
    t0 = datetime(2022, 1, 1)
    pl.DataFrame({"eid": [0], "tag": ["e0"]}).write_parquet(
        ds_dir / "db" / "entities.parquet"
    )
    n_ev = 50
    pl.DataFrame(
        {
            "evid": list(range(n_ev)),
            "eid": [0] * n_ev,
            "v": [float(i) for i in range(n_ev)],
            "ts": [t0] * n_ev,
        }
    ).write_parquet(ds_dir / "db" / "events.parquet")
    (ds_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "tied",
                "tables": {
                    "entities": {"pkey": "eid"},
                    "events": {
                        "pkey": "evid",
                        "time_col": "ts",
                        "fkeys": {"eid": "entities"},
                    },
                },
            }
        )
    )
    pl.DataFrame(
        {"eid": [0], "ts": [t0 + timedelta(days=1)], "y": [1.0]}
    ).write_parquet(ds_dir / "tasks" / "task" / "train.parquet")
    (ds_dir / "tasks" / "task" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "task",
                "kind": "forecast",
                "task_type": "regression",
                "entity_table": "entities",
                "entity_col": "eid",
                "target_col": "y",
                "time_col": "ts",
            }
        )
    )
    pre_dir = tmp_path / "pre"
    preprocess(str(ds_dir), str(pre_dir), source="test")
    _write_fake_embeddings(pre_dir / "tied")
    info = json.loads((pre_dir / "tied" / "table_info.json").read_text())
    ev_off = info["events:Db"]["node_idx_offset"]

    s = _sample_one(
        pre_dir,
        "tied",
        "train",
        0,
        ctx_size=256,
        local_ctx_size=256,
        bfs_width=12,
        num_walks=0,
        prefer_latest=True,
        max_f2p_nbrs=1,
        p2f_latest=True,
        p2f_stratify=True,
        p2f_detail_dfs=True,
        emit_p2f_stats=False,
    )
    valid = ~s["is_padding"]
    ev_nodes = {
        int(n) for n in s["node_idxs"][valid] if ev_off <= int(n) < ev_off + n_ev
    }
    assert len(ev_nodes) == 12
