"""retarget_amass: listing, input checks, and the worker pool's handling of failed, hung and killed motions."""

import pathlib

import fake_retarget
import numpy as np
import pytest
import retarget_amass as ra


def smplx_motion(path, n=40, gender="neutral", **extra):
    """Write a minimal AMASS SMPL-X N motion file (zero poses) to path."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        gender=np.array(gender),
        betas=np.zeros(16),
        pose_body=np.zeros((n, 63)),
        root_orient=np.zeros((n, 3)),
        trans=np.zeros((n, 3)),
        mocap_frame_rate=np.array(120.0),
        **extra,
    )


def test_list_jobs(tmp_path):
    """Shape files, excluded names, done and failed motions are skipped; the tree is mirrored."""
    src, tgt = tmp_path / "amass", tmp_path / "pkl"
    for rel in (
        "CMU/01/01_01_stageii.npz",
        "CMU/01/neutral_stagei.npz",
        "CMU/01/01_02_stagei.npz",
        "KIT/3/walking_slow01_stageii.npz",
        "KIT/3/crawl01_stageii.npz",
        "BMLrub/rub001/0001_walk_stageii.npz",
        "CMU/01/01_03_stageii.npz",
        "CMU/01/notes.txt",
    ):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_bytes(b"")
    (tgt / "CMU/01").mkdir(parents=True)
    (tgt / "CMU/01/01_03_stageii.pkl").write_bytes(b"")
    (tgt / "_failed.tsv").write_text("KIT/3/walking_slow01_stageii.npz\tValueError: x\n")
    jobs, skipped = ra.list_jobs(src, tgt)
    rels = sorted(r for _, _, r in jobs)
    assert rels == ["BMLrub/rub001/0001_walk_stageii.npz", "CMU/01/01_01_stageii.npz"]
    assert skipped == {"name excluded": 1, "already retargeted": 1, "failed before": 1}
    dst = {r: d for _, d, r in jobs}
    assert dst["CMU/01/01_01_stageii.npz"] == tgt / "CMU/01/01_01_stageii.pkl"
    jobs, _ = ra.list_jobs(src, tgt, retry_failed=True)
    assert len(jobs) == 3


def test_hard_motions_are_read():
    """GMR's hard-motion lists parse to flattened names."""
    hard = ra.hard_motions()
    assert "ACCAD_Male2MartialArtsExtended_c3d_Extended_3_stageii" in hard


def test_dry_run(tmp_path, capsys):
    """--dry-run lists the jobs and exits 0 without importing GMR; a missing directory is exit 2."""
    smplx_motion(tmp_path / "a" / "X" / "m_stageii.npz")
    assert ra.main([str(tmp_path / "a"), str(tmp_path / "b"), "--dry-run"]) == 0
    assert "X/m_stageii.npz" in capsys.readouterr().out
    assert ra.main([str(tmp_path / "missing"), str(tmp_path / "b")]) == 2


def test_name_exclusion_ignores_case(tmp_path):
    """GMR's name exclusions match any case (Crawl, UPSTAIRS)."""
    for rel in ("KIT/1/Crawl01_stageii.npz", "KIT/1/UPSTAIRS_stageii.npz", "KIT/1/walk_stageii.npz"):
        smplx_motion(tmp_path / "a" / rel)
    jobs, skipped = ra.list_jobs(tmp_path / "a", tmp_path / "b")
    assert [r for _, _, r in jobs] == ["KIT/1/walk_stageii.npz"] and skipped == {"name excluded": 2}


def test_sample_is_evenly_spaced():
    """--limit takes an evenly spaced sample, so a probe sees every dataset."""
    assert ra.sample(list(range(10)), 3) == [0, 3, 6]
    assert ra.sample(list(range(4)), 0) == [0, 1, 2, 3] == ra.sample(list(range(4)), 9)


@pytest.mark.parametrize(
    "value", ["neutral", "Neutral ", b"neutral", np.array("neutral"), np.array(b"neutral"), np.array(["neutral"])]
)
def test_gender_forms(value):
    """AMASS stores gender as str, bytes or arrays of either; all read as 'neutral'."""
    assert ra.gender_of(value) == "neutral"


def test_input_checks(tmp_path):
    """Empty, archives-only, SMPL+H and gendered inputs are refused with the fix; SMPL-X N passes."""
    models = tmp_path / "models"
    (tmp_path / "empty").mkdir()
    assert "holds no motions" in ra.check_input(tmp_path / "empty", models)
    arch = tmp_path / "arch"
    arch.mkdir()
    (arch / "CMU.tar.bz2").write_bytes(b"")
    msg = ra.check_input(arch, models)
    assert "archive" in msg and "tar -xjf" in msg
    smplh = tmp_path / "smplh" / "CMU" / "01" / "01_01_poses.npz"
    smplh.parent.mkdir(parents=True)
    np.savez(
        smplh,
        poses=np.zeros((5, 156)),
        trans=np.zeros((5, 3)),
        betas=np.zeros(16),
        gender=np.array("male"),
        mocap_framerate=np.array(120.0),
    )
    msg = ra.check_input(tmp_path / "smplh", models)
    assert "SMPL+H" in msg and "SMPL-X N" in msg
    smplx_motion(tmp_path / "good" / "KIT" / "1" / "a_stageii.npz", gender=np.array(b"neutral"))
    assert ra.check_input(tmp_path / "good", models) == ""
    smplx_motion(tmp_path / "male" / "KIT" / "1" / "a_stageii.npz", gender="male")
    assert "SMPLX_MALE.npz is missing" in ra.check_input(tmp_path / "male", models)
    assert ra.main([str(tmp_path / "smplh"), str(tmp_path / "out")]) == 2
    assert ra.main([str(arch), str(tmp_path / "out"), "--check-input"]) == 2
    assert ra.main([str(tmp_path / "good"), str(tmp_path / "out"), "--check-input"]) == 0


def run_fake(tmp_path, names, workers=2, timeout=3.0):
    """Run retarget_all on empty motion files with fake_retarget.by_name; return (exit code, stats, pkl dir)."""
    src, tgt = tmp_path / "amass", tmp_path / "pkl"
    for name in names:
        (src / "X").mkdir(parents=True, exist_ok=True)
        (src / "X" / name).write_bytes(b"")
    jobs, _ = ra.list_jobs(src, tgt)
    code, stats = ra.retarget_all(jobs, tgt, "unused", "unused", workers, 0.0, timeout, 0.0, fake_retarget.by_name)
    return code, stats, tgt


def test_failed_hung_and_killed_motions_are_recorded(tmp_path, monkeypatch):
    """A raising, a hung and an OOM-killed motion are each recorded in _failed.tsv; the run completes (exit 1)."""
    monkeypatch.setattr(ra, "POLL_S", 0.5)
    names = ["a_stageii.npz", "raise_stageii.npz", "hang_stageii.npz", "killme_stageii.npz", "b_stageii.npz"]
    code, stats, tgt = run_fake(tmp_path, names)
    assert code == ra.EXIT_SOME_FAILED and stats["done"] == 2 and stats["failed"] == 3
    failed = ra.read_failed(tgt)
    assert failed["X/raise_stageii.npz"].startswith("ValueError")
    assert failed["X/hang_stageii.npz"].startswith("Timeout")
    assert failed["X/killme_stageii.npz"].startswith("WorkerDied")
    assert (tgt / "X" / "a_stageii.pkl").exists() and (tgt / "X" / "b_stageii.pkl").exists()
    assert not list((tgt / "_inflight").iterdir())
    jobs, skipped = ra.list_jobs(tmp_path / "amass", tgt)
    assert jobs == [] and skipped == {"already retargeted": 2, "failed before": 3}


def test_repeated_worker_deaths_abort(tmp_path, monkeypatch):
    """MAX_DEATHS workers dying in a row abort the run (exit 3); the dead motions are recorded, no marker is left."""
    monkeypatch.setattr(ra, "POLL_S", 0.5)
    names = [f"killme{i}_stageii.npz" for i in range(4)] + ["z_stageii.npz"]
    code, stats, tgt = run_fake(tmp_path, names, workers=1)
    assert code == ra.EXIT_ABORTED
    assert sum(e.startswith("WorkerDied") for e in ra.read_failed(tgt).values()) >= ra.MAX_DEATHS
    assert not list((tgt / "_inflight").iterdir())


def test_markers_of_a_killed_run_are_recorded(tmp_path):
    """A marker whose worker no longer exists is recorded as WorkerLost at the next start; a live one is kept."""
    import os

    import psutil

    markers = tmp_path / "_inflight"
    markers.mkdir()
    ra.marker_path(markers, "X/dead_stageii.npz").write_text("X/dead_stageii.npz\t999999999\t1.0\t2.0\n")
    me = psutil.Process()
    live = ra.marker_path(markers, "X/live_stageii.npz")
    live.write_text(f"X/live_stageii.npz\t{os.getpid()}\t{me.create_time()}\t2.0\n")
    failed = {}
    assert ra.recover_markers(markers, failed) == 1
    assert failed["X/dead_stageii.npz"].startswith("WorkerLost") and live.exists()


def test_retry_clears_fixed_failures(tmp_path):
    """A motion retried with --retry-failed that now succeeds leaves _failed.tsv."""
    tgt = tmp_path / "pkl"
    tgt.mkdir()
    ra.write_failed(tgt, {"X/a_stageii.npz": "ValueError: x", "X/raise_stageii.npz": "ValueError: y"})
    src = tmp_path / "amass" / "X"
    src.mkdir(parents=True)
    for name in ("a_stageii.npz", "raise_stageii.npz"):
        (src / name).write_bytes(b"")
    jobs, _ = ra.list_jobs(tmp_path / "amass", tgt, retry_failed=True)
    code, _ = ra.retarget_all(jobs, tgt, "unused", "unused", 1, 0.0, 30.0, 0.0, fake_retarget.by_name)
    assert code == ra.EXIT_SOME_FAILED and list(ra.read_failed(tgt)) == ["X/raise_stageii.npz"]


def test_chunked_smplx_load(tmp_path, monkeypatch):
    """The body model runs in CHUNK-frame pieces without vertices; outputs are concatenated in order."""
    import numpy as np
    import torch

    n = 2500
    path = tmp_path / "m_stageii.npz"
    np.savez(
        path,
        gender=np.array("neutral"),
        betas=np.arange(16, dtype=float) * 0.1,
        pose_body=np.zeros((n, 63)),
        root_orient=np.zeros((n, 3)),
        trans=np.arange(n * 3, dtype=float).reshape(n, 3),
        mocap_frame_rate=np.array(120.0),
    )
    calls = []

    class FakeModel:
        """Stand in for smplx's SMPLX: joints = transl, records each call's batch size."""

        def __call__(self, **kw):
            """Return an output with joints, global_orient and full_pose for this chunk."""
            assert kw["return_verts"] is False and not torch.is_grad_enabled()
            m = kw["transl"].shape[0]
            calls.append(m)
            return type(
                "Out",
                (),
                {
                    "joints": kw["transl"][:, None, :].repeat(1, 2, 1),
                    "global_orient": kw["global_orient"],
                    "full_pose": torch.zeros(m, 165),
                },
            )()

    monkeypatch.setattr(ra, "CHUNK", 1000)
    data, _, out, height = ra.load_smplx_chunked(path, "unused", create=lambda *a, **k: FakeModel())
    assert calls == [1000, 1000, 500]
    assert out.joints.shape == (n, 2, 3) and torch.equal(out.joints[:, 0], torch.tensor(data["trans"]).float())
    assert out.full_pose.shape == (n, 165)
    assert height == 1.66
