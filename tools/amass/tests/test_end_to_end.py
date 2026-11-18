"""End to end on stand-in pkls: conversion, filter, selection with mirrors, and the summary."""

import csv

import filter_clips
import h12kin
import numpy as np
import pkl_to_clip
import pytest
import select_clips
import standins
import summary


def read_csv(path):
    """Return a CSV's rows as dicts."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_pipeline_on_standins(tmp_path, h12):
    """Good clips pass and are selected with mirrors; bad ones fail for the reason they were built for."""
    standins.write_standin_tree(tmp_path / "amass_pkl", h12)
    clips, reports = tmp_path / "clips" / "all", tmp_path / "reports"
    assert pkl_to_clip.main([str(tmp_path / "amass_pkl"), str(clips), "--workers", "4"]) == 0
    report = reports / "filter_report.csv"
    assert filter_clips.main([str(clips), str(report), "--workers", "4"]) == 0
    rows = {r["clip"]: r for r in read_csv(report)}
    expect = {
        "KIT/3/walking_medium01_stageii.npz": "",
        "KIT/3/walking_backwards01_stageii.npz": "",
        "KIT/4/walking_sideways01_stageii.npz": "",
        "KIT/4/turn_left01_stageii.npz": "",
        "ACCAD/Female1General_c3d/A1_-_Stand_stageii.npz": "",
        "ACCAD/Female1General_c3d/reach_shelf_stageii.npz": "",
        "ACCAD/Male2General_c3d/sit_on_floor_stageii.npz": "low_pelvis",
        "ACCAD/Male2General_c3d/lean_over_stageii.npz": "tilt",
        "CMU/01/01_10_stageii.npz": "limit_violation",
        "KIT/3/walking_short01_stageii.npz": "too_short",
        "CMU/02/02_04_stageii.npz": "support_drift",
        "CMU/02/02_05_stageii.npz": "flight",
        "CMU/02/02_06_stageii.npz": "flight",
        "CMU/03/03_01_stageii.npz": "golem_vel",
    }
    for clip, reason in expect.items():
        assert rows[clip]["reason"] == reason, clip
    sunk = rows["CMU/01/01_09_stageii.npz"]  # feet through the floor for the last 40 %
    assert sunk["passed"] == "1" and int(sunk["seg_end"]) < 0.6 * int(sunk["frames"])
    assert float(sunk["bad_penetration"]) > 0.3
    walk = rows["KIT/3/walking_medium01_stageii.npz"]
    assert float(walk["duration_s"]) == pytest.approx((int(walk["frames"]) - 1) / float(walk["fps"]), abs=1e-3)

    selected = tmp_path / "clips" / "selected"
    assert select_clips.main([str(report), str(clips), str(selected), str(reports), "--mirror", "--workers", "4"]) == 0
    manifest = read_csv(reports / "manifest.csv")
    by_clip = {m["clip"]: m for m in manifest}
    walk = by_clip["KIT/3/walking_medium01_stageii.npz"]
    assert walk["tier"] == "0" and "walk" in walk["tags"].split()
    assert by_clip["KIT/3/walking_medium01_stageii_mirror.npz"]["mirrored"] == "1"
    reach = by_clip["ACCAD/Female1General_c3d/reach_shelf_stageii.npz"]
    assert reach["arms"] == "1" and reach["tier"] == "1"
    assert by_clip["ACCAD/Female1General_c3d/A1_-_Stand_stageii.npz"]["arms"] == "0"
    assert not any("treadmill" in m["clip"] for m in manifest)
    assert [m["tier"] for m in manifest] == sorted(m["tier"] for m in manifest)
    trimmed = h12kin.load_clip(selected / "CMU/01/01_09_stageii.npz")
    assert len(trimmed["root_pos"]) == int(sunk["seg_end"]) - int(sunk["seg_start"])
    lo, hi = np.maximum(h12.lower, h12.golem_lower), np.minimum(h12.upper, h12.golem_upper)
    for m in manifest:
        c = h12kin.load_clip(selected / m["clip"])
        assert c["joint_names"] == h12.joint_names
        assert np.allclose(np.linalg.norm(c["root_quat"], axis=1), 1.0)
        assert (c["joint_pos"] >= lo).all() and (c["joint_pos"] <= hi).all()
    for name in (
        "coverage.png",
        "coverage_bins.csv",
        "coverage_regions.csv",
        "ee_coverage.png",
        "ee_coverage_bins.csv",
    ):
        assert (reports / name).stat().st_size > 0
    assert len(read_csv(reports / "coverage_bins.csv")) == 12 * 8 * 8
    ee = read_csv(reports / "ee_coverage_bins.csv")
    assert {r["side"] for r in ee} == {"left", "right"}
    assert sum(float(r["seconds"]) for r in ee if r["x_lo"] != "outside the grid") > 0

    text = "\n".join(summary.summary(tmp_path))
    assert "passed the filter" in text and "tier 0" in text

    # A second run measures nothing again and keeps the same report.
    before = report.read_text()
    filter_clips.main([str(clips), str(report), "--workers", "2"])
    assert report.read_text() == before


def test_select_refuses_without_a_report(tmp_path, h12, walk_clip):
    """A missing or empty filter report stops selection (exit 2) and leaves the selected clips alone."""
    selected = tmp_path / "sel"
    h12kin.save_clip(selected / "KIT" / "a_stageii.npz", **walk_clip)
    args = [str(tmp_path / "all"), str(selected), str(tmp_path / "reports"), "--workers", "1"]
    assert select_clips.main([str(tmp_path / "missing.csv")] + args) == 2
    empty = tmp_path / "empty.csv"
    filter_clips.write_report(empty, [])
    assert select_clips.main([str(empty)] + args) == 2
    assert (selected / "KIT" / "a_stageii.npz").exists()


def test_select_keeps_copies_of_unreadable_clips(tmp_path, h12, walk_clip):
    """A selected clip whose source cannot be read keeps its copies; a clip no longer selected loses them."""
    clips, reports, selected = tmp_path / "all", tmp_path / "reports", tmp_path / "sel"
    for name in ("a", "b", "c"):
        h12kin.save_clip(clips / "KIT" / f"{name}_walk_stageii.npz", **walk_clip)
    report = reports / "filter_report.csv"
    filter_clips.main([str(clips), str(report), "--workers", "1"])
    args = [str(report), str(clips), str(selected), str(reports), "--mirror", "--workers", "1"]
    assert select_clips.main(args) == 0
    assert len(list(selected.rglob("*.npz"))) == 6
    (clips / "KIT" / "a_walk_stageii.npz").write_bytes(b"broken")
    rows = read_csv(report)
    for r in rows:
        if r["clip"].startswith("KIT/b_"):
            r["passed"] = "0"
    filter_clips.write_report(report, rows)
    assert select_clips.main(args) == 0
    left = sorted(str(p.relative_to(selected)) for p in selected.rglob("*.npz"))
    assert left == [
        "KIT/a_walk_stageii.npz",
        "KIT/a_walk_stageii_mirror.npz",
        "KIT/c_walk_stageii.npz",
        "KIT/c_walk_stageii_mirror.npz",
    ]


def test_filter_resumes_from_partial(tmp_path, h12, walk_motion):
    """Rows in an interrupted run's .partial file are kept and their clips not measured again."""
    clip, _ = pkl_to_clip.pkl_to_clip(walk_motion, h12)
    for name in ("a", "b"):
        h12kin.save_clip(tmp_path / "clips" / f"{name}.npz", **clip)
    report = tmp_path / "r.csv"
    partial = tmp_path / "r.csv.partial"
    row = dict(filter_clips.evaluate(clip, h12), clip="a.npz", reason="from_partial")
    with open(partial, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=filter_clips.COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerow(row)
    filter_clips.main([str(tmp_path / "clips"), str(report), "--workers", "1"])
    rows = {r["clip"]: r for r in read_csv(report)}
    assert rows["a.npz"]["reason"] == "from_partial" and rows["b.npz"]["passed"] == "1"
    assert not partial.exists()


def test_reselect_rewrites_moved_segments(tmp_path, h12, walk_motion):
    """After a re-filter moves a clip's segment, selection rewrites the trimmed copy."""
    clip, _ = pkl_to_clip.pkl_to_clip(walk_motion, h12)
    clips, reports, selected = tmp_path / "all", tmp_path / "reports", tmp_path / "sel"
    h12kin.save_clip(clips / "KIT" / "walking_stageii.npz", **clip)
    report = reports / "filter_report.csv"
    filter_clips.main([str(clips), str(report), "--workers", "1"])
    select_clips.main([str(report), str(clips), str(selected), str(reports), "--workers", "1"])
    out = selected / "KIT" / "walking_stageii.npz"
    assert len(h12kin.load_clip(out)["root_pos"]) == len(clip["root_pos"])
    rows = read_csv(report)
    rows[0]["seg_start"], rows[0]["seg_end"] = "10", "200"
    filter_clips.write_report(report, rows)
    select_clips.main([str(report), str(clips), str(selected), str(reports), "--workers", "1"])
    assert len(h12kin.load_clip(out)["root_pos"]) == 190


def test_summary_survives_load_errors_and_failures(tmp_path):
    """A load_error row (blank metrics) and failed motions are counted, not a crash."""
    reports = tmp_path / "reports"
    filter_clips.write_report(
        reports / "filter_report.csv",
        [
            {"clip": "a.npz", "passed": 0, "reason": "load_error"},
            {
                "clip": "b.npz",
                "passed": 0,
                "reason": "at_limit",
                "duration_s": 4.0,
                "seg_duration_s": 3.0,
                "worst_limit_joint": "left_shoulder_roll_joint",
            },
        ],
    )
    (tmp_path / "amass_pkl").mkdir()
    (tmp_path / "amass_pkl" / "_failed.tsv").write_text("X/a.npz\tTimeout: no result\nX/b.npz\tWorkerDied: x\n")
    text = "\n".join(summary.summary(tmp_path))
    assert "load_error 1" in text and "left_shoulder_roll_joint 1" in text
    assert "failed: 2: Timeout 1, WorkerDied 1" in text


def test_model_load_failure_stops_the_stages(tmp_path, monkeypatch, walk_clip, walk_motion):
    """A missing URDF stops conversion and the filter instead of writing error rows."""
    import pytest

    standins.write_pkl(tmp_path / "pkl" / "a_stageii.pkl", walk_motion)
    h12kin.save_clip(tmp_path / "clips" / "a_stageii.npz", **walk_clip)
    monkeypatch.setattr(h12kin, "URDF", tmp_path / "missing.urdf")
    with pytest.raises(FileNotFoundError):
        pkl_to_clip.main([str(tmp_path / "pkl"), str(tmp_path / "out"), "--workers", "1"])
    with pytest.raises(FileNotFoundError):
        filter_clips.main([str(tmp_path / "clips"), str(tmp_path / "r.csv"), "--workers", "1"])
    assert not (tmp_path / "r.csv").exists()


def test_select_refuses_when_nothing_passed(tmp_path, h12, walk_clip):
    """A report in which no clip passed stops selection (exit 2) and keeps the selected set."""
    selected = tmp_path / "sel"
    h12kin.save_clip(selected / "KIT" / "a_stageii.npz", **walk_clip)
    report = tmp_path / "r.csv"
    filter_clips.write_report(report, [{"clip": "KIT/a_stageii.npz", "passed": 0, "reason": "load_error"}])
    args = [str(report), str(tmp_path / "all"), str(selected), str(tmp_path / "reports"), "--workers", "1"]
    assert select_clips.main(args) == 2
    assert (selected / "KIT" / "a_stageii.npz").exists()
