"""Name hints, kinematic tags, tiers and the coverage tables of select_clips."""

import numpy as np
import pytest
import select_clips as sc


def test_name_hints():
    """AMASS-style names give locomotion hints, or nothing (CMU numbers)."""
    tags, ex = sc.name_tags("ACCAD/Male1Walking_c3d/Walk_B10_-_Walk_turn_left_45_stageii.npz")
    assert "name_walk" in tags and "name_turn" in tags and not ex
    tags, ex = sc.name_tags("KIT/3/walking_slow01_stageii.npz")
    assert tags == ["name_walk"] and not ex
    assert sc.name_tags("ACCAD/Male1Running_c3d/Run_C24_-_quick_side_step_left_stageii.npz")[0] == [
        "name_run",
        "name_sidestep",
    ]
    assert sc.name_tags("CMU/01/01_01_stageii.npz") == ([], False)
    assert sc.name_tags("KIT/3/walking_backwards01_stageii.npz")[0] == ["name_walk", "name_backward"]
    assert sc.name_tags("KIT/317/trunk_rotation01_stageii.npz")[0] == []
    assert sc.name_tags("KIT/8/restart_stageii.npz")[0] == []


EXCLUDED = (
    "BMLrub/rub001/0001_treadmill_norm_stageii.npz",
    "BMLrub/rub012/0007_treadmill_jog_stageii.npz",
    "Transitions/mazen_c3d/sitdown_walk_stageii.npz",
    "Transitions/mazen_c3d/walk_sit_stageii.npz",
    "EyesJapanDataset/hamada/pose-11-sit chair-hamada_stageii.npz",
    "ACCAD/Male2General_c3d/A13_-_Lie_Down_stageii.npz",
    "KIT/1747/crawling01_stageii.npz",
    "KIT/425/upstairs01_stageii.npz",
    "KIT/425/downstairs02_stageii.npz",
    "MPI_HDM05/bk/HDM_bk_03-02_01_120_climbStairs_stageii.npz",
    "ACCAD/Male2General_c3d/kneeling_stageii.npz",
    "CMU/140/handstand_walk_stageii.npz",
    "ACCAD/Male2MartialArtsExtended_c3d/Extended_3_Cartwheel_stageii.npz",
    "DanceDB/2010/Breakdance_Flip_stageii.npz",
    "KIT/9/skiing01_stageii.npz",
    "ACCAD/Female1General_c3d/A9_-_fall_forward_stageii.npz",
)
KEPT = (
    "Transitions/mazen_c3d/walk_skip_stageii.npz",
    "DanceDB/2011/Ballet_Pirouette_stageii.npz",
    "Transitions/mazen_c3d/transition_jog_walk_stageii.npz",
    "BMLrub/rub001/0003_normal_walk_stageii.npz",
    "KIT/317/trunk_rotation01_stageii.npz",
    "ACCAD/Male2General_c3d/A6-_lift_box_stageii.npz",
    "HumanEva/S2/Box_1_stageii.npz",
    "KIT/11/pick_up_cup01_stageii.npz",
    "ACCAD/Female1General_c3d/throw_ball_stageii.npz",
    "ACCAD/Male2MartialArtsPunches_c3d/E1_-_Jab_punch_stageii.npz",
    "GRAB/s1/apple_eat_1_stageii.npz",
    "SFU/0005/0005_Jogging001_stageii.npz",
    "KIT/359/turn_left08_stageii.npz",
    "ACCAD/Female1Gestures_c3d/D2_-_Wait_1_stageii.npz",
    "BMLmovi/Subject_1_F_MoSh/Subject_1_F_10_stageii.npz",
    "TotalCapture/s1/acting1_stageii.npz",
    "KIT/8/situp_stageii.npz",
    "ACCAD/Male1Walking_c3d/Walk_B4_-_Stand_to_Walk_Back_stageii.npz",
)


@pytest.mark.parametrize("path", EXCLUDED)
def test_unsuitable_names_are_excluded(path):
    """Sitting, lying, crawling, stairs, treadmills, acrobatics and the like are excluded by whole word."""
    assert sc.name_tags(path)[1], path


@pytest.mark.parametrize("path", KEPT)
def test_other_names_are_kept(path):
    """Manipulation, sports, dance and names that only contain an excluded word (skip, ballet) are kept."""
    assert not sc.name_tags(path)[1], path


def test_arms_tag():
    """A tool frame sweeping the workspace at a slow base tags the arms; a still arm or a walking base does not."""
    n = 250
    t = np.arange(n) / sc.FPS
    tools = np.zeros((n, 2, 3))
    tools[:, 0] = [0.4, 0.25, 0.0]
    tools[:, 1, 0] = 0.4 + 0.3 * np.sin(2 * np.pi * 0.5 * t)
    tools[:, 1, 2] = 0.3 * np.cos(2 * np.pi * 0.5 * t)
    still = np.zeros((n, 3))
    m = sc.arm_metrics(tools, still)
    assert m["arms"] == 1 and m["arm_cells"] >= sc.ARM_MIN_CELLS and m["slow_s"] == pytest.approx(5.0)
    walking = np.tile([1.0, 0.0, 0.0], (n, 1))
    assert sc.arm_metrics(tools, walking)["arms"] == 0
    tools[:, 1] = tools[:, 0]
    assert sc.arm_metrics(tools, still)["arms"] == 0


def test_motion_tags_and_tiers():
    """Sustained commands tag the motion; sway does not; tiers follow the tags."""
    n = 300
    fwd = np.tile([1.0, 0.0, 0.0], (n, 1))
    assert sc.motion_tags(fwd) == ["walk"]
    side = np.tile([0.0, 0.35, 0.0], (n, 1))
    assert "sidestep" in sc.motion_tags(side)
    spin = np.tile([0.0, 0.0, 1.2], (n, 1))
    assert {"turn", "turn_in_place"} <= set(sc.motion_tags(spin))
    sway = np.zeros((n, 3))
    sway[:, 1] = 0.3 * (np.sin(np.arange(n) * 2 * np.pi / 40) > 0)  # 0.4-s bursts
    assert "sidestep" not in sc.motion_tags(sway)
    stop_go = np.zeros((n, 3))
    stop_go[150:, 0] = 1.0
    assert {"walk", "idle", "startstop"} <= set(sc.motion_tags(stop_go))
    assert sc.tier_of(["walk"], []) == 0
    assert sc.tier_of(["idle"], []) == 1
    assert sc.tier_of([], ["name_walk"]) == 1
    assert sc.tier_of([], []) == 2


def test_histogram_and_regions():
    """Seconds land in the right bins and named regions; under-covered regions are flagged."""
    cmd = np.zeros((500, 3))
    cmd[:400, 0] = 1.0
    h, outside, reg = sc.coverage(np.vstack([cmd, [[3.0, 0.0, 0.0]]]))
    assert h.sum() == 500 / sc.FPS and outside == 1 / sc.FPS
    regions = {name: (s, thin) for name, s, _, thin in sc.region_table(reg, h.sum())}
    assert regions["forward fast (vx>0.8)"][0] == pytest.approx(8.02) and not regions["forward fast (vx>0.8)"][1]
    assert regions["backward (vx<-0.2)"] == (0.0, True)
    assert regions["stand (|v|<0.1, |wz|<0.2)"][0] == 2.0
