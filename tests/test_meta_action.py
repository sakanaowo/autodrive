import numpy as np
import pytest

from tagdrive.data import EgoMotion
from tagdrive.taggers.meta_action import SOURCE, run_meta_action


def ego(v, h, t0=0.0, dt=0.1):
    v, h = np.asarray(v, float), np.asarray(h, float)
    x = np.cumsum(v * np.cos(h)) * dt
    y = np.cumsum(v * np.sin(h)) * dt
    return EgoMotion(t=t0 + np.arange(len(v)) * dt, x=x, y=y, heading=h, speed=v)


T = np.arange(0, 15, 0.1)
BRAKE = np.where(T < 5, 10.0, np.where(T < 8, 10 - 3 * (T - 5), 1.0))  # brake 5-8 s
STRAIGHT = np.zeros_like(T)


def by_tag(tags, prefix):
    return [g for g in tags if g.tag.startswith(prefix)]


def test_hard_brake_gives_deceleration_tag_over_the_brake():
    tags = run_meta_action(ego(BRAKE, STRAIGHT), "clip")
    dec = by_tag(tags, "ego.long.strong_deceleration")
    assert len(dec) == 1
    assert dec[0].start_s == pytest.approx(5.0, abs=0.5)
    assert dec[0].end_s == pytest.approx(8.0, abs=0.5)
    assert dec[0].clip_id == "clip" and dec[0].source == SOURCE
    assert dec[0].attributes["caption"] == "StrongDeceleration"


def test_left_turn_gives_steer_left_tag():
    heading = np.where(T < 9, 0.0, np.minimum((T - 9) * 0.25, np.pi / 2))
    tags = run_meta_action(ego(np.full_like(T, 5.0), heading), "clip")
    left = [g for g in by_tag(tags, "ego.lat.") if "left" in g.tag]
    assert len(left) >= 1
    assert left[0].start_s == pytest.approx(9.0, abs=0.7)


def test_tags_are_in_clip_time_and_ordered():
    tags = run_meta_action(ego(BRAKE, STRAIGHT, t0=2.0), "clip")
    assert all(2.0 <= g.start_s < g.end_s <= 2.0 + 15.0 + 1e-6 for g in tags)
    assert by_tag(tags, "ego.long.strong_deceleration")[0].start_s == pytest.approx(7.0, abs=0.5)


def test_both_channels_present():
    tags = run_meta_action(ego(BRAKE, STRAIGHT), "clip")
    assert by_tag(tags, "ego.long.") and by_tag(tags, "ego.lat.")


def test_rejects_ego_motion_not_at_10hz():
    with pytest.raises(ValueError, match="10 Hz"):
        run_meta_action(ego(BRAKE[::2], STRAIGHT[::2], dt=0.2), "clip")
