import pandas as pd

from book.figures.ch12_rl import p2_name, rise_then_fall


def test_rise_then_fall_needs_a_reliable_finish_before_the_exploit() -> None:
    assert rise_then_fall(pd.Series([0.3, 1.0, 0.9, 0.0, 0.0]))
    # The first evaluation (before any update) does not count.
    assert not rise_then_fall(pd.Series([0.95, 0.5, 0.0]))
    # Runs that keep finishing are not hacking.
    assert not rise_then_fall(pd.Series([0.3, 1.0, 1.0]))
    # Runs that never reached the goal reliably went straight to the exploit.
    assert not rise_then_fall(pd.Series([0.3, 0.8, 0.0]))


def test_p2_name_reuses_the_default_agent_for_full_ppo_without_lag() -> None:
    assert p2_name("ppo-full", 0) == "p3-walk-s0"
    assert p2_name("is-clip2", 16) == "p2-is-clip2-lag16-s0"
