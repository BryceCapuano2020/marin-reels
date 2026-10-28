from marin_reels.cli import main


def test_main_runs() -> None:
    assert main([]) == 0
