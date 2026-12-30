"""The method cards of patchwork: complete, seen by the docs, and checked."""

from methodcard.testing import method_suite

TestMethodCards = method_suite("patchwork")


def test_the_suite_has_the_cards_of_all_modules() -> None:
    """Not only those of the fields and kernels, whose suite is collected before this one."""
    (marks,) = TestMethodCards.test_card.pytestmark
    parts = {name.split(".")[1] for name in marks.args[1]}
    assert parts >= {"fields", "kernels", "maps", "mesh", "solvers", "spaces"}
