"""Wspólne dane testów: rozwiązanie gry liczone raz na całą sesję pytest."""

import pytest

from wilk.wolfsheep_solve import solve


@pytest.fixture(scope="session")
def sol():
    return solve()
