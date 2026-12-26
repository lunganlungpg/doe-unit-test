"""pytest collects every *.doe.toml file: each check becomes one test."""

from __future__ import annotations

import pytest

from .design import DesignError
from .spec import load


def pytest_collect_file(file_path, parent):
    if file_path.name.endswith(".doe.toml"):
        return DesignFile.from_parent(parent, path=file_path)


class DesignFile(pytest.File):
    def collect(self):
        for name, f in load(self.path)[1]:
            yield DesignCheck.from_parent(self, name=name, check=f)


class DesignCheck(pytest.Item):
    def __init__(self, *, check, **kwargs):
        super().__init__(**kwargs)
        self.check = check

    def runtest(self):
        self.check()

    def repr_failure(self, excinfo, style=None):
        if isinstance(excinfo.value, DesignError):
            return str(excinfo.value)
        return super().repr_failure(excinfo, style)

    def reportinfo(self):
        return self.path, None, f"{self.path.name}: {self.name}"
