"""Compare built-in frozendict inputs with plain dicts on CPython 3.15."""

import platform
import warnings
from importlib.metadata import version
from types import MappingProxyType

import pandas as pd


def report(name, call, data):
    print(f"\n{name}")
    expected = call(dict(data))
    for label, value in (
        ("dict", dict(data)),
        ("frozendict", frozendict(data)),
        ("dict(frozendict)", dict(frozendict(data))),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = call(value)
            except (TypeError, ValueError) as error:
                print(f"  {label}: {type(error).__name__}: {error}")
                if label != "frozendict":
                    raise
            else:
                print(f"  {label}: {result.to_dict('list')!r}")
                print(f"    shape={result.shape}; dtypes={list(map(str, result.dtypes))}")
                if label != "frozendict":
                    pd.testing.assert_frame_equal(result, expected)
        if caught:
            for warning in caught:
                print(f"    {warning.category.__name__}: {warning.message}")
        else:
            print("    warnings: none")
        if label != "frozendict":
            assert not caught


def main():
    print(f"{platform.python_implementation()} {platform.python_version()}")
    print(f"macOS {platform.mac_ver()[0]}, {platform.machine()}")
    for package in ("pandas", "numpy", "python-dateutil", "tzdata"):
        print(f"{package}=={version(package)}")

    columns = {"a": [1, 2], "b": [3, 4]}
    frame = pd.DataFrame({"a": [1.0, None], "k": [1, 1]})
    report("DataFrame(m)", pd.DataFrame, columns)
    report("DataFrame.from_dict(m)", pd.DataFrame.from_dict, columns)
    report("df.isin(m)", frame.isin, {"a": [1.0]})
    report("df.fillna(m)", frame.fillna, {"a": 0})
    report("df.groupby('k').agg(m)", frame.groupby("k").agg, {"a": "sum"})

    print(f"\nDataFrame(MappingProxyType(m)): {pd.DataFrame(MappingProxyType(columns)).to_dict('list')!r}")


if __name__ == "__main__":
    main()
