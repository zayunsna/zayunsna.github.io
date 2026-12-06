---
hub: upgrades
layout: post
title: "Using Python 3.15 frozendict for configs and pandas inputs"
description: >
  Use frozendict for read-only configs and cache keys. See which pandas mapping calls need dict() in tests with
  pandas 3.1.0 and 3.1.2.
image: /assets/img/blog/python_frozendict/cover.png
lastmod: 2026-12-07
last_modified_at: 2026-12-07
sitemap:
  changefreq: daily
  priority: 1.0
---

# Using Python 3.15 frozendict for configs and pandas inputs

If your code passes a Python 3.15 `frozendict` of column data to pandas, check the result's column
names. In pandas 3.1.0 and 3.1.2, a two-column input became a single column containing the keys,
with no warning. Pass `dict(columns)` to get the intended DataFrame.

`frozendict` is Python 3.15's built-in read-only mapping. Its keys and their associated objects
are fixed at creation. When all its values are hashable, the mapping can be a cache key, a dict
key, or a set member. Use it for read-only configs and defaults. [PEP 814](https://peps.python.org/pep-0814/)

## Check the DataFrame columns

```python
import pandas as pd

columns = frozendict(a=[1, 2], b=[3, 4])
print(pd.DataFrame(columns).to_dict("list"))
print(pd.DataFrame(dict(columns)).to_dict("list"))
```

```
{0: ['a', 'b']}
{'a': [1, 2], 'b': [3, 4]}
```

The direct call iterated over the keys. The result was 2×1 with a string column named `0`.
After conversion, the result was 2×2 with two `int64` columns. For an upgrade test, check the
column labels, dtypes, and values together. A row count check alone would pass here.

Use the same shallow `dict()` conversion for the mapping arguments below. The conversion
copies the mapping and keeps references to its values, including the lists in this example.

## pandas mapping arguments

On 2026-12-07 I reran the original script and checked five calls in separate environments on
CPython 3.15.0, macOS 27.0.1 (Apple M5, arm64). Both used NumPy 2.5.5, python-dateutil 4.0.0,
and tzdata 2026.6. pandas 3.1.2 was the latest release on PyPI that day. [PyPI release](https://pypi.org/project/pandas/3.1.2/) ·
[pandas 3.1.2 release notes](https://pandas.pydata.org/docs/whatsnew/v3.1.2.html)

The constructors used `frozendict(a=[1, 2], b=[3, 4])`. The other calls used a DataFrame with
`a=[1.0, None]` and `k=[1, 1]`. The `isin` check looked for `1.0` in column `a`, `fillna`
filled `a` with zero, and `groupby("k").agg` summed `a`. pandas 3.1.0 and 3.1.2 produced
the same results in all five tests.

| API | `frozendict` | With `dict()` |
|---|---|---|
| `DataFrame` | `{0: ['a', 'b']}` | `{'a': [1, 2], 'b': [3, 4]}` |
| `from_dict` | `{0: ['a', 'b']}` | `{'a': [1, 2], 'b': [3, 4]}` |
| `isin` | `[False, False]` | `[True, False]` |
| `fillna` | `ValueError` | `[1.0, 0.0]` |
| `groupby.agg` | `TypeError` | `[1.0]` |

The last three rows show column `a`. In the `isin` test, `k` was `[False, False]` in every run.
`DataFrame` and `isin` gave no warnings. The `Pandas4Warning` from `from_dict` suggests using
the constructor, which also returns the wrong column with direct `frozendict` input in these
releases. All five `dict()` calls matched the plain-`dict` baseline on labels, dtypes, and
values without warnings.
[Recheck script](/assets/code/python_frozendict/pandas_frozendict_recheck.py) ·
[pandas 3.1.0 output](/assets/code/python_frozendict/pandas_recheck_3.1.0.txt) ·
[pandas 3.1.2 output](/assets/code/python_frozendict/pandas_recheck_3.1.2.txt)

As of 2026-12-07, the constructor bug and the `from_dict` deprecation discussion were both
open under the pandas 3.1.3 milestone. The broader proposal for constructor input implementing
`Mapping` was open under the 3.2 milestone. `MappingProxyType` also produced `{0: ['a', 'b']}`
in both tested releases. [Constructor bug #71853](https://github.com/pandas-dev/pandas/issues/71853) ·
[`from_dict` issue #72068](https://github.com/pandas-dev/pandas/issues/72068) ·
[General `Mapping` proposal #72069](https://github.com/pandas-dev/pandas/issues/72069)

### What the October run recorded

On 2026-10-27, I tested on macOS (Apple M5) with Python 3.15.0 (released 2026-10-09) and pandas
3.1.0. For the inputs in that run, `pd.Series(m)`, `Series.map(m)`, `df.rename(columns=m)`, and
`df.astype(m)` matched `dict`. The constructor returned the same wrong table seen in December.
`df.fillna(m)` raised `ValueError: Invalid fill value: expected scalar, dict, Series or DataFrame; got frozendict`.
`df.groupby("city").agg(m)` raised `TypeError: 'frozendict' object does not support item assignment`.
`frozendict` implements `Mapping` and inherits directly from `object`. In these examples,
`json.dumps`, `pickle`, and `**` unpacking also worked.
[Python 3.15.0 release](https://www.python.org/downloads/release/python-3150/) ·
[Original script](/assets/code/python_frozendict/frozendict_demo.py) ·
[October output](/assets/code/python_frozendict/frozendict_out.txt) ·
[December 3.1.0 rerun](/assets/code/python_frozendict/frozendict_demo_3.1.0.txt) ·
[December 3.1.2 rerun](/assets/code/python_frozendict/frozendict_demo_3.1.2.txt)

## Cache a function that takes a config

A function wrapped in `functools.cache` needs hashable arguments. A plain dict raises
`TypeError`. A `frozendict` with hashable values lets the function receive a mapping.

```python
import functools

calls = 0

@functools.cache
def train(params):
    global calls
    calls += 1
    return f"model(lr={params['lr']}, depth={params['depth']})"

try:
    train({"lr": 0.1, "depth": 6})
except TypeError as error:
    print(f"TypeError: {error}")

train(frozendict(lr=0.1, depth=6))
train(frozendict(depth=6, lr=0.1))            # same items, different order
train(frozendict({"lr": 0.1, "depth": 6}))    # built from a dict
print(calls, train.cache_info())
```

```
TypeError: unhashable type: 'dict'
1 CacheInfo(hits=2, misses=1, maxsize=None, currsize=1)
```

The three `frozendict` calls hit the same cache entry, so the body ran once. Order does not matter for equality or for
the hash, and a `frozendict` also equals a `dict` with the same items:

```python
a, b = frozendict(x=1, y=2), frozendict(y=2, x=1)
print(a == b, hash(a) == hash(b), a == dict(x=1, y=2))   # True True True
print(list(a), list(b))                                  # ['x', 'y'] ['y', 'x']
```

Iteration still follows insertion order, like a dict.

On earlier Python versions, `tuple(sorted(params.items()))` can be a cache key if the keys can
be sorted and every item is hashable. The function receives a tuple in that case.

## frozendict vs MappingProxyType

`types.MappingProxyType` has exposed a read-only view since Python 3.3. Changes made through
the original dict appear in the view.

```python
from types import MappingProxyType

settings = {"currency": "USD"}
view = MappingProxyType(settings)
frozen = frozendict(settings)
settings["currency"] = "EUR"            # someone mutates the original dict

print(view["currency"], frozen["currency"])   # EUR USD
hash(view)                                    # TypeError: unhashable type: 'dict'
```

| | `dict` | `MappingProxyType` | `frozendict` |
|---|---|---|---|
| `m["k"] = v` | allowed | TypeError | TypeError |
| Changes if the source dict changes | — | yes (it is a view) | no (it is a copy) |
| Hashable with a plain dict as the source (cache key, set member) | no | no | yes, if every value is hashable |
| `isinstance(m, dict)` | True | False | False |

Use `MappingProxyType` when you want to expose live data read-only, for example a class's internal registry.
Use `frozendict` when the associations should stay as they were at creation.

## A safe default argument

A dict used as a default argument is created once and shared by every call.

```python
def add_tag_dict(row, defaults={}):
    defaults.setdefault("seen", 0)
    defaults["seen"] += 1                   # changes the shared default
    return {**defaults, **row}

def add_tag_frozen(row, defaults=frozendict(source="api")):
    return {**defaults, **row}

print([add_tag_dict({"id": i})["seen"] for i in range(3)])   # [1, 2, 3]
print([add_tag_frozen({"id": i}) for i in range(2)])
# [{'source': 'api', 'id': 0}, {'source': 'api', 'id': 1}]
```

The counter kept growing because all three calls shared one dict. With a `frozendict` default, code that tries to
change the default fails on the first call (`frozendict` has no `setdefault`, and item assignment
raises `TypeError`). Read-only use via `**` unpacking works as before.

## Only the top level is frozen

Each key keeps pointing to the same object. A list stored as a value still accepts changes.

```python
cfg = frozendict(features=["age", "income"])
cfg["features"].append("zip_code")      # the list inside is still a list
print(cfg)       # frozendict({'features': ['age', 'income', 'zip_code']})
hash(cfg)        # TypeError: unhashable type: 'list'
```

Creating it worked, and the error came only when the object was hashed. A config with a list inside can't be a
cache key. Use tuples (or nested `frozendict`s) for the values when you need hashing.

"Changing" a frozendict always creates a new one. `|` merges, and `|=` rebinds the name. Other references keep the
old object:

```python
base = frozendict(lr=0.1, depth=6)
tuned = base | {"lr": 0.05}       # frozendict({'lr': 0.05, 'depth': 6})
alias = base
base |= {"depth": 8}
print(base, alias)                # frozendict({'lr': 0.1, 'depth': 8}) frozendict({'lr': 0.1, 'depth': 6})
alias.update(depth=10)            # AttributeError: 'frozendict' object has no attribute 'update'
```

## Construction, lookup, and hash cost

These are the 2026-10-27 measurements from `timeit` (best of 5) on the Apple M5. The build
row starts from a dict. Converting a `frozendict` back to a dict is a separate operation.

| Operation | `dict` | `frozendict` |
|---|---:|---:|
| Build from a 20-key dict | 51.0 ns | 49.3 ns |
| Lookup `m["k7"]` | 9.9 ns | 9.9 ns |
| `hash()` of a new 20-key object | — | ~73 ns |
| `hash()` again, same object (20, 1,000 or 100,000 keys) | — | 13.5–13.8 ns |
| `sys.getsizeof`, 20 keys | 464 bytes | 472 bytes |

Building and lookups cost the same as with a dict. The first `hash()` walks the items. Repeated hashes of the same
object took the same ~13.5 ns at 20 keys and at 100,000 keys, which means the result is stored after the first
call. A large frozendict used as a cache key pays the hashing cost once.

For the other 3.15 changes (lazy imports, unpacking in comprehensions, the new profiler), see
[Python 3.15 for data work](/blog/2026-10-12-python_3_15_data/).
