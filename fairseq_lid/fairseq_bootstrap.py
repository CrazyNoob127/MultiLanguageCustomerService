"""在 Python 3.14 上引导 fairseq 0.12（不改动 fairseq 源码）。

Python 3.14 的 dataclasses 会把「不可 hash 的默认值」判为可变默认值并直接报错，
而 fairseq 的 FairseqConfig 就是用 `common: CommonConfig = CommonConfig()` 这种写法。
这里把 dataclasses.dataclass 包一层：类创建后补上 __hash__，让实例被视为不可变，
从而通过校验（fairseq 自身也不依赖这些 config 的 hash 语义）。
"""

import argparse
import dataclasses
import sys
import types
import typing

_FAIRSEQ_ROOT = r"E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\offical_code\fairseq"

_orig_dataclass = dataclasses.dataclass


def _patched_dataclass(cls=None, /, **kwargs):
    def wrap(c):
        new_cls = _orig_dataclass(c, **kwargs)
        if getattr(new_cls, "__hash__", None) is None:
            new_cls.__hash__ = object.__hash__
        return new_cls

    return wrap(cls) if cls is not None else wrap


dataclasses.dataclass = _patched_dataclass

# Python 3.10+ 的 `X | None` 是 types.UnionType，fairseq 会把它当 argparse 的 type= 传入，
# argparse 要求可调用 → 取出唯一的非 None 类型。注意 group 走的是 _ActionsContainer。
_orig_add_argument = argparse._ActionsContainer.add_argument


def _patched_add_argument(self, *args, **kwargs):
    type_func = kwargs.get("type")
    if type_func is not None and not callable(type_func):
        candidates = [t for t in getattr(type_func, "__args__", ()) if t is not type(None)]
        kwargs["type"] = candidates[0] if len(candidates) == 1 else str
    return _orig_add_argument(self, *args, **kwargs)


argparse._ActionsContainer.add_argument = _patched_add_argument

# fairseq 0.12 的旧 checkpoint 里存的是 argparse.Namespace，加载时会走
# convert_namespace_to_omegaconf → _override_attr，对非字面量字符串（如 --log-format json）
# 调 ast.literal_eval 会抛 ValueError。这里让 literal_eval 失败时原样返回字符串。
import ast as _ast

_orig_literal_eval = _ast.literal_eval


def _safe_literal_eval(node_or_string):
    try:
        return _orig_literal_eval(node_or_string)
    except Exception:
        return node_or_string


_ast.literal_eval = _safe_literal_eval

if _FAIRSEQ_ROOT not in sys.path:
    sys.path.insert(0, _FAIRSEQ_ROOT)
