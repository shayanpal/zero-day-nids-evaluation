"""Load only the model weights from a CLOSR checkpoint without executing pickled code.
Every class that is not a tensor-rebuild helper or a plain container is replaced by an inert stub."""
import collections
import pickle
import types
import torch as T

_ALLOW = {("collections", "OrderedDict"): collections.OrderedDict,
          ("collections", "defaultdict"): collections.defaultdict,
          ("builtins", "dict"): dict, ("builtins", "list"): list, ("builtins", "tuple"): tuple,
          ("builtins", "set"): set, ("torch", "Size"): T.Size}


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__["_state"] = state

    def __call__(self, *a, **k):
        return _Stub()


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOW:
            return _ALLOW[(module, name)]
        if module == "torch._utils" and name.startswith("_rebuild"):
            return getattr(__import__("torch._utils", fromlist=[name]), name)
        if module == "torch" and name.endswith("Storage"):
            return getattr(T, name)
        if module == "torch" and name in ("float32", "float16", "int64", "device"):
            return getattr(T, name)
        return _Stub


_mod = types.ModuleType("safe_pickle")
_mod.Unpickler = _Unpickler
_mod.load = pickle.load
_mod.__name__ = "safe_pickle"


def load_weights(path):
    ck = T.load(path, map_location="cpu", pickle_module=_mod, weights_only=False)
    return ck["model_state_dict"]
