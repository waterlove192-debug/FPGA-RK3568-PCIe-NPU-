"""Minimal local fallback for `addict.Dict`.

This avoids pip installation issues in restricted environments.
"""


class Dict(dict):
    """A tiny subset of addict.Dict used by YOLOv6 config loader."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.update(*args, **kwargs)

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:
            raise KeyError(item) from exc

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, item):
        try:
            del self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setitem__(self, key, value):
        if isinstance(value, dict) and not isinstance(value, Dict):
            value = Dict(value)
        elif isinstance(value, list):
            value = [Dict(v) if isinstance(v, dict) and not isinstance(v, Dict) else v for v in value]
        super().__setitem__(key, value)

    def update(self, *args, **kwargs):
        other = dict(*args, **kwargs)
        for k, v in other.items():
            self[k] = v
