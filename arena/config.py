"""Doc config.yaml thanh mot dict, co the ghi de tung gia tri de thu nghiem."""
import copy
import os

import yaml

_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")


def load_config(path=None, overrides=None):
    with open(path or _DEFAULT, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = copy.deepcopy(cfg)
        for dotted, value in overrides.items():
            node = cfg
            keys = dotted.split(".")
            for k in keys[:-1]:
                node = node[k]
            node[keys[-1]] = value
    return cfg
