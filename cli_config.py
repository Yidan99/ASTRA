"""JSON defaults with explicit CLI overrides and unknown-key rejection."""

import argparse
import json
from pathlib import Path


def parse_training_args(parser, argv=None):
    parser.add_argument(
        "--config", help="JSON training defaults; CLI flags take precedence"
    )
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config")
    known, _ = preliminary.parse_known_args(argv)
    if known.config:
        try:
            config = json.loads(Path(known.config).read_text())
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        actions = {
            a.dest: a for a in parser._actions if a.dest not in ("help", "config")
        }
        if not isinstance(config, dict) or set(config) - set(actions):
            parser.error(
                "Config must be an object containing known training argument names"
            )
        for name, value in config.items():
            action = actions[name]
            if action.type is int and (
                not isinstance(value, int) or isinstance(value, bool)
            ):
                parser.error(name + " must be an integer")
            if action.type is float and (
                not isinstance(value, (float, int)) or isinstance(value, bool)
            ):
                parser.error(name + " must be numeric")
            if action.type is None and not isinstance(value, str):
                parser.error(name + " must be a string")
            if action.choices is not None and value not in action.choices:
                parser.error("Invalid value for " + name)
        parser.set_defaults(**config)
    return parser.parse_args(argv)
