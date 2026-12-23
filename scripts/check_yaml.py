"""Checks YAML files (syntax, no name twice), then config.yaml and every prompt version as the app would load them.
No network. Usage: python -m scripts.check_yaml [file ...]"""

import os
import sys
from pathlib import Path

import yaml

# What is committed is checked, not this machine's own values.
os.environ.update(BANKNOTEAI_NO_DOTENV="1", BANKNOTEAI_NO_LOCAL_CONFIG="1")


def main(files: list[str]) -> int:
    try:
        import config
        from app.agent import prompts
    except ValueError as error:  # config.ConfigError: raised while config.py is imported
        print(error)
        return 1
    problems = []
    for name in (f for f in files if f.endswith((".yaml", ".yml"))):  # the hook also passes the Python files that load them
        try:
            config.read_yaml(Path(name))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
            problems.append(f"{name}: {error}")
    for number in {*prompts.available(), config.SETTINGS.prompts.version}:
        try:
            prompts.load(number)
        except prompts.PromptError as error:
            problems.append(str(error))
    print("\n".join(problems) or f"config.yaml and prompt versions {', '.join(prompts.available())}: ok")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
