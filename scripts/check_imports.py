"""Import each file given on the command line; fail if any import raises."""

import importlib.util
import sys
import traceback

if __name__ == "__main__":
    files = sys.argv[1:]
    has_failure = False
    for index, file in enumerate(files):
        try:
            spec = importlib.util.spec_from_file_location(f"_check_{index}", file)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load {file}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
        except Exception:
            has_failure = True
            print(file)  # noqa: T201
            traceback.print_exc()
            print()  # noqa: T201

    sys.exit(1 if has_failure else 0)
