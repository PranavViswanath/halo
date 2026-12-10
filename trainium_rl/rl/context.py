"""The nki_kernel environment's model-facing context (its system prompt and tool schemas) as a JSON file, so expert
iteration on a host without the Halo image writes SFT rows that open exactly as the environment's episodes do.
Run inside the Halo image: python -m trainium_rl.rl.context --out <ctx.json>"""

import argparse
import json

from trainium_rl.environment.nki_kernel import SUBMIT_TOOL, NkiKernelEnvironment, build_system_prompt


def build_context() -> dict:
    return {"system": build_system_prompt(), "tools": NkiKernelEnvironment().get_tools_schema(),
            "submit_tool": SUBMIT_TOOL}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.out, "w", encoding="utf8") as f:
        json.dump(build_context(), f, indent=1)


if __name__ == "__main__":
    main()
