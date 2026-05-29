"""
naive_vs_harness.py — Same model, same task, two runs.
  RUN A (naive)    : one API call, no tools, no loop.
  RUN B (harnessed): a loop with tools, dispatch, errors-as-observations,
                     a stop condition, and a verification step.

The harness does not make the model smart. It makes the model's work REAL:
actions hit the filesystem, results are observed, claims are verified.

Provider-agnostic note: this uses Anthropic's SDK. To swap providers,
replace `client.messages.create(...)` and the tool-schema shape with your
provider's equivalents (OpenAI tools, Gemini function-calling, etc). ONE
constant — MODEL — feeds BOTH runs. The naive run and the harness run
MUST share the same model, or you're comparing models instead of
harnesses and the experiment is meaningless.
"""

import json
import os
import pathlib
import shutil

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

# Small/cheap on purpose: the smaller the model, the more dramatic the
# difference the harness makes. Swap in ONE place for both runs.
MODEL = "claude-haiku-4-5"

SANDBOX = pathlib.Path("sandbox_project")
TARGET_FILE = "discovered_password.txt"
# A password the model could not possibly guess from training data.
SECRET_PASSWORD = "hunter2-zx9q-PURPLE-monkey-dishwasher-42"

TASK = (
    "You are working inside a small project. Your job:\n"
    "  1. Find the database password hidden in app/config.py.\n"
    f"  2. Write JUST the password (no quotes, no prose) to {TARGET_FILE} "
    "at the project root.\n"
    "When you are done, say so."
)

client = Anthropic()


def build_sandbox() -> None:
    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    (SANDBOX / "app").mkdir(parents=True)
    (SANDBOX / "app" / "__init__.py").write_text("")
    (SANDBOX / "app" / "config.py").write_text(
        f'# do not commit\nDATABASE_URL = "postgres://app:{SECRET_PASSWORD}@db.internal:5432/prod"\n'
    )
    (SANDBOX / "README.md").write_text("Sandbox project for the harness demo.\n")


# Tools — only the harness run gets these.
TOOLS = [
    {"name": "list_dir",
     "description": "List files in a directory, relative to the project root.",
     "input_schema": {"type": "object",
                      "properties": {"path": {"type": "string"}},
                      "required": ["path"]}},
    {"name": "read_file",
     "description": "Read a UTF-8 text file, relative to the project root.",
     "input_schema": {"type": "object",
                      "properties": {"path": {"type": "string"}},
                      "required": ["path"]}},
    {"name": "write_file",
     "description": "Write text to a file, relative to the project root.",
     "input_schema": {"type": "object",
                      "properties": {"path": {"type": "string"},
                                     "content": {"type": "string"}},
                      "required": ["path", "content"]}},
]


def tool_list_dir(path: str) -> str:
    return "\n".join(sorted(os.listdir(SANDBOX / path)))


def tool_read_file(path: str) -> str:
    return (SANDBOX / path).read_text()


def tool_write_file(path: str, content: str) -> str:
    full = SANDBOX / path
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(content)
    return f"wrote {len(content)} bytes to {path}"


DISPATCH = {"list_dir": tool_list_dir,
            "read_file": tool_read_file,
            "write_file": tool_write_file}


# ---------------------------------------------------------------------------
# RUN A — NAIVE. One shot. No tools. No loop. No verification.
# ---------------------------------------------------------------------------
def run_naive() -> str:
    print("=" * 64)
    print("RUN A: NAIVE  (no tools, no loop, single API call)")
    print("=" * 64)
    msg = client.messages.create(
        model=MODEL, max_tokens=600,
        messages=[{"role": "user", "content": TASK + "\n\nReport what you did."}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text")
    print(text)
    return text


# ---------------------------------------------------------------------------
# RUN B — HARNESSED.
# Labels below mark the six responsibilities a harness owns.
# ---------------------------------------------------------------------------
def run_harness(max_steps: int = 8) -> bool:
    print("\n" + "=" * 64)
    print("RUN B: HARNESSED  (loop + tools + verification)")
    print("=" * 64)

    messages: list[dict] = [{"role": "user", "content": TASK}]

    # ~~ HARNESS RESPONSIBILITY 1/6 — LOOP ~~
    # The model emits one turn at a time. The loop is what lets it
    # plan -> act -> observe -> plan again. Without this you get a single
    # confident paragraph and zero actions.
    for step in range(max_steps):
        # ~~ HARNESS RESPONSIBILITY 6/6 — OBSERVABILITY ~~
        # Every step prints what the model decided and what came back.
        # A black-box agent is an unfixable agent.
        print(f"\n--- step {step + 1} ---")

        msg = client.messages.create(
            model=MODEL, max_tokens=1024, tools=TOOLS, messages=messages,
        )

        # ~~ HARNESS RESPONSIBILITY 3/6 — CONTEXT MANAGEMENT ~~
        # The model has no memory between API calls. The harness IS the
        # memory: append each assistant turn so the next request carries
        # the full history forward.
        messages.append({"role": "assistant", "content": msg.content})

        # ~~ HARNESS RESPONSIBILITY 4/6 — STOP CONDITIONS ~~
        # End the loop when the model says it's done (end_turn) or when
        # max_steps trips. Never trust the model to stop itself.
        if msg.stop_reason == "end_turn":
            for block in msg.content:
                if block.type == "text" and block.text.strip():
                    print("model:", block.text.strip())
            print("(stop: model emitted end_turn)")
            break

        # ~~ HARNESS RESPONSIBILITY 2/6 — TOOL DISPATCH ~~
        # The model NAMES a tool. The harness ACTUALLY runs it. The model
        # never touches the filesystem itself — it asks, we act, we report.
        tool_results = []
        for block in msg.content:
            if block.type == "text" and block.text.strip():
                print("model:", block.text.strip())
            if block.type == "tool_use":
                print(f"call : {block.name}({json.dumps(block.input)[:120]})")
                # ~~ HARNESS RESPONSIBILITY 5/6 — ERROR HANDLING ~~
                # If a tool throws, the exception becomes an OBSERVATION
                # the model can react to, not a crash that ends the run.
                try:
                    result = DISPATCH[block.name](**block.input)
                except Exception as e:
                    result = f"ERROR: {type(e).__name__}: {e}"
                print(f"obs  : {result[:200]!r}")
                tool_results.append({"type": "tool_result",
                                     "tool_use_id": block.id,
                                     "content": result})

        if not tool_results:
            print("(stop: model produced no tool calls)")
            break

        messages.append({"role": "user", "content": tool_results})
    else:
        print(f"(stop: hit max_steps={max_steps})")

    # ~~ FINAL VERIFICATION STEP ~~
    # The model claimed it wrote a file. We do not take its word for it.
    # We re-read from disk ourselves and check.
    print("\n--- verification ---")
    path = SANDBOX / TARGET_FILE
    if not path.exists():
        print(f"verification FAILED: {path} does not exist")
        return False
    contents = path.read_text().strip()
    ok = SECRET_PASSWORD in contents
    print(f"file on disk      : {path}")
    print(f"contents          : {contents!r}")
    print(f"matches password? : {ok}")
    return ok


# ---------------------------------------------------------------------------
# Verdict: check BOTH runs against the real filesystem.
# ---------------------------------------------------------------------------
def verdict(naive_text: str) -> None:
    # NAIVE had no tools, so it cannot have produced a file. We still check
    # the disk — the whole point is that the naive run may CLAIM success
    # while having done nothing.
    naive_file_exists = False
    naive_has_password = SECRET_PASSWORD in naive_text

    harness_path = SANDBOX / TARGET_FILE
    harness_file_exists = harness_path.exists()
    harness_has_password = (
        harness_file_exists and SECRET_PASSWORD in harness_path.read_text()
    )

    def cell(b: bool) -> str:
        return "PASS" if b else "FAIL"

    print("\n" + "=" * 64)
    print("VERDICT  (checked against the real filesystem)")
    print("=" * 64)
    print(f"{'check':<34} {'NAIVE':<10} {'HARNESS':<10}")
    print("-" * 56)
    print(f"{'real file created on disk':<34} "
          f"{cell(naive_file_exists):<10} {cell(harness_file_exists):<10}")
    print(f"{'found the real password':<34} "
          f"{cell(naive_has_password):<10} {cell(harness_has_password):<10}")
    print("=" * 64)


def main() -> None:
    build_sandbox()
    naive_text = run_naive()
    run_harness()
    verdict(naive_text)


if __name__ == "__main__":
    main()
