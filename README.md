# harness-vs-naive

**The harness, not the model, is what makes the task complete.** This repo
runs the same model, with the same prompt, on the same task — once without a
harness and once with one. The naive run produces a confident paragraph and
zero files. The harnessed run produces a real file on disk with the right
contents. The harness does not make the model smart; it makes the model's
work *real and verifiable* — actions hit the filesystem, results are
observed, and every claim is checked against the world before we believe it.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env       # then paste your Anthropic key into .env
```

## Run

```bash
python naive_vs_harness.py
```

## Expected verdict

```
================================================================
VERDICT  (checked against the real filesystem)
================================================================
check                              NAIVE      HARNESS
--------------------------------------------------------
real file created on disk          FAIL       PASS
found the real password            FAIL       PASS
================================================================
```

The naive run cannot create a file (it has no tools) — but it will often
*claim* it did, which is the whole point. The harness run actually does the
work, and the verification step re-reads the file from disk so the PASS is
earned, not asserted.

## Try this

- **Watch the stop condition fire.** Lower `max_steps` in `run_harness(...)`
  to `2` and rerun. The loop terminates mid-task instead of looping forever.
- **Watch the agent adapt.** Delete `write_file` from the `TOOLS` list and
  from `DISPATCH`. The model will try, see it doesn't exist, and pivot
  (often by reporting the password in text instead). Same model, different
  capabilities, different behaviour.
- **Watch an error become an observation.** Change `tool_read_file` to
  `raise RuntimeError("disk on fire")`. The harness catches it, hands the
  error string back to the model as a tool result, and the model reasons
  about it instead of crashing the run.

## What the six harness responsibilities look like in code

Search `naive_vs_harness.py` for `HARNESS RESPONSIBILITY` — each of the six
is labelled inline at the exact line that implements it: loop, tool
dispatch, context management, stop conditions, error handling,
observability.

## Carousel

LinkedIn / Instagram carousel that explains this in plain language: _[add
link here when the post is live]_.
