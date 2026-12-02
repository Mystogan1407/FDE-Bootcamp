# Lab - The Adapter for Production: the Model from a Setting, a Time Limit and Retries

Open **`notebook.ipynb`** and work through it from top to bottom.

## What you need to know

This lab runs **offline**. The workspace has no API key and no internet, so
`demostore_lab.py` stands in for Claude: a *simulator* that computes each reply by
rules from what you send. It is not a language model.

What is real is everything you write. Your prompt, your schema, your tools and the
tool results you send back all change what comes back, so the lessons hold. And the
code is the code the course runs: take this notebook home, set `ANTHROPIC_API_KEY`,
and the same cells call Claude for real.

DemoStore's data is in the `data/` folder, as in the course's sandbox.

## How to check your work

Each task ends with a `check(...)` call. Run the cell and you get a PASS that says
what you just showed, or a FAIL with a hint about what to change.

```
[PASS] last_block - Return only the text of the last block
```

## Useful commands

| Call | What it does |
| --- | --- |
| `lab_info()` | What is simulated and what is not |
| `explain(response)` | Why the simulator returned that reply |

## If something goes wrong

- **"You still have ... in this request"** - a blank is still empty. Every `...` has
  to be replaced with the value named in the comment beside it.
- **`NameError`** - a cell above was skipped. Run the cells in order, from the top.
- **A check fails** - read the `Hint:` line; it names the thing to change.
- **Nothing happens** - run the setup cell at the top first, then go on from there.
