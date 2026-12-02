"""InfiAgent-DABench evaluation against the frozen DALE catalog.

Implements `docs/superpowers/specs/2026-09-04-dabench-full-evaluation-design.md`.

The question this package exists to answer is *not* "how accurate is DALE".
It is the combination the design calls for: what fraction of an externally
authored benchmark a frozen 17-operation catalog can express at all, how
reliably the agent solves that fraction, how generated code does on the same
subset, which capabilities are missing when it cannot, and what each arm costs
in requests and tokens. An accuracy number quoted without the coverage
denominator beside it is the specific misreading this package is arranged to
prevent, which is why `report.py` refuses to emit one alone.

DABench was published before this catalog was designed, so unlike every use
case in `eval/use_cases.py` it cannot be accused of having been shaped to fit.
That is the entire point of running it, and it is also why nothing here may
modify `src/dale/`. A coverage measurement taken against a catalog that was
adjusted after seeing the tasks measures nothing.
"""
