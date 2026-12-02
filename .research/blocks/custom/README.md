# Custom blocks

Agents add reusable block specs here when no base block fits a problem they hit mid-run. Examples: a
`trace_bloat_probe` that measures where `<think>` tokens go per benchmark, or a `format_failure_probe` for
answer-extraction errors.

1. Copy `_template.md` to `<name>.md` and keep the front matter keys `name, goal, requires, inputs, outputs, exit`
   (CI checks them).
2. Commit it together with the DAG block that first uses it (`board.py spawn --block <name> ...`).
3. Mention it in section 5 of the card. The Atlas "Live Ops" view lists every custom block.
