---
name: my_custom_block
goal: One sentence - the scientific question this block answers.
requires: {gpu: false, min_vram_gb: 0, validity_mode: none, priority: 50, checkpointable: false}
inputs:
  - what the agent must read
outputs:
  - artifacts it must produce (files, records, evidence row)
exit: Measurable condition for closing the block.
next: [critic_triage]
created_by: "<human>/<agent> while executing #N (H-xxx)"
---

# my_custom_block

Why the base blocks were not enough, the procedure, and the rubric. Keep it reusable (no hypothesis-specific
paths). Copy this file to `<name>.md`, set `name: <name>`, and commit it together with the first DAG block that uses
it.
