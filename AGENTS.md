# Bash style

Write Bash launchers as simple, readable sequences of commands, following the
style of the original `inference/run_inference_9x_dbh.sh`.

- Put editable paths and model settings at the top.
- Use short comments and explicit copy, inference, conversion, and cleanup commands.
- Keep data movement and copy-before-cleanup order visible.
- Show optional preparation or resume commands as commented examples.
- Use standard BlockFS rebasing: `find . -name "precomputed.blockfs" -exec blockfs-rebase {} \;`.
- Avoid generic stage dispatchers, helper frameworks, completion markers, automatic
  resume selection, locks, and storage checks unless explicitly requested.
