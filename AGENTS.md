# Working environment

Use `ssh siena09` for work that needs the remote machine. Develop locally when convenient, then commit and push changes and pull them on siena09 before running them there. Check the repository and working-tree state on both machines before syncing; do not overwrite uncommitted work.

Download scripts must show visible progress while running, including bytes downloaded and percentage when the total size is known.

## Interrupting and replacing experiment queues safely

- Never send `SIGTERM`/`SIGINT` to the original `run_biomassters_matched_batch4_dag.py` coordinator expecting a drain: its stop handler kills every running child process group. Its `--resume` mode moves every unfinished output directory to `preserved_failed_attempts/` and restarts unfinished tasks from scratch, so never run `--resume` while an original worker or unregistered output directory exists.
- Never edit or rely on `summary.json` as a control channel while a scheduler is running; it is output state held in memory by its owner. Never run two schedulers against the same GPU or write to the same task output directory.
- Use `drain` on the replacement schedulers (see below) to interrupt safely: stop launching new tasks, let active tasks finish and be verified, and save state for restart.
- Torchrun workers create their own sessions/process groups. Do not assume killing a launcher script's process group kills all training or data-loader descendants; verify the whole process tree and check GPU memory afterwards.

### Current BioMassters batch-4 handover topology (since 2026-12-30)

Root on `siena04`: `~/tessera-test/data/runs/biomassters_matched_batch4_01`.

- The original `siena04` DAG coordinator was paused with `SIGSTOP` to its **single PID only** (never a process group) so its live children kept running. **NEVER send `SIGCONT` to the old coordinator** and never use its `--resume` while old or handover outputs exist. Its `siena04_handover` journal belongs to the replacement, not to the old process.
- To interrupt the replacement cleanly, `touch <run_root>/siena04_handover/drain` (or send SIGINT/SIGTERM to the handover controller PID only). It stops launching new tasks, lets active ones finish, and saves state. To resume after a drain, remove the `drain` file and run the exact same handover command again; its `state.json` and per-attempt `start.json`/`exit.json` markers reconcile results.
- Never move, delete, or overwrite any task output directory manually. Unregistered partial outputs are reported as `blocked` and require manual review.
- Independent tasks delegated to `siena09` are excluded from `siena04` (`teacher-march-terramind-random10_10`, `teacher-year-ssl4eo-full`, `teacher-year-resnet50-full`, and `teacher-year-terramind-full`).
- Small March/spring jobs on `siena04` (caches, KD students and subset TerraMind teachers) run under `run_biomassters_siena04_small_jobs.py` in tmux `biomassters-siena04-small-jobs-01`. State is `<run_root>/siena04_small_jobs/state.json`. Drain by touching `<run_root>/siena04_small_jobs/drain` or sending SIGINT/SIGTERM to that controller PID only; resume after drain by removing `drain` and rerunning the script. It never uses GPU 1 while the adopted spring full-data teacher is still running and never touches the old stopped coordinator PID. Annual TerraMind (`teacher-year-terramind-full`) runs on `siena09` via `run_biomassters_siena09_year_terramind.py` (tmux `biomassters-siena09-year-tm-01`) after `siena09`'s earlier queue finishes; to interrupt that follower safely, stop only its follower Python process before it launches training (or let its single active training finish and reconcile later).
- Results produced on `siena09` or in replacement journals are **not** automatically in the original `summary.json`. Before final unified evaluation, merge only fully verified completions offline with checksum verification, never overwrite, and preserve provenance.
