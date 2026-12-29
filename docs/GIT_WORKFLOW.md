# GIT WORKFLOW - step by step (read once, use every day)

Rules in one line each: **never push to `main`** - **one task = one branch = one pull request (PR)** - **every PR is reviewed by your partner** (Poojitha <-> Manas, Jayanth <-> Prasanth) - **never commit data, big models, `.env` or keys**.

## 0. One-time setup (each person)
```
git config --global user.name  "Your Name"
git config --global user.email "your-github-email@example.com"
git clone https://github.com/<owner>/digital-twin-aero-engine-rul.git
cd digital-twin-aero-engine-rul
python -m venv .venv  &&  .venv\Scripts\activate       # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_setup.py                            # tells you what is missing
```

## 1. Every task, from start to merge
```
git checkout main
git pull                                        # always start from the newest main
git checkout -b feat/<yourname>-<topic>         # e.g.  feat/manas-baseline   feat/jayanth-agent
# ... write code, run the tests ...
git status                                      # what changed?
git add src/models/baseline.py tests/test_x.py  # add the files you mean (avoid "git add ." if you are unsure)
git commit -m "feat: baseline LSTM with training script"
git push -u origin feat/<yourname>-<topic>      # first push of the branch
```
2. On GitHub press **Compare & pull request**. Title = the task ID and name (`M2 - Baseline single-branch LSTM`). Fill the template (what, how tested, which interface touched). Choose your **reviewer**, link the Issue (`Closes #12`).
3. The reviewer reads the code, runs it if possible, writes comments, then **Approve**. Fix comments with new commits on the same branch (`git add`, `git commit`, `git push`).
4. After approval the author presses **Squash and merge**, then **Delete branch**. Back on your laptop:
```
git checkout main
git pull
```
5. Write one line in the group chat: "M2 merged: models/baseline.keras ready".

## 2. Commit messages
`type: short description`  with type = `feat` (new function), `fix` (bug), `test`, `docs`, `refactor`, `chore` (setup). Small commits, written in the present tense.
Good: `feat: add window_stats with slope` - Bad: `changes`, `final`, `asdfg`.

## 3. Keep your branch up to date (when others merged to main meanwhile)
```
git fetch origin
git merge origin/main
```
If Git says **CONFLICT**: open the listed file, find the markers
```
<<<<<<< HEAD
your version
=======
their version
>>>>>>> origin/main
```
keep the right lines (talk to the other person if unsure), delete the three marker lines, then `git add <file>` and `git commit` (no message needed). Run the tests again.
Conflicts are rare if everybody edits only the files they own (see the owner table in `docs/TASKS.md`). `src/config.py`, `docs/*`, `requirements.txt` are changed only through Poojitha.

## 4. What must NEVER go into git
`data/raw/*`, `data/processed/*`, `outputs/*`, `.env`, API keys, large model files, `.venv/`. The `.gitignore` already blocks them.
Mistake?  Not yet pushed: `git rm --cached <file>` and commit. Already pushed a **key**: tell Poojitha immediately and create a NEW key (deleting the file is not enough - the old key stays in the history).
Share data and model files through a shared Google Drive folder with the same names as in `docs/INTERFACES.md`.

## 5. Notebooks
Allowed in `notebooks/` for exploration, named `<name>_<topic>.ipynb`. Final code must live in `src/` (notebooks are not part of the pipeline). Clear the outputs before committing (Kernel -> Restart & clear output).

## 6. Handy commands
```
git log --oneline -10        # last 10 commits         git diff                 # what did I change?
git restore <file>           # throw away my edits     git stash / git stash pop   # park changes for a moment
git branch -a                # list branches           git checkout <branch>       # switch branch
```

## 7. Release (Poojitha, day 41)
```
git checkout main && git pull
git tag -a v1.0 -m "final submission" && git push origin v1.0
git add -f models/multibranch.keras models/xgb.json models/scaler.json     # only the final small files
```

## 8. PR checklist (copy into the PR description - it is also in `.github/pull_request_template.md`)
- [ ] Runs from a clean clone with the command in the task file  - [ ] Tests added/updated and passing (`python -m pytest -q`)
- [ ] Docstrings match `docs/INTERFACES.md` (or an `interface-change` Issue was approved)  - [ ] No data, keys or big files committed  - [ ] Hand-off announced in the group chat
