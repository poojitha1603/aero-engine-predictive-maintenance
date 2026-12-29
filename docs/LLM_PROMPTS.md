# Using an LLM (Claude, ChatGPT, Copilot ...) safely and well

An LLM is a fast helper, not the owner of the code. **You** must understand, run and test everything you commit.

## What to give the LLM (the more precise the context, the better the answer)
1. `AGENTS.md` (rules + repo map) and the parts of `docs/PROJECT_CONTEXT.md` that concern your task.
2. The exact function signature and docstring from the stub file, and the relevant lines of `docs/INTERFACES.md` (shapes, file names).
3. The check values from your task file (for example "T24 = 641.82 must become 0.1837").
4. For bugs: the full error message, the smallest code that fails, the Python/library versions.

## Rules
* Ask for **small pieces** (one function, one page, one test), not "write the whole project".
* Ask for a **test or a shape check** with every function, then run it yourself.
* **Never paste** API keys, passwords or personal data. Use `.env`.
* **Never let the LLM invent numbers** for the report or for tables: every number must come from a script and an output file.
* If the LLM suggests changing a signature, a file name or a constant, do NOT accept silently: raise an `interface-change` Issue.
* If you do not understand a line, ask the LLM to explain it in simple English before you commit it.

## Template A - new task
```
You are helping me with task <ID> in a student project (repo "digital-twin-aero-engine-rul").
Context: <paste AGENTS.md and the relevant part of PROJECT_CONTEXT.md>
My task: <paste the task steps from docs/tasks/xx.md>
File to write: <path>   Signature/docstring: <paste stub>
Constraints: use constants from src/config.py, shapes as in INTERFACES.md, TensorFlow/Keras functional API, no new dependencies.
Please: 1) write the function, 2) write a pytest test with these check values: <values>, 3) explain in simple English what each step does.
```
## Template B - debugging
```
Task <ID>. This code fails with the error below. Environment: Python <ver>, tensorflow <ver>, numpy <ver>.
Error: <full traceback>      Code: <smallest example>
Expected shapes: <from INTERFACES.md>.  Find the cause, explain it simply, give the smallest fix. Do not rewrite unrelated code.
```
## Template C - code review of a teammate's PR
```
Review this code against docs/INTERFACES.md and AGENTS.md. List: (1) bugs, (2) violated shapes/file formats, (3) missing tests, (4) unclear names.
Do not rewrite it - only list problems with line numbers, most serious first.   Code: <paste>
```
## Template D - understand a concept
```
Explain <attention softmax / LSTM gates / XGBoost leaf weight / PHM score> in simple English with a tiny numeric example,
for a 3rd-year B.Tech student, in under 200 words, then give 2 questions to check my understanding.
```
## Template E - report text from real results
```
Write section <6.5 / 8.4 / ...> of our report in simple English (same style as the sample below). Use ONLY the numbers in the table I paste.
If a number is missing write [TO BE FILLED]. Do not add any claim that is not supported by the table. Sample style: <paste a paragraph of docs/report/Project_Report_Text.txt>   Table: <paste CSV>
```
