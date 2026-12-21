# Writing an answer key

Each key is a file in the course's `answer-keys/` folder that copies its assignment's problems word for word, and
follows each with its answer (code, output and text) and a grading block (see the README for the layout). It can be:

- a Jupyter notebook (`.ipynb`): run it and save it, so its outputs are shown too
- Markdown (`.md`) or LaTeX (`.tex`): code goes in fenced blocks (or `verbatim`), and has no outputs
- a marimo notebook (`.py`, `uvx marimo edit --sandbox <file>`): after changing one, run `uv run src/answer_keys.py`
  from the repository's root, which runs it and saves its outputs for the app

Process with AI reads the "Needed" items as the checklist it ticks off for each response, and
the rest as context.

These rules come from comparing the first keys with how a course was actually graded. Where a key and the grading
disagreed, it was nearly always because the key listed what a model answer contains, rather than what the question
asks for.

## Loading data

Put the course's datasets in `course-files/data/`, as students find them in Canvas Files. A marimo or Jupyter key can
find that folder wherever the key is in `answer-keys/`:

```python
from pathlib import Path

COURSE = next(p for p in Path.cwd().resolve().parents if (p / "course.json").exists())
DATA = COURSE / "course-files" / "data"
```

(In marimo, use `mo.notebook_dir()` in place of `Path.cwd()`.)

## The grading block

```markdown
*Grading:*

- **Needed:**
  - Calculates a 95% CI of the simulated differences, which should be around [−0.6 cm, 0.6 cm].
  - Says the actual difference (2.53 cm) falls outside it.
- **Also fine:**
  - Uses `np.percentile(diffs, [2.5, 97.5])`, or the mean ± 1.96 SD of the differences.
- **Partial credit:**
  - Calculates a CI of the heights instead of the differences (about −4).
- **Worth a comment, not a deduction:**
  - Doesn't plot the CI with the differences.
- **Not a mistake:**
  - Rounds to one decimal.
```

Each item is a sub-bullet: one checkable thing, starting with a verb ("Calculates", "Plots", "States"), in the
third person. Labs are graded for completion, so their keys use "Worth a comment, not a deduction" where a problem
set's would use "Partial credit".

## What goes where

1. **Needed is what the question explicitly asks for, and nothing else.** Go through the question clause by clause:
   each thing it asks for is one item. Leave out what a model answer would add (a source, a nuance, a second
   method, "notes that..."). If a strong answer would include it but the question doesn't ask, it's "Worth a
   comment".
2. **Give the expected value, and how close is close enough**: "which should be around 2.53 cm", "about 164 (up to
   175 if ...)". Where it depends on the student's own data or simulation, say "matching their own output".
3. **Accept code, output or text as evidence**, unless the question asks for words ("explain", "describe", "state",
   "how many"): "Identifies, in text or in code that uses them, which columns hold the names". Use "Says" or
   "States" only when the question wants it written.
4. **A method the question names is Needed** (`np.ones`, a list comprehension, a t-table, "7 days"), and the
   near-miss goes under Partial credit, e.g. "Averages over 7 rows that aren't 7 days". Decide these strict calls in
   the key, before grading, not while grading.
5. **Use the method taught in class** (check the course's lecture notebooks) as the Needed answer, and
   put correct alternatives that weren't taught under "Also fine", e.g. the paired SE for fathers and sons.
6. **For an open-ended question, say what makes an answer specific enough**, e.g. "gives a reason tied to this
   data, not a generic one", and put "vague or generic" under Partial credit.
7. **Partial credit names the usual wrong answers, with points in line with past grading**: roughly half the
   problem for a missing part, a quarter to a half for a wrong but related answer, a little for a false claim about
   the data. A blank answer loses everything, so it needn't be listed.
8. **"Worth a comment" lists the good practice you'd remark on without taking points off**, in problem sets too:
   cleaning before counting, looking into odd values, tidy variable names, a fuller answer.
9. **Check for collisions**: no Partial-credit value should equal what a correct alternative gives (the SE of one
   group's heights and the paired SE are both about 0.21 cm). Where they do, say how to tell them apart.
