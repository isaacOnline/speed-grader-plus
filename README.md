# Speed Grader Plus

*Grade Jupyter-based assignments from Canvas one problem at a time. Easily reapply deductions to new submissions, get notified when students comment on assignments, and more! "It's like SpeedGrader, but good."*

Speed Grader Plus is a package that helps you grade more consistently. It splits each submission into their constituent problems, so you can view all students' responses to a problem together in a batch. As you view submissions you write and apply deductions, which you then re-apply to other students' responses with a key press (and edit later if you want to change the point value or wording). 

When you've reviewed all submissions for an assignment, you push your grades back to canvas, along with a comment describing all the applied deductions. On the backend, SG+ uses the Canvas API to push/pull assignments, grades, and comments. Student names are hashed before assignments are written to disk. 

![A tour of SG+: grading a problem (the answer key on the left, students' answers in the middle, deductions on the right), the assignments, a student's whole notebook, every submission, the AI features, and late policies](docs/screenshots/tour.gif)


## Setup
1. Install [uv](https://docs.astral.sh/uv/) (Mac: `brew install uv`).
2. Get this repository: `git clone https://github.com/isaacOnline/speed-grader-plus`
3. Run the app from a terminal: `uv run app.py`
3. Open <http://localhost:8000> 
6. Pick the course to grade from your Canvas courses, then click **Pull from Canvas**.

## Formating Your Assignments

Each course you add gets a folder, `courses/<course>/`:

- `course-files/`: what students get, laid out as in the course's Canvas Files. Assignments go here, as Jupyter notebooks, Markdown (`.md`) or LaTeX (`.tex`). Notebooks in Canvas Files are pulled here for you. Datasets go in `course-files/data/`.
- `answer-keys/`: your answer keys (see below).
- `submissions/`: everything pulled from Canvas, and your grading. Don't edit it by hand.

To split assignments, SG+ asks that they follow a few conventions.

- The **first cell** (or first line) names the assignment as Canvas does, e.g. `# Homework 1: Summarizing data`.
- Each **problem** starts with a header such as `## Problem 1 (5 points)`, with its points as `(5 points)`.
- Problems can be split into **parts**, e.g. `### 1. (2 points) How many heights are above 170?`, or a numbered list in the problem's statement.
- Go no deeper than a problem and its parts. A part's own numbered list stays part of it.
- Points should sum to 100 for an assignment.
- A problem whose header says "extra credit" or "bonus" adds its points on top of the grade.

You can then ask students only add new cells in their submissions, and to do so directly under the appropriate header. 


## Providing Answer keys

If you provide an answer key, SG+ can display it alongside students' submissions as you grade. Keys go in the course's `answer-keys/` folder, as a Jupyter notebook, Markdown, LaTeX, or a [marimo](https://marimo.io) notebook (see [docs/answer-keys.md](docs/answer-keys.md)). Its first line names the assignment, and it copies each problem, or part, **word for word**, followed by its answer and how to grade it:

```markdown
*Grading:*

- **Needed:**
  - Computes the mean, 166.9.
  - Computes the median, 167.0.
- **Partial credit:**
  - Computes only one of the two (half the points).
```


[examples/example-course](examples/example-course) has an example of each format: assignments as Jupyter notebooks (`course-files/hw1.ipynb`, `course-files/lab1.ipynb`) and Markdown (`course-files/hw2.md`), and keys in marimo (`answer-keys/hw1.py`), Markdown (`answer-keys/hw2.md`) and Jupyter (`answer-keys/lab1.ipynb`).

## Using SG+

It should be pretty intuitive! Click around and feel free to submit a PR or issue :)

## ~ *AI Features* ~

There are AI features, sorry! They require a local model and are aimed at helping you grade consistently and fairly. You can enable them in your settings. 

- **Better Assignment Splitting** Students don't always put their answers in the right place. This  tags each of a student's cells with the question it should be graded under. 
- **Highlight Answer Components** If you provide an answer key, SG+ can tag where each of a problem's required comonents are is in each student's answer.
- **Check Your Work** SG+ can flag any places where it thinks you've applied a deduction incorrectly, as well as tag places where it thinks you should have applied a deduction but didn't.

To use the AI features, install/kick-off ollama, then change your settings in SG+ (Mac: `brew install ollama && brew services start ollama && ollama pull gemma4:26b-mlx`).

