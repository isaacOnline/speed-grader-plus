# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "numpy",
# ]
# ///

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    return mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Homework 1: Summarizing data (solutions)
    """)
    return


@app.cell
def _(np):
    heights = np.array([152, 160, 165, 171, 158, 180, 175, 162, 169, 177])
    return (heights,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Problem 1 (4 points)

    Compute the mean and the median of `heights` with NumPy.
    """)
    return


@app.cell
def _(heights, np):
    np.mean(heights), np.median(heights)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Grading:*

    - **Needed:**
      - Computes the mean, 166.9.
      - Computes the median, 167.0.
    - **Also fine:**
      - `heights.mean()`, or rounding to whole numbers.
    - **Partial credit:**
      - Computes only one of the two (half the points).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Problem 2 (6 points)

    1. (2pt) How many of the heights are above 170?
    """)
    return


@app.cell
def _(heights):
    (heights > 170).sum()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Grading:*

    - **Needed:**
      - Counts 4 heights above 170.
    - **Partial credit:**
      - Counts the heights at or below 170 (6) instead.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    2. (4pt) Standardize `heights` (subtract the mean, then divide by the standard deviation). Which height is furthest from the mean?
    """)
    return


@app.cell
def _(heights, np):
    z = (heights - heights.mean()) / heights.std()
    heights[np.argmax(np.abs(z))], z.round(2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Grading:*

    - **Needed:**
      - Standardizes the heights, giving z-scores between about −1.6 and 1.4.
      - Says 152 is furthest from the mean.
    - **Also fine:**
      - Uses `ddof=1` for the standard deviation.
    - **Partial credit:**
      - Picks the largest z-score (180) rather than the largest in absolute value.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Problem 3 (5 points)

    In a sentence or two, explain why the median can be a better summary than the mean for data like household incomes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Incomes are skewed: a few very high incomes pull the mean up, but barely move the median, so the median is
    closer to a typical household's income.

    *Grading:*

    - **Needed:**
      - Says incomes are skewed, or have a few very large values (outliers).
      - Says the median is less affected by them than the mean.
    - **Partial credit:**
      - Says the median is "more accurate" without saying why.
    - **Worth a comment, not a deduction:**
      - Doesn't say which way the outliers pull the mean.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Problem 4: Extra credit (2 points)

    Plot a histogram of `heights`.
    """)
    return


@app.cell
def _(heights, plt):
    plt.hist(heights, bins=6)
    plt.xlabel("Height (cm)")
    plt.gca()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Grading:*

    - **Needed:**
      - Plots a histogram of `heights`.
    - **Not a mistake:**
      - Any number of bins, or no axis labels.
    """)
    return


if __name__ == "__main__":
    app.run()
