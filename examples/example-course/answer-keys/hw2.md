# Homework 2: Relationships (solutions)

```python
import numpy as np

hours = np.array([1, 2, 2, 3, 4, 5, 5, 6, 7, 8])
scores = np.array([52, 55, 61, 60, 68, 70, 74, 75, 81, 85])
```

## Problem 1 (6 points)

`hours` is how long each of ten students studied for an exam, and `scores` is what they got.

### 1. (2 points) Make a scatter plot of `scores` against `hours`, with `hours` on the x-axis.

```python
import matplotlib.pyplot as plt

plt.scatter(hours, scores)
plt.xlabel("Hours studied")
plt.ylabel("Score")
```

*Grading:*

- **Needed:**
  - Plots a scatter plot of `scores` (y) against `hours` (x).
- **Also fine:**
  - Uses seaborn, or pandas' `.plot`.
- **Partial credit:**
  - Swaps the axes (half the points).
- **Worth a comment, not a deduction:**
  - Leaves the axes unlabelled.

### 2. (4 points) Describe the relationship in a sentence or two: its direction, and whether it looks linear.

Students who studied longer scored higher, and the points lie close to a straight line: a strong, positive, linear
relationship.

*Grading:*

- **Needed:**
  - Says the relationship is positive (more hours, higher scores).
  - Says it looks linear, or close to a straight line.
- **Partial credit:**
  - Gives only one of the two (half the points).
- **Not a mistake:**
  - Calling it "strong", or not saying how strong.

## Problem 2 (9 points)

### 1. (4 points) Compute the correlation between `hours` and `scores` with NumPy.

```python
np.corrcoef(hours, scores)[0, 1]
```

The correlation is about 0.98.

*Grading:*

- **Needed:**
  - Computes the correlation, about 0.98, with NumPy (e.g. `np.corrcoef`).
- **Partial credit:**
  - Reports the whole 2×2 matrix without saying which entry is the correlation (1 point off).
  - Computes it without NumPy, e.g. with pandas (1 point off).

### 2. (5 points) Fit a line with `np.polyfit` and report its slope. What does the slope mean here?

```python
slope, intercept = np.polyfit(hours, scores, 1)
slope, intercept
```

The slope is about 4.67: each extra hour of study goes with about 4.7 more points on the exam.

*Grading:*

- **Needed:**
  - Fits a line with `np.polyfit(hours, scores, 1)` and reports a slope of about 4.67.
  - Says what it means: about 4.7 more points for each extra hour studied.
- **Partial credit:**
  - Swaps `hours` and `scores`, giving a slope of about 0.21 (2 points off).
  - Reports the slope without saying what it means (2 points off).
- **Worth a comment, not a deduction:**
  - Says studying *causes* the higher scores.

## Problem 3: Extra credit (2 points)

Use your line to predict the score of a student who studies for 10 hours, and say why that prediction could be off.

```python
intercept + slope * 10
```

About 94.7. It could be off because 10 hours is beyond the 1 to 8 hours in the data, and scores can't keep rising
past 100.

*Grading:*

- **Needed:**
  - Predicts about 95.
  - Says why it could be off, e.g. 10 hours is outside the data, or scores are capped at 100.
