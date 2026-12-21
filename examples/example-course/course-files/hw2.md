# Homework 2: Relationships

Name:

Answer each problem in a notebook of your own, in the cells under its heading. Start your notebook with this cell:

```python
import numpy as np

hours = np.array([1, 2, 2, 3, 4, 5, 5, 6, 7, 8])
scores = np.array([52, 55, 61, 60, 68, 70, 74, 75, 81, 85])
```

## Problem 1 (6 points)

`hours` is how long each of ten students studied for an exam, and `scores` is what they got.

### 1. (2 points) Make a scatter plot of `scores` against `hours`, with `hours` on the x-axis.

```python
# Your code here
```

### 2. (4 points) Describe the relationship in a sentence or two: its direction, and whether it looks linear.

*Your answer here*

## Problem 2 (9 points)

### 1. (4 points) Compute the correlation between `hours` and `scores` with NumPy.

```python
# Your code here
```

### 2. (5 points) Fit a line with `np.polyfit` and report its slope. What does the slope mean here?

```python
# Your code here
```

## Problem 3: Extra credit (2 points)

Use your line to predict the score of a student who studies for 10 hours, and say why that prediction could be off.
