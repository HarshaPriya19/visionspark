# Study-time Statistics

Eight synthetic study days are summarised with NumPy, then a tiny linear model is fit by gradient descent at two learning rates.

## Run

From this folder:

```
pip install numpy matplotlib
python study_stats.py
python walkthrough/reproduce.py
```

`study_stats.py` prints the walkthrough, the outlier run, and the constant-vector run. It writes:

- `output.txt` — the full printed results
- `loss_curve.png` — mean squared error against iteration for learning rates 0.01 and 0.1

`walkthrough/reproduce.py` repeats only the supplied inputs.

## Dependencies

Python 3, NumPy, and Matplotlib. No dataset is downloaded.

## Data provenance

Self-created synthetic sample of 8 days. The base pairs are the example from the Week 2 brief:

- study hours: 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0
- quiz marks: 42, 48, 55, 62, 68, 74, 81, 88

The independent run changes the last study hour from 5.0 to 25.0. The constant-vector check uses 5.0 eight times.

## Variance convention

Population variance divides the sum of squared deviations by n. Sample variance divides that sum by n − 1. Each standard deviation is the square root of the matching variance. Covariance and correlation use the sample divisor n − 1.

## Calculation steps

For a list x of n values:

- mean = (sum of x) / n
- median = middle of the ordered list (average of the 4th and 5th values when n = 8)
- population variance = (sum of (x − mean)²) / n
- sample variance = (sum of (x − mean)²) / (n − 1)
- dot product = sum of hours × marks
- sample covariance = (sum of (hours − mean hours) × (marks − mean marks)) / (n − 1)
- correlation = covariance / (sample standard deviation of hours × sample standard deviation of marks)

The descent model is `predicted marks = weight * hours + bias`, started at weight 0 and bias 0. Loss is mean squared error. Each update subtracts learning rate times the gradient, and the gradient uses the 2/n factor from mean squared error. Both rates run for 100 iterations.

## Walkthrough results

Study hours: mean 2.8125, median 2.7500, population variance 1.5586, sample variance 1.7812, population standard deviation 1.2484, sample standard deviation 1.3346.

Quiz marks: mean 64.7500, median 65.0000, population variance 225.1875, sample variance 257.3571.

Dot product = 1606. Sample covariance = 21.3036. Correlation = 0.994997.

After 100 iterations, learning rate 0.01 cuts the loss from 4417.75 to 59.42. Learning rate 0.1 raises it to about 9.66×10⁸.

## Outlier

Replacing 5.0 with 25.0 moves the mean from 2.8125 to 5.3125 and the population variance from 1.5586 to 56.2461. The median stays 2.7500. In the ordered list, 25 is still above the two middle values, so the median does not move, while the squared distance of that one day inflates the variance.

On these outlier hours, learning rate 0.01 still finishes 100 iterations (loss 4417.75 to 271.10). Learning rate 0.1 reaches about 8.93×10¹² at iteration 4 and is stopped. The step is too large once a study hour is 25 and the marks stay near 40–90.

## Constant vector

The hours `[5, 5, 5, 5, 5, 5, 5, 5]` have population and sample variance 0, so both standard deviations are 0. The dot product with the quiz marks is 2590 and the sample covariance is 0. Correlation is reported as undefined, and the script does not divide by zero.

## Correlation

The supplied correlation of 0.994997 is a tight linear association in this made-up sample. The outlier correlation is 0.682101. Neither value is evidence that studying causes a higher quiz mark.
