# Linear Regression: Predicting Assembly Time from Product Weight

This project demonstrates how to apply **Linear Regression** to predict the assembly time required for a product based on its size (in kilograms).  
The work includes **Ordinary Least Squares (OLS)**, **Regularized Linear Regression (Ridge)**, and a **qualitative comparison** between different models.

---

## 📊 Problem Description

You work for a manufacturing company tasked with predicting the **assembly time (in hours)** of a product given its **weight (in kg)**.

The dataset contains the following 4 products:

| Size (kg) | Assembly Time (hours) |
|:----------:|:---------------------:|
| 15 | 25 |
| 20 | 25 |
| 30 | 55 |
| 52 | 81 |

The goal is to find a model of the form:

\[
\text{Assembly Time} = w_0 + w_1 \times \text{Size}
\]

---

## 🧮 a. Model Training using Ordinary Least Squares (OLS)

The parameters \( w_0 \) (intercept) and \( w_1 \) (slope) are found by minimizing the **Mean Squared Error (MSE)**:

\[
J(w_0, w_1) = \frac{1}{N} \sum_{i=1}^{N} (y_i - (w_0 + w_1 x_i))^2
\]

The optimal parameters are computed analytically as:

\[
w_1 = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2}, \quad
w_0 = \bar{y} - w_1 \bar{x}
\]

This gives the **best-fit line** that minimizes the squared difference between predicted and actual assembly times.

---

## 🧠 b. Regularization to Prevent Overfitting

To reduce overfitting, we apply **L2 Regularization (Ridge Regression)**, which adds a penalty on large weight values:

\[
J(w_0, w_1) = \frac{1}{N} \sum (y_i - (w_0 + w_1 x_i))^2 + \lambda w_1^2
\]

- When **λ = 0** → Regular OLS (unpenalized)  
- When **λ = 10** → Slightly smoother, reduced slope  
- When **λ = 1000** → Model flattens (almost horizontal line)

This encourages smaller model weights, improving generalization on unseen data.

---

## 📈 c. Visualization

The notebook produces three plots:

1. **OLS Fit (λ = 0):** Best fit to data  
2. **Regularized Fit (λ = 10):** Slightly reduced slope and intercept  
3. **Large Regularization (λ = 1000):** Nearly flat line (underfitting)

Example output:

