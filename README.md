# APANPS5902 Midterm Project: Fashion Image Classification

**Author:** [Qingchuan Lu](https://github.com/Simon-lu1) (individual work)

Client: Nikhil Banerjee, Vice President of Product Development, Virtually Real, Inc. (fictional social media company).

Goal: classify images of clothing into 10 categories, and find the model that best balances accuracy, training data size and running time. The analysis is done in **R**.

## Approach

- **Data:** [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) with each image reduced to 7 x 7 pixels (60,000 training images, 10,000 test images).
- **Experiments:** 5 models x 4 training sample sizes (500, 1,000, 2,000 and 3,000) = 20 experiments.
- **Score (lower is better):** `Points = 0.15 * A + 0.10 * B + 0.75 * C`, where A is the share of training data used, B is the running time in seconds divided by 60 (maximum 1), and C is the error rate on the test set.

## Results

Best result for each model:

| Model | Sample size | Error rate (C) | Points |
|---|---:|---:|---:|
| **Random Forest (200 trees)** | 3,000 | 18.3% | **0.1484** |
| Support Vector Machine (radial) | 3,000 | 19.0% | 0.1529 |
| K-Nearest Neighbors (k = 5) | 3,000 | 20.9% | 0.1658 |
| Multinomial Logistic Regression | 3,000 | 21.3% | 0.1685 |
| Classification Tree | 1,000 | 34.9% | 0.2641 |

![Points by training sample size for the five models](part1/points-by-sample-size.png)

Random Forest scored best using only 5% of the training data. Shirts were the hardest item to classify (51.8% error) and bags the easiest (3.5%).

## Files

- [`part1/MP_Part_1.md`](part1/MP_Part_1.md): the full report in a format that GitHub displays directly
- [`part1/MP_Part_1.html`](part1/MP_Part_1.html): the original knitted report; download it and open it in a browser
- [`part1/MP_Part_1.Rmd`](part1/MP_Part_1.Rmd): R Markdown source

## How to run

1. Install the R packages once:
   `install.packages(c("data.table", "DT", "nnet", "class", "rpart", "randomForest", "e1071", "rmarkdown"))`
2. Put the two course data files in `part1/`. They are not included in this repository:
   - `MNIST-fashion training set-49.csv`
   - `MNIST-fashion testing set-49.csv`
3. Open `part1/MP_Part_1.Rmd` in RStudio and click **Knit**.

Knitting creates `samples/`, `models/` and `results/` folders in `part1/`. Running times, and so the Points, vary slightly between computers.
