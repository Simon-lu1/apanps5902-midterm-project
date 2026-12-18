# Automated Fashion Image Classification for Virtually Real, Inc.

### Part 1: A Practical Machine Learning Competition

*Qingchuan Lu*

``` r
# Sampling
sample.training <- function(dat, n) {
  dat[sample(x = .N, size = n, replace = FALSE)]
}

# Scoring
score.model <- function(n, seconds, predictions, truth, n.total) {
  A <- n / n.total
  B <- min(1, seconds / 60)
  C <- mean(as.character(predictions) != as.character(truth))
  points <- 0.15 * A + 0.1 * B + 0.75 * C
  data.table(A = A, B = B, C = C, Points = points)
}

# Modeling functions
fit.multinom <- function(train, test) {
  mod <- multinom(formula = label ~ ., data = train, maxit = 200,
                  trace = FALSE)
  pred <- predict(object = mod, newdata = test, type = "class")
  list(model = mod, predictions = pred)
}

fit.knn <- function(train, test, k = 5) {
  pred <- knn(train = train[, ..pixel.names], test = test[, ..pixel.names],
              cl = train$label, k = k)
  list(model = list(k = k, n.train = nrow(train)), predictions = pred)
}

fit.rpart <- function(train, test) {
  mod <- rpart(formula = label ~ ., data = train, method = "class")
  pred <- predict(object = mod, newdata = test, type = "class")
  list(model = mod, predictions = pred)
}

fit.rf <- function(train, test, ntree = 200) {
  mod <- randomForest(formula = label ~ ., data = train, ntree = ntree)
  pred <- predict(object = mod, newdata = test, type = "response")
  list(model = mod, predictions = pred)
}

fit.svm <- function(train, test) {
  mod <- svm(formula = label ~ ., data = train, kernel = "radial",
             cost = 1)
  pred <- predict(object = mod, newdata = test)
  list(model = mod, predictions = pred)
}

# Run models and calculate scores
run.model <- function(model.name, model.code, fit.fun, samples, test,
                      n.total) {
  results <- list()
  for (n in names(samples)) {
    train <- samples[[n]]
    start <- Sys.time()
    fit <- fit.fun(train = train, test = test)
    end <- Sys.time()
    seconds <- as.numeric(difftime(end, start, units = "secs"))
    saveRDS(object = fit$model,
            file = file.path(model.dir, sprintf("mod_%s_%s.rds", model.code, n)))
    results[[n]] <- data.table(
      Model = model.name, `Sample Size` = nrow(train),
      Data = sprintf("dat_%s", n),
      score.model(n = nrow(train), seconds = seconds,
                  predictions = fit$predictions, truth = test$label,
                  n.total = n.total))
  }
  rbindlist(results)
}

# Reporting
round.numerics <- function(x, digits = 4) {
  if (is.numeric(x)) round(x = x, digits = digits) else x
}

display.scoreboard <- function(scores, sort = TRUE, page.length = 20) {
  out <- copy(scores)
  if (sort) setorderv(out, cols = "Points", order = 1)
  out <- out[, lapply(X = .SD, FUN = round.numerics)]
  datatable(out, rownames = FALSE,
            options = list(pageLength = page.length, dom = "t"))
}
```

``` r
n.values <- c(500, 1000, 2000, 3000)
sample.dir <- "samples"
model.dir <- "models"
results.dir <- "results"
```

``` r
# Data cleaning
label.levels <- sort(unique(train.full$label))
train.full[, label := factor(label, levels = label.levels)]
test.full[, label := factor(label, levels = label.levels)]

pixel.names <- grep(pattern = "^pixel", x = names(train.full), value = TRUE)
n.total <- nrow(train.full)

missing.values <- sum(is.na(train.full)) + sum(is.na(test.full))

train.full[, (pixel.names) := lapply(.SD, function(x) x / 255),
           .SDcols = pixel.names]
test.full[, (pixel.names) := lapply(.SD, function(x) x / 255),
          .SDcols = pixel.names]
```

``` r
for (d in c(sample.dir, model.dir, results.dir)) {
  dir.create(path = d, showWarnings = FALSE)
}

samples <- list()
for (n in n.values) {
  dat <- sample.training(dat = train.full, n = n)
  fwrite(x = dat, file = file.path(sample.dir, sprintf("dat_%d.csv", n)))
  samples[[as.character(n)]] <- dat
}
```

## Introduction

**Background.** Virtually Real, Inc. operates a social media platform where users can explore fashion trends and try on various clothing items within a virtual reality environment. The company aims to achieve automatic recognition of clothing categories, thereby better understanding user interests and optimizing marketing strategies. Our DS Consulting team is collaborating with Product Development Vice President Nikhil Banerjee to conduct a comparative evaluation of multiple machine learning models. Our goal is to find a method that maintains high accuracy while performing better in terms of training data volume and computational time.

**Task.** We use the [Fashion-MNIST dataset](https://github.com/zalandoresearch/fashion-mnist) to classify 10 types of clothing (including T-shirts, trousers, dresses, shoes, and bags). Each image is reduced to 7 × 7 pixels, containing 49 pixel values; the original pixel values range from 0 to 255. There are 60,000 training images and 10,000 test images in the dataset. These 10 categories are evenly distributed, and there are 0 missing values in the data.

**Machine Learning.** Machine learning models learn patterns from images with known labels. After training, the models can be used to predict the labels of new images. We use an independent test set to evaluate the performance of each model when handling unseen images.

**Model Scoring Method.** We compare the models using a metric called “Points”. The lower the score, the better the overall performance of the model.

$$\text{Points} = 0.15 \cdot A + 0.10 \cdot B + 0.75 \cdot C$$

Where **A** is the proportion of the training data; **B** is the total running time (in seconds) divided by 60 (maximum value of 1); **C** is the prediction error rate on the test set.

The error rate has the highest weight, accounting for 75%. This means that prediction accuracy is the most crucial factor in the scoring, but the amount of data used and running time are also important.

**Our Approach.** We selected five machine learning models:

1.  **Multinomial Logistic Regression** (`nnet::multinom`)
2.  **K-Nearest Neighbors Algorithm** (`class::knn`)
3.  **Classification Tree** (`rpart::rpart`)
4.  **Random Forest** (with 200 trees) (`randomForest::randomForest`)
5.  **Support Vector Machine** (using the radial basis kernel function) (`e1071::svm`)

We conducted tests on each model for four different sample sizes, with the sample sizes being: 500, 1,000, 2,000, 3,000. The samples were randomly selected without replacement, and all five models used the same sample set. This resulted in a total of **20 experiments**.

Before training, we converted the pixel values from the range of 0–255 to the range of 0–1. For each experiment, we recorded the time required for training and prediction, calculated the error rate, and counted the final score. Additionally, we saved each model and its results for subsequent comparison and analysis.

The following sections will introduce each of these models, compare their experimental results, and explore which method is most suitable for the company.

### Model 1: Multinomial Logistic Regression

**Reason for Selection.** We chose multinomial logistic regression because it is a simple and commonly used classification method. It can handle more than two categories and usually runs very quickly. We used it as a baseline to compare with other models.

**Working Principle.** This model uses 49 pixel values to calculate a score for each clothing category. Then, it converts these scores into probabilities and selects the category with the highest probability as the prediction result. During training, the model learns which pixel values are crucial for identifying different types of clothing.

**Parameter Settings.** We used the `nnet::multinom` function and set `maxit` to 200, meaning it allows up to 200 training iterations. Other parameters remain at their default values, with `decay = 0`, indicating no regularization is added.

**Advantages.**

- It runs very fast and is easy to use.
- It can provide prediction probabilities for each clothing category.
- Compared to more complex models, it is easier to understand.

**Disadvantages.**

- It can only learn linear relationships between pixel values and clothing categories.
- When identifying similar clothing items, there may be difficulties.
- When the number of training samples is small, overfitting is prone to occur.

``` r
scores.multinom <- run.model(model.name = "Multinomial Logistic Regression",
                             model.code = "multinom", fit.fun = fit.multinom,
                             samples = samples, test = test.full,
                             n.total = n.total)
saveRDS(object = scores.multinom,
        file = file.path(results.dir, "scores_multinom.rds"))
```

``` r
scores.multinom <- readRDS(file = file.path(results.dir, "scores_multinom.rds"))
display.scoreboard(scores = scores.multinom, sort = FALSE)
```

| Model                           | Sample Size | Data     | A      | B      | C      | Points |
|---------------------------------|-------------|----------|--------|--------|--------|--------|
| Multinomial Logistic Regression | 500         | dat_500  | 0.0083 | 0.0035 | 0.3190 | 0.2408 |
| Multinomial Logistic Regression | 1000        | dat_1000 | 0.0167 | 0.0057 | 0.2716 | 0.2068 |
| Multinomial Logistic Regression | 2000        | dat_2000 | 0.0333 | 0.0102 | 0.2314 | 0.1796 |
| Multinomial Logistic Regression | 3000        | dat_3000 | 0.0500 | 0.0147 | 0.2127 | 0.1685 |

### Model 2: KNN (K-Nearest Neighbor Algorithm)

**Reason for Selection.** We chose KNN because it is a simple method for image classification. It makes predictions by comparing the new image with similar images in the training data and calculating the distances between them, then identifying the 5 most similar images. Among these 5 images, the clothing category with the highest frequency is the predicted result.

**Working Principle.** KNN compares the 49 pixel values of the new image with those in the training set, calculates the distances, and selects the 5 most similar images. Among these 5 images, the clothing category with the highest frequency is the predicted outcome.

**Parameter Settings.** We used class::knn and set the parameter k to 5. This means that each time the model makes a prediction, it will refer to 5 “nearest neighbor” samples. A smaller k value makes the model more sensitive to abnormal images, while a larger k value may make it difficult for the model to distinguish between similar clothing categories.

**Advantages.**

- Simple and easy to understand.

- No separate training steps required.

- Capable of identifying non-linear patterns.

**Disadvantages.**

- When the training dataset increases, the prediction speed will slow down.

- All training images need to be retained for subsequent predictions.

- It treats all pixel values equally, even though some pixels are not important.

``` r
scores.knn <- run.model(model.name = "K-Nearest Neighbors (k = 5)",
                        model.code = "knn", fit.fun = fit.knn,
                        samples = samples, test = test.full,
                        n.total = n.total)
saveRDS(object = scores.knn, file = file.path(results.dir, "scores_knn.rds"))
```

``` r
scores.knn <- readRDS(file = file.path(results.dir, "scores_knn.rds"))
display.scoreboard(scores = scores.knn, sort = FALSE)
```

| Model                       | Sample Size | Data     | A      | B      | C      | Points |
|-----------------------------|-------------|----------|--------|--------|--------|--------|
| K-Nearest Neighbors (k = 5) | 500         | dat_500  | 0.0083 | 0.0023 | 0.2779 | 0.2099 |
| K-Nearest Neighbors (k = 5) | 1000        | dat_1000 | 0.0167 | 0.0044 | 0.2532 | 0.1928 |
| K-Nearest Neighbors (k = 5) | 2000        | dat_2000 | 0.0333 | 0.0096 | 0.2278 | 0.1768 |
| K-Nearest Neighbors (k = 5) | 3000        | dat_3000 | 0.0500 | 0.0147 | 0.2091 | 0.1658 |

### Model 3: Classification Tree

**Reason for Selection.** We chose the classification tree because it is simple and easy to understand. It can show how different pixel values assist in classifying clothing images. Additionally, we also wanted to compare it with “Random Forest” to observe whether increasing the number of trees can improve the model’s performance.

**Working Principle.** The classification tree makes predictions by posing a series of questions regarding pixel values. For example, it can determine whether the brightness of a certain pixel exceeds a specific threshold. Each answer will further divide the image into smaller subsets. The model repeats this process continuously, ultimately predicting the most common clothing category based on the final subsets obtained.

**Parameter Settings.** We used the `rpart::rpart` function and set the parameter `method` to `"class"` to perform the classification task. We retained the default parameter `cp = 0.01`, which helps control the size of the tree and reduces the risk of overfitting.

**Advantages.**

- The training and prediction processes are fast.
- It is easy to understand and interpret.
- It can learn the nonlinear relationships between pixel values.

**Disadvantages.**

- A single tree may have difficulty in identifying similar clothing categories.
- Minor changes in the training data can cause the generated tree structure to change.
- Compared to more complex models, its accuracy may be lower.

``` r
scores.rpart <- run.model(model.name = "Classification Tree",
                          model.code = "rpart", fit.fun = fit.rpart,
                          samples = samples, test = test.full,
                          n.total = n.total)
saveRDS(object = scores.rpart, file = file.path(results.dir, "scores_rpart.rds"))
```

``` r
scores.rpart <- readRDS(file = file.path(results.dir, "scores_rpart.rds"))
display.scoreboard(scores = scores.rpart, sort = FALSE)
```

| Model               | Sample Size | Data     | A      | B      | C      | Points |
|---------------------|-------------|----------|--------|--------|--------|--------|
| Classification Tree | 500         | dat_500  | 0.0083 | 0.0009 | 0.3636 | 0.2740 |
| Classification Tree | 1000        | dat_1000 | 0.0167 | 0.0016 | 0.3486 | 0.2641 |
| Classification Tree | 2000        | dat_2000 | 0.0333 | 0.0043 | 0.3520 | 0.2694 |
| Classification Tree | 3000        | dat_3000 | 0.0500 | 0.0046 | 0.3448 | 0.2666 |

### Model 4: Random Forest

**Reason for Selection.** We chose Random Forest because it is a commonly used classification method and usually achieves good results. Unlike a single classification tree, Random Forest makes predictions by combining multiple trees. We wanted to investigate whether this combination of multiple trees is superior to a single classification tree.

**Working Principle.** Random Forest uses random samples of the training data to construct multiple classification trees. When making a decision, each tree also randomly selects some pixel values as the basis. Each tree gives a prediction result, and the final result is determined by the mode (i.e., the result that appears most frequently) among these prediction results.

**Parameter Settings.** We used the `randomForest::randomForest` function and set `ntree` to 200, meaning the model consists of 200 trees. We also kept the default `mtry = 7` parameter, which means that each time a node is split, the model randomly selects 7 pixel values as references. We chose 200 trees to achieve a balance between prediction accuracy and running time.

**Advantages.**

- Compared to a single classification tree, it usually provides more accurate predictions.
- It can learn the complex correlations between pixel values.
- Compared to a single classification tree, it is more robust (stable).

**Disadvantages.**

- Compared to a single classification tree, it takes longer to train and make predictions.
- Due to the inclusion of multiple trees, it will consume more computer memory.
- Compared to a single classification tree, it is more difficult to understand and explain.

``` r
scores.rf <- run.model(model.name = "Random Forest (200 trees)",
                       model.code = "rf", fit.fun = fit.rf,
                       samples = samples, test = test.full,
                       n.total = n.total)
saveRDS(object = scores.rf, file = file.path(results.dir, "scores_rf.rds"))
```

``` r
scores.rf <- readRDS(file = file.path(results.dir, "scores_rf.rds"))
display.scoreboard(scores = scores.rf, sort = FALSE)
```

| Model                     | Sample Size | Data     | A      | B      | C      | Points |
|---------------------------|-------------|----------|--------|--------|--------|--------|
| Random Forest (200 trees) | 500         | dat_500  | 0.0083 | 0.0073 | 0.2411 | 0.1828 |
| Random Forest (200 trees) | 1000        | dat_1000 | 0.0167 | 0.0109 | 0.2081 | 0.1597 |
| Random Forest (200 trees) | 2000        | dat_2000 | 0.0333 | 0.0190 | 0.2007 | 0.1574 |
| Random Forest (200 trees) | 3000        | dat_3000 | 0.0500 | 0.0349 | 0.1832 | 0.1484 |

### Model 5: Support Vector Machine (SVM)

**Reason for Selection.** We chose the Support Vector Machine (SVM) because it is a commonly used classification method and performs well when dealing with image data. Additionally, it can handle complex patterns, which is why we wanted to compare its performance with other models.

**Working Principle.** SVM aims to find the best boundary to distinguish different categories. It uses key training samples (referred to as “support vectors”) to determine the position of the boundary. By using the radial basis kernel function (radial kernel), SVM can construct curve boundaries, effectively distinguishing clothing images with similar pixel values.

**Parameter Settings.** We used `e1071::svm` and set the parameters to `kernel = "radial"` and `cost = 1`; the `gamma` parameter was left at the default value of `1/49`. Here, the `cost` parameter is used to control the model’s tolerance for training errors (that is, how much the model tries to avoid training errors), while the `gamma` parameter determines the extent to which a single training sample affects the prediction result. Moreover, this function automatically scales the pixel values by default.

**Advantages.**

- In the image classification task, it can provide accurate prediction results.
- It can learn the complex correlations between pixel values.
- Even when the size of the training dataset is small, it still performs well.

**Disadvantages.**

- When the size of the dataset is large, the training speed may slow down.
- The model performance is highly dependent on the settings of the `cost` and `gamma` parameters.
- Compared to simpler models, its principle is more difficult to understand and explain.

``` r
scores.svm <- run.model(model.name = "Support Vector Machine (radial)",
                        model.code = "svm", fit.fun = fit.svm,
                        samples = samples, test = test.full,
                        n.total = n.total)
saveRDS(object = scores.svm, file = file.path(results.dir, "scores_svm.rds"))
```

``` r
scores.svm <- readRDS(file = file.path(results.dir, "scores_svm.rds"))
display.scoreboard(scores = scores.svm, sort = FALSE)
```

| Model                           | Sample Size | Data     | A      | B      | C      | Points |
|---------------------------------|-------------|----------|--------|--------|--------|--------|
| Support Vector Machine (radial) | 500         | dat_500  | 0.0083 | 0.0048 | 0.2468 | 0.1868 |
| Support Vector Machine (radial) | 1000        | dat_1000 | 0.0167 | 0.0105 | 0.2150 | 0.1648 |
| Support Vector Machine (radial) | 2000        | dat_2000 | 0.0333 | 0.0189 | 0.2092 | 0.1638 |
| Support Vector Machine (radial) | 3000        | dat_3000 | 0.0500 | 0.0304 | 0.1898 | 0.1529 |

## Scoreboard

The table below presents the results of all 20 experiments. The models are ranked from the lowest to the highest “Points” value. The values of A, B, C and Points are all rounded to four decimal places.

``` r
scoreboard <- rbindlist(list(scores.multinom, scores.knn, scores.rpart,
                             scores.rf, scores.svm))
display.scoreboard(scores = scoreboard, sort = TRUE)
```

| Model                           | Sample Size | Data     | A      | B      | C      | Points |
|---------------------------------|-------------|----------|--------|--------|--------|--------|
| Random Forest (200 trees)       | 3000        | dat_3000 | 0.0500 | 0.0349 | 0.1832 | 0.1484 |
| Support Vector Machine (radial) | 3000        | dat_3000 | 0.0500 | 0.0304 | 0.1898 | 0.1529 |
| Random Forest (200 trees)       | 2000        | dat_2000 | 0.0333 | 0.0190 | 0.2007 | 0.1574 |
| Random Forest (200 trees)       | 1000        | dat_1000 | 0.0167 | 0.0109 | 0.2081 | 0.1597 |
| Support Vector Machine (radial) | 2000        | dat_2000 | 0.0333 | 0.0189 | 0.2092 | 0.1638 |
| Support Vector Machine (radial) | 1000        | dat_1000 | 0.0167 | 0.0105 | 0.2150 | 0.1648 |
| K-Nearest Neighbors (k = 5)     | 3000        | dat_3000 | 0.0500 | 0.0147 | 0.2091 | 0.1658 |
| Multinomial Logistic Regression | 3000        | dat_3000 | 0.0500 | 0.0147 | 0.2127 | 0.1685 |
| K-Nearest Neighbors (k = 5)     | 2000        | dat_2000 | 0.0333 | 0.0096 | 0.2278 | 0.1768 |
| Multinomial Logistic Regression | 2000        | dat_2000 | 0.0333 | 0.0102 | 0.2314 | 0.1796 |
| Random Forest (200 trees)       | 500         | dat_500  | 0.0083 | 0.0073 | 0.2411 | 0.1828 |
| Support Vector Machine (radial) | 500         | dat_500  | 0.0083 | 0.0048 | 0.2468 | 0.1868 |
| K-Nearest Neighbors (k = 5)     | 1000        | dat_1000 | 0.0167 | 0.0044 | 0.2532 | 0.1928 |
| Multinomial Logistic Regression | 1000        | dat_1000 | 0.0167 | 0.0057 | 0.2716 | 0.2068 |
| K-Nearest Neighbors (k = 5)     | 500         | dat_500  | 0.0083 | 0.0023 | 0.2779 | 0.2099 |
| Multinomial Logistic Regression | 500         | dat_500  | 0.0083 | 0.0035 | 0.3190 | 0.2408 |
| Classification Tree             | 1000        | dat_1000 | 0.0167 | 0.0016 | 0.3486 | 0.2641 |
| Classification Tree             | 3000        | dat_3000 | 0.0500 | 0.0046 | 0.3448 | 0.2666 |
| Classification Tree             | 2000        | dat_2000 | 0.0333 | 0.0043 | 0.3520 | 0.2694 |
| Classification Tree             | 500         | dat_500  | 0.0083 | 0.0009 | 0.3636 | 0.2740 |

**Summary by method.** Best and average Points for each method across the four sample sizes:

| Model                           | Best Points | Sample Size at Best | Average Points | Lowest Error (C) | Longest Run (sec) |
|---------------------------------|-------------|---------------------|----------------|------------------|-------------------|
| Random Forest (200 trees)       | 0.1484      | 3000                | 0.1621         | 0.1832           | 2.0934            |
| Support Vector Machine (radial) | 0.1529      | 3000                | 0.1671         | 0.1898           | 1.8265            |
| K-Nearest Neighbors (k = 5)     | 0.1658      | 3000                | 0.1863         | 0.2091           | 0.8820            |
| Multinomial Logistic Regression | 0.1685      | 3000                | 0.1989         | 0.2127           | 0.8813            |
| Classification Tree             | 0.2641      | 1000                | 0.2685         | 0.3448           | 0.2766            |

![Points by training sample size for the five models](points-by-sample-size.png)

## Discussion

**Best Model.** The model with the best performance is **Random Forest (200 trees)**, which was trained using **3,000** rows of training data. This model achieved a score of **0.1484** and had an error rate of 18.3%. The worst-performing model is Classification Tree, which scored **0.2740** and had an error rate of 36.4%. This indicates that the choice of model can lead to significant differences.

**Why Accuracy is Crucial.** The error rate accounts for 75% of the final score. In our experiments, the range of error rates varied from 18.3% to 36.4%. All models took no more than 3 seconds to complete training and prediction. Due to the short running time, prediction accuracy has the greatest impact on the final score.

**Would More Data Help?** We tested sample sizes ranging from **500** to **3,000** rows. Increasing the sample size added 0.0063 Points in data cost. In all five models, the score was lower when using the maximum sample size compared to when using the minimum sample size. However, not every stage benefits from more data. For example, the classification tree had the lowest score when the sample size was 1,000 rows.

**The Improvement in Error Rate for Multinomial Logistic Regression was the Largest.** The error rate improved from 31.9% to 21.3%. The improvement for Classification Tree was the smallest, changing from 36.4% to 34.5%. Every increase of 1,000 rows of training data resulted in an increase of 0.0025 units in data cost. If the running time remained unchanged, the error rate must decrease by more than 0.33 percentage points to offset this cost. In practical applications, larger sample sizes often also mean longer running times.

For the Random Forest (200 trees) model, when the training data volume increased from 2,000 rows to 3,000 rows, for every 1,000 additional rows of data, the error rate decreased by 1.75 percentage points. This indicates that using more training data may still be beneficial, but further experiments are needed to verify this.

**Model Comparison.** Random Forest and SVM gave the best overall results. Compared to simpler models, they can learn more complex patterns. The Classification Tree performs the worst because a single decision tree may not be able to distinguish the subtle differences between similar clothing categories. KNN and Logistic Regression perform better than the Classification Tree, but their accuracy is still lower than that of Random Forest and SVM.

**Remaining Challenges.** The following table shows the error rates for each type of clothing when using the optimal model.

| Item Type   | Error Rate | Most Common Mistake |
|-------------|------------|---------------------|
| Shirt       | 0.5180     | T-shirt/top         |
| Pullover    | 0.2980     | Coat                |
| Coat        | 0.2480     | Pullover            |
| T-shirt/top | 0.2030     | Shirt               |
| Sneaker     | 0.1310     | Ankle boot          |
| Dress       | 0.1190     | Coat                |
| Sandal      | 0.1110     | Sneaker             |
| Ankle boot  | 0.0950     | Sneaker             |
| Trouser     | 0.0750     | Dress               |
| Bag         | 0.0350     | Shirt               |

The results show that the classification difficulty varies among different clothing categories. Among them, shirts have the highest error rate, reaching 51.8%; followed by pullovers (29.8%) and coats (24.8%). Shirts are often mistaken for T-shirts because their shapes are very similar in a 7 × 7 image.

Certain types of shoes are also prone to confusion, especially sneakers and ankle boots. In contrast, bags (3.5%) and trousers (7.5%) have much lower error rates.

One possible reason for this is that the details presented in a 7 × 7 image are insufficient to distinguish similar clothing items. Using higher-resolution images or more advanced models (such as Convolutional Neural Networks, or CNN) might improve accuracy, but this could also require more computational resources.

**Actual considerations of the engineering team:**

**Running time.** The running time was measured on a single computer, so it may vary on other machines. Since the running time accounts for only 10% of the total score, accuracy is more important in our experiments.

**Training and prediction.** KNN (K-Nearest Neighbor algorithm) does not require a separate training step, but it needs to compare each new image with the images in the training set. As the dataset size increases, this may lead to slower prediction speeds. Other models such as Random Forest and Support Vector Machine (SVM) require training before making predictions.

**Model settings.** We mainly used the default settings in the model and did not extensively test multiple parameters. Adjusting parameters (such as the `k` value in KNN or the `cost` value in SVM) might improve accuracy, but testing more parameter combinations also means investing additional computing time.

**Recommendations.** We recommend **Random Forest (200 trees)** with 3,000 training rows because it had the lowest Points. **Support Vector Machine (radial)** is also a good choice. Its score was 0.1529, compared with 0.1484 for the best model. If the company wants a simpler model, Logistic Regression may be easier to explain.

**Implications for the “Virtually Real” platform:**

**Even with a small dataset, valuable results can be obtained.** Our best-performing model used only **3,000** training images, or **5%** of the available training data. This indicates that the company does not need a massive dataset to build a practical initial model.

**Some clothing categories are difficult to identify.** Shirts, pullovers, coats, and T-shirts are often confused due to their similar appearances in small-sized images. Therefore, when applying the prediction results of these categories, the company should be cautious. In our tests, the error rates for categories such as bags and trousers were relatively low.

**The difficulty of image recognition in real scenarios might be higher.** The images in the Fashion-MNIST dataset are relatively simple with a single background. However, users on the Virtually Real platform might upload photos containing people, complex backgrounds, and multiple clothing items. Therefore, before the system is put into use, the company must first test the model using images uploaded by real users.

**Improving image quality helps to enhance the recognition effect.** To shorten the computing time, we used 7 × 7 pixel images, but this resulted in some loss of details. If larger-sized images or more advanced models were used, the recognition accuracy might be improved. The company should weigh the benefits of these improvements against the increased computing costs.

**Other potential application scenarios.** The company can use the clothing classification results to understand fashion trends. For example, by tracking the most frequently uploaded clothing categories by users, the company can optimize product recommendation strategies and develop more precise marketing campaigns.
