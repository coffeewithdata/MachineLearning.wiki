# Machine Learning, Data Science and Deep Learning with Python By Frank 

## Intro :

This repo will have all the information about ML and reference link.

List of ML course [Link](https://github.com/coffeewithdata/Star-GanG/wiki/NextGen-Technology-10Y-timeline#cloud-and-ai )

# 1. Getting Started 


## Install anaconda,tensorflow 


> `brew install --cask anaconda` // For mac: anaconda install [more](https://medium.com/ayuth/install-anaconda-on-macos-with-homebrew-c94437d63a37)

You can use conda or pip to install tensorflow, pydotplus


> `conda install tensorflow`

> `conda install pydotplus`

> `pip install tensorflow`


# 2. Statics and probabilities 


##  **Types Of Data :**
* Numerical
   > Numerical data has two categories: discrete data and continuous data, where the latter is further classified into interval data and ratio data.
* Categorical 
   * Categorical variables represent types of data which may be divided into groups. Examples of categorical variables are race, sex, age group, and educational level. 
   * There are three types of categorical variables: binary, nominal, and ordinal variables 



## **Mean median and mode**

* The mean (average) of a data set is found by adding all numbers in the data set and then dividing by the number of values in the set.
* The median is the middle value when a data set is ordered from least to greatest. 
* The mode is the number that occurs most often in a data set. 


## **Variance and Standard Deviation**

  Suppose we have the data set {3, 5, 8, 1} and we want to find the population variance.
  The mean is given as (3 + 5 + 8 + 1) / 4 = 4.25.
  Then by using the definition of variance we get [(3 - 4.25)2 + (5 - 4.25)2 + (8 - 4.25)2 + (1 - 4.25)2] / 4 = 6.68. 
  Thus, variance = 6.68.

Note : variance measures, How "spread out" data is. 

  For [more](https://www.cuemath.com/data/variance/)

  
And the _Standard Deviation_ is just the square root of Variance.

SD=Square root of ( variance) 

SD help to identify  outlier. 



## Probability density function (PDF) AND Probability mass function(PMF)

Probability density function is a function that provides the likelihood that the value of a random variable will fall between a certain range of values. [For More](https://www.cuemath.com/data/probability-density-function/)

Probability mass function can be defined as the probability that a discrete random variable will be exactly equal to some particular value.


## python visualization libraries

Matplotlib is a library in Python that enables users to generate visualizations like histograms, scatter plots, bar charts, pie charts and much more. 

Seaborn is a visualization library that is built on top of Matplotlib. It provides data visualizations that are typically more aesthetic and statistically sophisticated.

## Correlation  and Covariance 

Correlation is a statistical measure that indicates the extent to which two variables are related. A correlation of 1 indicates a perfect positive relationship, a correlation of -1 indicates a perfect negative relationship, and a correlation of 0 indicates no relationship at all.

For example, there is a positive correlation between height and weight. This means that taller people tend to be heavier than shorter people. There is also a negative correlation between income and crime rate. This means that areas with higher incomes tend to have lower crime rates.


Covariance is a measure of how two variables change together. It can be positive, negative, or zero. A positive covariance means that the variables tend to move in the same direction, while a negative covariance means that they tend to move in opposite directions. A zero covariance means that there is no relationship between the variables.

## Conditional probability

Conditional probability is a measure of the likelihood of an event occurring, given that another event has already occurred. It expresses the probability of an event A happening, given that event B has already occurred and is denoted as P(A|B), read as "the probability of A given B."

The formula for conditional probability is:

P(A|B) = P(A ∩ B) / P(B)

where:

P(A|B) represents the conditional probability of event A given event B,
P(A ∩ B) denotes the probability of both events A and B occurring together (the intersection of A and B), and
P(B) represents the probability of event B occurring.

# 3. Predictive modeling

Predictive modeling is a commonly used statistical technique to predict future behavior. Predictive modeling solutions are a form of data-mining technology that works by analyzing historical and current data and generating a model to help predict future outcomes.


![Predictive models](https://github.com/coffeewithdata/MachineLearning/blob/main/predictiveAnalytics.png)

## Regression

Regression is a statistical method that is used to analyze the relationship between a dependent variable and one or more independent variables. The dependent variable is the variable that is being predicted, and the independent variables are the variables that are used to predict the dependent variable.


Here are some examples of how regression can be used:

> A company might use regression to predict sales for the next quarter based on past sales data and other factors such as the economy and the weather.

> A researcher might use regression to test the hypothesis that there is a causal relationship between smoking and lung cancer.




There are several types of regression analysis, including:

1. Linear Regression
1. Polynomial Regression
1. Logistic Regression
1. Random Forest Regression:


<p style="margin: 24px 0px; white-space: pre-wrap; word-break: break-word; color: rgb(31, 31, 31); font-family: &quot;Google Sans&quot;, &quot;Helvetica Neue&quot;, sans-serif; font-size: 16px; font-style: normal; font-variant-ligatures: normal; font-variant-caps: normal; font-weight: 400; letter-spacing: normal; orphans: 2; text-align: start; text-indent: 0px; text-transform: none; widows: 2; word-spacing: 0px; -webkit-text-stroke-width: 0px; background-color: rgb(255, 255, 255); text-decoration-thickness: initial; text-decoration-style: initial; text-decoration-color: initial;">Here is a table that summarizes the key differences between correlation and regression:</p><div class="horizontal-scroll-wrapper" style="overflow-x: scroll; color: rgb(31, 31, 31); font-family: &quot;Google Sans&quot;, &quot;Helvetica Neue&quot;, sans-serif; font-size: 16px; font-style: normal; font-variant-ligatures: normal; font-variant-caps: normal; font-weight: 400; letter-spacing: normal; orphans: 2; text-align: start; text-indent: 0px; text-transform: none; white-space: normal; widows: 2; word-spacing: 0px; -webkit-text-stroke-width: 0px; background-color: rgb(255, 255, 255); text-decoration-thickness: initial; text-decoration-style: initial; text-decoration-color: initial;">

Feature | Correlation | Regression
-- | -- | --
Purpose | To measure the strength and direction of the relationship between two variables | To predict the value of one variable based on the value of another variable
Measure | Correlation coefficient | Regression line
Range | -1 to 1 | Slope and y-intercept
Direction | Positive, negative, or no relationship | Positive or negative relationship
Prediction | Not possible | Possible

</div><p style="margin: 24px 0px; white-space: pre-wrap; word-break: break-word; color: rgb(31, 31, 31); font-family: &quot;Google Sans&quot;, &quot;Helvetica Neue&quot;, sans-serif; font-size: 16px; font-style: normal; font-variant-ligatures: normal; font-variant-caps: normal; font-weight: 400; letter-spacing: normal; orphans: 2; text-align: start; text-indent: 0px; text-transform: none; widows: 2; word-spacing: 0px; -webkit-text-stroke-width: 0px; background-color: rgb(255, 255, 255); text-decoration-thickness: initial; text-decoration-style: initial; text-decoration-color: initial;"></p>


## ensemble [Learning](https://www.udemy.com/course/data-science-and-machine-learning-with-python-hands-on/learn/lecture/4020582#overview) 

ensemble Learning is technic to combine more than one model.  There are multiple techine people use to compine more than one model together 

Random forest is one of the sample algorithms  for ensemble learning
Random forest algorithm creates decision trees on data samples and then gets the prediction from each of them and finally selects the best solution by means of voting

A "bucket of models" is an ensemble technique in which a model selection algorithm is used to choose the best model for each problem.


## 3. XGBoost

XGBoost is a boosting algorithm that uses bagging, which trains multiple decision trees and then combines the results. It allows XGBoost to learn more quickly than other algorithms but also gives it an advantage in situations with many features to consider.

This algorithm can be used in java,scala,spark,Julia and Python.


## 4. SVM

# 4. Recommendation system


Recommendation systems are machine learning algorithms that predict a user's interests and suggest items they might like. They're like personalized shopping assistants that expertly guide you towards products, movies, music, or content that aligns with your tastes.

## Key elements:

* **User data:** Collects information about users' past behavior, preferences, demographics, and other relevant factors.
* **Item data:** Gathers details about items, including features, categories, and descriptions.
* **Algorithm: ** Employs machine learning techniques to analyze patterns and make recommendations.
* **Recommendations:** Presents a list of suggested items to the user.

## Common types:

### a. Content-based filtering:

* Recommends items similar to those a user has liked in the past.
* Analyzes item features and builds a user profile based on preferences.
* Example: Recommending books based on previously read genres.

[More Info ](https://www.geeksforgeeks.org/ml-content-based-recommender-system/)

**Algorithm :**

* User-based collaborative filtering (UBCF): Recommends items that similar users have liked.
* Item-based collaborative filtering (IBCF): Recommends items similar to those the user has liked in the past.
* Matrix factorization techniques (e.g., SVD, SVD++): Decompose the user-item interaction matrix into latent factors to model user preferences and item characteristics.


### b.Collaborative filtering:

* Recommends items that similar **users** have liked.
* Identifies patterns in user behavior and makes predictions based on collective preferences.
* Example: Suggesting movies based on what other users with similar tastes have enjoyed.

[ More info ](https://medium.com/@ashmi_banerjee/understanding-collaborative-filtering-f1f496c673fd)


### c.Hybrid systems:

Combine content-based and collaborative filtering techniques for more comprehensive recommendations.
Leverages strengths of both approaches to enhance accuracy and personalization.
Example: Recommending music based on both personal listening history and popular artists among similar users.
Image of Hybrid recommendation system[Opens in a new window](https://www.analyticsvidhya.com/blog/2022/03/a-comprehensive-guide-on-recommendation-engines-and-implementation/)
[www.analyticsvidhya.com](https://www.analyticsvidhya.com/blog/2022/03/a-comprehensive-guide-on-recommendation-engines-and-implementation/)
Hybrid recommendation system
Popular applications:

E-commerce (product recommendations)
Video streaming services (movie/TV show suggestions)
Music streaming platforms (song recommendations)
Social media (friend/content suggestions)
News and article feeds (personalized content)
Search engines (personalized search results)
Online advertising (targeted ads)
Recommendation systems have become a crucial part of many online experiences, helping users discover relevant and engaging content while also benefiting businesses through increased engagement, sales, and customer satisfaction.