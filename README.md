# DA5401: Assignment 8 - Ensemble Learning

**Name:** Karan Kishore
**Roll Number:** DA25D400


## Experiments Done

This project involved building and comparing several ensemble regression models to predict bike-sharing demand. All experiments were built on a robust preprocessing pipeline using `ColumnTransformer` to One-Hot Encode categorical features and Standard-Scale numerical features.

1.  **Baseline Models:**
    * A `LinearRegression` model.
    * A `DecisionTreeRegressor` (with `max_depth=6`) to serve as a simple, non-linear baseline.

2.  **Bagging Regressor:**
    * Implemented `BaggingRegressor` using the `DecisionTreeRegressor(max_depth=6)` as its base estimator.
    * Trained with `n_estimators=50`.

3.  **Gradient Boosting Regressor (Finetuned):**
    * Implemented `GradientBoostingRegressor`.
    * A manual grid search (using a `tqdm` loop) was performed to find the optimal hyperparameters.
    * **Best Parameters Found:** `{'learning_rate': 0.2, 'max_depth': 4, 'min_samples_split': 5, 'n_estimators': 400}`.

4.  **Stacking Regressor (Finetuned):**
    * Implemented `StackingRegressor` with a diverse set of Level-0 (base) learners:
        * `KNeighborsRegressor`
        * `BaggingRegressor`
        * `GradientBoostingRegressor` (using its best-found parameters)
    * The Level-1 (meta) learner was a `RidgeCV` to find the optimal alpha automatically.
    * A `GridSearchCV` was run on the Stacker to find the best `passthrough` setting.



## Main Results

The performance of all models was compared using the Root Mean Squared Error (RMSE) on the test set.

| Model | RMSE |
|:---|---:|
| Stacking Regressor | 47.3249 |
| Gradient Boosting Regressor (Finetuned) | 47.7636 |
| Gradient Boosting Regressor (Default) | 56.1669 |
| Decision Tree (Baseline) | 85.5734 |
| Bagging Regressor | 112.2650 |


## Final Result and Conclusion

**The Stacking Regressor was the best-performing model**, achieving the lowest RMSE of **47.3249**.

The results show a clear hierarchy of model performance:

1.  **Ensembles > Single Models:** The advanced ensembles (Stacking and Gradient Boosting) massively outperformed the single Decision Tree baseline. This highlights that the bike-sharing dataset contains complex, non-linear relationships (like time of day, weather, and season) that a single, simple model cannot capture.

2.  **Bias-Reduction vs. Variance-Reduction:**
    * The **Bagging Regressor** performed the worst (RMSE 112.26). This is because Bagging is a variance-reduction technique, but it was applied to a simple, high-bias (underfit) `max_depth=6` tree. Averaging many underfit models does not fix their fundamental flaws.
    * **Gradient Boosting** performed exceptionally well because it's a bias-reduction technique. It sequentially built trees to correct the errors of its predecessors, allowing it to successfully model the complex patterns and achieve a low RMSE.

3.  **Stacking (Diversity) Wins:** The Stacking Regressor won by a slight margin because it combined the strengths of *diverse* models. It used the powerful, low-bias GBR as its "expert," but also included the predictions from KNN (a local, instance-based model) and Bagging. The meta-learner (Ridge) then learned the optimal blend of all three, creating the most nuanced and robust model.
