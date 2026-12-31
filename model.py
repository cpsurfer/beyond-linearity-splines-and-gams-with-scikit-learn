"""
Beyond Linearity: Splines and GAMs with Scikit-Learn

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_wage
import os
import tempfile
import urllib.request
import pandas as pd

WAGE_URL = "https://raw.githubusercontent.com/intro-stat-learning/ISLP/main/ISLP/data/Wage.csv"

def load_wage():
    # TODO: download once into tempfile.gettempdir(); return pd.read_csv(path)
    path=os.path.join(tempfile.gettempdir(), "Wage.csv")
    if not os.path.exists(path):
        with urllib.request.urlopen(WAGE_URL, timeout=30) as resp, open(path,"wb") as f:
            f.write(resp.read())
    return pd.read_csv(path)
    pass

def describe_wage(df):
    # TODO: {'n', 'columns', 'age_range', 'wage_mean' rounded 2, 'n_education_levels'}
    return {
        "n": int(len(df)),
        "columns": list(df.columns),
        "age_range": (int(df["age"].min()), int(df["age"].max())),
        "wage_mean": round(float(df["wage"].mean()), 2),
        "n_education_levels": int(df["education"].nunique()),
    }
    pass

# Step 2 - split_wage
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def split_wage(df, test_size=0.25, random_state=0):
    train, test = train_test_split(
        df, test_size=test_size, random_state=random_state
    )
    return train, test

def age_xy(df):
    return (df[['age']], df['wage'])

def age_grid(lo=18, hi=80, n=63):
    age = np.linspace(lo, hi, n)
    return pd.DataFrame({'age': age})

# Step 3 - cv_tools
import numpy as np
from sklearn.model_selection import cross_val_score

def cv_mse(model, X, y, cv):
    scores = cross_val_score(model, X, y, cv=cv, scoring="neg_mean_squared_error")
    mses = -scores
    mean = mses.mean()
    se = mses.std(ddof=1) / np.sqrt(len(mses))
    return (float(mean), float(se))

def cv_curve(make_model, X, y, values, cv):
    means = []
    ses = []
    for v in values:
        m, s = cv_mse(make_model(v), X, y, cv)
        means.append(m)
        ses.append(s)
    return (means, ses)

def one_se_rule(values, means, ses, prefer='smaller'):
    best_idx = int(np.argmin(means))
    cutoff = means[best_idx] + ses[best_idx]
    candidates = [v for v, m in zip(values, means) if m <= cutoff]
    if prefer == 'smaller':
        return min(candidates)
    return max(candidates)

# Step 4 - polynomial_regression
import numpy as np
from scipy.stats import f as f_dist
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

def poly_model(degree):
    # TODO: StandardScaler -> PolynomialFeatures(degree, include_bias=False) -> LinearRegression
    return Pipeline([
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree,include_bias=False)),
        ("linear", LinearRegression())
    ])
    pass

def poly_curve(X, y, degrees, cv):
    # TODO: cv_curve over degrees
    return cv_curve(poly_model,X,y,degrees,cv)
    pass

def anova_degrees(X, y, max_degree):
    # TODO: [(d, F, p)] for the nested test of degree d against d - 1, d = 2..max_degree
    y = np.asarray(y).ravel() #flatten to 1 D arrray using ravel
    n = len(y)
    results = []
    for d in range(2,max_degree+1) :
        #run model on d-1 and d
        red_mod=poly_model(d-1)
        full_mod=poly_model(d)
        red_mod.fit(X,y)
        full_mod.fit(X,y)
        #make predictions
        pred_red=red_mod.predict(X)
        pred_full=full_mod.predict(X)
        #calculate rss values
        rss_red=np.sum((y-pred_red)**2)
        rss_full=np.sum((y-pred_full)**2)
        #calculate the degree of freedom using scikit learn
        rank_red=red_mod.named_steps["linear"].rank_
        rank_full=full_mod.named_steps["linear"].rank_
        #additional parameters used by full model df_num
        #and residual degree of freedoms df_den
        df_num=rank_full-rank_red
        df_den=len(y)-rank_full
        if df_num <= 0 or df_den <= 0:
            raise ValueError("Invalid degrees of freedom")
        #calculate F-statistics and P-values
        numerator = max(0.0, rss_red - rss_full) / df_num
        denominator = rss_full / df_den
        F = numerator / denominator if denominator > 0 else (np.inf if numerator > 0 else 0.0)
        P=f_dist.sf(F,df_num,df_den)
        results.append((d, float(F), float(P)))
    return results
    pass

def choose_degree(X, y, degrees, cv, alpha=0.05):
    # TODO: (CV minimizer over degrees, ANOVA choice: last significant degree before the first failure)
    means, ses = poly_curve(X, y, degrees, cv)
    cv_degree = degrees[np.argmin(means)]
    anova_results = anova_degrees(X, y, max(degrees))
    anova_degree = 1

    for d, F, p in anova_results:
        if p < alpha:
            anova_degree = d
        else:
            break
    return cv_degree, anova_degree
    pass

def curve_on_grid(model, grid):
    # TODO: 1-D predictions on the grid rounded to 2 decimals
    grid = np.asarray(grid).reshape(-1, 1) #scikit learn expects input array as 2-D
    predictions = model.predict(grid)
    return np.round(predictions.ravel(), 2)
    pass

# Step 5 - step_functions
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer

def step_model(n_bins):
    # TODO: KBinsDiscretizer(n_bins, encode='onehot-dense', strategy='uniform') -> LinearRegression
    return make_pipeline(KBinsDiscretizer(n_bins=n_bins, encode='onehot-dense', strategy='uniform'), LinearRegression())
    pass

def step_curve(X, y, bins, cv):
    # TODO: cv_curve over bin counts
    return cv_curve(step_model,X,y,bins,cv)
    pass

def choose_bins(X, y, bins, cv):
    # TODO: (argmin bins, one-SE bins preferring smaller)
    means, se=step_curve(X,y,bins,cv)
    bins_min = bins[int(np.argmin(means))]
    bins_1se = one_se_rule(bins, means, se, prefer='smaller')
    return bins_min, bins_1se
    pass

def bin_edges(model):
    # TODO: fitted edges of the discretizer, rounded to 1 decimal
    edges = model.named_steps['kbinsdiscretizer'].bin_edges_[0]
    return np.round(edges, 1).tolist()
    pass

def step_levels(model, grid):
    # TODO: sorted distinct predictions on the grid, rounded to 1 decimal
    preds = np.round(model.predict(grid), 1)
    return np.unique(preds)
    pass

# Step 6 - spline_regression (not yet solved)
# TODO: implement

# Step 7 - extrapolation (not yet solved)
# TODO: implement

# Step 8 - smoothing_spline (not yet solved)
# TODO: implement

# Step 9 - local_smoother (not yet solved)
# TODO: implement

# Step 10 - gam_pipeline (not yet solved)
# TODO: implement

# Step 11 - partial_effects (not yet solved)
# TODO: implement

# Step 12 - logistic_gam (not yet solved)
# TODO: implement

# Step 13 - fit_age_models (not yet solved)
# TODO: implement

# Step 14 - test_comparison (not yet solved)
# TODO: implement

