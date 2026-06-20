import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV

df = pd.read_csv('https://codefinity-content-media.s3.eu-west-1.amazonaws.com/b71ff7ac-3932-41d2-a4d8-060e24b00129/breastcancer.csv')
y = df['diagnosis']
X = df.drop('diagnosis', axis=1)
# Scale the `X` since it is needed for most models
X = StandardScaler().fit_transform(X)

# You will keep trained models here to print the result easier
model_grids = []

# Write your code below
knn = KNeighborsClassifier()
knn_params = {'n_neighbors': [3, 5, 7, 12]}
knn_grid = GridSearchCV(knn, 
                        knn_params, 
                        scoring='recall').fit(X, y)
model_grids.append(knn_grid)

lr = LogisticRegression()
lr_params = {"C" : [0.1, 1, 10]}
lr_grid = GridSearchCV(lr, 
                       lr_params, 
                       scoring='recall').fit(X, y)
model_grids.append(lr_grid)

dt = DecisionTreeClassifier()
dt_params = { "max_depth" : [2, 4, 6,10] ,
              "min_samples_leaf" : [1, 2, 4, 7]}
dt_grid = GridSearchCV(dt, 
                       dt_params, 
                       scoring='recall').fit(X, y)
model_grids.append(dt_grid)

rf = RandomForestClassifier()
rf_params = { "max_depth" : [2, 4, 6] ,
              "n_estimators" : [20, 50, 100]}
rf_grid = GridSearchCV(rf, 
                       rf_params, 
                       scoring='recall').fit(X, y)
model_grids.append(rf_grid)

for model in model_grids:
  print(model.best_estimator_, '– recall:', model.best_score_)