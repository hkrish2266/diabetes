import pandas as pd
from sklearn.model_selection import train_test_split,cross_val_score,StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
######################--- using KNN

###-- train_test_split
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
# x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# print(y_test)
# model=KNeighborsClassifier(n_neighbors=3)
# model.fit(x_train,y_train)
# pred=model.predict(x_test)
# pred=pd.DataFrame(pred)
# print(accuracy_score(y_test,pred))

# ##-- StratifiedKFold
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
#
# model=KNeighborsClassifier(n_neighbors=3)
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
#
# scores=cross_val_score(model,X=X,y=y,cv=skf,scoring="accuracy")
#
# print(scores)
# print(scores.mean())

###-- best params

# from sklearn.model_selection import GridSearchCV
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
#
# model=KNeighborsClassifier(n_neighbors=3)
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
#
# param_grid = [
#     {
#         'n_neighbors': [3, 5, 7, 9, 15, 21, 31],
#         'weights': ['uniform', 'distance'],
#         'metric': ['minkowski'],
#         'p': [1, 2]
#     },
#     {
#         'n_neighbors': [3, 5, 7, 9, 15, 21, 31],
#         'weights': ['uniform', 'distance'],
#         'metric': ['manhattan'],
#     }
# ]
# grid=GridSearchCV(
#     estimator=model,
#     param_grid=param_grid,
#     cv=skf,
#     scoring="accuracy",
#     n_jobs=-1
# )
# grid.fit(X,y)
# print("Best Params:", grid.best_params_)
# print("Best Score:", grid.best_score_)
#
#
# ###-- best params
# from sklearn.model_selection import GridSearchCV
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# scalar=MinMaxScaler()
# X=pd.DataFrame(scalar.fit_transform(X),columns=X.columns)
# # print(X)
# y=data["Outcome"]
# # print(y)
#
# model=KNeighborsClassifier(n_neighbors=3)
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
#
# param_grid = [
#     {
#         'n_neighbors': [3, 5, 7, 9, 15, 21, 31],
#         'weights': ['uniform', 'distance'],
#         'metric': ['minkowski'],
#         'p': [1, 2]
#     },
#     {
#         'n_neighbors': [3, 5, 7, 9, 15, 21, 31],
#         'weights': ['uniform', 'distance'],
#         'metric': ['manhattan'],
#     }
# ]
# grid=GridSearchCV(
#     estimator=model,
#     param_grid=param_grid,
#     cv=skf,
#     scoring="accuracy",
#     n_jobs=-1
# )
# grid.fit(X,y)
# print("Best Params:", grid.best_params_)
# print("Best Score:", grid.best_score_)

######################--- using Decisiontree
from sklearn.tree import DecisionTreeClassifier

###-- train_test_split
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
# x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# print(y_test)
# model=DecisionTreeClassifier(criterion="entropy")
# model.fit(x_train,y_train)
# pred=model.predict(x_test)
# pred=pd.DataFrame(pred)
# print(accuracy_score(y_test,pred))

###-- StratifiedKFold
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
#
# model=DecisionTreeClassifier(criterion="entropy")
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
#
# scores=cross_val_score(model,X=X,y=y,cv=skf,scoring="accuracy")
#
# print(scores)
# print(scores.mean())

###-- best params
# from sklearn.model_selection import  GridSearchCV
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
# param_grid = {
#     'criterion': ['gini', 'entropy'],
#     'max_depth': [3, 5, 10, 15, None],
#     'min_samples_split': [2, 5, 10, 20],
#     'min_samples_leaf': [1, 2, 5, 10],
#     'max_features': ['sqrt', 'log2', None]
# }
# model=DecisionTreeClassifier()
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
#
# grid=GridSearchCV(estimator=model,
#                   param_grid=param_grid,
#                   cv=skf,
#                   scoring="accuracy",
#                   n_jobs=-1
#                   )
# grid.fit(X,y)
# print("Best Params:", grid.best_params_)
# print("Best Score:", grid.best_score_)



######################--- using Gradient boosting
# from sklearn.ensemble import GradientBoostingClassifier

###-- train_test_split
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
# x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# print(y_test)
# model=GradientBoostingClassifier(n_estimators=50,learning_rate=0.1,max_depth=3,random_state=42)
# model.fit(x_train,y_train)
# pred=model.predict(x_test)
# pred=pd.DataFrame(pred)
# print(accuracy_score(y_test,pred))


###-- StratifiedKFold

# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
#
# model=GradientBoostingClassifier(n_estimators=50,learning_rate=0.1,max_depth=3,random_state=42)
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
#
# scores=cross_val_score(model,X=X,y=y,cv=skf,scoring="accuracy")
#
# print(scores)
# print(scores.mean())

###-- best params
# from sklearn.model_selection import GridSearchCV
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
# param_grid = {
#     'n_estimators': [200, 500, 800],
#     'learning_rate': [0.01, 0.05, 0.1],
#     'max_depth': [2, 3, 4],
#     'subsample': [0.6, 0.8, 1.0],
#     'max_features': ['sqrt', None]
# }
# model=GradientBoostingClassifier()
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
# grid=GridSearchCV(estimator=model,
#                   param_grid=param_grid,
#                   cv=skf,
#                   scoring="accuracy",  # change to 'f1' for imbalance
#                   n_jobs=-1
#                   )
# grid.fit(X,y)
# print("Best Params:", grid.best_params_)
# print("Best Score:", grid.best_score_)
######################--- using RandomForestClassifier
# from sklearn.ensemble import RandomForestClassifier

###-- train_test_split
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
# x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# print(y_test)
# model=RandomForestClassifier(n_estimators=50,random_state=42)
# model.fit(x_train,y_train)
# pred=model.predict(x_test)
# pred=pd.DataFrame(pred)
# print(accuracy_score(y_test,pred))


###-- StratifiedKFold

# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
#
# model=RandomForestClassifier(n_estimators=50,random_state=42)
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
#
# scores=cross_val_score(model,X=X,y=y,cv=skf,scoring="accuracy")
#
# print(scores)
# print(scores.mean())


###-- best params
# from sklearn.model_selection import GridSearchCV

# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
#
# param_grid = {
#     "n_estimators": [50, 100, 200, 300],            # number of trees
#     "max_depth": [None, 5, 10, 20, 30],             # depth of trees
#     "min_samples_split": [2, 5, 10],                # min samples to split
#     "min_samples_leaf": [1, 2, 4],                  # min samples at leaf
#     "max_features": ["sqrt", "log2"],               # features per split
#     "bootstrap": [True, False]                      # sampling method
# }
#
# model=RandomForestClassifier()
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
#
# grid=GridSearchCV(estimator=model,
#                   param_grid=param_grid,
#                   cv=skf,
#                   scoring="accuracy",
#                   n_jobs=-1,    # parallel processing
#                   verbose=1
#                   )
# grid.fit(X,y)
# print("Best Params:", grid.best_params_)
# print("Best Score:", grid.best_score_)
######################--- using SVM
from sklearn.svm import SVC

###-- train_test_split
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
# x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# print(y_test)
# model=SVC(kernel="linear")
# model.fit(x_train,y_train)
# pred=model.predict(x_test)
# pred=pd.DataFrame(pred)
# print(accuracy_score(y_test,pred))


###-- StratifiedKFold

# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
#
# model=SVC(kernel="linear")
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
#
# scores=cross_val_score(model,X=X,y=y,cv=skf,scoring="accuracy")
#
# print(scores)
# print(scores.mean())

###-- best params
# from sklearn.model_selection import GridSearchCV
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
# param_grid = [
#     {
#         "kernel": ["linear"],
#         "C": [0.1, 1, 10, 100]   # gamma not needed for linear
#     },
#     {
#         "kernel": ["rbf"],
#         "C": [0.1, 1, 10, 100],
#         "gamma": ["scale", "auto", 0.01, 0.001]
#     },
#     {
#         "kernel": ["poly"],
#         "C": [0.1, 1, 10],
#         "degree": [2, 3, 4],
#         "gamma": ["scale", "auto"]
#     }
# ]
# model=SVC()
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
# grid=GridSearchCV(estimator=model,
#                   param_grid=param_grid,
#                   cv=skf,
#                   scoring="accuracy",
#                   n_jobs=-1
#                   )
#
# grid.fit(X,y)
# print("Best Params:", grid.best_params_)
# print("Best Score:", grid.best_score_)
#
#
# ###-- using scaling
#
# from sklearn.model_selection import GridSearchCV
#
#
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# scalar=MinMaxScaler()
# X=pd.DataFrame(scalar.fit_transform(X),columns=X.columns)
# y=data["Outcome"]
# # print(y)
# param_grid = [
#     {
#         "kernel": ["linear"],
#         "C": [0.1, 1, 10, 100]   # gamma not needed for linear
#     },
#     {
#         "kernel": ["rbf"],
#         "C": [0.1, 1, 10, 100],
#         "gamma": ["scale", "auto", 0.01, 0.001]
#     },
#     {
#         "kernel": ["poly"],
#         "C": [0.1, 1, 10],
#         "degree": [2, 3, 4],
#         "gamma": ["scale", "auto"]
#     }
# ]
# model=SVC()
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
# grid=GridSearchCV(estimator=model,
#                   param_grid=param_grid,
#                   cv=skf,
#                   scoring="accuracy",
#                   n_jobs=-1
#                   )
#
# grid.fit(X,y)
# print("Best Params:", grid.best_params_)
# print("Best Score:", grid.best_score_)

######################--- using logistic regression
from sklearn.linear_model import LogisticRegression

###-- train_test_split
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
# x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# # print(y_test)
# model=LogisticRegression()
# model.fit(x_train,y_train)
# pred=model.predict(x_test)
# pred=pd.DataFrame(pred)
# print(accuracy_score(y_test,pred))


###-- StratifiedKFold

# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
#
# model=LogisticRegression(max_iter=1000)
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
#
# scores=cross_val_score(model,X=X,y=y,cv=skf,scoring="accuracy")
#
# print(scores)
# print(scores.mean())


###-- best params
# from sklearn.model_selection import GridSearchCV
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
#
# param_grid = [
#     {   # For lbfgs (only l2)
#         "penalty": ["l2"],
#         "C": [0.01, 0.1, 1, 10, 100],
#         "solver": ["lbfgs"]
#     },
#     {   # For saga (supports l2 and l1)
#         "penalty": ["l1", "l2"],
#         "C": [0.01, 0.1, 1, 10, 100],
#         "solver": ["saga"]
#     }
# ]
#
#
#
# model=LogisticRegression(max_iter=1000)
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
#
# grid = GridSearchCV(estimator=model,
#                     param_grid=param_grid,
#                     cv=skf,
#                     scoring="accuracy",
#                     n_jobs=-1)
# grid.fit(X,y)
#
# # print(grid.cv_results_)
# print("Best Params:", grid.best_params_)
# print("Best Score:", grid.best_score_)
#
#
# ###-- using scaling
#
# from sklearn.model_selection import GridSearchCV
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# scalar=MinMaxScaler()
# X=pd.DataFrame(scalar.fit_transform(X),columns=X.columns)
# y=data["Outcome"]
# # print(y)
#
# param_grid = [
#     {   # For lbfgs (only l2)
#         "penalty": ["l2"],
#         "C": [0.01, 0.1, 1, 10, 100],
#         "solver": ["lbfgs"]
#     },
#     {   # For saga (supports l2 and l1)
#         "penalty": ["l1", "l2"],
#         "C": [0.01, 0.1, 1, 10, 100],
#         "solver": ["saga"]
#     }
# ]
#
#
#
# model=LogisticRegression(max_iter=1000)
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
#
# grid = GridSearchCV(estimator=model,
#                     param_grid=param_grid,
#                     cv=skf,
#                     scoring="accuracy",
#                     n_jobs=-1)
# grid.fit(X,y)
#
# # print(grid.cv_results_)
# print("Best Params:", grid.best_params_)
# print("Best Score:", grid.best_score_)


################----- before finding best parameters
# print("==================================== before finding best parameters ===================================================")
# from sklearn.linear_model import LogisticRegression
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.svm import SVC
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.ensemble import GradientBoostingClassifier,RandomForestClassifier
# from sklearn.model_selection import cross_val_score,StratifiedKFold
#
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
#
#
# models={
#     "LogisticRegression":LogisticRegression(max_iter=1000),
#     "KNeighboursClassifier":KNeighborsClassifier(n_neighbors=3),
#     "SVC":SVC(kernel="linear"),
#     "DecisionTreeClassifier":DecisionTreeClassifier(criterion="entropy"),
#     "GradientBoostingClassifier":GradientBoostingClassifier(n_estimators=50,learning_rate=0.1,max_depth=3,random_state=42),
#     "RandomForestClassifier":RandomForestClassifier(n_estimators=50,random_state=42)
# }
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
#
# result={}
# for name,model in models.items():
#     scores = cross_val_score(model, X=X, y=y, cv=skf,scoring="accuracy")
#     result[name]=scores.mean()
# print(result)
#
# best_model="LogisticRegression"
# for name,value in result.items():
#     if value>result[best_model]:
#         best_model=name
# print(best_model)
# print(result[best_model])
#
# ################----- after finding best parameters
# print("==================================== after finding best parameters ===================================================")
# from sklearn.linear_model import LogisticRegression
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.svm import SVC
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.ensemble import GradientBoostingClassifier,RandomForestClassifier
# from sklearn.model_selection import cross_val_score,StratifiedKFold
#
# data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# # print(data)
# data.dropna(inplace=True)
# # print(data)
# X=data.drop("Outcome",axis=1)
# # print(X)
# y=data["Outcome"]
# # print(y)
#
#
# models={
#     "LogisticRegression":LogisticRegression(max_iter=1000,C=100,penalty="l2",solver="lbfgs"),
#     "KNeighboursClassifier":KNeighborsClassifier(n_neighbors=31,p=2,weights="distance",metric="minkowski"),
#     "SVC":SVC(kernel="linear"),
#     "DecisionTreeClassifier":DecisionTreeClassifier(criterion="gini",max_depth=10,max_features="log2",min_samples_split=20,min_samples_leaf=1),
#     "GradientBoostingClassifier":GradientBoostingClassifier(n_estimators=200,learning_rate=0.05,max_depth=3,subsample=1.0,max_features=None,random_state=42),
#     "RandomForestClassifier":RandomForestClassifier(n_estimators=100,min_samples_split=10,min_samples_leaf=2,max_depth=30,max_features="sqrt",bootstrap=True,random_state=42)
# }
#
# skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
#
# result={}
# for name,model in models.items():
#     scores = cross_val_score(model, X=X, y=y, cv=skf,scoring="accuracy")
#     result[name]=scores.mean()
# print(result)
#
# best_model="LogisticRegression"
# for name,value in result.items():
#     if value>result[best_model]:
#         best_model=name
# print(best_model)
# print(result[best_model])


# ################----- after finding best parameters and using scaling

# print("==================================== after finding best parameters and using scaling ===================================================")
#
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier,RandomForestClassifier
from sklearn.model_selection import cross_val_score,StratifiedKFold

data=pd.read_csv(r"C:\Users\madak\Downloads\diabetes.csv")
# print(data)
data.dropna(inplace=True)
# print(data)
X=data.drop("Outcome",axis=1)
# print(X)
scaler=MinMaxScaler()
X_scale=pd.DataFrame(scaler.fit_transform(X),columns=X.columns)
y=data["Outcome"]
# print(y)

models_scaling={
    "LogisticRegression":LogisticRegression(max_iter=1000,C=100,penalty="l2",solver="lbfgs"),
    "KNeighboursClassifier":KNeighborsClassifier(n_neighbors=31,p=2,weights="distance",metric="minkowski"),
    "SVC":SVC(kernel="linear")
}
models_no_scaling={
    "DecisionTreeClassifier":DecisionTreeClassifier(criterion="gini",max_depth=10,max_features="log2",min_samples_split=20,min_samples_leaf=1),
    "GradientBoostingClassifier":GradientBoostingClassifier(n_estimators=200,learning_rate=0.05,max_depth=3,subsample=1.0,max_features=None,random_state=42),
    "RandomForestClassifier":RandomForestClassifier(n_estimators=100,min_samples_split=10,min_samples_leaf=2,max_depth=30,max_features="sqrt",bootstrap=True,random_state=42)
}

skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)

result={}
for name,model in models_scaling.items():
    scores = cross_val_score(model, X=X_scale, y=y, cv=skf,scoring="accuracy")
    result[name]=scores.mean()

for name,model in models_no_scaling.items():
    scores = cross_val_score(model, X=X, y=y, cv=skf,scoring="accuracy")
    result[name]=scores.mean()
# print(result)

best_model="LogisticRegression"
for name,value in result.items():
    if value>result[best_model]:
        best_model=name
if best_model in models_scaling:
    model=models_scaling[best_model]
else:
    model=models_no_scaling[best_model]

model.fit(X_scale,y)

print(type(model))
import pickle

pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(model, open("best_model.pkl", "wb"))


