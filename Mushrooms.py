import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
import pickle
df = pd.read_csv("mushrooms.csv")
print(df.head())

X = df.loc[:,'cap-shape':'habitat']
y = df['class']
X = pd.get_dummies(X)
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = DecisionTreeClassifier(criterion='gini',max_depth=3)
model.fit(X_train,y_train)
y_predict = model.predict(X_test)

print(classification_report(y_test,y_predict))
plot_tree(model,feature_names=X.columns,class_names=['Edible','Poisonous'], filled=True,fontsize=8)
plt.show()
