import pandas as pd
df=pd.read_csv("50_Startups.csv")
print(df.head())
print(df.tail())
print(df.info())
print(df.describe())
print(df.isna().sum())
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['State'] = le.fit_transform(df['State'])
from sklearn.preprocessing import StandardScaler
scalar=StandardScaler()
df[['R&D Spend','Administration','Marketing Spend','Profit']]=scalar.fit_transform(df[['R&D Spend','Administration','Marketing Spend','Profit']])
print(df.head())
corr=df.corr()
import seaborn as sns
import matplotlib.pyplot as plt
plt.figure(figsize=(10,6))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix of Startup Features')
plt.show() 
X=df.drop('Profit',axis=1)
y=df['Profit']
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=30)
from sklearn.linear_model import LinearRegression
model=LinearRegression()
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
print('R² Score:', r2_score(y_test, y_pred))
print('MSE:', mean_squared_error(y_test, y_pred))
print('MAE:', mean_absolute_error(y_test, y_pred))
plt.scatter(y_test, y_pred)
plt.xlabel('Actual Profit')
plt.ylabel('Predicted Profit')
plt.title('Actual vs Predicted')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.show()