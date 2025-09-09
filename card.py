import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


df=pd.read_csv('creditcard.csv')
#print(df.head())
#print(df.isnull().sum())
print(df['Class'].value_counts())

legit=df[df['Class']==0]
fraud=df[df['Class']==1]

#print(legit.shape)
#print(fraud.shape)

#legit.Amount.describe()
#fraud.Amount.describe()


df.groupby('Class').mean()


legit_sample=legit.sample(n=492)

new_df=pd.concat([legit_sample,fraud],axis=0)


X=new_df.drop('Class',axis=1)
y=new_df['Class']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,stratify=y,random_state=2)

model=LogisticRegression()
model.fit(X_train,y_train)
y_pred=model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,y_pred))


