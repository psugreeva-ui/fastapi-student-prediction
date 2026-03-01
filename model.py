import pandas as pd
from sklearn.linear_model import LogisticRegression
import joblib
data = {
    "Studied_hours":[1,2,3,4,5,6,7,8],
    "Pass":[0,0,0,0,1,1,1,1]
}
df = pd.DataFrame(data)
x = df[["Studied_hours"]]
y = df["Pass"]
model = LogisticRegression()
model.fit(x,y)
joblib.dump(model,"student_model.pkl")
print("Model trained successfully")