#data load and clean krne k liye
import pandas as pd

#numpy for mathematical operations
import numpy as np

#pickle model ko file mein save krne k liye
import pickle

#linear Regression main ALGORITHM
#from sklearn.linear_model import LinearRegression X NAHI WORK KRRA YE

# RandomForestRegressor = 100 decision trees ka combination
# Linear Regression se bohot better hai complex data ke liye
from sklearn.ensemble import RandomForestRegressor


#train test split data ko 80 20 mein todne k liye
from sklearn.model_selection import train_test_split

#r2_score model kitna accurate hai
#mean_absolute error=average kitne rupaye ka error hai
from sklearn.metrics import r2_score,mean_absolute_error

#matplotlib=graphs banane k liye
import matplotlib.pyplot as plt

#data load krna from csv file
df=pd.read_csv("../data/Delhi.csv")

#Outliers remove karo
#99% house iss price k neeche hai
#upar waale 1% hatao
#upar waale 1% hatao wo model ko confuse krte hai
df=df[df["Price"]<df["Price"].quantile(0.99)]

print(f"Outliers hatane ke baad rows: {len(df)}")


# ===== NEW: RARE LOCATIONS GROUP KARNA =====
# Delhi mein 339 alag locations hain
# 144 locations mein sirf 1 hi ghar hai - model in se kuch nahi seekh sakta
# isliye jin locations mein 5 se kam ghar hain unhe "Other" bana do
loc_counts = df["Location"].value_counts()
rare = loc_counts[loc_counts <= 5].index
df["Location"] = df["Location"].apply(lambda x: "Other" if x in rare else x)


#dataset mein ek problem hai location column mein text hai hume usse no. mein badalna padega because ml model doesnt understand texts
#spam mein countvectorizer use kia tha mein yaha get_dummies and isko one hot encoding kehte hai
df=pd.get_dummies(df,columns=["Location"])

#X=input features
#price column hatao because yahi predict krna hai
#axis=1 matlab column hatao axis=0 matlab row hatao
X=df.drop("Price",axis=1)


# Price ko log scale mein convert karo
# Bade numbers → chhote numbers → model easy seekhta hai
y = np.log(df["Price"])
# ===== NEW: y=np.log ZARURI HAI =====
# Delhi prices ka range 20L se 85Cr tak hai - bohot bada
# bina log ke RandomForest fail hota hai (sirf 8% R2)
# log ke saath R2 56% aata hai - isliye log wapas laga diya

#random mein same rakho
#y=df["Price"]
# ===== ye line comment ki kyunki: log wala y use kar rahe hain, seedha price nahi =====


#splitting data
#80% model training k liye and 20% testing k liye
# random_state=42 → har baar same split ho
# test_size=0.2 → 20% test mein

X_train, X_test , y_train ,y_test=train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)

#linear regression k model ka object banao
#ye st. line dhundta hai data mein
#formula price=(Wt. *area)+(wt. *bedrooms)+.....+ Bias
#model=LinearRegression() X NAHI WORK KRRA


# RandomForest = 100 decision trees ka jungle
# Har tree apni prediction deta hai
# Sabka average → final prediction
# Linear Regression se better kyun?
# Linear → ek straight line dhundhta hai
# RandomForest → complex patterns pakad leta hai
# Example:
# Dwarka + 1000sqft = Tree1: 55L, Tree2: 48L, Tree3: 52L
# Average = 51.6L ← much more accurate!
model = RandomForestRegressor(
    n_estimators=300,  # 300 trees banao (zyada trees = thodi better accuracy)
    random_state=42    # same trees har baar
)

#model ko training data pe train kro
#X_train =input features 
#y_train=actual prices
#model seekhega ki area badha toh price kitna badha

model.fit(X_train, y_train)

#predict kro ab
#test data predict kro
y_pred=model.predict(X_test)

#Accuracy check kro
#r2 score batata model kitna accurate hai
#1.0 perf
# .8=80% accurate
r2=r2_score(y_test, y_pred)

# Wapas actual rupaye mein convert karo
# np.log ka ulta → np.exp
y_pred_actual = np.exp(y_pred)
y_test_actual = np.exp(y_test)
# ===== NEW: np.exp wapas laga diya =====
# kyunki y=np.log liya tha, toh predictions bhi log mein hain
# np.exp se wapas actual rupaye mein convert karna zaruri hai
# warna MAE galat (log values mein) aayega

mae = mean_absolute_error(y_test_actual, y_pred_actual)
#MAE=mean  absolute error
#average mein kitne rupaye ka error hai


print(f"R2 score:{r2*100:.2f}%")
print (f"MAE: Rs.{mae:,.0f}")

#model saving
#taaki baar baar train na krna pade
pickle.dump(model,open("../model/house_model.pkl","wb"))
pickle.dump(list(X.columns), open("../model/columns.pkl", "wb"))
print("Model Saved!")

#graph banana
#setting figure size
plt.figure(figsize=(10,6))

#scatter plot 
#x axis =actual price jo sach mein hai
#y axis =predicted price
#alpha 0.5 dots thode transparent hinge

plt.scatter(y_test_actual, y_pred_actual, color="blue", alpha=0.5)

#perfect prediction line
#agar model perfect hota toh
#har dot is line pe hota 
#red line =ideal line
plt.plot([y_test_actual.min(),y_test_actual.max()],
         [y_test_actual.min(),y_test_actual.max()],
         color="red",linewidth=2)

plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual Price") #x axis label
plt.ylabel("Predicted price")#y axis label
plt.savefig("../notebooks/actual_vs_predicted.png")
plt.show()
print("Graph saved!")