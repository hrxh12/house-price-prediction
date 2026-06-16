import pickle #saved model ko import krne k liye
import numpy as np #np.exp ke liye
import pandas as pd #data format banae k liye

model=pickle.load(open("../model/house_model.pkl", "rb"))
#saved columns load karo
#ye woh saare columns hai jo training mein theh 
columns= pickle.load(open("../model/columns.pkl","rb"))

def predict_price(area, bedrooms,location, **amenities):
    #ek empty dictionary banao saare columns k liye 
    #sabko zero se shuru kro
    input_data={col:0 for col in columns}
    #ab jo values pata hai wo bharo
    input_data ["Area"]=area
    input_data["No. of bedrooms"]=bedrooms
    #location column set kro
    #training mein "location dwarka "jaise columns bane theh
    loc_col=f"Location_{location}"
    if loc_col in input_data:
        input_data[loc_col]=1
    else:
        #agar location nahi mili toh other use kro
        if"Location_other" in input_data:
            input_data["Location_Other"]=1
    #amenities set karo (gymnesium,swiming pool etc)
    for key, value in amenities.items():
        if key in input_data:
            input_data[key]=value

    #dictionary ko data frame banao
    # columns ka order same hona zaroori hai
    df=pd.DataFrame([input_data])[columns] 
    #predict karo ab 
    log_price=model.predict(df)[0]
    price=np.exp(log_price)
    return price


#TESTING
# Dwarka mein 1200 sqft, 2 BHK ghar
price1 = predict_price(1200, 2, "Sector 10 Dwarka", Gymnasium=1, SwimmingPool=1)
print(f"Dwarka 2BHK 1200sqft: Rs. {price1:,.0f}")

# Uttam Nagar mein 1000 sqft, 3 BHK
price2 = predict_price(1000, 3, "Uttam Nagar")
print(f"Uttam Nagar 3BHK 1000sqft: Rs. {price2:,.0f}")