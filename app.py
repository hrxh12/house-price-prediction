#flask api banene k liye
from flask import Flask, request, jsonify
import pickle 
import numpy as np
import pandas as pd
import os, sys
#src folder ko path mein add kro
sys.path.append(os.path.join(os.path.dirname(__file__),"src"))

#flask app banao
app=Flask(__name__)

#saved model air columns load karo
model=pickle.load(open("model/house_model.pkl","rb"))
columns=pickle.load(open("model/columns.pkl","rb"))

#API route- ghar ki price predict karega
@app.route("/predict",methods=["POST"])
def predict():
    #user ka json data lo
    data=request.json

    #saare columns 0 se shuru karo
    input_data={col: 0 for col in columns}

    #values bharo
    input_data["Area"]=data["area"]
    input_data["No. of Bedrooms"]=data["bedrooms"]

    #location set karo
    loc_col= f"Location_{data['location']}"
    if loc_col in input_data:
        input_data[loc_col]=1
    elif "Location_Other" in input_data:
        input_data["Location_Other"]=1

    #DataFrame banao
    df=pd.DataFrame([input_data])[columns]
    #predict karo aur wapas rupay mein convert karo
    log_price=model.predict(df)[0]
    price=np.exp(log_price)

    #response bhejo
    return jsonify({
        "location": data["location"],
        "area": data["area"],
        "bedrooms": data["bedrooms"],
        "predicted_price": round(price)     
    })

if __name__ == "__main__":
    app.run(debug=True)