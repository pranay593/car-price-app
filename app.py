import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle as pk

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="wide")
st.title("🚗 Car Price Analysis & Prediction")

model = pk.load(open('model.pk1', 'rb'))

@st.cache_data
def load_data():
    df = pd.read_csv('Cardetails.csv')
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    df['name'] = df['name'].apply(lambda x: x.split(' ')[0].strip())
    def clean_col(val):
        val = str(val).split(' ')[0].strip()
        return float(val) if val != '' else 0.0
    df['mileage']   = df['mileage'].apply(clean_col)
    df['engine']    = df['engine'].apply(clean_col)
    df['max_power'] = df['max_power'].apply(clean_col)
    return df

raw_df = load_data()

st.header("📋 Dataset Overview")
st.write(f"Total cars: **{len(raw_df)}** | Brands: **{raw_df['name'].nunique()}** | Years: **{raw_df['year'].min()} – {raw_df['year'].max()}**")
if st.checkbox("Show raw data table"):
    st.dataframe(raw_df.head(50))

st.header("📊 Data Visualizations")
sns.set_style("whitegrid")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Selling price distribution")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.histplot(raw_df['selling_price'], bins=40, kde=True, color='coral', ax=ax)
    ax.set_xlabel("Selling price (₹)")
    ax.set_ylabel("Number of cars")
    st.pyplot(fig)
    plt.close()

with col2:
    st.subheader("Cars by fuel type")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    fuel_counts = raw_df['fuel'].value_counts()
    sns.barplot(x=fuel_counts.index, y=fuel_counts.values, palette='Set2', ax=ax)
    ax.set_xlabel("Fuel type")
    ax.set_ylabel("Count")
    st.pyplot(fig)
    plt.close()

col3, col4 = st.columns(2)
with col3:
    st.subheader("Average selling price by year")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    year_avg = raw_df.groupby('year')['selling_price'].mean().reset_index()
    sns.lineplot(data=year_avg, x='year', y='selling_price', marker='o', color='steelblue', ax=ax)
    ax.set_xlabel("Year")
    ax.set_ylabel("Avg price (₹)")
    st.pyplot(fig)
    plt.close()

with col4:
    st.subheader("Manual vs Automatic price")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.boxplot(data=raw_df, x='transmission', y='selling_price', palette='pastel', ax=ax)
    ax.set_xlabel("Transmission")
    ax.set_ylabel("Selling price (₹)")
    st.pyplot(fig)
    plt.close()

col5, col6 = st.columns(2)
with col5:
    st.subheader("Top 10 brands by avg price")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    brand_avg = raw_df.groupby('name')['selling_price'].mean().sort_values(ascending=False).head(10)
    sns.barplot(x=brand_avg.values, y=brand_avg.index, palette='Blues_d', ax=ax)
    ax.set_xlabel("Avg price (₹)")
    ax.set_ylabel("Brand")
    st.pyplot(fig)
    plt.close()

with col6:
    st.subheader("KMs driven vs selling price")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sample = raw_df.sample(500, random_state=42)
    sns.scatterplot(data=sample, x='km_driven', y='selling_price', hue='fuel', alpha=0.6, ax=ax)
    ax.set_xlabel("KMs driven")
    ax.set_ylabel("Selling price (₹)")
    st.pyplot(fig)
    plt.close()

st.subheader("Correlation heatmap")
fig, ax = plt.subplots(figsize=(8, 4))
num_cols = raw_df[['year','selling_price','km_driven','mileage','engine','max_power','seats']]
sns.heatmap(num_cols.corr(), annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
st.pyplot(fig)
plt.close()

st.header("🔮 Predict Car Selling Price")
st.write("Fill in the car details below and click **Predict**.")

col_a, col_b, col_c = st.columns(3)
with col_a:
    name = st.selectbox("Car brand", ['Maruti','Skoda','Honda','Hyundai','Toyota','Ford','Renault','Mahindra','Tata','Chevrolet','Datsun','Jeep','Mercedes-Benz','Mitsubishi','Audi','Volkswagen','BMW','Nissan','Lexus','Jaguar','Land','MG','Volvo','Daewoo','Kia','Fiat','Force','Ambassador','Ashok','Isuzu','Opel'])
    year      = st.number_input("Year", min_value=1994, max_value=2020, value=2015)
    km_driven = st.number_input("KMs driven", min_value=1, max_value=2360457, value=50000)
    mileage   = st.number_input("Mileage (kmpl)", min_value=0.0, max_value=50.0, value=18.0)

with col_b:
    fuel         = st.selectbox("Fuel type", ['Diesel','Petrol','LPG','CNG'])
    seller_type  = st.selectbox("Seller type", ['Individual','Dealer','Trustmark Dealer'])
    transmission = st.selectbox("Transmission", ['Manual','Automatic'])
    owner        = st.selectbox("Owner", ['First Owner','Second Owner','Third Owner','Fourth & Above Owner','Test Drive Car'])

with col_c:
    engine    = st.number_input("Engine (CC)", min_value=600, max_value=4000, value=1248)
    max_power = st.number_input("Max power (bhp)", min_value=30.0, max_value=500.0, value=74.0)
    seats     = st.number_input("Seats", min_value=2, max_value=14, value=5)

name_map         = {'Maruti':1,'Skoda':2,'Honda':3,'Hyundai':4,'Toyota':5,'Ford':6,'Renault':7,'Mahindra':8,'Tata':9,'Chevrolet':10,'Datsun':11,'Jeep':12,'Mercedes-Benz':13,'Mitsubishi':14,'Audi':15,'Volkswagen':16,'BMW':17,'Nissan':18,'Lexus':19,'Jaguar':20,'Land':21,'MG':22,'Volvo':23,'Daewoo':24,'Kia':25,'Fiat':26,'Force':27,'Ambassador':28,'Ashok':29,'Isuzu':30,'Opel':31}
fuel_map         = {'Diesel':1,'Petrol':2,'LPG':3,'CNG':4}
seller_map       = {'Individual':1,'Dealer':2,'Trustmark Dealer':3}
transmission_map = {'Manual':1,'Automatic':2}
owner_map        = {'First Owner':1,'Second Owner':2,'Third Owner':3,'Fourth & Above Owner':4,'Test Drive Car':5}

if st.button("🔍 Predict Price"):
    input_data = pd.DataFrame([[
        name_map[name], year, km_driven, fuel_map[fuel],
        seller_map[seller_type], transmission_map[transmission],
        owner_map[owner], mileage, engine, max_power, seats
    ]], columns=['name','year','km_driven','fuel','seller_type','transmission','owner','mileage','engine','max_power','seats'])

    prediction = model.predict(input_data)
    price = prediction[0]
    st.success(f"✅ Estimated selling price: ₹ {price:,.0f}")
    if price < 300000:
        st.info("💡 Budget segment car")
    elif price < 700000:
        st.info("💡 Mid-range segment car")
    elif price < 1500000:
        st.info("💡 Premium segment car")
    else:
        st.info("💡 Luxury segment car")
