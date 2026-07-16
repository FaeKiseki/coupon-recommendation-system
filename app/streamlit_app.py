import streamlit as st
import pandas as pd
import joblib

# Load trained model and metadata
model = joblib.load("outputs/models/coupon_rf_model.pkl")
feature_columns = joblib.load("outputs/models/feature_columns.pkl")
ordinal_map = joblib.load("outputs/models/ordinal_mappings.pkl")

st.set_page_config(page_title="Coupon Acceptance Predictor", page_icon="🎫")

st.title("🎫 In-Vehicle Coupon Acceptance Predictor")
st.write(
    "Simulate whether a driver will accept a coupon, based on the targeting "
    "decision (what/when to send) and the customer's known profile."
)

nominal_cols = ["destination", "passenger", "weather", "coupon", "gender", "maritalStatus", "occupation"]

# ---------------------------------------------------------------
# SECTION 1 — Targeting Decision (controlled by the marketing team)
# ---------------------------------------------------------------
st.header("1. Targeting Decision")
st.caption("Variables the marketing team actively controls when triggering a send.")

col1, col2 = st.columns(2)
with col1:
    coupon = st.selectbox("Coupon type", 
        ["Carry out & Take away", "Restaurant(<20)", "Coffee House", "Restaurant(20-50)", "Bar"])
    time = st.selectbox("Time of day", ["7AM", "10AM", "2PM", "6PM", "10PM"])
    destination = st.selectbox("Destination", ["No Urgent Place", "Home", "Work"])
with col2:
    passenger = st.selectbox("Passenger", ["Alone", "Friend(s)", "Partner", "Kid(s)"])
    weather = st.selectbox("Weather", ["Sunny", "Rainy", "Snowy"])
    expiration = st.selectbox("Coupon expiration", ["2h", "1d"])

distance = st.select_slider(
    "Distance to venue",
    options=["Less than 15 min", "15 to 24 min", "25 min or more"]
)
direction_same = st.checkbox("Venue is in the same direction as destination", value=True)

# ---------------------------------------------------------------
# SECTION 2 — Customer Profile (already known from CRM / loyalty data)
# ---------------------------------------------------------------
st.header("2. Customer Profile")
st.caption("Variables already known about the customer, e.g. from account or loyalty data.")

col3, col4 = st.columns(2)
with col3:
    age = st.selectbox("Age", ordinal_map["age"])
    education = st.selectbox("Education", ordinal_map["education"])
    income = st.selectbox("Income", ordinal_map["income"])
    gender = st.selectbox("Gender", ["Female", "Male"])
with col4:
    marital_status = st.selectbox("Marital status", ["Single", "Married partner", "Unmarried partner", "Divorced", "Widowed"])
    has_children = st.checkbox("Has children")
    occupation = st.selectbox("Occupation", 
        ["Unemployed", "Student", "Computer & Mathematical", "Sales & Related", "Management",
         "Business & Financial", "Education&Training&Library", "Healthcare Support",
         "Office & Administrative Support"])  # shortened list — extend if needed

temperature = st.slider("Temperature (°F)", 30, 100, 65)

st.subheader("Visit frequency habits")
col5, col6 = st.columns(2)
with col5:
    bar = st.selectbox("Bar visits/month", ordinal_map["Bar"])
    coffeehouse = st.selectbox("Coffee House visits/month", ordinal_map["CoffeeHouse"])
    carryaway = st.selectbox("Carry-away visits/month", ordinal_map["CarryAway"])
with col6:
    rest_less20 = st.selectbox("Restaurant (<$20) visits/month", ordinal_map["RestaurantLessThan20"])
    rest_20to50 = st.selectbox("Restaurant ($20-50) visits/month", ordinal_map["Restaurant20To50"])

# ---------------------------------------------------------------
# Predict
# ---------------------------------------------------------------
if st.button("Predict Acceptance"):

    # Build raw input as a single-row dataframe
    raw_input = pd.DataFrame([{
        "destination": destination, "passenger": passenger, "weather": weather,
        "temperature": temperature, "time": time, "coupon": coupon, "expiration": expiration,
        "gender": gender, "age": age, "maritalStatus": marital_status,
        "has_children": int(has_children), "education": education, "occupation": occupation,
        "income": income, "Bar": bar, "CoffeeHouse": coffeehouse, "CarryAway": carryaway,
        "RestaurantLessThan20": rest_less20, "Restaurant20To50": rest_20to50,
        "toCoupon_GEQ15min": int(distance != "Less than 15 min"),
        "toCoupon_GEQ25min": int(distance == "25 min or more"),
        "direction_same": int(direction_same),
    }])

    # Apply the same ordinal encoding used in training
    for col, order in ordinal_map.items():
        raw_input[col] = raw_input[col].map({val: i for i, val in enumerate(order)})

    # Apply one-hot encoding, then align to the exact training column structure
    encoded_input = pd.get_dummies(raw_input, columns=nominal_cols)
    encoded_input = encoded_input.reindex(columns=feature_columns, fill_value=0)

    prediction = model.predict(encoded_input)[0]
    probability = model.predict_proba(encoded_input)[0][1]

    st.divider()
    if prediction == 1:
        st.success(f"✅ Likely to ACCEPT the coupon — confidence: {probability:.1%}")
    else:
        st.error(f"❌ Likely to REJECT the coupon — confidence: {(1 - probability):.1%}")