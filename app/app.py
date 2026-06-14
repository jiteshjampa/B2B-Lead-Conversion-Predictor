import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and scaler
model = joblib.load('model/model.pkl')
scaler = joblib.load('model/scaler.pkl')

# All 93 feature columns the model was trained on
FEATURE_COLUMNS = [
    'TotalVisits', 'Total Time Spent on Website', 'Page Views Per Visit',
    'Lead Origin_Landing Page Submission', 'Lead Origin_Lead Add Form',
    'Lead Origin_Lead Import', 'Lead Origin_Quick Add Form',
    'Lead Source_Direct Traffic', 'Lead Source_Facebook', 'Lead Source_Google',
    'Lead Source_Live Chat', 'Lead Source_NC_EDM', 'Lead Source_Olark Chat',
    'Lead Source_Organic Search', 'Lead Source_Pay per Click Ads',
    'Lead Source_Press_Release', 'Lead Source_Reference',
    'Lead Source_Referral Sites', 'Lead Source_Social Media',
    'Lead Source_WeLearn', 'Lead Source_Welingak Website', 'Lead Source_bing',
    'Lead Source_blog', 'Lead Source_google', 'Lead Source_testone',
    'Lead Source_welearnblog_Home', 'Lead Source_youtubechannel',
    'Do Not Email_Yes', 'Do Not Call_Yes',
    'Last Activity_Converted to Lead', 'Last Activity_Email Bounced',
    'Last Activity_Email Link Clicked', 'Last Activity_Email Marked Spam',
    'Last Activity_Email Opened', 'Last Activity_Email Received',
    'Last Activity_Form Submitted on Website',
    'Last Activity_Had a Phone Conversation',
    'Last Activity_Olark Chat Conversation',
    'Last Activity_Page Visited on Website',
    'Last Activity_Resubscribed to emails', 'Last Activity_SMS Sent',
    'Last Activity_Unreachable', 'Last Activity_Unsubscribed',
    'Last Activity_View in browser link Clicked',
    'Last Activity_Visited Booth in Tradeshow',
    'Specialization_Business Administration', 'Specialization_E-Business',
    'Specialization_E-COMMERCE', 'Specialization_Finance Management',
    'Specialization_Healthcare Management',
    'Specialization_Hospitality Management',
    'Specialization_Human Resource Management',
    'Specialization_IT Projects Management',
    'Specialization_International Business',
    'Specialization_Marketing Management', 'Specialization_Media and Advertising',
    'Specialization_Operations Management', 'Specialization_Retail Management',
    'Specialization_Rural and Agribusiness', 'Specialization_Select',
    'Specialization_Services Excellence', 'Specialization_Supply Chain Management',
    'Specialization_Travel and Tourism', 'Specialization_Unknown',
    'Search_Yes', 'Newspaper Article_Yes', 'X Education Forums_Yes',
    'Newspaper_Yes', 'Digital Advertisement_Yes', 'Through Recommendations_Yes',
    'City_Other Cities', 'City_Other Cities of Maharashtra',
    'City_Other Metro Cities', 'City_Select', 'City_Thane & Outskirts',
    'City_Tier II Cities', 'City_Unknown',
    'A free copy of Mastering The Interview_Yes',
    'Last Notable Activity_Email Bounced', 'Last Notable Activity_Email Link Clicked',
    'Last Notable Activity_Email Marked Spam', 'Last Notable Activity_Email Opened',
    'Last Notable Activity_Email Received',
    'Last Notable Activity_Form Submitted on Website',
    'Last Notable Activity_Had a Phone Conversation',
    'Last Notable Activity_Modified',
    'Last Notable Activity_Olark Chat Conversation',
    'Last Notable Activity_Page Visited on Website',
    'Last Notable Activity_Resubscribed to emails', 'Last Notable Activity_SMS Sent',
    'Last Notable Activity_Unreachable', 'Last Notable Activity_Unsubscribed',
    'Last Notable Activity_View in browser link Clicked'
]

st.set_page_config(page_title="B2B Lead Conversion Predictor", page_icon="🎯")
st.title("🎯 B2B Lead Conversion Predictor")
st.markdown("*Predict whether a sales lead will convert — powered by ML*")
st.markdown("---")

# Sidebar inputs
st.sidebar.header("Enter Lead Details")

total_visits = st.sidebar.slider("Total Website Visits", 0, 30, 3)
time_spent = st.sidebar.slider("Time Spent on Website (mins)", 0, 2000, 400)
page_views = st.sidebar.slider("Page Views Per Visit", 0.0, 20.0, 2.0)

lead_origin = st.sidebar.selectbox("Lead Origin", [
    "Landing Page Submission", "Lead Add Form", "Lead Import", "Quick Add Form"
])

lead_source = st.sidebar.selectbox("Lead Source", [
    "Google", "Direct Traffic", "Organic Search", "Referral Sites",
    "Facebook", "Reference", "Olark Chat", "Social Media",
    "Pay per Click Ads", "Live Chat", "WeLearn", "bing", "blog",
    "Welingak Website", "NC_EDM", "Press_Release", "youtubechannel",
    "testone", "welearnblog_Home", "google"
])

last_activity = st.sidebar.selectbox("Last Activity", [
    "Email Opened", "Page Visited on Website", "Email Link Clicked",
    "Form Submitted on Website", "SMS Sent", "Olark Chat Conversation",
    "Email Received", "Had a Phone Conversation", "Email Bounced",
    "Converted to Lead", "Email Marked Spam", "Unreachable",
    "Unsubscribed", "Resubscribed to emails",
    "View in browser link Clicked", "Visited Booth in Tradeshow"
])

last_notable_activity = st.sidebar.selectbox("Last Notable Activity", [
    "Email Opened", "Modified", "Email Link Clicked", "SMS Sent",
    "Page Visited on Website", "Email Received", "Olark Chat Conversation",
    "Form Submitted on Website", "Had a Phone Conversation",
    "Email Bounced", "Email Marked Spam", "Unreachable",
    "Unsubscribed", "Resubscribed to emails",
    "View in browser link Clicked"
])

specialization = st.sidebar.selectbox("Specialization", [
    "Unknown", "Select", "Business Administration", "Finance Management",
    "Marketing Management", "Human Resource Management", "Operations Management",
    "IT Projects Management", "Supply Chain Management", "International Business",
    "E-Business", "Healthcare Management", "Retail Management",
    "Hospitality Management", "E-COMMERCE", "Media and Advertising",
    "Travel and Tourism", "Services Excellence", "Rural and Agribusiness"
])

city = st.sidebar.selectbox("City", [
    "Unknown", "Select", "Other Cities", "Other Cities of Maharashtra",
    "Other Metro Cities", "Thane & Outskirts", "Tier II Cities"
])

do_not_email = st.sidebar.checkbox("Do Not Email")
do_not_call = st.sidebar.checkbox("Do Not Call")
free_copy = st.sidebar.checkbox("Requested Free Copy of Mastering The Interview")
through_recommendations = st.sidebar.checkbox("Through Recommendations")
digital_ad = st.sidebar.checkbox("Digital Advertisement")
search = st.sidebar.checkbox("Search")
newspaper = st.sidebar.checkbox("Newspaper")
newspaper_article = st.sidebar.checkbox("Newspaper Article")
x_education_forums = st.sidebar.checkbox("X Education Forums")

if st.sidebar.button("🔍 Predict Conversion", use_container_width=True):

    # Build input dict — all zeros by default
    input_dict = {col: 0 for col in FEATURE_COLUMNS}

    # Set numerical features
    input_dict['TotalVisits'] = total_visits
    input_dict['Total Time Spent on Website'] = time_spent
    input_dict['Page Views Per Visit'] = page_views

    # Lead Origin
    origin_col = f'Lead Origin_{lead_origin}'
    if origin_col in input_dict:
        input_dict[origin_col] = 1

    # Lead Source
    source_col = f'Lead Source_{lead_source}'
    if source_col in input_dict:
        input_dict[source_col] = 1

    # Last Activity
    activity_col = f'Last Activity_{last_activity}'
    if activity_col in input_dict:
        input_dict[activity_col] = 1

    # Last Notable Activity
    notable_col = f'Last Notable Activity_{last_notable_activity}'
    if notable_col in input_dict:
        input_dict[notable_col] = 1

    # Specialization
    spec_col = f'Specialization_{specialization}'
    if spec_col in input_dict:
        input_dict[spec_col] = 1

    # City
    city_col = f'City_{city}'
    if city_col in input_dict:
        input_dict[city_col] = 1

    # Binary flags
    if do_not_email:
        input_dict['Do Not Email_Yes'] = 1
    if do_not_call:
        input_dict['Do Not Call_Yes'] = 1
    if free_copy:
        input_dict['A free copy of Mastering The Interview_Yes'] = 1
    if through_recommendations:
        input_dict['Through Recommendations_Yes'] = 1
    if digital_ad:
        input_dict['Digital Advertisement_Yes'] = 1
    if search:
        input_dict['Search_Yes'] = 1
    if newspaper:
        input_dict['Newspaper_Yes'] = 1
    if newspaper_article:
        input_dict['Newspaper Article_Yes'] = 1
    if x_education_forums:
        input_dict['X Education Forums_Yes'] = 1

    # Convert to array in correct column order
    input_df = pd.DataFrame([input_dict])[FEATURE_COLUMNS]
    input_array = input_df.values.astype(float)
    input_scaled = scaler.transform(input_array)

    prob = model.predict_proba(input_scaled)[0][1]
    prediction = model.predict(input_scaled)[0]

    st.markdown("## Prediction Result")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Conversion Probability", f"{prob * 100:.1f}%")
    with col2:
        st.metric("Prediction", "✅ Will Convert" if prediction == 1 else "❌ Won't Convert")

    if prediction == 1:
        st.success(f"This lead has a **{prob * 100:.1f}%** probability of converting.")
        if prob > 0.7:
            st.info("🔥 High priority lead — follow up immediately.")
    else:
        st.warning(f"This lead has only a **{prob * 100:.1f}%** probability of converting.")
        if prob < 0.3:
            st.info("💤 Low priority — consider nurturing with email campaigns first.")

    # Show key inputs summary
    st.markdown("### Lead Summary")
    st.write({
        "Total Visits": total_visits,
        "Time on Site (mins)": time_spent,
        "Page Views / Visit": page_views,
        "Lead Source": lead_source,
        "Last Activity": last_activity,
        "Specialization": specialization,
        "City": city
    })

st.markdown("---")
st.caption("Model: Random Forest | Dataset: X Education Lead Scoring | Built to demonstrate B2B intent scoring similar to Demandbase")