import pywhatkit

phone = "+91-----"          
message = "🚨 Urgent: Glioma Tumor Detected - 98% Confidence\nPatient ID: 4782\nRecommend immediate referral!"

try:
    pywhatkit.sendwhatmsg_instantly(phone, message, wait_time=15, tab_close=True)
    print("Message sent successfully!")
except Exception as e:
    print("Error:", e)