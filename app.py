from flask import Flask, request, render_template_string
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import numpy as np

# ---------------- AI MODEL TRAINING ---------------- #

data = {
    "fever": [1,1,0,1,0,0],
    "cough": [1,0,1,1,0,1],
    "headache": [0,1,1,1,0,0],
    "rash": [0,1,0,0,1,1],
    "disease": ["Flu","Malaria","Cold","Flu","Allergy","Allergy"]
}

df = pd.DataFrame(data)
X = df[["fever","cough","headache","rash"]]
y = df["disease"]

model = RandomForestClassifier()
model.fit(X, y)

# ---------------- FLASK APP ---------------- #

app = Flask(__name__)

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Disease Identifier</title>
</head>
<body style="font-family: Arial; text-align: center; margin-top: 50px;">

    <h2>AI Disease Identifier</h2>

    <form method="POST">
        <p>Fever:
            <select name="fever">
                <option value="1">Yes</option>
                <option value="0">No</option>
            </select>
        </p>

        <p>Cough:
            <select name="cough">
                <option value="1">Yes</option>
                <option value="0">No</option>
            </select>
        </p>

        <p>Headache:
            <select name="headache">
                <option value="1">Yes</option>
                <option value="0">No</option>
            </select>
        </p>

        <p>Rash:
            <select name="rash">
                <option value="1">Yes</option>
                <option value="0">No</option>
            </select>
        </p>

        <button type="submit">Check Disease</button>
    </form>

    {% if prediction %}
        <h3>Possible Disease: {{ prediction }}</h3>
    {% endif %}

    <p style="color:red;">
    Disclaimer: This app does not provide medical diagnosis.
    Please consult a healthcare professional.
    </p>

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    if request.method == "POST":
        fever = int(request.form["fever"])
        cough = int(request.form["cough"])
        headache = int(request.form["headache"])
        rash = int(request.form["rash"])

        input_data = np.array([[fever, cough, headache, rash]])
        prediction = model.predict(input_data)[0]

    return render_template_string(HTML_PAGE, prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)