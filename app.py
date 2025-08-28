from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

# Load the model
model = pickle.load(open('C:/Users/barka/PycharmProjects/machine learningproject/Data/model.pkl', 'rb'))





@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get input for both users
    age1 = float(request.form['feature1'])
    gender1 = float(request.form['feature2'])
    age2 = float(request.form['feature3'])
    gender2 = float(request.form['feature4'])

    # Predict separately for each user (2 features each)
    pred1 = model.predict([[age1, gender1]])[0]
    pred2 = model.predict([[age2, gender2]])[0]

    return render_template('result.html', prediction=[pred1, pred2])

if __name__ == '__main__':
    app.run(debug=True)
