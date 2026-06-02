Diabetes Prediction API

A Machine Learning API built with FastAPI that predicts whether a person is diabetic based on health parameters. The API uses a trained Scikit-learn model and provides predictions through REST endpoints with interactive Swagger documentation.

Features

- FastAPI-based REST API
- Diabetes prediction using a trained Machine Learning model
- Interactive Swagger UI documentation
- JSON input and output support
- Easy deployment and integration

Tech Stack

- Python
- FastAPI
- Scikit-learn
- Pandas
- NumPy
- Uvicorn
- Pydantic

Project Structure

Diabetes-Prediction-API/
│
├── app.py
├── Diabetes_model.sav
├── requirements.txt
├── README.md
└── .gitignore
└── LICENSE

Installation

Clone the repository:

git clone https://github.com/menavathpavankumar/Diabetes-Prediction-API.git
cd Diabetes-Prediction-API

Install dependencies:

pip install -r requirements.txt

Run the API

uvicorn app:app --reload

The API will be available at:

http://127.0.0.1:8000

API Documentation

Swagger UI:

http://127.0.0.1:8000/docs

Sample Request

{
  "Pregnancies": 1,
  "Glucose": 120,
  "BloodPressure": 70,
  "SkinThickness": 20,
  "Insulin": 80,
  "BMI": 25.5,
  "DiabetesPedigreeFunction": 0.5,
  "Age": 30
}

Sample Response

{
  "prediction": "The person is not diabetic"
}

Author

Pavan Kumar

License

This project is licensed under the MIT License.