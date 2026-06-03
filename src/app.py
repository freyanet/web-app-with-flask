from src.utils import db_connect
# engine = db_connect()

from flask import Flask, request, render_template
from pickle import load

app = Flask(__name__)
model = load(open("models/random_forest_classifier_default_42.sav", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])  
def predict():
    if request.method == "POST":
        # 1. Capturar los 8 inputs enviados desde el HTML
        pregnancies = float(request.form["pregnancies"])
        glucose = float(request.form["glucose"])
        blood_pressure = float(request.form["blood_pressure"])
        skin_thickness = float(request.form["skin_thickness"])
        insulin = float(request.form["insulin"])
        bmi = float(request.form["bmi"])
        pedigree = float(request.form["pedigree"])
        age = float(request.form["age"])
        
        # 2. Guardarlos en una lista de listas respetando el orden original del dataset
        caracteristicas = [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, pedigree, age]]
        
        # 3. Realizar la predicción
        prediccion = model.predict(caracteristicas)
        
        # 4. Traducir el resultado (0 = No diabetes, 1 = Diabetes)
        if prediccion[0] == 1:
            texto_resultado = "Positivo (Alto riesgo de diabetes)"
        else:
            texto_resultado = "Negativo (Bajo riesgo de diabetes)"
            
        return render_template("index.html", resultado=texto_resultado)

if __name__ == "__main__":
    app.run(debug=True)