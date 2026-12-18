from fastapi import FastAPI
app=FastAPI(
    title='Battery Demand Forecaster',
    description='A Pakistan based battery forecasting application that predicts battery demand based on weather data and historical demand patterns.',
    version='1.0.0',
)
@app.get("/")
def home():
    return {"message": "Welcome to the Battery Demand Forecaster API!"}
@app.get("/health")
def health_check():
    return {"status": "healthy"}   
