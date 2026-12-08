# YUV ACADEMY AI SPAM CLASSIFIER

Files to upload to the GitHub repository:
- main.py
- train_model.py
- requirements.txt

The model file `spam_model.pkl` is generated during deployment by running:
`python train_model.py`

For Render:
- Build command: `pip install -r requirements.txt && python train_model.py`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

Test:
- Open the service URL in a browser to check the home message.
- Send a POST request to `/predict` with JSON such as:
  `{"message":"Congratulations, you won a free prize"}`

Important: This model uses only 40 sample messages for demonstration. It is not accurate enough for real-world spam filtering. Train and evaluate it on a much larger, representative dataset before relying on it. Restrict CORS to your actual Lovable website domain before production.
