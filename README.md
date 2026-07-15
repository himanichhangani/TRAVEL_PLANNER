# 🌍 AI-Powered Travel Planner Agent

> A full-stack web application using **Python Flask** + **IBM watsonx.ai Granite** models for intelligent travel planning.

---

## ✨ Features

| Category | Features |
|---|---|
| **AI Chat** | Natural language travel assistant powered by IBM Granite |
| **Itinerary** | Day-wise personalised travel plans with morning/afternoon/evening breakdown |
| **Destinations** | Recommendations by interest (adventure, beach, heritage, wildlife, etc.) |
| **Budget** | Itemised cost estimates across Budget / Mid-Range / Luxury tiers |
| **Hotels** | Accommodation suggestions categorised by budget |
| **Transport** | Flights, trains, buses, taxis, local transport suggestions |
| **Packing** | Smart packing checklists based on destination and season |
| **Safety** | Travel advisories, emergency contacts, cultural tips |
| **Dashboard** | Visual overview of all planned trips |
| **Dark Mode** | Full light/dark theme toggle |
| **Responsive** | Mobile-friendly Bootstrap 5 interface |
| **Eco-Travel** | Sustainable and eco-friendly travel recommendations |

---

## 🗂️ Project Structure

```
travel_planner/
├── app.py                  # Flask application + watsonx.ai integration
├── .env                    # Your secret credentials (DO NOT commit)
├── .env.example            # Template for environment variables
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
├── templates/
│   ├── base.html           # Base layout (navbar, footer, dark mode)
│   ├── index.html          # Landing page with hero banner
│   ├── chat.html           # AI chat assistant
│   ├── itinerary.html      # Itinerary generator
│   ├── dashboard.html      # Travel dashboard
│   ├── trips.html          # Saved trips & travel history
│   ├── profile.html        # User profile & preferences
│   ├── faq.html            # FAQ page
│   ├── 404.html            # 404 error page
│   └── 500.html            # 500 error page
│
├── static/
│   ├── css/
│   │   └── style.css       # Custom styles + dark mode + animations
│   ├── js/
│   │   └── main.js         # Interactive JS, chat, toast, particles
│   └── images/             # (optional) custom images
│
└── data/                   # (optional) local data files
```

---

## 🚀 Quick Start

### 1. Clone or Download

```bash
git clone https://github.com/your-username/travel-planner-ai.git
cd travel-planner-ai
```

### 2. Create a Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

```bash
cp .env.example .env
```

Open `.env` and fill in your credentials:

```env
IBM_API_KEY=your_ibm_cloud_api_key
WATSONX_PROJECT_ID=your_watsonx_project_id
WATSONX_URL=https://us-south.ml.cloud.ibm.com
SECRET_KEY=your_random_flask_secret_key
FLASK_DEBUG=True
```

> **Note:** If you don't have IBM credentials yet, the app will run in **demo mode** using intelligent mock responses — fully functional for testing.

### 5. Run the Application

```bash
python app.py
```

Open your browser at **http://localhost:5000** 🎉

---

## 🔑 Getting IBM watsonx.ai Credentials

### Step 1 — Create an IBM Cloud Account
1. Visit [https://cloud.ibm.com](https://cloud.ibm.com) and sign up (free tier available).

### Step 2 — Get Your API Key
1. Go to **Manage → Access (IAM) → API Keys**.
2. Click **Create an IBM Cloud API key**.
3. Copy and save the key — you won't see it again.

### Step 3 — Create a watsonx.ai Project
1. Visit [https://dataplatform.cloud.ibm.com/wx/home](https://dataplatform.cloud.ibm.com/wx/home).
2. Click **New Project → Create an empty project**.
3. Copy the **Project ID** from the project settings.

### Step 4 — Paste into `.env`
```env
IBM_API_KEY=<your api key>
WATSONX_PROJECT_ID=<your project id>
```

---

## 🤖 Customising the AI Agent

Open `app.py` and find the **`AGENT_INSTRUCTIONS`** section at the top. You can customise:

| Setting | Description |
|---|---|
| `PERSONALITY` | Adjust the AI's tone and personality |
| `RESPONSE TONE` | Formal, casual, enthusiastic |
| `BUDGET OPTIMIZATION` | Change pricing tiers and savings tips |
| `TRAVEL STYLE` | Solo, couple, family, group behaviour |
| `SAFETY GUIDELINES` | Modify safety advisory content |
| `SUSTAINABILITY` | Eco-friendly travel preferences |
| `INDIAN TRAVEL` | Domestic India specialisation |

### Changing the Model

In `app.py`, change `GRANITE_MODEL_ID`:

```python
GRANITE_MODEL_ID = "ibm/granite-3-3-8b-instruct"  # default

# Other available models:
# "ibm/granite-3-8b-instruct"
# "ibm/granite-13b-chat-v2"
# "ibm/granite-20b-multilingual"
```

### Tuning Generation Parameters

```python
GENERATION_PARAMS = {
    GenParams.MAX_NEW_TOKENS: 2048,   # increase for longer responses
    GenParams.TEMPERATURE: 0.7,       # 0.0 = deterministic, 1.0 = creative
    GenParams.TOP_P: 0.9,
    GenParams.REPETITION_PENALTY: 1.1,
}
```

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/chat` | Send a message, get AI response |
| `POST` | `/api/generate-itinerary` | Generate a full itinerary |
| `POST` | `/api/save-trip` | Save a trip |
| `DELETE` | `/api/delete-trip/<id>` | Delete a saved trip |
| `GET` | `/api/favorites` | Get favourite destinations |
| `POST` | `/api/favorites` | Add to favourites |
| `DELETE` | `/api/favorites/<dest>` | Remove from favourites |
| `POST` | `/api/update-profile` | Update user preferences |
| `POST` | `/api/clear-chat` | Clear chat history |
| `POST` | `/api/weather-tips` | Get weather/season tips |

---

## ☁️ Deployment

### Deploy on Render (Free)

1. Push your code to GitHub.
2. Go to [https://render.com](https://render.com) → **New Web Service**.
3. Connect your repository.
4. Set **Build Command**: `pip install -r requirements.txt`
5. Set **Start Command**: `gunicorn app:app`
6. Add environment variables from your `.env` file.
7. Click **Deploy** ✅

Add `gunicorn` to your requirements first:
```bash
echo "gunicorn==21.2.0" >> requirements.txt
```

### Deploy on Railway

```bash
npm install -g @railway/cli
railway login
railway init
railway up
```
Add env vars in the Railway dashboard.

### Deploy on IBM Cloud (Code Engine)

```bash
# Build and push container
ibmcloud ce app create \
  --name travel-planner-ai \
  --image icr.io/your-ns/travel-planner:latest \
  --port 5000 \
  --env IBM_API_KEY=xxx \
  --env WATSONX_PROJECT_ID=xxx
```

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app"]
```

```bash
docker build -t travel-planner-ai .
docker run -p 5000:5000 --env-file .env travel-planner-ai
```

---

## 🔒 Security Notes

- **Never commit** `.env` to version control — it's in `.gitignore`.
- Use a strong random `SECRET_KEY` in production.
- In production, set `FLASK_DEBUG=False`.
- Consider adding Flask-Login for multi-user support.
- Replace in-memory session storage with a database (SQLite/PostgreSQL) for persistence.

---

## 🛠️ Extending the Application

### Add a Database (SQLAlchemy)
```bash
pip install Flask-SQLAlchemy
```
Replace `session` dict storage with SQLAlchemy models for persistent trips and user profiles.

### Add Real Weather Data
```python
import requests
url = f"https://api.openweathermap.org/data/2.5/weather?q={destination}&appid={API_KEY}"
```

### Add Authentication
```bash
pip install Flask-Login Flask-Bcrypt
```

### Add Currency Conversion
```python
# Use exchangerate-api.com or openexchangerates.org
```

---

## 🧱 Tech Stack

| Layer | Technology |
|---|---|
| **AI Model** | IBM watsonx.ai — Granite 3.3 8B Instruct |
| **Backend** | Python Flask 3.0 |
| **Frontend** | Bootstrap 5.3, Vanilla JS |
| **Fonts** | Inter + Playfair Display (Google Fonts) |
| **Icons** | Bootstrap Icons 1.11 |
| **Env Vars** | python-dotenv |

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- [IBM watsonx.ai](https://www.ibm.com/watsonx) — Granite foundation models
- [Bootstrap 5](https://getbootstrap.com) — UI framework
- [Flask](https://flask.palletsprojects.com) — Python web framework

---

*Built with ❤️ using IBM watsonx.ai Granite & Python Flask*
