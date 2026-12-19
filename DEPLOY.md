# How to Make This Project Live

Three ways, easiest first.

## Option 1: Netlify Drop (fastest, no coding, free)
Best for showing the dashboard live with a public link.

1. Go to https://app.netlify.com/drop
2. Drag and drop the `results` folder of this project onto the page.
3. Netlify gives you a public link like `https://your-site.netlify.app`
4. Share that link with your guide / team. Done.

(`results/index.html` is already prepared for this.)

## Option 2: Render (full project live, free)
Best if you want the Python project itself running online, so results are
generated on the server every time it starts.

1. Push this project folder to a GitHub repository.
2. Go to https://render.com and sign up (free).
3. Click **New + → Web Service** and connect your GitHub repo.
4. Render auto-detects `render.yaml` in this project. If asked manually:
   - Build command: `pip install -r requirements.txt`
   - Start command: `python main.py && python dashboard.py`
   - Plan: Free
5. Click **Create Web Service**. After a few minutes you get a link like
   `https://federated-learning-healthcare-privacy.onrender.com`
6. Note: on the free plan the site sleeps after inactivity and takes
   ~30-60 seconds to wake up on the first visit. This is normal.

## Option 3: Run locally (for viva / lab demo)
```bash
pip install -r requirements.txt
python main.py
python dashboard.py
```
Open http://localhost:8000 in the browser.

## Single-file dashboard
`results/live_dashboard.html` is one self-contained file (graphs embedded).
It can be opened directly in any browser, sent on WhatsApp/email, or
uploaded to any static hosting.
