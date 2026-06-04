# VendorHub v4 - AI-Powered B2B Vendor Discovery

VendorHub discovers supplier/vendor names first, then deep-researches only the vendors the user chooses to analyze. This keeps cost under control while avoiding the old "top 10/top 15" filter that could hide useful suppliers.

## Production Flow

1. LLM refines the buyer query into a broad supplier-name discovery plan.
2. Search runs many query variants through Serper and collects all available search results.
3. The backend extracts supplier names only, including names mentioned inside marketplace/directory results.
4. The UI shows all discovered names with pagination and never applies a top-10/top-15 cap.
5. When the user clicks Analyse, FastAPI searches that vendor, scrapes official website pages plus marketplace/review/government evidence, extracts structured facts with Gemini, and saves the profile to MongoDB.
6. Details and Ask AI use the cached MongoDB vendor profile.
7. Rank & Compare sends cached vendor profiles to the reasoning model for objective-based top-N rankings.

## Architecture

The production backend is Python FastAPI. The frontend is a static app in `public/` served by FastAPI.

```
backend/
├── main.py       # FastAPI routes and background jobs
├── config.py     # .env settings
├── db.py         # MongoDB profile/job store with dev memory fallback
├── ai.py         # Gemini query planning, extraction, summaries, ranking
├── search.py     # Serper search and source classification
├── scraper.py    # Jina + direct HTTP/Trafilatura/BeautifulSoup scraping
├── services.py   # Discovery and vendor-analysis pipelines
└── models.py     # Pydantic request/profile models

public/
├── index.html
└── static/
    ├── app.js
    └── style.css
```

Node/Vite is optional and only used for frontend static preview/build. API traffic goes to FastAPI.

## Environment

Copy `.env.example` to `.env` and fill these values:

```bash
MONGODB_URI=mongodb+srv://user:password@cluster.mongodb.net/vendorhub
MONGODB_DB=vendorhub
GEMINI_API_KEY=...
SERPER_API_KEY=...
JINA_API_KEY=...
```

`JINA_API_KEY` is optional, but recommended for better scraping. MongoDB is required for production caching. Without MongoDB, the app starts with an in-memory fallback for local UI checks only.

If your MongoDB password contains special characters, URL-encode them in `MONGODB_URI` (`@` becomes `%40`). The app also repairs the common accidental `password@@cluster` form at startup.

## Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm install
cp .env.example .env
npm run dev
```

Open [http://localhost:8000](http://localhost:8000).

## Verification

```bash
python3 -m compileall backend
npm run type-check
npm run build
curl http://127.0.0.1:8000/api/health
```

The health endpoint reports whether MongoDB, Gemini, Serper, and Jina are configured.

## Deployment

Use the included Dockerfile for Render, Railway, Fly, AWS, or any container host:

```bash
docker build -t vendorhub .
docker run --env-file .env -p 8000:8000 vendorhub
```

Set these production environment variables in the host dashboard:

```bash
APP_ENV=production
MONGODB_URI=...
MONGODB_DB=vendors_db
GEMINI_API_KEY=...
SERPER_API_KEY=...
JINA_API_KEY=...
API_BASE_URL=https://your-domain.example
CORS_ORIGINS=https://your-domain.example
```

Never commit `.env`; it is already ignored. Rotate any API keys or database passwords that were pasted into chat or logs.

## Cost Controls

- Discovery collects names first and does not scrape every vendor automatically.
- Deep scraping runs only after Analyse/Analyse Selected.
- Vendor profiles are cached in MongoDB and reused across future searches.
- Query counts, pages per query, search result counts, and scrape depth are controlled by `.env`.
- Official vendor scraping is bounded by `MAX_VENDOR_SCRAPE_PAGES`; sitemap and relevant internal pages are included before the cap is reached.
