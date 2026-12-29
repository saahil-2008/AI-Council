from fastapi import FastAPI
from app.routes import router

app = FastAPI(title="AI Council")

app.include_router(router)