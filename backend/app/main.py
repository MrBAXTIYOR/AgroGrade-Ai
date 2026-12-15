from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes import router
from .core.config import CORS_ORIGINS
from .services.model_service import ModelService


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_service = ModelService()
    model_service.load()
    app.state.model_service = model_service
    yield


app = FastAPI(
    title="AgroGrade AI",
    description="Fruit classification and quality inspection API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)
