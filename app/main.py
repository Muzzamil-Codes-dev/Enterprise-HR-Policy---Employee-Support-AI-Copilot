# Modified from entbappy's tutorial project. See NOTICE and CHANGES.md.
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.access import check_keys
from app.api.limits import LimitBody
from app.api.routes import router
from app.core.config import BASE_DIR, get_settings
from app.core.logging import configure_logging
from app.services import policies

logger = logging.getLogger(__name__)
templates = Jinja2Templates(directory=BASE_DIR / "templates")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    settings = get_settings()
    check_keys(settings)
    if settings.demo_mode:
        logger.warning("Demo mode: anyone who can reach this server can sign in as HR.")
        policies.load_samples()
    yield


app = FastAPI(title="HR policy copilot", version="1.0.0", lifespan=lifespan)
# Added first so that it sits inside hide_errors. The other way round, the 413 becomes a 400.
app.add_middleware(LimitBody)


@app.middleware("http")
async def hide_errors(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    try:
        return await call_next(request)
    except Exception as error:  # noqa: BLE001 - anything unexpected gets the same safe reply
        # Type and place only: an exception message can carry the question or a document.
        logger.error("%s on %s %s", type(error).__name__, request.method, request.url.path)
        return JSONResponse({"detail": "Something went wrong. Please try again."}, 500)


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
    # Name the fields only. The default response repeats what was sent. A location with no field
    # name, such as a position in broken JSON, means the body as a whole could not be read.
    locations = [item["loc"] for item in error.errors()]
    fields = {
        loc[-1].replace("_", " ") for loc in locations if len(loc) > 1 and isinstance(loc[-1], str)
    }
    if not fields:
        return JSONResponse({"detail": "The request could not be read."}, 422)
    return JSONResponse({"detail": f"Please check: {', '.join(sorted(fields))}."}, 422)


app.include_router(router)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    context = {"app_name": get_settings().app_name}
    return templates.TemplateResponse(request, "index.html", context)
