"""Production-framework adapter for the same demo and classifier."""
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from app import ASSETS, metadata
from router import ROOT, classify

app=FastAPI(title="Support Ticket Router",version="1.0.0")


class Ticket(BaseModel):
    text: str = Field(min_length=1,max_length=2000)
    threshold: float | None = Field(default=None,ge=.25,le=1)


@app.get("/api/meta")
def get_metadata():
    return metadata()


@app.post("/api/route")
def route(ticket: Ticket):
    try:
        return classify(ticket.text,ticket.threshold)
    except ValueError as error:
        raise HTTPException(status_code=422,detail=str(error)) from error


def serve_asset(route):
    def asset():
        name,mime=ASSETS[route]
        return FileResponse(ROOT/name,media_type=mime)
    return asset


for route in ASSETS:
    app.add_api_route(route,serve_asset(route),include_in_schema=False)
