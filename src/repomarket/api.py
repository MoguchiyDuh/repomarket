from __future__ import annotations

import dataclasses
import queue
import threading
from collections.abc import Iterator
from typing import Annotated

from fastapi import FastAPI
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, StringConstraints

from .discover import Discovery, DiscoveryError
from .llm import ModelError
from .settings import Settings, SettingsError
from .websearch import SearchError

settings = Settings.from_env()
app = FastAPI(title="RepoMarket")


class SearchRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    include_inactive: bool = False


@app.post("/search", response_class=EventSourceResponse)
def search(request: SearchRequest) -> Iterator[ServerSentEvent]:
    events: queue.Queue[ServerSentEvent | None] = queue.Queue()

    def work() -> None:
        try:
            report = Discovery(
                settings,
                progress=lambda message: events.put(
                    ServerSentEvent(data=message, event="progress")
                ),
                include_inactive=request.include_inactive,
            ).run(request.query)
            events.put(ServerSentEvent(data=dataclasses.asdict(report), event="result"))
        except (SettingsError, DiscoveryError, ModelError, SearchError) as error:
            events.put(ServerSentEvent(data=str(error), event="error"))
        finally:
            events.put(None)

    threading.Thread(target=work, daemon=True).start()
    while (event := events.get()) is not None:
        yield event
