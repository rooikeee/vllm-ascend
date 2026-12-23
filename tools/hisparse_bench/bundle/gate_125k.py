"""Local benchmark. Admit a whole DP wave before resuming decoding."""

import os

from starlette.requests import Request
from starlette.responses import JSONResponse


class Gate:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") != "/_local_replay_batch":
            return await self.app(scope, receive, send)
        req = Request(scope)
        if (
            req.method != "POST"
            or req.headers.get("X-Replay-Tag") != os.environ["KV_MATRIX_TAG"]
        ):
            return await JSONResponse({}, status_code=403)(scope, receive, send)
        eng = req.app.state.engine_client
        action = req.query_params["action"]
        if action == "begin":
            if eng.get_num_unfinished_requests():
                return await JSONResponse({}, status_code=409)(scope, receive, send)
            await eng.pause_generation(mode="keep", clear_cache=False)
        elif action == "resume":
            await eng.resume_generation()
        elif action != "count":
            return await JSONResponse({}, status_code=400)(scope, receive, send)
        n = eng.get_num_unfinished_requests()
        if action != "count":
            print(f"Admission {action} pending={n}", flush=True)
        await JSONResponse({"n": n})(scope, receive, send)
