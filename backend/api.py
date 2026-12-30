import json
import logging
import os
from contextlib import aclosing, contextmanager
from datetime import timezone
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID

import httpx
from anyio import CancelScope
from authlib.integrations.starlette_client import OAuth, OAuthError
from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from joserfc.errors import JoseError
from pydantic import AwareDatetime, BaseModel, ConfigDict, StringConstraints
from starlette.types import Send
from starlette.middleware.sessions import SessionMiddleware
from starlette.responses import JSONResponse, RedirectResponse, StreamingResponse

from backend import memory
from backend.auth import GOOGLE_ISSUER, Account, account_session
from backend.storage import (
    DEFAULT_THREAD_TITLE,
    ConversationUnavailable,
    create_thread,
    delete_conversation_async,
    get_account,
    list_documents,
    remove_document,
    require_owned_thread,
    resolve_account,
    retrieve_all_thread_metadata_async,
    save_attachment_thread_title,
    save_thread_title_async,
)

app = FastAPI(title="Lammit API")
logger = logging.getLogger(__name__)
MAX_DOCUMENT_BYTES = 200 * 1024 * 1024

callback_url = os.getenv("LAMMIT_GOOGLE_CALLBACK_URL", "http://127.0.0.1:8000/api/auth/google/callback")
callback = urlsplit(callback_url)
app_origin = f"{callback.scheme}://{callback.netloc}"
client_id = os.getenv("LAMMIT_GOOGLE_CLIENT_ID")
client_secret = os.getenv("LAMMIT_GOOGLE_CLIENT_SECRET")
session_secret = os.getenv("LAMMIT_API_SESSION_SECRET", "")
auth_headers = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}

oauth = OAuth()
if client_id and client_secret and len(session_secret) >= 32:
    local_http = callback.scheme == "http" and callback.hostname in {"localhost", "127.0.0.1", "::1"}
    if not callback.hostname or (callback.scheme != "https" and not local_http):
        raise ValueError("LAMMIT_GOOGLE_CALLBACK_URL must use HTTPS or local HTTP.")
    app.add_middleware(
        SessionMiddleware,
        secret_key=session_secret,
        session_cookie="lammit_api_session",
        max_age=8 * 60 * 60,
        path="/api",
        https_only=callback.scheme == "https",
    )
    oauth.register(
        name="google",
        client_id=client_id,
        client_secret=client_secret,
        server_metadata_url=f"{GOOGLE_ISSUER}/.well-known/openid-configuration",
        client_kwargs={"scope": "openid email profile", "code_challenge_method": "S256"},
    )


class AccountProfile(BaseModel):
    id: UUID
    email: str | None
    name: str | None


class Conversation(BaseModel):
    thread_id: str
    title: str


class RenameConversation(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=30)]


class ChatMessage(BaseModel):
    id: str | None
    role: Literal["user", "assistant"]
    content: str | list[str | dict]
    rag: dict | None


class SendMessage(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    message_id: UUID
    occurred_at: AwareDatetime
    use_documents: bool | None = None


class DocumentAttachment(BaseModel):
    id: UUID
    filename: str


class UploadDocumentBody(BaseModel):
    file: UploadFile


class DocumentUpload(BaseModel):
    chunks: int
    reused: bool


class SavedFact(BaseModel):
    id: str
    fact: str


class SavedEntity(BaseModel):
    id: str
    name: str
    type: str
    can_forget: bool


class RenameSavedEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class MemoryMessageReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: Annotated[str, StringConstraints(min_length=1)]
    source_id: Annotated[str, StringConstraints(min_length=1)]


class MemoryStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: list[MemoryMessageReference]


class MemoryMessageStatus(MemoryMessageReference):
    status: Literal["saved", "skipped", "submitted", "never_submitted"]
    skipped_reason: str | None


class SkippedMemoryMessage(BaseModel):
    episode_id: str
    source_id: str | None
    conversation_id: str | None
    skipped_reason: str


class ReplyStream(StreamingResponse):
    media_type = "application/x-ndjson"

    async def stream_response(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        finally:
            # A dropped connection can interrupt send while the generator is suspended.
            with CancelScope(shield=True):
                await self.body_iterator.aclose()


def google_client():
    client = oauth.create_client("google")
    if client is None:
        raise HTTPException(503, "Google login is not configured.", headers=auth_headers)
    return client


async def signed_in_account(request: Request) -> Account:
    account_id = request.scope.get("session", {}).get("account_id")
    if account_id:
        account = await get_account(UUID(account_id))
        if account is not None:
            return account
        request.session.clear()
    raise HTTPException(401, "Sign in with Google.", headers=auth_headers)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/auth/google/login", response_class=RedirectResponse, status_code=302)
async def google_login(request: Request):
    try:
        response = await google_client().authorize_redirect(request, callback_url)
    except httpx.HTTPError as exc:
        raise HTTPException(502, "Google login is temporarily unavailable.", headers=auth_headers) from exc
    response.headers.update(auth_headers)
    return response


@app.get("/api/auth/google/callback", response_class=RedirectResponse, status_code=303)
async def google_callback(request: Request):
    try:
        token = await google_client().authorize_access_token(request)
    except (OAuthError, JoseError) as exc:
        raise HTTPException(400, "Google sign-in failed. Start sign-in again.", headers=auth_headers) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, "Google login is temporarily unavailable.", headers=auth_headers) from exc

    claims = token.get("userinfo")
    if claims is None or not claims.get("sub"):
        raise HTTPException(400, "Google did not return a verified account.", headers=auth_headers)

    email = claims.get("email") if claims.get("email_verified") is True else None
    account = await resolve_account(claims["sub"], email, claims.get("name"))
    request.session.clear()
    request.session["account_id"] = str(account.id)
    return RedirectResponse("/api/me", status_code=303, headers=auth_headers)


@app.get("/api/me")
async def me(response: Response, account: Annotated[Account, Depends(signed_in_account)]) -> AccountProfile:
    response.headers.update(auth_headers)
    return AccountProfile(id=account.id, email=account.email, name=account.name)


def require_same_origin(request: Request):
    origin = request.headers.get("origin")
    if origin is not None and origin != app_origin:
        raise HTTPException(403, "Request origin is not allowed.", headers=auth_headers)


@app.post("/api/auth/logout", status_code=204, dependencies=[Depends(require_same_origin)])
async def logout(request: Request, response: Response) -> None:
    session = request.scope.get("session")
    if session is not None:
        session.clear()
    response.headers.update(auth_headers)


@app.exception_handler(ConversationUnavailable)
async def conversation_unavailable(request: Request, exc: ConversationUnavailable):
    return JSONResponse({"detail": str(exc)}, status_code=404, headers=auth_headers)


async def api_account(
    request: Request, response: Response, account: Annotated[Account, Depends(signed_in_account)]
):
    if request.method in {"POST", "PATCH", "DELETE"}:
        require_same_origin(request)
    response.headers.update(auth_headers)
    with account_session(account):
        yield


conversations = APIRouter(prefix="/api/conversations", dependencies=[Depends(api_account)])


@conversations.get("", response_model=list[Conversation])
@conversations.get("/titles", response_model=list[Conversation], summary="List conversation titles")
async def list_conversations():
    return await retrieve_all_thread_metadata_async()


@conversations.post("", status_code=201)
async def create_conversation() -> Conversation:
    return Conversation(thread_id=await create_thread(), title=DEFAULT_THREAD_TITLE)


@conversations.get("/{thread_id}/messages", response_model=list[ChatMessage])
async def conversation_messages(thread_id: str):
    from backend.chatbot import load_visible_history

    return await load_visible_history(thread_id)


def encode_event(event: dict) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


async def stream_reply(thread_id: str, body: SendMessage):
    try:
        from backend.chatbot import ChatTurn, run_turn

        turn = ChatTurn(body.text, id=str(body.message_id), occurred_at=body.occurred_at.astimezone(timezone.utc))
        async with aclosing(run_turn(turn, thread_id, use_documents=body.use_documents, stream=True)) as events:
            async for event in events:
                if isinstance(event, str):
                    yield encode_event({"type": "delta", "text": event})
                    continue
                message = ChatMessage(
                    id=event.id, role="assistant", content=event.content, rag=event.response_metadata.get("rag")
                )
                break
            else:
                raise RuntimeError("Chat stream ended without a completed reply.")
        try:
            from backend.thread_title import schedule_automatic_thread_title

            schedule_automatic_thread_title(thread_id)
        except Exception as exc:
            logger.warning("Could not schedule an automatic chat title (%s)", type(exc).__name__)
        yield encode_event({"type": "done", "message": message.model_dump(mode="json")})
    except ConversationUnavailable as exc:
        yield encode_event({"type": "error", "message": str(exc)})
    except Exception as exc:
        logger.warning("Chat stream failed (%s)", type(exc).__name__)
        yield encode_event({"type": "error", "message": "Could not complete the reply."})


@conversations.post("/{thread_id}/messages", response_class=ReplyStream)
async def send_message(thread_id: str, body: SendMessage):
    await require_owned_thread(thread_id)
    return ReplyStream(
        stream_reply(thread_id, body),
        headers={**auth_headers, "X-Accel-Buffering": "no"},
    )


@conversations.get("/{thread_id}/documents", response_model=list[DocumentAttachment])
async def conversation_documents(thread_id: str):
    return await list_documents(thread_id)


@conversations.post("/{thread_id}/documents", status_code=201, responses={200: {"model": DocumentUpload}})
async def upload_document(
    thread_id: str,
    body: Annotated[UploadDocumentBody, File()],
    response: Response,
) -> DocumentUpload:
    from backend.document_chat import index_file

    await require_owned_thread(thread_id)
    file = body.file
    if file.size is not None and file.size > MAX_DOCUMENT_BYTES:
        raise HTTPException(413, "Choose a file of at most 200 MB.", headers=auth_headers)

    data = await file.read(MAX_DOCUMENT_BYTES + 1)
    if len(data) > MAX_DOCUMENT_BYTES:
        raise HTTPException(413, "Choose a file of at most 200 MB.", headers=auth_headers)
    if not data or not file.filename:
        raise HTTPException(422, "Choose a non-empty file.", headers=auth_headers)

    try:
        chunks, reused = await index_file(thread_id, file.filename, data)
    except ValueError as exc:
        raise HTTPException(422, "Choose a readable PDF or UTF-8 text file with extractable text.", headers=auth_headers) from exc
    try:
        await save_attachment_thread_title(thread_id)
    except Exception as exc:
        logger.warning("Could not set a title from the attached filename (%s)", type(exc).__name__)
    if reused:
        response.status_code = 200
    return DocumentUpload(chunks=chunks, reused=reused)


@conversations.delete("/{thread_id}/documents/{document_id}", status_code=204)
async def delete_document_attachment(thread_id: str, document_id: str) -> None:
    await remove_document(thread_id, document_id)


@conversations.patch("/{thread_id}")
async def rename_conversation(thread_id: str, body: RenameConversation) -> Conversation:
    await save_thread_title_async(thread_id, body.title)
    return Conversation(thread_id=thread_id, title=body.title)


@conversations.delete("/{thread_id}", status_code=204)
async def delete_conversation(thread_id: str) -> None:
    await delete_conversation_async(thread_id)


@contextmanager
def memory_operation():
    if not memory.MEMORY_ENABLED:
        raise HTTPException(503, "Saved memories are disabled.", headers=auth_headers)
    try:
        yield
    except ConversationUnavailable:
        raise
    except memory.MemoryItemUnavailable as exc:
        raise HTTPException(404, str(exc), headers=auth_headers) from exc
    except memory.InvalidMemoryAction as exc:
        raise HTTPException(422, str(exc), headers=auth_headers) from exc
    except Exception as exc:
        logger.warning("Saved memory operation failed (%s)", type(exc).__name__)
        raise HTTPException(503, "Saved memories are temporarily unavailable.", headers=auth_headers) from exc


memories = APIRouter(prefix="/api/memories", dependencies=[Depends(api_account)])


@memories.get("", response_model=list[SavedFact])
async def saved_memories():
    with memory_operation():
        return await memory.list_saved_facts()


@memories.post("/{fact_id}/stop-using", status_code=204)
async def stop_using_memory(fact_id: str) -> None:
    with memory_operation():
        await memory.stop_using_fact(fact_id)


@memories.delete("/{fact_id}", status_code=204)
async def delete_saved_fact(fact_id: str) -> None:
    with memory_operation():
        await memory.delete_fact(fact_id)


@memories.get("/entities", response_model=list[SavedEntity])
async def saved_entities():
    with memory_operation():
        return await memory.list_saved_entities()


@memories.patch("/entities/{entity_id}", status_code=204)
async def rename_entity(entity_id: str, body: RenameSavedEntity) -> None:
    with memory_operation():
        await memory.rename_saved_entity(entity_id, body.name)


@memories.delete("/entities/{entity_id}", status_code=204)
async def forget_entity(entity_id: str) -> None:
    with memory_operation():
        await memory.forget_saved_entity(entity_id)


@memories.post("/messages/status", response_model=list[MemoryMessageStatus])
async def memory_message_statuses(body: MemoryStatusRequest):
    with memory_operation():
        return await memory.get_message_statuses([(item.conversation_id, item.source_id) for item in body.messages])


@memories.get("/messages/skipped", response_model=list[SkippedMemoryMessage])
async def skipped_memory_messages():
    with memory_operation():
        return await memory.list_skipped_messages()


app.include_router(conversations)
app.include_router(memories)
