"""Identity established by the server-side Streamlit OIDC session."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import time
from uuid import UUID

from backend.config import OWNER_GOOGLE_SUB

GOOGLE_ISSUER = "https://accounts.google.com"


@dataclass(frozen=True)
class Account:
    id: UUID
    subject: str
    email: str | None
    name: str | None

    @property
    def is_owner(self):
        return self.subject == OWNER_GOOGLE_SUB


_account = ContextVar[Account | None]("account", default=None)


def current_account() -> Account:
    account = _account.get()
    if account is None:
        raise PermissionError("Sign in to continue.")
    return account


@contextmanager
def account_session(account: Account):
    token = _account.set(account)
    try:
        yield
    finally:
        _account.reset(token)


async def resolve_google_session(user) -> Account:
    """Accept claims only from Streamlit's verified st.user object."""
    subject = user.get("sub")
    expires = user.get("exp")
    if (
        user.get("is_logged_in") is not True
        or user.get("iss") != GOOGLE_ISSUER
        or not isinstance(subject, str)
        or not subject
        or not isinstance(expires, (int, float))
        or expires <= time()
    ):
        raise PermissionError("Sign in again with Google.")

    from backend.storage import resolve_account

    return await resolve_account(subject, user.get("email"), user.get("name"))
