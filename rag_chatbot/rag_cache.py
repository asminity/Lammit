"""Thread-scoped exact and semantic answer caching in PostgreSQL."""

import hashlib
import json
import logging
import re

import psycopg
from psycopg.types.json import Jsonb

from CONFIG import config

log = logging.getLogger(__name__)


def key(kind, *parts):
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
    return f"crag:v1:{kind}:{digest}"


def semantic_guard(question):
    """Keep numbers, quoted phrases, names and polarity aligned across paraphrases."""
    tokens = re.findall(r'"[^"]+"|[+-]?\d+(?:[.,:/-]\d+)*%?|[\w\u2019\']+', question)
    protected = {
        "no", "not", "never", "without", "except", "exclude", "excluding",
        "before", "after", "above", "below", "more", "less", "least", "most",
        "increase", "decrease", "first", "last", "today", "yesterday", "tomorrow",
        "latest", "current", "only", "all", "true", "false", "why", "when", "where",
    }
    starters = {"what", "who", "how", "is", "are", "can", "could", "does", "do",
                "explain", "describe", "define", "please", "tell", "give", "list", "the"}
    markers = []
    for index, token in enumerate(tokens):
        word = token.casefold().replace("\u2019", "'")
        if index == 0 and word in starters:
            continue
        if (word in protected or word.endswith("n't") or token.startswith('"')
                or any(c.isdigit() or c.isupper() for c in token)):
            markers.append(word)
    return key("guard", markers)


def read_answer(thread, ids, scope, cache_key, guard, vector=None):
    from rag.documents import connect

    # Verify the snapshot still exists, including when another session deleted a file.
    sql = """
        SELECT answer, sources FROM answer_cache
        WHERE thread_id = %s AND scope_hash = %s AND expires_at > now()
          AND (SELECT count(*) FROM documents
               WHERE thread_id = %s AND document_id = ANY(%s::uuid[])) = %s
    """
    params = [thread, scope, thread, list(ids), len(ids)]
    if vector is None:
        sql += " AND cache_key = %s"
        params.append(cache_key)
    else:
        sql += """
            AND semantic_guard = %s
            AND 1 - (question_embedding <=> %s::real[]::vector(1536)) >= %s
            ORDER BY question_embedding <=> %s::real[]::vector(1536), created_at DESC
            LIMIT 1
        """
        params.extend([guard, vector, config.SEMANTIC_CACHE_THRESHOLD, vector])
    try:
        with connect() as db:
            return db.execute(sql, params).fetchone()
    except psycopg.Error as exc:
        log.warning("Answer lookup failed (%s)", type(exc).__name__)
        return None


def write_answer(thread, scope, cache_key, guard, vector, answer, sources, ttl):
    from rag.documents import connect

    if ttl <= 0:
        return
    try:
        with connect() as db:
            db.execute("""
                DELETE FROM answer_cache WHERE cache_key IN (
                    SELECT cache_key FROM answer_cache WHERE expires_at <= now()
                    ORDER BY expires_at LIMIT 100 FOR UPDATE SKIP LOCKED
                )
            """)
            db.execute("""
                INSERT INTO answer_cache
                    (thread_id, scope_hash, cache_key, semantic_guard, question_embedding,
                     answer, sources, expires_at)
                VALUES (%s, %s, %s, %s, %s::real[]::vector(1536), %s, %s,
                        now() + %s * interval '1 second')
                ON CONFLICT (cache_key) DO UPDATE SET
                    question_embedding = EXCLUDED.question_embedding,
                    semantic_guard = EXCLUDED.semantic_guard,
                    answer = EXCLUDED.answer, sources = EXCLUDED.sources,
                    created_at = EXCLUDED.created_at, expires_at = EXCLUDED.expires_at
            """, (thread, scope, cache_key, guard, vector, answer, Jsonb(sources or []), ttl))
    except psycopg.Error as exc:
        log.warning("Answer cache write failed (%s)", type(exc).__name__)


def web_ttl(question):
    fresh = re.search(
        r"\b(today|now|current|latest|recent|live|weather|price|news|score)\b", question, re.I
    )
    return 3600 if fresh else 86400
