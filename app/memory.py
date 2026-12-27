"""Long-term memory, rolling summaries, and cross-conversation context retrieval."""

from __future__ import annotations

import json
import re
from typing import Any

from bson import ObjectId
from pymongo import DESCENDING
from pymongo.database import Database
from pymongo.errors import PyMongoError

from .config import settings
from .db import utc_now

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "what",
    "where", "who", "whom", "whose", "which", "why", "how", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "to", "of", "in", "for", "on", "with", "at", "by", "from", "up", "about",
    "into", "over", "after", "under", "again", "further", "once", "here", "there",
    "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s",
    "t", "just", "don", "now", "i", "me", "my", "myself", "we", "our", "you",
    "your", "he", "him", "his", "she", "her", "it", "its", "they", "them", "their",
    "this", "that", "these", "those", "am", "im", "ive", "also", "like", "know",
    "think", "want", "need", "tell", "talk", "talked", "remember", "please",
    "hey", "hi", "hello", "okay", "ok", "yeah", "yes", "no", "really", "very",
}


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks when storing summaries or searching."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def extract_keywords(text: str, limit: int = 12) -> list[str]:
    cleaned = strip_thinking(text).lower()
    tokens = re.findall(r"[a-z0-9][a-z0-9_\-]{2,}", cleaned)
    seen: list[str] = []
    for tok in tokens:
        if tok in STOPWORDS:
            continue
        if tok not in seen:
            seen.append(tok)
        if len(seen) >= limit:
            break
    return seen


def normalize_memory_key(content: str) -> str:
    words = re.findall(r"[a-z0-9]+", content.lower())
    return " ".join(words[:14])[:140]


def retrieve_relevant_memories(
    db: Database, query: str, limit: int | None = None
) -> list[dict[str, Any]]:
    max_items = limit if limit is not None else settings.max_memories_in_prompt
    if max_items <= 0:
        return []

    selected: list[dict[str, Any]] = []
    seen_ids: set[Any] = set()

    # 1. Text search match against the current user prompt
    keywords = extract_keywords(query, limit=10)
    if keywords:
        search_str = " ".join(keywords)
        try:
            cursor = (
                db.memories.find(
                    {"$text": {"$search": search_str}},
                    {"score": {"$meta": "textScore"}},
                )
                .sort([("score", {"$meta": "textScore"}), ("importance", DESCENDING)])
                .limit(max_items)
            )
            for doc in cursor:
                selected.append(doc)
                seen_ids.add(doc["_id"])
        except PyMongoError:
            # Regex fallback if text index is unavailable
            regex = "|".join(re.escape(k) for k in keywords[:6])
            for doc in (
                db.memories.find({"content": {"$regex": regex, "$options": "i"}})
                .sort([("importance", DESCENDING), ("updated_at", DESCENDING)])
                .limit(max_items)
            ):
                selected.append(doc)
                seen_ids.add(doc["_id"])

    # 2. Always include top high-importance core memories (name, preferences, etc.)
    if len(selected) < max_items:
        remaining = max_items - len(selected)
        for doc in (
            db.memories.find({"_id": {"$nin": list(seen_ids)}})
            .sort([("importance", DESCENDING), ("updated_at", DESCENDING)])
            .limit(remaining)
        ):
            selected.append(doc)
            seen_ids.add(doc["_id"])

    return selected


def retrieve_past_conversation_snippets(
    db: Database,
    query: str,
    exclude_conversation_id: ObjectId,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    max_items = limit if limit is not None else settings.max_past_snippets_in_prompt
    if max_items <= 0:
        return []

    keywords = extract_keywords(query, limit=10)
    if not keywords:
        return []

    matches: list[dict[str, Any]] = []
    search_str = " ".join(keywords)
    try:
        cursor = (
            db.messages.find(
                {
                    "conversation_id": {"$ne": exclude_conversation_id},
                    "$text": {"$search": search_str},
                },
                {"score": {"$meta": "textScore"}},
            )
            .sort([("score", {"$meta": "textScore"}), ("created_at", DESCENDING)])
            .limit(max_items * 2)
        )
        raw_docs = list(cursor)
    except PyMongoError:
        regex = "|".join(re.escape(k) for k in keywords[:5])
        raw_docs = list(
            db.messages.find(
                {
                    "conversation_id": {"$ne": exclude_conversation_id},
                    "content": {"$regex": regex, "$options": "i"},
                }
            )
            .sort([("created_at", DESCENDING)])
            .limit(max_items * 2)
        )

    if not raw_docs:
        return []

    conv_ids = list({d["conversation_id"] for d in raw_docs})
    conv_titles = {
        c["_id"]: c.get("title", "Past chat")
        for c in db.conversations.find({"_id": {"$in": conv_ids}}, {"title": 1})
    }

    # Pick diverse snippets across conversations
    per_conv_count: dict[ObjectId, int] = {}
    for doc in raw_docs:
        cid = doc["conversation_id"]
        if per_conv_count.get(cid, 0) >= 2:
            continue
        content = strip_thinking(doc.get("content", ""))
        if len(content) < 20:
            continue
        if len(content) > 420:
            content = content[:420].rstrip() + "..."
        matches.append(
            {
                "conversation_title": conv_titles.get(cid, "Past chat"),
                "role": doc.get("role", "user"),
                "content": content,
                "created_at": doc.get("created_at"),
            }
        )
        per_conv_count[cid] = per_conv_count.get(cid, 0) + 1
        if len(matches) >= max_items:
            break

    return matches


def build_messages_for_llm(
    db: Database,
    conversation: dict[str, Any],
    user_query: str,
    *,
    system_prompt: str,
    memory_enabled: bool = True,
) -> list[dict[str, str]]:
    """Assemble system prompt + memories + past snippets + rolling summary + recent history."""
    system_parts: list[str] = [system_prompt.strip()]

    now_str = utc_now().strftime("%Y-%m-%d %H:%M UTC")
    system_parts.append(f"Current date/time: {now_str}.")

    if memory_enabled:
        memories = retrieve_relevant_memories(db, user_query)
        if memories:
            lines = []
            for m in memories:
                cat = m.get("category", "general")
                lines.append(f"- [{cat}] {m.get('content', '').strip()}")
            system_parts.append(
                "Long-term memories about the user (use naturally when relevant):\n"
                + "\n".join(lines)
            )

        snippets = retrieve_past_conversation_snippets(
            db, user_query, exclude_conversation_id=conversation["_id"]
        )
        if snippets:
            snip_lines = []
            for s in snippets:
                dt = s.get("created_at")
                date_label = dt.strftime("%Y-%m-%d") if dt else "earlier"
                snip_lines.append(
                    f"- ({date_label}, chat \"{s['conversation_title']}\", {s['role']}): {s['content']}"
                )
            system_parts.append(
                "Potentially relevant excerpts from earlier conversations:\n"
                + "\n".join(snip_lines)
            )

    summary = (conversation.get("summary") or "").strip()
    if summary:
        system_parts.append(
            f"Summary of earlier messages in THIS conversation:\n{summary}"
        )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": "\n\n".join(system_parts)}
    ]

    # Recent messages window
    recent = list(
        db.messages.find({"conversation_id": conversation["_id"]})
        .sort([("created_at", DESCENDING)])
        .limit(settings.max_recent_messages)
    )
    recent.reverse()

    for msg in recent:
        role = msg.get("role", "user")
        if role not in {"user", "assistant"}:
            continue
        content = msg.get("content", "")
        # Strip old <think> blocks from assistant history to save KV cache VRAM
        if role == "assistant":
            content = strip_thinking(content)
        if content.strip():
            messages.append({"role": role, "content": content})

    return messages


def parse_extracted_memories(raw_text: str) -> list[dict[str, Any]]:
    """Safely parse JSON array of extracted memories from LLM output."""
    cleaned = strip_thinking(raw_text)
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip())

    # Find first JSON array
    match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []

    results: list[dict[str, Any]] = []
    allowed_categories = {"profile", "preference", "project", "fact", "goal", "general"}
    for item in data[:8]:
        if not isinstance(item, dict):
            continue
        content = str(item.get("content", "")).strip()
        if len(content) < 6 or len(content) > 280:
            continue
        category = str(item.get("category", "general")).strip().lower()
        if category not in allowed_categories:
            category = "general"
        try:
            importance = int(item.get("importance", 3))
        except (TypeError, ValueError):
            importance = 3
        importance = max(1, min(5, importance))
        tags = item.get("tags", [])
        if not isinstance(tags, list):
            tags = []
        tags = [str(t).strip().lower()[:30] for t in tags[:6] if str(t).strip()]
        results.append(
            {
                "content": content,
                "category": category,
                "importance": importance,
                "tags": tags,
            }
        )
    return results


def upsert_memory(
    db: Database,
    *,
    content: str,
    category: str = "general",
    importance: int = 3,
    tags: list[str] | None = None,
    source_conversation_id: ObjectId | None = None,
) -> dict[str, Any]:
    now = utc_now()
    clean_content = content.strip()
    key_norm = normalize_memory_key(clean_content)
    doc_fields: dict[str, Any] = {
        "content": clean_content,
        "category": category,
        "importance": max(1, min(5, int(importance))),
        "tags": tags or extract_keywords(clean_content, limit=5),
        "key_norm": key_norm,
        "updated_at": now,
    }
    if source_conversation_id is not None:
        doc_fields["source_conversation_id"] = source_conversation_id

    db.memories.update_one(
        {"key_norm": key_norm},
        {"$set": doc_fields, "$setOnInsert": {"created_at": now}},
        upsert=True,
    )
    return db.memories.find_one({"key_norm": key_norm}) or doc_fields


def build_memory_extraction_prompt(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    transcript_lines = []
    for m in messages:
        role = m.get("role", "user").upper()
        content = strip_thinking(m.get("content", ""))[:1000]
        if content:
            transcript_lines.append(f"{role}: {content}")
    transcript = "\n".join(transcript_lines)
    return [
        {
            "role": "system",
            "content": (
                "You extract durable, useful long-term facts about the USER from a chat transcript. "
                "Only save facts worth remembering across future conversations (name, job, preferences, "
                "projects, tech stack, goals, recurring context, strong likes/dislikes). "
                "Skip small talk, temporary errors, or one-off questions. "
                "Respond with ONLY a JSON array (or [] if nothing worth saving). "
                "Schema: [{\"content\": \"concise 3rd-person fact\", "
                "\"category\": \"profile|preference|project|fact|goal|general\", "
                "\"importance\": 1-5, \"tags\": [\"short\", \"keywords\"]}]"
            ),
        },
        {"role": "user", "content": f"Transcript:\n{transcript}"},
    ]


def build_summary_prompt(existing_summary: str, messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    lines = []
    for m in messages:
        role = m.get("role", "user").upper()
        content = strip_thinking(m.get("content", ""))[:1200]
        if content:
            lines.append(f"{role}: {content}")
    transcript = "\n".join(lines)
    prompt = (
        f"Existing summary:\n{existing_summary or '(none)'}\n\n"
        f"New messages to fold into the summary:\n{transcript}\n\n"
        "Write an updated concise summary (max 220 words) capturing key facts, decisions, "
        "user preferences, code/project context, and open threads. Plain text only."
    )
    return [
        {
            "role": "system",
            "content": "You maintain a tight, factual rolling summary of a conversation.",
        },
        {"role": "user", "content": prompt},
    ]
