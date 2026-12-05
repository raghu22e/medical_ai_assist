import json
import os
import threading
import uuid
from datetime import datetime, timezone

from werkzeug.security import generate_password_hash, check_password_hash

from config.config import config
from utils.logger import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_MOCK_DB_PATH = os.path.join("uploads", "_mock_db.json")

# Firestore rejects any document over 1 MiB. Stored analyses are normally
# a few kilobytes, but a long OCR'd report carries its full extracted text,
# so an unusually large scan could push one over and fail the write - which
# would lose the turn. Trim the biggest fields rather than let that happen.
_MAX_DOCUMENT_BYTES = 900_000
_TRIMMED_NOTE = "\n\n[trimmed: the stored copy was too large; the full text was shown at the time]"


def _document_size(value: dict) -> int:
    return len(json.dumps(value, default=str).encode("utf-8"))


def _fit_document(metadata: dict) -> dict:
    """Shrink a message's metadata until it will fit in one Firestore
    document, dropping the least useful parts first."""
    if _document_size(metadata) <= _MAX_DOCUMENT_BYTES:
        return metadata

    trimmed = dict(metadata)
    logger.warning("Message metadata exceeds the Firestore document limit - trimming it.")

    # 1. The raw OCR dump is the usual culprit and the least needed later.
    text = trimmed.get("extracted_text")
    if isinstance(text, str) and len(text) > 2000:
        trimmed["extracted_text"] = text[:2000] + _TRIMMED_NOTE
        if _document_size(trimmed) <= _MAX_DOCUMENT_BYTES:
            return trimmed

    # 2. Then the per-model alternatives, which are display detail.
    analysis = dict(trimmed.get("analysis") or {})
    for result in analysis.get("results") or []:
        result.pop("alternatives", None)
    trimmed["analysis"] = analysis
    if _document_size(trimmed) <= _MAX_DOCUMENT_BYTES:
        return trimmed

    # 3. Last resort: keep only what a follow-up question actually needs.
    narrative = analysis.get("narrative") or {}
    trimmed["analysis"] = {
        "narrative": {
            "condition_key": narrative.get("condition_key"),
            "what_we_found": narrative.get("what_we_found"),
            "knowledge_available": narrative.get("knowledge_available"),
        },
        "trimmed": True,
    }
    trimmed.pop("extracted_text", None)
    trimmed.pop("youtube", None)
    return trimmed


# ----------------------------------------------------------------------
# Mock backend (file-based, dev only - not for production use)
# ----------------------------------------------------------------------
class _MockBackend:
    """Shape:
        users         : {email: user}
        conversations : {user_id: [{id, title, created_at, updated_at}]}
        messages      : {conversation_id: [message]}
        chat_history  : legacy flat per-user list, migrated on first read
    """

    def __init__(self):
        self._data = {"users": {}, "conversations": {}, "messages": {}, "chat_history": {}}
        self._load()

    def _load(self):
        if os.path.exists(_MOCK_DB_PATH):
            try:
                with open(_MOCK_DB_PATH, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                # Merge rather than replace, so a file written by an older
                # build (no conversations/messages keys) still works.
                self._data.update(loaded)
                for key in ("users", "conversations", "messages", "chat_history"):
                    self._data.setdefault(key, {})
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not read mock DB, starting fresh: %s", exc)

    def _save(self):
        os.makedirs(os.path.dirname(_MOCK_DB_PATH), exist_ok=True)
        with open(_MOCK_DB_PATH, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)

    def create_user(self, email: str, password_hash: str) -> dict:
        with _lock:
            if email in self._data["users"]:
                raise ValueError("An account with this email already exists.")
            user_id = str(uuid.uuid4())
            user = {
                "user_id": user_id,
                "email": email,
                "password_hash": password_hash,
                "preferred_language": "English",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self._data["users"][email] = user
            self._data["conversations"][user_id] = []
            self._save()
            return user

    def get_user_by_email(self, email: str) -> dict | None:
        return self._data["users"].get(email)

    def get_user_by_id(self, user_id: str) -> dict | None:
        for user in self._data["users"].values():
            if user["user_id"] == user_id:
                return user
        return None

    def update_language(self, user_id: str, language: str) -> None:
        with _lock:
            for user in self._data["users"].values():
                if user["user_id"] == user_id:
                    user["preferred_language"] = language
                    self._save()
                    return

    # ---- Conversations ----

    def _migrate_legacy_history(self, user_id: str) -> None:
        """Older builds kept one flat message list per user. Move it into a
        single conversation the first time we look, so nothing is lost when
        the multi-conversation model arrives."""
        legacy = self._data.get("chat_history", {}).get(user_id)
        if not legacy or self._data["conversations"].get(user_id):
            return
        conversation = {
            "id": str(uuid.uuid4()),
            "title": "Earlier conversation",
            "created_at": legacy[0].get("timestamp", datetime.now(timezone.utc).isoformat()),
            "updated_at": legacy[-1].get("timestamp", datetime.now(timezone.utc).isoformat()),
        }
        self._data["conversations"][user_id] = [conversation]
        self._data["messages"][conversation["id"]] = legacy
        self._data["chat_history"][user_id] = []
        logger.info("Migrated %d legacy messages into a conversation.", len(legacy))

    def create_conversation(self, user_id: str, title: str) -> dict:
        with _lock:
            now = datetime.now(timezone.utc).isoformat()
            conversation = {"id": str(uuid.uuid4()), "title": title, "created_at": now, "updated_at": now}
            self._data["conversations"].setdefault(user_id, []).append(conversation)
            self._data["messages"][conversation["id"]] = []
            self._save()
            return conversation

    def list_conversations(self, user_id: str) -> list[dict]:
        with _lock:
            self._migrate_legacy_history(user_id)
            items = list(self._data["conversations"].get(user_id, []))
        # Most recently active first.
        items.sort(key=lambda c: c.get("updated_at", ""), reverse=True)
        for item in items:
            item["message_count"] = len(self._data["messages"].get(item["id"], []))
        return items

    def get_conversation(self, user_id: str, conversation_id: str) -> dict | None:
        for conversation in self._data["conversations"].get(user_id, []):
            if conversation["id"] == conversation_id:
                return conversation
        return None

    def rename_conversation(self, user_id: str, conversation_id: str, title: str) -> None:
        with _lock:
            conversation = self.get_conversation(user_id, conversation_id)
            if conversation:
                conversation["title"] = title
                self._save()

    def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        with _lock:
            conversations = self._data["conversations"].get(user_id, [])
            remaining = [c for c in conversations if c["id"] != conversation_id]
            if len(remaining) == len(conversations):
                return False
            self._data["conversations"][user_id] = remaining
            self._data["messages"].pop(conversation_id, None)
            self._save()
            return True

    def append_message(self, user_id: str, conversation_id: str, message: dict) -> None:
        with _lock:
            self._data["messages"].setdefault(conversation_id, []).append(message)
            conversation = self.get_conversation(user_id, conversation_id)
            if conversation:
                conversation["updated_at"] = message.get(
                    "timestamp", datetime.now(timezone.utc).isoformat()
                )
            self._save()

    def get_messages(self, conversation_id: str, limit: int = 200) -> list[dict]:
        return self._data["messages"].get(conversation_id, [])[-limit:]


class FirebaseService:
    def __init__(self):
        # FORCE_LOCAL_STORAGE wins over real credentials. The test suite
        # relies on it: without it, running the tests against a configured
        # project would create accounts and conversations in the live
        # Firestore database.
        self.mock_mode = config.FORCE_LOCAL_STORAGE or not config.FIREBASE_CONFIGURED
        self.init_error = ""

        if not self.mock_mode:
            # Real credentials are present, but they can still be rejected
            # (expired key, wrong project, no network). Falling back to local
            # storage keeps the app usable instead of turning every single
            # API call into a 500 - which is exactly what used to happen.
            try:
                self._init_firebase()
                logger.info("Firebase initialized for project '%s'.", config.FIREBASE_PROJECT_ID)
                return
            except Exception as exc:  # noqa: BLE001
                self.mock_mode = True
                self.init_error = str(exc)
                logger.error(
                    "Firebase initialization failed (%s) - falling back to local storage "
                    "so the app stays usable. Check FIREBASE_* values in .env.",
                    exc,
                )

        logger.warning(
            "Using local mock storage (uploads/_mock_db.json). Fill in valid "
            "FIREBASE_* values in .env to switch to real Firebase."
        )
        self._backend = _MockBackend()
        self._firebase_app = None

    def _init_firebase(self):
        import firebase_admin
        from firebase_admin import credentials, firestore

        cred = credentials.Certificate(
            {
                "type": "service_account",
                "project_id": config.FIREBASE_PROJECT_ID,
                "client_email": config.FIREBASE_CLIENT_EMAIL,
                "private_key": config.FIREBASE_PRIVATE_KEY,
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        )
        self._firebase_app = firebase_admin.initialize_app(
            cred, {"storageBucket": config.FIREBASE_STORAGE_BUCKET}
        )
        self._db = firestore.client()

    # ---- Auth / users ----

    def _users_by_email(self, email: str, limit: int = 1) -> list:
        """Users matching an email, as Firestore documents.

        Uses FieldFilter rather than the positional form of where(), which
        google-cloud-firestore deprecated - the positional call still works
        but prints a UserWarning on every single lookup.
        """
        from google.cloud.firestore_v1.base_query import FieldFilter

        return list(
            self._db.collection("users")
            .where(filter=FieldFilter("email", "==", email))
            .limit(limit)
            .get()
        )

    def sign_up(self, email: str, password: str) -> dict:
        password_hash = generate_password_hash(password)
        if self.mock_mode:
            return self._backend.create_user(email, password_hash)

        if self._users_by_email(email, limit=1):
            raise ValueError("An account with this email already exists.")

        doc_ref = self._db.collection("users").document()
        user = {
            "user_id": doc_ref.id,
            "email": email,
            "password_hash": password_hash,
            "preferred_language": "English",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        doc_ref.set(user)
        return user

    def verify_login(self, email: str, password: str) -> dict | None:
        user = self.get_user_by_email(email)
        if not user:
            return None
        if not check_password_hash(user["password_hash"], password):
            return None
        return user

    def get_user_by_email(self, email: str) -> dict | None:
        if self.mock_mode:
            return self._backend.get_user_by_email(email)
        docs = self._users_by_email(email, limit=1)
        return docs[0].to_dict() if docs else None

    def get_user_by_id(self, user_id: str) -> dict | None:
        if self.mock_mode:
            return self._backend.get_user_by_id(user_id)
        doc = self._db.collection("users").document(user_id).get()
        return doc.to_dict() if doc.exists else None

    def update_preferred_language(self, user_id: str, language: str) -> None:
        if self.mock_mode:
            self._backend.update_language(user_id, language)
            return
        self._db.collection("users").document(user_id).update({"preferred_language": language})

    # ------------------------------------------------------------------
    # Conversations
    #
    # Messages belong to a conversation, not directly to a user, so a
    # person can keep several separate threads and come back to any of
    # them. Crucially it also scopes follow-up questions: "what caused
    # this?" resolves against the analysis in THIS conversation, never one
    # from an unrelated chat days earlier.
    # ------------------------------------------------------------------

    def _conversations_ref(self, user_id: str):
        return self._db.collection("users").document(user_id).collection("conversations")

    def create_conversation(self, user_id: str, title: str = "New conversation") -> dict:
        if self.mock_mode:
            return self._backend.create_conversation(user_id, title)

        now = datetime.now(timezone.utc).isoformat()
        doc_ref = self._conversations_ref(user_id).document()
        conversation = {
            "id": doc_ref.id,
            "title": title,
            "created_at": now,
            "updated_at": now,
            # Kept on the conversation document and incremented on append.
            # The alternative - counting the messages sub-collection when
            # listing - costs a query per conversation on every sidebar
            # refresh, which is the app's most frequent call.
            "message_count": 0,
        }
        doc_ref.set(conversation)
        return conversation

    def list_conversations(self, user_id: str) -> list[dict]:
        if self.mock_mode:
            return self._backend.list_conversations(user_id)

        docs = self._conversations_ref(user_id).order_by("updated_at").get()
        items = [d.to_dict() for d in docs]
        items.sort(key=lambda c: c.get("updated_at", ""), reverse=True)
        for item in items:
            item.setdefault("message_count", 0)
        return items

    def get_conversation(self, user_id: str, conversation_id: str) -> dict | None:
        if self.mock_mode:
            return self._backend.get_conversation(user_id, conversation_id)

        doc = self._conversations_ref(user_id).document(conversation_id).get()
        return doc.to_dict() if doc.exists else None

    def rename_conversation(self, user_id: str, conversation_id: str, title: str) -> None:
        if self.mock_mode:
            self._backend.rename_conversation(user_id, conversation_id, title)
            return
        self._conversations_ref(user_id).document(conversation_id).update({"title": title})

    def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        if self.mock_mode:
            return self._backend.delete_conversation(user_id, conversation_id)

        doc_ref = self._conversations_ref(user_id).document(conversation_id)
        if not doc_ref.get().exists:
            return False
        for message in doc_ref.collection("messages").stream():
            message.reference.delete()
        doc_ref.delete()
        return True

    def get_or_create_conversation(self, user_id: str, conversation_id: str | None) -> dict:
        """Resolve the conversation a request belongs to. An unknown or
        absent id starts a new one rather than erroring, so a stale tab
        never blocks the user."""
        if conversation_id:
            existing = self.get_conversation(user_id, conversation_id)
            if existing:
                return existing
        return self.create_conversation(user_id)

    # ---- Messages within a conversation ----

    def append_message(
        self, user_id: str, conversation_id: str, role: str, content: str, metadata: dict | None = None
    ) -> None:
        message = {
            "role": role,
            "content": content,
            "metadata": _fit_document(metadata or {}),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if self.mock_mode:
            self._backend.append_message(user_id, conversation_id, message)
            return

        from google.cloud import firestore

        doc_ref = self._conversations_ref(user_id).document(conversation_id)
        doc_ref.collection("messages").add(message)
        doc_ref.update(
            {
                "updated_at": message["timestamp"],
                "message_count": firestore.Increment(1),
            }
        )

    def get_messages(self, user_id: str, conversation_id: str, limit: int = 200) -> list[dict]:
        if self.mock_mode:
            return self._backend.get_messages(conversation_id, limit)

        # .get(), not .stream(): Firestore refuses to stream a query that
        # uses limit_to_last() - "Query results for queries that include
        # limit_to_last() constraints cannot be streamed." That raised on
        # every single attempt to open a conversation.
        docs = (
            self._conversations_ref(user_id)
            .document(conversation_id)
            .collection("messages")
            .order_by("timestamp")
            .limit_to_last(limit)
            .get()
        )
        return [d.to_dict() for d in docs]


_service_instance: FirebaseService | None = None


def get_firebase_service() -> FirebaseService:
    global _service_instance
    if _service_instance is None:
        _service_instance = FirebaseService()
    return _service_instance
