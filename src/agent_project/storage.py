from datetime import datetime, timezone
from functools import lru_cache
from os import environ
from uuid import uuid4

from dotenv import dotenv_values
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, create_engine, select, update, delete
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, Session
from sqlalchemy.engine import URL
from .access import owner


def now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class StoreError(Exception):
    def __init__(self, code, status, message):
        self.code, self.status, self.message = code, status, message


class Base(DeclarativeBase):
    pass


class Conversation(Base):
    __tablename__ = "sessions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    owner: Mapped[str] = mapped_column(String(64), default="local", server_default="local", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=now, index=True)
    revision: Mapped[int] = mapped_column(Integer, default=0)


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (UniqueConstraint("session_id", "position", name="uq_messages_position"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), index=True)
    position: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)


class ToolEvent(Base):
    __tablename__ = "tool_events"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), index=True)
    tool_name: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16))
    arguments_summary: Mapped[str] = mapped_column(String(200))
    duration_ms: Mapped[int] = mapped_column(Integer)


class ChatReceipt(Base):
    __tablename__ = "chat_receipts"
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), primary_key=True)
    key: Mapped[str] = mapped_column(String(36), primary_key=True)
    fingerprint: Mapped[str] = mapped_column(String(64))
    answer: Mapped[str] = mapped_column(Text)
    source_ids: Mapped[str] = mapped_column(Text)


def database_url():
    if environ.get("DATABASE_HOST"):
        required = ("MYSQL_USER", "MYSQL_PASSWORD", "MYSQL_DATABASE")
        if not all(environ.get(name) for name in required):
            raise StoreError("database_not_configured", 503, "缺少 MySQL 容器连接配置。")
        return URL.create("mysql+pymysql", username=environ["MYSQL_USER"],
                          password=environ["MYSQL_PASSWORD"], host=environ["DATABASE_HOST"],
                          port=3306, database=environ["MYSQL_DATABASE"], query={"charset": "utf8mb4"})
    url = environ.get("DATABASE_URL") or dotenv_values(".env", interpolate=False).get("DATABASE_URL")
    if not url:
        raise StoreError("database_not_configured", 503, "缺少 DATABASE_URL 配置。")
    return url


@lru_cache(maxsize=4)
def engine_for(url):
    driver = url.drivername if isinstance(url, URL) else url
    options = {"connect_timeout": 5, "read_timeout": 10, "write_timeout": 10} if driver.startswith("mysql") else {}
    return create_engine(url, pool_pre_ping=True, hide_parameters=True, connect_args=options)


def get_repository():
    return Repository(engine_for(database_url()), owner.get())


class Repository:
    def __init__(self, engine, owner="local"):
        self.engine = engine
        self.owner = owner

    def require(self, db, session_id):
        row = db.get(Conversation, session_id)
        if row is None or row.owner != self.owner:
            raise StoreError("session_not_found", 404, "会话不存在。")
        return row

    def create(self, title):
        with Session(self.engine, expire_on_commit=False) as db, db.begin():
            row = Conversation(id=str(uuid4()), title=title, owner=self.owner)
            db.add(row)
        return row

    def list(self, offset, limit):
        with Session(self.engine) as db:
            return list(db.scalars(select(Conversation).where(Conversation.owner == self.owner).order_by(
                Conversation.created_at, Conversation.id
            ).offset(offset).limit(limit)))

    def messages(self, session_id, offset, limit):
        with Session(self.engine) as db:
            self.require(db, session_id)
            return list(db.scalars(select(Message).where(Message.session_id == session_id)
                .order_by(Message.position, Message.id).offset(offset).limit(limit)))

    def context(self, session_id):
        with Session(self.engine) as db:
            row = self.require(db, session_id)
            revision = row.revision
            messages = list(db.scalars(select(Message).where(Message.session_id == session_id)
                .order_by(Message.position.desc()).limit(12)))
            return revision, [(m.role, m.content) for m in reversed(messages)]

    def receipt(self, session_id, key):
        with Session(self.engine) as db:
            self.require(db, session_id)
            return db.get(ChatReceipt, (session_id, key))

    def save_turn(self, session_id, revision, question, answer, events, receipt=None):
        with Session(self.engine) as db, db.begin():
            result = db.execute(update(Conversation).where(
                Conversation.id == session_id, Conversation.owner == self.owner, Conversation.revision == revision
            ).values(revision=revision + 1, updated_at=now()))
            if result.rowcount != 1:
                raise StoreError("session_conflict", 409, "会话已更新或删除，请重新获取记录后重试。")
            for index, (role, content) in enumerate((("user", question), ("assistant", answer))):
                db.add(Message(id=str(uuid4()), session_id=session_id, position=revision * 2 + index,
                               role=role, content=content))
            for event in events:
                db.add(ToolEvent(id=str(uuid4()), session_id=session_id, **event))
            if receipt is not None:
                db.add(receipt)

    def delete(self, session_id):
        with Session(self.engine) as db, db.begin():
            self.require(db, session_id)
            for table in (ChatReceipt, ToolEvent, Message):
                db.execute(delete(table).where(table.session_id == session_id))
            db.execute(delete(Conversation).where(Conversation.id == session_id))
