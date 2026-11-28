"""Knowledge bases, source documents and authoritative chunks."""
from alembic import op
import sqlalchemy as sa

revision = "0003"
down_revision = "0002"


def upgrade():
    op.create_table("knowledge_bases",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("owner", sa.String(100), nullable=False),
        sa.Column("name", sa.String(200), nullable=False))
    op.execute(sa.text("INSERT INTO knowledge_bases (id, owner, name) VALUES ('00000000-0000-0000-0000-000000000001', 'local', 'Default')"))
    op.create_table("documents",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("knowledge_base_id", sa.String(36), sa.ForeignKey("knowledge_bases.id"), nullable=False),
        sa.Column("filename", sa.String(200), nullable=False),
        sa.Column("suffix", sa.String(8), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("generation", sa.String(36), nullable=False),
        sa.Column("index_name", sa.String(100), nullable=False),
        sa.Column("error_code", sa.String(50), nullable=True))
    op.create_index("ix_documents_knowledge_base_id", "documents", ["knowledge_base_id"])
    op.create_table("chunks",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("document_id", sa.String(36), sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("generation", sa.String(36), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("page", sa.Integer(), nullable=True),
        sa.Column("content", sa.Text(), nullable=False))
    op.create_index("ix_chunks_document_id", "chunks", ["document_id"])


def downgrade():
    for table in ("chunks", "documents", "knowledge_bases"):
        op.drop_table(table)
