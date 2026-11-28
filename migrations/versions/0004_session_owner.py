"""Assign existing sessions to the local workspace."""
from alembic import op
import sqlalchemy as sa

revision = "0004"
down_revision = "0003"


def upgrade():
    op.add_column("sessions", sa.Column("owner", sa.String(64), nullable=False, server_default="local"))
    op.create_index("ix_sessions_owner", "sessions", ["owner"])


def downgrade():
    if op.get_bind().execute(sa.text(
        "SELECT 1 FROM sessions WHERE owner <> 'local' LIMIT 1"
    )).first():
        raise RuntimeError("Downgrade would expose sessions belonging to protected workspaces.")
    op.drop_index("ix_sessions_owner", table_name="sessions")
    op.drop_column("sessions", "owner")
