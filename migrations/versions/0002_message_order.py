"""Ensure each message occupies a unique position within its session."""
from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade():
    with op.batch_alter_table("messages") as batch:
        batch.create_unique_constraint("uq_messages_position", ["session_id", "position"])


def downgrade():
    with op.batch_alter_table("messages") as batch:
        batch.drop_constraint("uq_messages_position", type_="unique")
