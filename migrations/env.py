from alembic import context
from agent_project.storage import Base, database_url, engine_for
from agent_project.knowledge import models

engine = engine_for(database_url())
with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()
