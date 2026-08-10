from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from app.config import settings

# Sync engine — used by Alembic migrations (pymysql)
SYNC_DATABASE_URL = settings.DATABASE_URL  # mysql+pymysql://...

# Async engine — used by FastAPI route handlers (aiomysql)
ASYNC_DATABASE_URL = settings.DATABASE_URL.replace("mysql+pymysql", "mysql+aiomysql")

sync_engine = create_engine(SYNC_DATABASE_URL, pool_pre_ping=True)
async_engine = create_async_engine(ASYNC_DATABASE_URL, echo=False, pool_pre_ping=True)

AsyncSessionLocal = async_sessionmaker(async_engine, expire_on_commit=False)
SyncSessionLocal = sessionmaker(sync_engine, autocommit=False, autoflush=False)


class Base(DeclarativeBase):
    pass


async def get_db() -> AsyncSession:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
