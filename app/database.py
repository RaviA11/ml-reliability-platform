from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


DATABASE_URL = "sqlite:///predictions.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)


class Base(DeclarativeBase):
    pass


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
    )

    request_id: Mapped[str] = mapped_column(
        String(36),
        unique=True,
        index=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )

    model_version: Mapped[str] = mapped_column(String(100))
    prediction: Mapped[int] = mapped_column(Integer)
    confidence: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    latency_ms: Mapped[float] = mapped_column(Float)


def init_database() -> None:
    Base.metadata.create_all(bind=engine)


def save_prediction(
    request_id: str,
    model_version: str,
    prediction: int,
    confidence: float,
    threshold: float,
    latency_ms: float,
) -> None:
    with SessionLocal() as session:
        record = PredictionLog(
            request_id=request_id,
            model_version=model_version,
            prediction=prediction,
            confidence=confidence,
            threshold=threshold,
            latency_ms=latency_ms,
        )

        session.add(record)
        session.commit()


def get_recent_predictions(limit: int = 20) -> list[dict]:
    with SessionLocal() as session:
        statement = (
            select(PredictionLog)
            .order_by(PredictionLog.id.desc())
            .limit(limit)
        )

        records = session.scalars(statement).all()

    return [
        {
            "request_id": record.request_id,
            "created_at": record.created_at.isoformat(),
            "model_version": record.model_version,
            "prediction": record.prediction,
            "confidence": record.confidence,
            "threshold": record.threshold,
            "latency_ms": record.latency_ms,
        }
        for record in records
    ]