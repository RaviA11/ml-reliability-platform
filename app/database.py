import json
import os
from datetime import datetime, timezone

from sqlalchemy import (
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    event,
    select,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    sessionmaker,
)


DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "sqlite:///predictions.db",
)

# SQLite serializes writes. Under concurrent load the default
# behaviour is to fail immediately on a locked database, so a busy
# timeout makes writers wait instead. Configurable so the benchmark
# can measure the default and the tuned configuration.
SQLITE_BUSY_TIMEOUT_SECONDS = float(
    os.environ.get("SQLITE_BUSY_TIMEOUT", "5")
)

# WAL (write-ahead logging) lets readers proceed during a write and
# reduces writer contention. Off by default so the benchmark baseline
# reflects the original configuration; set SQLITE_WAL=1 to enable.
SQLITE_WAL_ENABLED = os.environ.get("SQLITE_WAL", "0") == "1"

_is_sqlite = DATABASE_URL.startswith("sqlite")

if _is_sqlite:
    engine = create_engine(
        DATABASE_URL,
        connect_args={
            "check_same_thread": False,
            "timeout": SQLITE_BUSY_TIMEOUT_SECONDS,
        },
    )
else:
    engine = create_engine(DATABASE_URL)


@event.listens_for(engine, "connect")
def _configure_sqlite_connection(dbapi_connection, connection_record):
    """Apply per-connection SQLite pragmas.

    Pragmas are connection-scoped, so they are set on every new
    connection rather than once at startup. journal_mode is a
    persistent database property, but re-issuing it is harmless.
    """
    if not _is_sqlite or not SQLITE_WAL_ENABLED:
        return

    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA journal_mode=WAL")
        # NORMAL trades a small durability guarantee for far fewer
        # fsyncs per commit. In WAL mode a crash can lose the most
        # recent transactions but cannot corrupt the database.
        cursor.execute("PRAGMA synchronous=NORMAL")
    finally:
        cursor.close()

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


class PredictionFeatureLog(Base):
    __tablename__ = "prediction_feature_logs"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
    )

    request_id: Mapped[str] = mapped_column(
        String(36),
        unique=True,
        index=True,
    )

    features_json: Mapped[str] = mapped_column(Text)

class GroundTruthLabel(Base):
    __tablename__ = "ground_truth_labels"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
    )

    request_id: Mapped[str] = mapped_column(
        String(36),
        unique=True,
        index=True,
    )

    actual_label: Mapped[int] = mapped_column(Integer)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )


def init_database() -> None:
    Base.metadata.create_all(bind=engine)


def save_prediction(
    request_id: str,
    model_version: str,
    prediction: int,
    confidence: float,
    threshold: float,
    latency_ms: float,
    features: list[float],
) -> None:
    with SessionLocal() as session:
        prediction_record = PredictionLog(
            request_id=request_id,
            model_version=model_version,
            prediction=prediction,
            confidence=confidence,
            threshold=threshold,
            latency_ms=latency_ms,
        )

        feature_record = PredictionFeatureLog(
            request_id=request_id,
            features_json=json.dumps(features),
        )

        session.add(prediction_record)
        session.add(feature_record)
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


def get_recent_feature_records(
    limit: int = 100,
) -> list[list[float]]:
    with SessionLocal() as session:
        statement = (
            select(PredictionFeatureLog)
            .order_by(PredictionFeatureLog.id.desc())
            .limit(limit)
        )

        records = session.scalars(statement).all()

    return [
        json.loads(record.features_json)
        for record in records
    ]

def save_ground_truth(
    request_id: str,
    actual_label: int,
) -> None:
    with SessionLocal() as session:
        prediction_statement = select(
            PredictionLog
        ).where(
            PredictionLog.request_id == request_id
        )

        prediction_record = session.scalar(
            prediction_statement
        )

        if prediction_record is None:
            raise ValueError(
                f"No prediction exists for request ID "
                f"{request_id}."
            )

        label_statement = select(
            GroundTruthLabel
        ).where(
            GroundTruthLabel.request_id == request_id
        )

        existing_label = session.scalar(
            label_statement
        )

        if existing_label is None:
            label_record = GroundTruthLabel(
                request_id=request_id,
                actual_label=actual_label,
            )
            session.add(label_record)
        else:
            existing_label.actual_label = actual_label

        session.commit()


def get_labeled_predictions(
    limit: int = 100,
) -> list[dict]:
    with SessionLocal() as session:
        statement = (
            select(
                PredictionLog,
                GroundTruthLabel,
            )
            .join(
                GroundTruthLabel,
                PredictionLog.request_id
                == GroundTruthLabel.request_id,
            )
            .order_by(
                GroundTruthLabel.id.desc()
            )
            .limit(limit)
        )

        rows = session.execute(statement).all()

    return [
        {
            "request_id": prediction.request_id,
            "prediction": prediction.prediction,
            "confidence": prediction.confidence,
            "actual_label": label.actual_label,
            "model_version": prediction.model_version,
        }
        for prediction, label in rows
    ]