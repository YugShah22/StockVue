from datetime import date

from scripts.assess_historical import calendar_evidence
from scripts.ingest_historical import seed_security_master
from sqlalchemy.orm import Session


def test_calendar_round_trip(db_session: Session) -> None:
    seed_security_master(db_session, [])
    first = calendar_evidence(db_session, True)
    assert first == calendar_evidence(db_session, True)
    assert len(first.confirmed) == 82 and set(first.scheduled) == first.confirmed
    assert date(2024, 1, 20) in first.confirmed
    assert date(2024, 1, 22) not in first.confirmed
    assert date(2024, 3, 2) in first.confirmed
    assert date(2024, 1, 26) not in first.confirmed
