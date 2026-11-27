"""Local deployments database."""

import pytest
from deploy_fakes import new_deployment

from summon.core import db


def test_insert_get_update_list() -> None:
    dep = new_deployment("alpha-0001")
    assert dep.id is not None
    assert dep.label == "summon:alpha-0001"
    db.update(dep, instance_id=4242, status="ready", dph=0.1)

    loaded = db.get("alpha-0001")
    assert loaded is not None and loaded.instance_id == 4242 and loaded.status == "ready"
    assert db.get("4242") is not None  # by instance id
    assert db.get("missing") is None

    new_deployment("beta-0002")
    db.update(db.get("beta-0002"), status=db.DESTROYED)  # type: ignore[arg-type]
    assert [d.name for d in db.list_all(active_only=True)] == ["alpha-0001"]
    assert len(db.list_all()) == 2
    assert db.name_taken("beta-0002")


def test_update_rejects_unknown_fields() -> None:
    dep = new_deployment()
    with pytest.raises(ValueError):
        db.update(dep, bogus=1)


def test_migrations_are_idempotent() -> None:
    new_deployment("one-0001")
    with db.connect() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == len(db._MIGRATIONS)
    assert db.get("one-0001") is not None
