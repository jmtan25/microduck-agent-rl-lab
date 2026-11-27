"""Durable task state. Compare-and-set transitions prevent duplicate jobs."""

from __future__ import annotations
import json, sqlite3, time, uuid
from pathlib import Path
from contextlib import contextmanager


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,task INTEGER NOT NULL,mode TEXT NOT NULL,
              provider TEXT NOT NULL,goal TEXT NOT NULL,status TEXT NOT NULL,created REAL,updated REAL,report TEXT,error TEXT);
            CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,run_id TEXT NOT NULL,
              kind TEXT NOT NULL,data TEXT NOT NULL,created REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS event_run ON events(run_id,seq);
            CREATE TABLE IF NOT EXISTS automatic_reviews(experiment_id TEXT PRIMARY KEY,run_id TEXT,status TEXT,error TEXT);
            CREATE TABLE IF NOT EXISTS experiments(id TEXT PRIMARY KEY,run_id TEXT NOT NULL,card TEXT NOT NULL,
              sha TEXT NOT NULL,status TEXT NOT NULL,created REAL,updated REAL,result TEXT,error TEXT);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def create_run(self, task, mode, provider, goal):
        ident = uuid.uuid4().hex
        now = time.time()
        with self.connect() as db:
            db.execute(
                "INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?)",
                (ident, task, mode, provider, goal, "queued", now, now, None, None),
            )
        self.event(
            ident,
            "run_created",
            {"task": task, "mode": mode, "provider": provider, "goal": goal},
        )
        return self.run(ident)

    @staticmethod
    def _run(row):
        if not row:
            return None
        d = dict(row)
        d["report"] = json.loads(d["report"]) if d.get("report") else None
        return d

    def run(self, ident):
        with self.connect() as db:
            return self._run(
                db.execute("SELECT * FROM runs WHERE id=?", (ident,)).fetchone()
            )

    def runs(self, limit=60):
        with self.connect() as db:
            return [
                self._run(x)
                for x in db.execute(
                    "SELECT * FROM runs ORDER BY created DESC LIMIT ?", (limit,)
                )
            ]

    def transition_run(self, ident, old, status, report=None, error=None):
        old = [old] if isinstance(old, str) else list(old)
        with self.connect() as db:
            c = db.execute(
                "UPDATE runs SET status=?,updated=?,report=COALESCE(?,report),error=? WHERE id=? AND status IN ("
                + ",".join("?" for _ in old)
                + ")",
                (
                    status,
                    time.time(),
                    json.dumps(report, ensure_ascii=False, allow_nan=False)
                    if report is not None
                    else None,
                    error,
                    ident,
                    *old,
                ),
            )
            return c.rowcount == 1

    def event(self, run_id, kind, data):
        with self.connect() as db:
            c = db.execute(
                "INSERT INTO events(run_id,kind,data,created) VALUES(?,?,?,?)",
                (
                    run_id,
                    kind,
                    json.dumps(data, ensure_ascii=False, allow_nan=False),
                    time.time(),
                ),
            )
            return c.lastrowid

    def events(self, run_id, after=0):
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM events WHERE run_id=? AND seq>? ORDER BY seq LIMIT 2000",
                (run_id, after),
            ).fetchall()
        return [{**dict(x), "data": json.loads(x["data"])} for x in rows]

    def create_experiment(self, run_id, card, sha):
        ident = uuid.uuid4().hex
        now = time.time()
        with self.connect() as db:
            db.execute(
                "INSERT INTO experiments VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    ident,
                    run_id,
                    json.dumps(card, ensure_ascii=False, allow_nan=False),
                    sha,
                    "draft",
                    now,
                    now,
                    None,
                    None,
                ),
            )
        self.event(
            run_id, "experiment_drafted", {"id": ident, "sha": sha, "card": card}
        )
        return self.experiment(ident)

    @staticmethod
    def _experiment(row):
        if not row:
            return None
        d = dict(row)
        d["card"] = json.loads(d["card"])
        d["result"] = json.loads(d["result"]) if d["result"] else None
        return d

    def experiment(self, ident):
        with self.connect() as db:
            return self._experiment(
                db.execute("SELECT * FROM experiments WHERE id=?", (ident,)).fetchone()
            )

    def experiments(self, run_id=None):
        with self.connect() as db:
            rows = (
                db.execute(
                    "SELECT * FROM experiments WHERE run_id=? ORDER BY created",
                    (run_id,),
                ).fetchall()
                if run_id
                else db.execute(
                    "SELECT * FROM experiments ORDER BY created DESC LIMIT 100"
                ).fetchall()
            )
        return [self._experiment(x) for x in rows]

    def transition_experiment(self, ident, old, status, result=None, error=None):
        old = [old] if isinstance(old, str) else list(old)
        with self.connect() as db:
            c = db.execute(
                "UPDATE experiments SET status=?,updated=?,result=COALESCE(?,result),error=? WHERE id=? AND status IN ("
                + ",".join("?" for _ in old)
                + ")",
                (
                    status,
                    time.time(),
                    json.dumps(result, ensure_ascii=False, allow_nan=False)
                    if result is not None
                    else None,
                    error,
                    ident,
                    *old,
                ),
            )
            return c.rowcount == 1

    def recover_runs(self):
        with self.connect() as db:
            rows = db.execute(
                "SELECT id FROM runs WHERE status IN ('queued','running')"
            ).fetchall()
            db.execute(
                "UPDATE runs SET status='interrupted',error='Service restarted; no automatic model retry',updated=? WHERE status IN ('queued','running')",
                (time.time(),),
            )
        return [x["id"] for x in rows]

    def active_experiments(self):
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM experiments WHERE status IN ('launching','running','unknown','recovering') ORDER BY created"
            ).fetchall()
        return [self._experiment(x) for x in rows]

    def claim_review(self, experiment_id):
        with self.connect() as db:
            c = db.execute(
                "INSERT OR IGNORE INTO automatic_reviews VALUES(?,NULL,'claimed',NULL)",
                (experiment_id,),
            )
            return c.rowcount == 1

    def review(self, experiment_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM automatic_reviews WHERE experiment_id=?",
                (experiment_id,),
            ).fetchone()
        return dict(row) if row else None

    def finish_review_claim(self, experiment_id, run_id=None, error=None):
        with self.connect() as db:
            db.execute(
                "UPDATE automatic_reviews SET run_id=?,status=?,error=? WHERE experiment_id=?",
                (run_id, "started" if run_id else "failed", error, experiment_id),
            )

    def reviewed_experiments(self, run_id):
        ids = set()
        with self.connect() as db:
            ids.update(
                row[0]
                for row in db.execute(
                    "SELECT experiment_id FROM automatic_reviews WHERE run_id=?",
                    (run_id,),
                )
            )
        for event in self.events(run_id):
            if (
                event["kind"] == "tool_result"
                and event["data"].get("tool") == "read_experiment"
            ):
                ident = event["data"].get("result", {}).get("id")
                if ident:
                    ids.add(ident)
        return [
            value
            for ident in sorted(ids)
            if (value := self.experiment(ident)) is not None
        ]
