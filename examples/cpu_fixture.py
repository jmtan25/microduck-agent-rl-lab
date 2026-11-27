"""Exercise the job transport without a robot, model call or GPU.

This is an explicit infrastructure fixture, never presented as task performance.
"""

import json, os, time
from pathlib import Path

root = Path(os.environ["MICRODUCK_JOB_DIR"])
time.sleep(0.2)
(root / "result.json").write_text(
    json.dumps(
        {
            "schema_version": 1,
            "kind": "transport_fixture",
            "new_robot_evaluation": False,
            "new_training": False,
            "message": "The approved command ran and wrote an artifact.",
        }
    )
)
