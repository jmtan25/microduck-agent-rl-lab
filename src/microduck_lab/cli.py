import argparse, json, shutil, sys, webbrowser
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from .config import Config
from .server import make_server
from .codex_rpc import AppServer


def main():
    p = argparse.ArgumentParser(
        description="MicroDuck Agent RL Lab · local task-oriented Coach"
    )
    p.add_argument(
        "command",
        choices=["serve", "doctor", "connect", "recompute", "profiles"],
        nargs="?",
        default="serve",
    )
    p.add_argument("--data-dir")
    p.add_argument(
        "--output", help="JSON destination for the fixed handoff96 recomputation"
    )
    p.add_argument("--workspace")
    p.add_argument("--port", type=int, default=8768)
    p.add_argument("--open", action="store_true")
    p.add_argument("--check-subscription", action="store_true")
    p.add_argument("--host")
    p.add_argument(
        "--task", choices=[str(i) for i in range(1, 9)] + ["all"], default="1"
    )
    p.add_argument(
        "--profiles-dir",
        default="lab-config",
        help="Private per-task connection profiles",
    )
    p.add_argument("--root", help="Remote task root using the documented layout")
    p.add_argument(
        "--profile", help="Private JSON with remote python/source_repo/checkpoint"
    )
    p.add_argument(
        "--remote-root", help="New remote directory for platform runtimes and jobs"
    )
    p.add_argument("--gpu", default="auto")
    p.add_argument(
        "--asset-cache",
        help="Optional local directory with pinned public source.tar.gz and checkpoint.pt",
    )
    p.add_argument(
        "--bootstrap",
        action="store_true",
        help="Install pinned basketball assets/environment; never train",
    )
    p.add_argument("--uv-binary", help="Optional existing remote uv executable")
    p.add_argument("--uv-cache", help="Optional remote uv package cache to reuse")
    args = p.parse_args()
    try:
        if args.command == "profiles":
            from .task_connection import write_profiles

            print(
                json.dumps(
                    write_profiles(args.profiles_dir), ensure_ascii=False, indent=2
                )
            )
            return
        if args.command == "recompute":
            from pathlib import Path
            from .catalog import analyze

            result = analyze("handoff96")
            text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
            if args.output:
                path = Path(args.output)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
                counts = ", ".join(
                    f"{model}={values['successes']}/{values['trials']}"
                    for model, values in result["totals"].items()
                )
                print(f"Recomputed handoff96: {counts}. JSON: {path}")
            else:
                print(text, end="")
            return
        conf = Config.load(args.data_dir, args.workspace)
        if conf.codex_binary == "codex" and not shutil.which("codex"):
            from pathlib import Path

            mac = Path(
                "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
            )
            if mac.exists():
                conf.codex_binary = str(mac)
        if args.command == "connect":
            if not args.host:
                raise ValueError("connect requires --host (SSH alias)")
            from pathlib import Path
            from .connection import connect
            from .task_connection import connect_task

            selected = list(range(1, 9)) if args.task == "all" else [int(args.task)]
            if args.bootstrap and selected != [1]:
                raise ValueError(
                    "Automatic environment bootstrap is basketball-specific; prepare task environments and use their profiles"
                )
            results = []
            for task_id in selected:
                profile_path = args.profile or (
                    str(Path(args.profiles_dir) / f"task-{task_id:02}.local.json")
                    if args.task == "all"
                    else None
                )
                profile = (
                    json.loads(Path(profile_path).read_text()) if profile_path else None
                )
                if task_id == 1:
                    result = connect(
                        conf,
                        args.host,
                        args.root,
                        profile,
                        args.remote_root,
                        args.gpu,
                        args.bootstrap,
                        args.port,
                        args.asset_cache,
                        args.uv_binary,
                        args.uv_cache,
                    )
                else:
                    if not profile or profile.get("task_id") != task_id:
                        raise ValueError(
                            "Use the matching task profile; generate with microduck-lab profiles"
                        )
                    result = connect_task(
                        conf, args.host, profile, args.remote_root, args.gpu, args.port
                    )
                results.append(result)
            print(
                json.dumps(
                    results if args.task == "all" else results[0],
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        if args.command == "doctor":
            result = {
                "python": sys.version.split()[0],
                "workspace_configured": bool(conf.workspace_root),
                "codex_available": bool(shutil.which(conf.codex_binary)),
                "adapters": len(conf.adapters),
            }
            if args.check_subscription:
                with AppServer(conf.codex_binary) as app:
                    result["subscription"] = {
                        k: v
                        for k, v in app.subscription_status().items()
                        if not k.startswith("_")
                    }
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if args.port:
            try:
                req = Request(
                    f"http://127.0.0.1:{args.port}/api/status",
                    headers={"Authorization": "Bearer " + conf.token},
                )
                with urlopen(req, timeout=1) as response:
                    existing = json.load(response)
                if existing.get("version"):
                    url = f"http://127.0.0.1:{args.port}/#token={conf.token}"
                    print("Existing local workbench: " + url, flush=True)
                    if args.open:
                        webbrowser.open(url)
                    return
            except HTTPError as exc:
                exc.close()
            except Exception:
                pass
        server = make_server(conf, args.port)
        port = server.server_address[1]
        url = f"http://127.0.0.1:{port}/#token={conf.token}"
        print("MicroDuck Agent RL Lab · local only\n" + url, flush=True)
        print(
            "This URL grants local app access. Do not share it. GPU execution requires a reviewed experiment card.",
            flush=True,
        )
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.app.close()
            server.server_close()
    except Exception as exc:
        p.exit(1, "Error: " + str(exc) + "\n")


if __name__ == "__main__":
    main()
